"""cocotb test: gemv_lane (W4/W8 x A16, FP32 block accumulation) vs the reference formats.dot_q, bit-exact.
Run: python tb/test_gemv_lane.py   (needs env.ps1 tools on PATH)
"""
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, NextTimeStep

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
from potionmaster.formats import F32, W4, W8, quant_a16, unpack_rows, dot_q   # noqa: E402


def make_row(rng, fmt, nb):
    """Random row of nb blocks: raw block bytes + fp16 scales, and the reference's view (q, d) of them."""
    raw, q, d16 = [], [], []
    for _ in range(nb):
        if fmt == W4:
            b = np.array([rng.randrange(256) for _ in range(16)], np.uint8)
            sb = np.zeros(144, np.uint8); sb[:16] = b
            q.append(unpack_rows(W4, sb, 1, 256)[0][0, 0])
        else:
            b = np.array([rng.randrange(256) for _ in range(32)], np.uint8)
            sb = np.zeros(272, np.uint8); sb[:32] = b
            q.append(unpack_rows(W8, sb, 1, 256)[0][0, 0])
        raw.append(b)
        d16.append(np.float16(rng.uniform(-0.05, 0.05) * 10 ** rng.uniform(-3, 0)))
    return raw, np.stack(q), np.array(d16, np.float16)


@cocotb.test()
async def rows_match_reference(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    rng, exp, checked = random.Random(3), deque(), 0
    stream = []
    for r in range(600):
        fmt, nb = (W4, W8)[r % 2], rng.randint(1, 12)
        raw, q, d16 = make_row(rng, fmt, nb)
        x = np.array([rng.gauss(0, 1) * (30 if rng.random() < 0.05 else 1) for _ in range(32 * nb)], F32)
        qx, dx = quant_a16(x)
        want = dot_q(q[None], d16.astype(F32)[None], qx, dx)[0]
        exp.append(int(np.asarray(want, F32).view(np.uint32)))
        for k in range(nb):
            stream.append(dict(fmt=fmt, w=int.from_bytes(raw[k].tobytes(), 'little'),
                               dw=int(np.asarray(d16[k]).view(np.uint16)),
                               x=int.from_bytes(qx[k].astype('<i2').tobytes(), 'little'),
                               dx=int(np.asarray(dx[k], F32).view(np.uint32)), first=k == 0, last=k == nb - 1))
    i = 0
    while i < len(stream) or exp:
        if i < len(stream) and rng.random() < 0.85:   # bubbles between blocks
            s = stream[i]
            dut.in_valid.value, dut.in_first.value, dut.in_last.value = 1, int(s['first']), int(s['last'])
            dut.w_fmt.value, dut.w.value, dut.dw.value = int(s['fmt'] == W8), s['w'], s['dw']
            dut.x.value, dut.dx.value = s['x'], s['dx']
            i += 1
        else:
            dut.in_valid.value = 0
        await RisingEdge(dut.clk)
        await ReadOnly()
        if dut.out_valid.value:
            got, want = int(dut.y.value), exp.popleft()
            assert got == want, f'row {checked}: got {got:#010x}, want {want:#010x}'
            checked += 1
        await NextTimeStep()
        if i >= len(stream) and not exp:
            break
    assert checked == 600, checked
    dut._log.info(f'{checked} rows (W4/W8 x A16, 1-12 blocks) bit-exact with the reference dot_q')


def test_gemv_lane():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp_conv.sv', 'mac_block_dot.sv', 'gemv_lane.sv')],
                 hdl_toplevel='gemv_lane', build_dir=ROOT / 'build' / 'gemv_lane', timescale=('1ns', '1ps'),
                 always=True)
    runner.test(hdl_toplevel='gemv_lane', test_module='test_gemv_lane', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_gemv_lane()
