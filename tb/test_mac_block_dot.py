"""cocotb test: mac_block_dot (W4/W8 x A16) vs the Potionmaster reference block dot, bit-exact.
Run: python tb/test_mac_block_dot.py   (needs env.ps1 tools on PATH)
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
from potionmaster.formats import W4, W8, unpack_rows   # noqa: E402  (the reference's own unpacker)

LATENCY = 2


def ref_block_dot(fmt, wbytes, xq):
    """Unpack exactly as the reference machine does (one 32-block of a row), then the exact integer dot."""
    if fmt == W4:   # a 144-byte super-block holds 8 blocks; place ours as block 0, scales irrelevant here
        sb = np.zeros(144, np.uint8); sb[:16] = wbytes
        q = unpack_rows(W4, sb, 1, 256)[0][0, 0]
    else:
        sb = np.zeros(272, np.uint8); sb[:32] = wbytes
        q = unpack_rows(W8, sb, 1, 256)[0][0, 0]
    return int(np.dot(q.astype(np.int64), np.asarray(xq, np.int64)))


def pack(fmt, wbytes, xq):
    return (int.from_bytes(bytes(wbytes), 'little'),
            int.from_bytes(np.asarray(xq, '<i2').tobytes(), 'little'))


def vectors(rng, n):
    a = 32767
    edge = [(W4, [0x00] * 16, [-a] * 32),               # all W4 weights -8, x = -max: max positive
            (W4, [0xFF] * 16, [a] * 32),                # all +7
            (W4, [0x88] * 16, [rng.randint(-a, a) for _ in range(32)]),   # all-zero weights
            (W8, [0x81] * 32, [-a] * 32),               # -127 x -32767: largest W8 positive
            (W8, [0x81] * 32, [a] * 32),                # largest W8 negative
            (W8, [0x7F] * 32, [a] * 32)]
    rand = [(fmt, [rng.randrange(256) for _ in range(16 if fmt == W4 else 32)],
             [rng.randint(-a, a) for _ in range(32)]) for fmt in (W4, W8) for _ in range(n // 2)]
    rng.shuffle(rand)
    return edge + rand


@cocotb.test()
async def random_and_edge_blocks(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    rng, expected, checked = random.Random(1), deque(), 0
    stim = vectors(rng, 3000)
    for i in range(len(stim) + LATENCY + 1):
        if i < len(stim):
            fmt, wb, x = stim[i]
            dut.w_fmt.value = int(fmt == W8)
            dut.w.value, dut.x.value = pack(fmt, wb, x)
            valid = rng.random() < 0.9 or i == 0   # bubbles exercise the valid pipe
            dut.in_valid.value = int(valid)
            if valid:
                expected.append(ref_block_dot(fmt, wb, x))
        else:
            dut.in_valid.value = 0
        await RisingEdge(dut.clk)
        await ReadOnly()
        if dut.out_valid.value:
            got, want = dut.sum.value.to_signed(), expected.popleft()
            assert got == want, f'block {checked}: got {got}, want {want}'
            checked += 1
        await NextTimeStep()
    assert not expected and checked > 2500, f'checked {checked}, left {len(expected)}'
    dut._log.info(f'{checked} blocks (W4 and W8 x A16) matched the reference exactly')


def test_mac_block_dot():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / 'mac_block_dot.sv'], hdl_toplevel='mac_block_dot',
                 build_dir=ROOT / 'build' / 'mac_block_dot', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='mac_block_dot', test_module='test_mac_block_dot', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_mac_block_dot()
