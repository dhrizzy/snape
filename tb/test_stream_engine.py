"""cocotb test: stream_engine runs whole GEMVs from a DDR model holding the real packed matrix; every output row
must equal the reference machine's GEMV bit-exactly. Memory: 4 ports, in-order, random latency and stalls.
Run: python tb/test_stream_engine.py   (needs env.ps1 tools on PATH)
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
from potionmaster.build import Builder                     # noqa: E402
from potionmaster.formats import F32, W4, W8, W16          # noqa: E402
from potionmaster.ref import Machine                       # noqa: E402

CASES = [(W4, 13, 320), (W8, 10, 288), (W4, 33, 512), (W8, 6, 864), (W16, 6, 256), (W16, 11, 96)]
BASE = 0x1000


def reference(fmt, w, x):
    rows, cols = w.shape
    b = Builder()
    off = b.matrix(fmt, w)
    b.gemv(fmt, 0, 8192, off, rows, cols)
    img = b.image(0)
    m = Machine(img)
    m.sp[8192:8192 + cols] = x
    m.run(0, 0)
    return bytes(img.regions[0][1][off:]), m.sp[:rows].copy()


@cocotb.test()
async def gemv_matches_reference(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    rng, prng = np.random.default_rng(2), random.Random(4)
    total = 0
    for fmt, rows, cols in CASES:
        w = rng.normal(size=(rows, cols)).astype(F32)
        x = (rng.normal(size=cols) * np.where(rng.random(cols) < 0.03, 40, 1)).astype(F32)
        mem, y = reference(fmt, w, x)
        dut.rst_n.value = 0
        dut.start.value = 0
        dut.m_req_ready.value = 0
        dut.m_rsp_valid.value = 0
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        dut.w_fmt.value, dut.rows.value, dut.cols.value, dut.base.value = fmt, rows, cols, BASE
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        inflight = [deque() for _ in range(4)]       # (ready_cycle, beat) per lane, in order
        got, cyc, xdata = {}, 0, 0
        while True:
            # drive: scratchpad read data (registered), memory request acceptance and responses
            ready = [prng.random() < 0.8 for _ in range(4)]
            dut.m_req_ready.value = sum(int(r) << j for j, r in enumerate(ready))
            rv, rd = 0, [0] * 4
            for j in range(4):
                if inflight[j] and inflight[j][0][0] <= cyc:
                    rv |= 1 << j
                    rd[j] = inflight[j].popleft()[1]
            dut.m_rsp_valid.value = rv
            for j in range(4):
                dut.m_rsp_data[j].value = rd[j]
            dut.x_rd_data.value = xdata
            await ReadOnly()
            reqv = int(dut.m_req_valid.value)
            xen, xaddr = int(dut.x_rd_en.value), int(dut.x_rd_addr.value)
            addrs = [int(dut.m_req_addr[j].value) for j in range(4)]
            if dut.y_valid.value:
                got[int(dut.y_row.value)] = int(dut.y_data.value)
            done = bool(dut.done.value)
            await RisingEdge(dut.clk)
            cyc += 1
            for j in range(4):
                if reqv >> j & 1 and ready[j]:
                    a = addrs[j] - BASE
                    inflight[j].append((cyc + prng.randint(5, 40), int.from_bytes(mem[a:a + 16], 'little')))
            xdata = sum(int(np.asarray(x[xaddr + k], F32).view(np.uint32)) << (32 * k) for k in range(4)) if xen else 0
            await NextTimeStep()
            if done or cyc > 200000:
                break
        want = {r: int(np.asarray(y[r], F32).view(np.uint32)) for r in range(rows)}
        assert got == want, f'fmt {fmt} {rows}x{cols}: rows wrong/missing: ' \
                            f'{[r for r in range(rows) if got.get(r) != want[r]][:8]}'
        total += rows
        dut._log.info(f'GEMV {rows}x{cols} { {W4: "W4", W8: "W8", W16: "W16"}[fmt] }: {cyc} cycles, all rows bit-exact')
    dut._log.info(f'{total} rows across {len(CASES)} GEMVs bit-exact with the reference machine')


def test_stream_engine():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    srcs = ('fp32.sv', 'fp_pipe.sv', 'fp_conv.sv', 'a16_quant.sv', 'mac_block_dot.sv', 'stream_lane.sv',
            'stream_engine.sv')
    runner.build(sources=[ROOT / 'rtl' / f for f in srcs], hdl_toplevel='stream_engine', includes=[ROOT / 'rtl'],
                 build_dir=ROOT / 'build' / 'stream_engine', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='stream_engine', test_module='test_stream_engine', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_stream_engine()
