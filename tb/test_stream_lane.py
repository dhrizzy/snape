"""cocotb test: stream_lane fed the real HBPrince DDR layout must equal the reference machine's GEMV, bit-exact.
Run: python tb/test_stream_lane.py   (needs env.ps1 tools on PATH)
"""
import random
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, NextTimeStep

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
from potionmaster.build import Builder                               # noqa: E402
from potionmaster.formats import F32, W4, W8, SB, cdiv, row_bytes, quant_a16   # noqa: E402
from potionmaster.ref import Machine                                 # noqa: E402

CASES = [(W4, 13, 320), (W8, 9, 256), (W4, 8, 864), (W8, 5, 288)]   # (fmt, rows, cols): padding + odd rows


def reference(fmt, w, x):
    """Run the actual reference machine: one GEMV over the packed matrix. Returns (packed bytes, y, x blocks)."""
    rows, cols = w.shape
    b = Builder()
    off = b.matrix(fmt, w)
    b.gemv(fmt, 0, 4096, off, rows, cols)
    img = b.image(0)
    m = Machine(img)
    m.sp[4096:4096 + cols] = x
    m.run(0, 0)
    blob = img.regions[0][1]
    nsb = cdiv(cols, SB)
    xp = np.zeros(nsb * SB, F32); xp[:cols] = x
    q, d = quant_a16(xp)
    return blob[off:off + 4 * cdiv(rows, 4) * row_bytes(fmt, cols)], m.sp[:rows].copy(), q, d, nsb


@cocotb.test()
async def lane0_matches_reference_gemv(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    rng = np.random.default_rng(5)
    total = 0
    for fmt, rows, cols in CASES:
        dut.rst_n.value = 0
        dut.beat_valid.value = 0
        dut.xq_we.value = dut.xf_we.value = 0
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        w = rng.normal(size=(rows, cols)).astype(F32)
        x = (rng.normal(size=cols) * np.where(rng.random(cols) < 0.03, 40, 1)).astype(F32)
        packed, y, q, d, nsb = reference(fmt, w, x)
        for k in range(len(q)):                                   # load the A16 activation blocks
            dut.xq_we.value, dut.xq_addr.value = 1, k
            dut.x_q.value = int.from_bytes(q[k].astype('<i2').tobytes(), 'little')
            dut.x_d.value = int(np.asarray(d[k], F32).view(np.uint32))
            await RisingEdge(dut.clk)
        dut.xq_we.value = 0
        dut.w_fmt.value, dut.nsb.value = int(fmt == W8), nsb
        rb = row_bytes(fmt, cols)
        lane_rows = list(range(0, rows, 4))                       # lane 0's row-set: rows 0, 4, 8, ...
        data = bytes(packed[:len(lane_rows) * rb])
        beats = [int.from_bytes(data[i:i + 16], 'little') for i in range(0, len(data), 16)]
        got, i = [], 0
        while len(got) < len(lane_rows):
            send = i < len(beats) and pyrng.random() < 0.85
            dut.beat_valid.value = int(send)
            if send:
                dut.beat.value = beats[i]
            ready = bool(dut.beat_ready.value)      # ready as the DUT sees it at this edge (registered state)
            await RisingEdge(dut.clk)
            await ReadOnly()
            if send and ready:
                i += 1
            if dut.out_valid.value:
                got.append(int(dut.y.value))
            await NextTimeStep()
        want = [int(np.asarray(y[r], F32).view(np.uint32)) for r in lane_rows]
        assert got == want, f'fmt {fmt} {rows}x{cols}: got {[hex(g) for g in got]} want {[hex(v) for v in want]}'
        total += len(got)
    dut._log.info(f'{total} rows from packed DDR beats bit-exact with the reference GEMV (W4/W8, padded cols)')


pyrng = random.Random(9)


def test_stream_lane():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp_conv.sv', 'fp_pipe.sv', 'mac_block_dot.sv', 'stream_lane.sv')],
                 hdl_toplevel='stream_lane', includes=[ROOT / 'rtl'], build_dir=ROOT / 'build' / 'stream_lane', timescale=('1ns', '1ps'),
                 always=True)
    runner.test(hdl_toplevel='stream_lane', test_module='test_stream_lane', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_stream_lane()
