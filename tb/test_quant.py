"""cocotb test: the pipelined fdiv vs numpy and a16_quant vs formats.quant_a16, bit-exact, one input per cycle.
Run: python tb/test_quant.py   (needs env.ps1 tools on PATH)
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
from potionmaster.formats import F32, quant_a16   # noqa: E402


def u32(x):
    return int(np.asarray(x, F32).view(np.uint32))


async def stream(dut, drive, sample, inputs, lat):
    """Apply inputs[k] after edge k; the result of input k is sampled after edge k + lat."""
    outs = []
    for k in range(len(inputs) + lat + 1):
        await RisingEdge(dut.clk)
        await ReadOnly()
        outs.append(sample())
        await NextTimeStep()
        if k < len(inputs):
            drive(inputs[k])
    return [outs[k + lat] for k in range(len(inputs))]


@cocotb.test()
async def div_and_quant_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    rng = random.Random(11)
    await RisingEdge(dut.clk)
    await ReadOnly()
    ldiv, lq = int(dut.ldiv.value), int(dut.lq.value)
    await NextTimeStep()
    bad = []
    pairs = []
    for _ in range(20000):   # divider: raw bits + typical magnitudes
        a = rng.getrandbits(32) if rng.random() < 0.4 else u32(F32(rng.gauss(0, 1) * 10 ** rng.uniform(-30, 30)))
        b = rng.getrandbits(32) if rng.random() < 0.4 else u32(F32(rng.gauss(0, 1) * 10 ** rng.uniform(-30, 30)))
        pairs.append((a, b))

    def drive_div(ab):
        dut.da.value, dut.db.value = ab
    got = await stream(dut, drive_div, lambda: int(dut.dy.value) if dut.dy.value.is_resolvable else -1, pairs, ldiv)
    with np.errstate(all='ignore'):
        for (a, b), g in zip(pairs, got):
            want = np.asarray(a, np.uint32).view(F32) / np.asarray(b, np.uint32).view(F32)
            if g != u32(want) and not (np.isnan(want) and g == 0x7FC00000):
                bad.append(('div', hex(a), hex(b), hex(g), hex(u32(want))))
    blocks = []
    for _ in range(3000):        # quantiser: Gaussian blocks with occasional outliers, all-zero blocks
        scale = 10 ** rng.uniform(-6, 4)
        x = np.array([rng.gauss(0, 1) * scale * (50 if rng.random() < 0.03 else 1) for _ in range(32)], F32)
        if rng.random() < 0.02:
            x[:] = 0
        blocks.append(x)

    def drive_q(x):
        dut.x.value = int.from_bytes(x.astype('<f4').tobytes(), 'little')

    def sample_q():
        return (int(dut.q.value) if dut.q.value.is_resolvable else -1, int(dut.d.value) if dut.d.value.is_resolvable else -1)
    got = await stream(dut, drive_q, sample_q, blocks, lq)
    for x, (gq_int, gd) in zip(blocks, got):
        q, d = quant_a16(x)
        gq = np.frombuffer(max(gq_int, 0).to_bytes(64, 'little'), '<i2')
        if gq_int < 0 or not (np.array_equal(gq, q[0]) and gd == u32(d[0])):
            bad.append(('quant', x[:4], gq[:4], q[0][:4], hex(gd), hex(u32(d[0]))))
    assert not bad, f'{len(bad)} mismatches, first {bad[:3]}'
    dut._log.info(f'20,000 divides (latency {ldiv}) and 3,000 A16 blocks (latency {lq}) bit-exact with numpy / quant_a16')


def test_quant():
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    top = ROOT / 'build' / 'quant_top.sv'
    top.write_text('module quant_top(input logic clk, input logic [31:0] da, db, output logic [31:0] dy,\n'
                   '                 input logic [1023:0] x, output logic [511:0] q, output logic [31:0] d,\n'
                   '                 output logic [7:0] ldiv, lq);\n'
                   '  `include "fp_lat.svh"\n'
                   '  assign ldiv = 8\'(LDIV); assign lq = 8\'(3 + LDIV + LM);\n'
                   '  fdiv dv(.clk, .a(da), .b(db), .y(dy));\n  a16_quant aq(.clk, .x(x), .q(q), .d(d));\nendmodule\n')
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp_pipe.sv', 'a16_quant.sv')] + [top],
                 hdl_toplevel='quant_top', includes=[ROOT / 'rtl'], build_dir=ROOT / 'build' / 'quant',
                 timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='quant_top', test_module='test_quant', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_quant()
