"""cocotb test: fp32_mul / fp32_add / fp32_sqrt vs numpy float32, bit-exact (NaN results only need to be NaN).
Run: python tb/test_fp32.py   (needs env.ps1 tools on PATH)
"""
import random
from pathlib import Path

import numpy as np
import cocotb
from cocotb.triggers import Timer

ROOT = Path(__file__).resolve().parent.parent
F32 = np.float32


def bits(x):
    return int(np.asarray(x, F32).view(np.uint32))


def f(u):
    return np.asarray(u, np.uint32).view(F32)[()]


def vectors(rng, n):
    out = []
    specials = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x807FFFFF, 0x00800000,
                0x7F7FFFFF, 0xFF7FFFFF, 0x3F800000, 0xBF800000, 0x3F7FFFFF, 0x33800000, 0x00400000]
    out += [(a, b) for a in specials for b in specials]
    for _ in range(n):
        kind = rng.random()
        if kind < 0.3:                                    # raw bit patterns: NaN/Inf/subnormal coverage
            a, b = rng.getrandbits(32), rng.getrandbits(32)
        elif kind < 0.55:                                 # near-equal magnitudes: cancellation in add
            a = rng.getrandbits(32)
            b = (a ^ 0x80000000) + rng.randint(-3000, 3000) & 0xFFFFFFFF
        elif kind < 0.75:                                 # tiny: subnormal results and inputs
            a = bits(F32(rng.uniform(-1, 1)) * F32(2.0 ** rng.randint(-149, -100)))
            b = bits(F32(rng.uniform(-1, 1)) * F32(2.0 ** rng.randint(-40, 10)))
        elif kind < 0.85:                                 # near overflow
            a = bits(F32(rng.uniform(1, 2)) * F32(2.0 ** rng.randint(60, 127)))
            b = bits(F32(rng.uniform(-2, 2)) * F32(2.0 ** rng.randint(0, 127)))
        else:                                             # typical inference values
            a, b = bits(F32(rng.gauss(0, 10))), bits(F32(rng.gauss(0, 1)))
        out.append((a, b))
    return out


def same(got, want):
    return got == want or (np.isnan(f(got)) and np.isnan(f(want)))


@cocotb.test()
async def mul_add_bit_exact(dut):
    rng = random.Random(7)
    errs = {'mul': [], 'add': [], 'sqrt': []}
    vs = vectors(rng, 40000)
    with np.errstate(all='ignore'):
        for a, b in vs:
            dut.a.value, dut.b.value = a, b
            await Timer(1, unit='ns')
            for name, got, want in (('mul', int(dut.y_mul.value), bits(f(a) * f(b))),
                                    ('add', int(dut.y_add.value), bits(f(a) + f(b))),
                                    ('sqrt', int(dut.y_sqrt.value), bits(np.sqrt(f(a))))):
                if not same(got, want):
                    errs[name].append((hex(a), hex(b), hex(got), hex(want)))
    for k, e in errs.items():
        assert not e, f'{k}: {len(e)} mismatches, first {e[:5]}'
    dut._log.info(f'{len(vs)} vector pairs: fp32 mul, add and sqrt bit-exact with numpy')


def test_fp32():
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    top = ROOT / 'build' / 'fp32_top.sv'
    top.write_text('module fp32_top(input logic [31:0] a, b, output logic [31:0] y_mul, y_add, y_sqrt);\n'
                   '  fp32_mul m(.a(a), .b(b), .y(y_mul));\n  fp32_add s(.a(a), .b(b), .y(y_add));\n'
                   '  fp32_sqrt q(.a(a), .y(y_sqrt));\nendmodule\n')
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / 'fp32.sv', ROOT / 'rtl' / 'fp32_sqrt.sv', top], hdl_toplevel='fp32_top',
                 build_dir=ROOT / 'build' / 'fp32', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='fp32_top', test_module='test_fp32', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_fp32()
