"""cocotb test: v3 pipelined units (fdiv, fsqrt, exp_p, tanh_p, log_p, softplus_p) streamed one input per cycle,
bit-exact with numpy float32 / potionmaster.smath after each unit's latency (NaN results must be the canonical qNaN).
Run: python tb/test_fp_pipe.py   (needs env.ps1 tools on PATH)
"""
import random
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
from potionmaster import smath   # noqa: E402

F32 = np.float32
SPECIAL = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x807FFFFF, 0x3F800000,
           0xBF800000, 0x40000000, 0x41A00001, 0xC1700001, 0x39800000, 0x3F3504F3, 0x3FB504F3, 0x42B17217, 0xC2CFF1B4]


def inputs(rng, n):
    out = []
    for k in range(n):
        r = rng.random()
        if k < len(SPECIAL) ** 2:
            out.append((SPECIAL[k % len(SPECIAL)], SPECIAL[k // len(SPECIAL)]))
            continue
        if r < 0.3:
            a, b = rng.getrandbits(32), rng.getrandbits(32)
        else:   # typical magnitudes
            a = int(np.array(rng.gauss(0, 10 ** rng.uniform(-3, 2)), F32).view(np.uint32))
            b = int(np.array(rng.gauss(0, 10 ** rng.uniform(-3, 2)), F32).view(np.uint32))
        out.append((a, b))
    return out


def same(got, want):
    w = np.array(want, F32)
    if got == int(w.view(np.uint32)):
        return True
    return bool(np.isnan(w)) and got == 0x7FC00000   # computed NaNs are canonical (exp passes input NaNs through)


@cocotb.test()
async def pipelined_units_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    rng = random.Random(7)
    xs = inputs(rng, 1500)
    await RisingEdge(dut.clk)
    await ReadOnly()
    lat = {k: int(getattr(dut, f'l_{k}').value) for k in ('div', 'sqrt', 'exp', 'tanh', 'log', 'sp')}
    dut._log.info(f'latencies {lat}')
    nmax = max(lat.values())
    outs = []
    for k in range(len(xs) + nmax + 2):
        await RisingEdge(dut.clk)              # input k is applied after edge k, sampled at edge k + L
        await ReadOnly()
        vals = {u: getattr(dut, f'y_{u}').value for u in lat}       # X until the pipelines fill
        outs.append({u: int(v) if v.is_resolvable else -1 for u, v in vals.items()})
        a, b = xs[k] if k < len(xs) else (0, 0)
        await cocotb.triggers.NextTimeStep()
        dut.a.value, dut.b.value = a, b
    fa = lambda v: np.array(v, np.uint32).view(F32)
    with np.errstate(all='ignore'):
        refs = {'div': lambda a, b: fa(a) / fa(b), 'sqrt': lambda a, b: np.sqrt(fa(a)),
                'exp': lambda a, b: smath.exp(np.array([fa(a)]))[0], 'tanh': lambda a, b: smath.tanh(np.array([fa(a)]))[0],
                'log': lambda a, b: smath.log(np.array([fa(a)]))[0], 'sp': lambda a, b: smath.softplus(np.array([fa(a)]))[0]}
        bad = {}
        for u, f in refs.items():
            for i, (a, b) in enumerate(xs):
                got = outs[i + lat[u]][u]
                if not same(got, f(a, b)):
                    bad.setdefault(u, []).append((hex(a), hex(b), hex(got), hex(int(np.array(f(a, b), F32).view(np.uint32)))))
    for u, v in bad.items():
        dut._log.error(f'{u}: {len(v)} mismatches, first {v[:3]}')
    assert not bad, f'mismatches in {sorted(bad)}'
    dut._log.info(f'{len(xs)} inputs x 6 units bit-exact')


def test_fp_pipe():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp_conv.sv', 'fp_pipe.sv', 'smath_pipe.sv')] +
                 [ROOT / 'tb' / 'fp_pipe_top.sv'], hdl_toplevel='fp_pipe_top', includes=[ROOT / 'rtl'],
                 build_dir=ROOT / 'build' / 'fp_pipe', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='fp_pipe_top', test_module='test_fp_pipe', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_fp_pipe()
