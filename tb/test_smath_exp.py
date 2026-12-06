"""cocotb test: smath_exp RTL vs the reference potionmaster.smath.exp, bit-exact (incl. specials, subnormal results).
Run: python tb/test_smath_exp.py   (needs env.ps1 tools on PATH)
"""
import random
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.triggers import Timer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
from potionmaster import smath   # noqa: E402

F32 = np.float32


@cocotb.test()
async def exp_bit_exact(dut):
    rng = random.Random(5)
    xs = [np.inf, -np.inf, 0.0, -0.0, 88.72283, 88.7228, 88.72284, -103.97208, -103.97207, -104, 1e-30, -1e-30,
          0.34657359, -0.34657359, 1.0, -1.0, 87.0, -87.0, -100.0]
    xs += [rng.uniform(-110, 95) for _ in range(12000)] + [rng.gauss(0, 3) for _ in range(6000)] + \
          [rng.uniform(-104, -86) for _ in range(4000)]
    xs = np.array(xs, F32)
    want = smath.exp(xs).view(np.uint32)
    bad = []
    for x, w in zip(xs, want):
        dut.x.value = int(np.asarray(x, F32).view(np.uint32))
        await Timer(1, unit='ns')
        if int(dut.y.value) != int(w):
            bad.append((float(x), hex(int(dut.y.value)), hex(int(w))))
    nan_in = int(np.asarray(F32(np.nan)).view(np.uint32))
    dut.x.value = nan_in
    await Timer(1, unit='ns')
    assert int(dut.y.value) == nan_in, 'NaN must pass through'
    assert not bad, f'{len(bad)} mismatches, first {bad[:5]}'
    dut._log.info(f'{len(xs)} inputs: RTL exp bit-exact with smath.exp')


def test_smath_exp():
    from cocotb_tools.runner import get_runner
    hdr = ROOT / 'rtl' / 'smath_consts.svh'
    if '--regen' in sys.argv:
        hdr.write_text(smath.sv_constants(), newline='\n')
    assert hdr.read_text() == smath.sv_constants(), 'rtl/smath_consts.svh is stale: rerun with --regen'
    (ROOT / 'build').mkdir(exist_ok=True)
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'smath_exp.sv')], hdl_toplevel='smath_exp',
                 build_dir=ROOT / 'build' / 'smath_exp', timescale=('1ns', '1ps'), always=True,
                 includes=[ROOT / 'rtl'])
    runner.test(hdl_toplevel='smath_exp', test_module='test_smath_exp', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_smath_exp()
