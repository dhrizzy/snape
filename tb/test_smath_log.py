"""cocotb test: smath_log and smath_softplus RTL vs potionmaster.smath, bit-exact (incl. subnormals and specials).
Run: python tb/test_smath_log.py   (needs env.ps1 tools on PATH)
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
async def bit_exact(dut):
    fn = cocotb.plusargs['FN']
    rng = random.Random(7)
    xs = [np.inf, -np.inf, np.nan, 0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 1.4142135, 1.4142136, 1e-45, 1e-40, 3e38, 20.0,
          20.000002, 19.999998, -15.0, -15.000001, -14.999999, -88.0, 88.0, -120.0]
    if fn == 'log':
        xs += [10 ** rng.uniform(-44, 38) for _ in range(8000)] + [rng.uniform(0.5, 2) for _ in range(4000)] + \
              [-rng.uniform(0, 10) for _ in range(200)]
    else:
        xs += [rng.uniform(-30, 30) for _ in range(8000)] + [rng.gauss(0, 4) for _ in range(4000)]
    xs = np.array(xs, F32)
    with np.errstate(all='ignore'):
        want = getattr(smath, fn)(xs).view(np.uint32)
    bad = []
    for x, w in zip(xs, want):
        dut.x.value = int(np.asarray(x, F32).view(np.uint32))
        await Timer(1, unit='ns')
        if int(dut.y.value) != int(w):
            bad.append((float(x), hex(int(dut.y.value)), hex(int(w))))
    assert not bad, f'{len(bad)} mismatches, first {bad[:5]}'
    dut._log.info(f'{len(xs)} inputs: RTL {fn} bit-exact with smath.{fn}')


def test_smath_log():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    for fn in ('log', 'softplus'):
        top = f'smath_{fn}'
        runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp32_div.sv', 'fp_conv.sv', 'smath_exp.sv',
                     'smath_log.sv')], hdl_toplevel=top, build_dir=ROOT / 'build' / top, timescale=('1ns', '1ps'),
                     always=True, includes=[ROOT / 'rtl'])
        runner.test(hdl_toplevel=top, test_module='test_smath_log', test_dir=Path(__file__).parent,
                    plusargs=[f'+FN={fn}'])


if __name__ == '__main__':
    test_smath_log()
