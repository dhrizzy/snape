"""cocotb test: fp32_div vs numpy and a16_quant vs formats.quant_a16, bit-exact.
Run: python tb/test_quant.py   (needs env.ps1 tools on PATH)
"""
import random
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.triggers import Timer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
from potionmaster.formats import F32, quant_a16   # noqa: E402


def u32(x):
    return int(np.asarray(x, F32).view(np.uint32))


@cocotb.test()
async def div_and_quant_bit_exact(dut):
    rng = random.Random(11)
    bad = []
    with np.errstate(all='ignore'):
        for _ in range(20000):   # divider: raw bits + typical magnitudes
            a = rng.getrandbits(32) if rng.random() < 0.4 else u32(F32(rng.gauss(0, 1) * 10 ** rng.uniform(-30, 30)))
            b = rng.getrandbits(32) if rng.random() < 0.4 else u32(F32(rng.gauss(0, 1) * 10 ** rng.uniform(-30, 30)))
            dut.da.value, dut.db.value = a, b
            await Timer(1, unit='ns')
            want = np.asarray(a, np.uint32).view(F32) / np.asarray(b, np.uint32).view(F32)
            got = int(dut.dy.value)
            if got != u32(want) and not (np.isnan(want) and (got & 0x7F800000) == 0x7F800000 and got & 0x7FFFFF):
                bad.append(('div', hex(a), hex(b), hex(got), hex(u32(want))))
    for _ in range(3000):        # quantiser: Gaussian blocks with occasional outliers, all-zero blocks
        scale = 10 ** rng.uniform(-6, 4)
        x = np.array([rng.gauss(0, 1) * scale * (50 if rng.random() < 0.03 else 1) for _ in range(32)], F32)
        if rng.random() < 0.02:
            x[:] = 0
        dut.x.value = int.from_bytes(x.astype('<f4').tobytes(), 'little')
        await Timer(1, unit='ns')
        q, d = quant_a16(x)
        gq = np.frombuffer(int(dut.q.value).to_bytes(64, 'little'), '<i2')
        if not (np.array_equal(gq, q[0]) and int(dut.d.value) == u32(d[0])):
            bad.append(('quant', x[:4], gq[:4], q[0][:4], hex(int(dut.d.value)), hex(u32(d[0]))))
    assert not bad, f'{len(bad)} mismatches, first {bad[:3]}'
    dut._log.info('20,000 divides and 3,000 A16 blocks bit-exact with numpy / quant_a16')


def test_quant():
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    top = ROOT / 'build' / 'quant_top.sv'
    top.write_text('module quant_top(input logic [31:0] da, db, output logic [31:0] dy,\n'
                   '                 input logic [1023:0] x, output logic [511:0] q, output logic [31:0] d);\n'
                   '  fp32_div dv(.a(da), .b(db), .y(dy));\n  a16_quant aq(.x(x), .q(q), .d(d));\nendmodule\n')
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in ('fp32.sv', 'fp32_div.sv', 'a16_quant.sv')] + [top],
                 hdl_toplevel='quant_top', build_dir=ROOT / 'build' / 'quant', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='quant_top', test_module='test_quant', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_quant()
