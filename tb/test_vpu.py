"""cocotb test: vpu_core executes random VPU instructions; the scratchpad must match the reference machine's own
_exec on the same instruction, bit-exact. Run: python tb/test_vpu.py   (needs env.ps1 tools on PATH)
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
from potionmaster.build import Builder        # noqa: E402
from potionmaster.formats import pad_to       # noqa: E402
from potionmaster.isa import Op, Instr        # noqa: E402
from potionmaster.ref import Machine          # noqa: E402

F32 = np.float32
SPW = 4096
A, B, C, P = 0, 1024, 2048, 3072   # dst, src0, src1/weights/tables, params


def instr(rng):
    op = rng.choice([Op.VADD, Op.VMUL, Op.VSCALE, Op.VMOV, Op.VBCAST, Op.VEXP, Op.VSIGMOID, Op.VRECIP, Op.VRSQRT,
                     Op.VSUM, Op.VMAX, Op.VNORM, Op.VSOFTMAX, Op.VSWIGLU, Op.VROPE, Op.VTANH, Op.VSOFTPLUS, Op.VGEGLU, Op.VTOPK])
    if op == Op.VNORM:
        rows, n = rng.randint(1, 3), rng.choice([32, 48, 64, 100])
        return Instr(op, a=A, b=B, c=C, imm=n | (P // 16) << 18, aux=rows)
    if op == Op.VSOFTMAX:
        rows, n = rng.randint(1, 3), rng.randint(1, 70)
        return Instr(op, a=A if rng.random() < 0.5 else B, b=B, c=C, imm=n, aux=rows, flags=rng.randint(0, 1))
    if op == Op.VTOPK:
        return Instr(op, a=A, b=B, imm=rng.randint(2, 128), aux=rng.randint(1, 8))
    if op == Op.VROPE:
        return Instr(op, a=B, b=C, imm=rng.choice([32, 64, 128]), aux=rng.randint(1, 3))
    return Instr(op, a=A if rng.random() < 0.7 else B, b=B, c=C, imm=rng.randint(1, 200))


def fill(rng, op):
    sp = np.zeros(SPW, F32)
    scale = 10 ** rng.uniform(-2, 1.5)
    sp[:] = np.array([rng.gauss(0, scale) for _ in range(SPW)], F32)
    if op in (Op.VRSQRT, Op.VNORM):
        sp[B:B + 400] = np.abs(sp[B:B + 400])
    sp[P], sp[P + 1] = F32(1 / rng.choice([32, 48, 64, 100])), F32(1e-5)
    if rng.random() < 0.2:
        sp[B:B + 8] = 0
    if op == Op.VTOPK and rng.random() < 0.5:   # duplicate values: ties must resolve to the lower index
        sp[B:B + 128] = np.round(sp[B:B + 128])                                # zeros (signed-zero handling in reductions)
    return sp


@cocotb.test()
async def random_vpu_ops(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.cmd_valid.value = 0
    dut.h_we.value = 0
    dut.h_raddr.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    rng = random.Random(21)
    m = Machine(Builder().image(0))
    for t in range(200):
        ins = instr(rng)
        sp = fill(rng, ins.op)
        for k in range(SPW):                           # load DUT scratchpad
            dut.h_we.value, dut.h_addr.value = 1, k
            dut.h_wdata.value = int(np.asarray(sp[k]).view(np.uint32))
            await RisingEdge(dut.clk)
        dut.h_we.value = 0
        m.sp[:SPW] = sp
        m._exec(ins)
        n = ins.imm & 0x3FFFF
        dut.op.value, dut.flags.value, dut.a.value, dut.b.value, dut.c.value = int(ins.op), ins.flags, ins.a, ins.b, ins.c
        dut.n.value, dut.rows.value, dut.par.value = n, ins.aux, (ins.imm >> 18) * 16
        dut.cmd_valid.value = 1
        await RisingEdge(dut.clk)
        dut.cmd_valid.value = 0
        for _ in range(200000):
            await RisingEdge(dut.clk)
            await ReadOnly()
            if not dut.busy.value:
                break
            await NextTimeStep()
        await NextTimeStep()
        want = m.sp[:SPW].view(np.uint32)
        bad = []
        for k in range(SPW):                           # host reads are registered: data after the next edge
            dut.h_raddr.value = k
            await RisingEdge(dut.clk)
            await ReadOnly()
            got = int(dut.h_rdata.value)
            if got != int(want[k]) and not (np.isnan(m.sp[k]) and (got & 0x7F800000) == 0x7F800000):
                bad.append((k, hex(got), hex(int(want[k]))))
            await NextTimeStep()
        assert not bad, f'op {ins.op.name} n={n} rows={ins.aux} flags={ins.flags}: {len(bad)} words differ, first {bad[:4]}'
    dut._log.info('200 random VPU instructions: scratchpad bit-exact with the reference machine')


def test_vpu():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    srcs = ('fp32.sv', 'fp_conv.sv', 'fp_pipe.sv', 'smath_pipe.sv', 'spad.sv', 'vpu_core.sv')
    runner.build(sources=[ROOT / 'rtl' / f for f in srcs], hdl_toplevel='vpu_core', includes=[ROOT / 'rtl'],
                 build_dir=ROOT / 'build' / 'vpu', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='vpu_core', test_module='test_vpu', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_vpu()
