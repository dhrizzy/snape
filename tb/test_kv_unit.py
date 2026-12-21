"""cocotb test: kv_unit (BF16 KV) vs the reference machine's KVSTORE/KVDOT/KVAXPY (fmt W16), bit-exact.
Run: python tb/test_kv_unit.py   (needs env.ps1 tools on PATH)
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
from potionmaster.build import KV_BASE                     # noqa: E402
from potionmaster.formats import W16, QK, kv_pack           # noqa: E402
from potionmaster.isa import Op, Instr                     # noqa: E402
from potionmaster.ref import Machine                       # noqa: E402
from potionmaster.build import Image                       # noqa: E402

F32 = np.float32
SPW, MEMB = 8192, 8192
A, B = 0, 4096


async def host_sp(dut, sp):
    for k in range(SPW):
        dut.h_sp_we.value, dut.h_sp_addr.value = 1, k
        dut.h_sp_wdata.value = int(np.asarray(sp[k]).view(np.uint32))
        await RisingEdge(dut.clk)
    dut.h_sp_we.value = 0


@cocotb.test()
async def kv_ops_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.cmd_valid.value = dut.h_sp_we.value = dut.h_mem_we.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    rng = random.Random(8)
    for t in range(40):
        hd, g, n = rng.choice([32, 64, 128]), rng.choice([1, 2, 4]), rng.randint(1, 20)
        stride = hd * 2
        kvmem = bytearray(MEMB * 16)
        rows = np.array([[rng.gauss(0, 2) for _ in range(hd)] for _ in range(n)], F32)
        for j in range(n):                                       # pre-existing BF16 rows in "DDR"
            kvmem[j * stride:(j + 1) * stride] = kv_pack(rows[j], W16).tobytes()
        sp = np.array([rng.gauss(0, 1) for _ in range(SPW)], F32)
        m = Machine(Image([(KV_BASE, bytes(kvmem))], 0, {}, {'n_instr': 0}))
        m.sp[:SPW] = sp
        op = rng.choice([Op.KVSTORE, Op.KVDOT, Op.KVAXPY])
        aux = hd // QK | (g - 1) << 8
        row0 = n * stride if op == Op.KVSTORE else 0
        ins = Instr(op, a=A, b=B, c=n, aux=aux, imm=row0, rb=4, flags=W16 << 2)
        m.r = [0] * 16
        m.r[4] = KV_BASE
        m._exec(ins)
        # DUT
        await host_sp(dut, sp)
        for k in range(len(kvmem) // 16):
            dut.h_mem_we.value, dut.h_mem_addr.value = 1, k
            dut.h_mem_wdata.value = int.from_bytes(kvmem[16 * k:16 * k + 16], 'little')
            await RisingEdge(dut.clk)
            if k > (n + 2) * stride // 16:
                break
        dut.h_mem_we.value = 0
        dut.op.value, dut.a.value, dut.b.value, dut.n.value = int(op), A, B, n
        dut.hd.value, dut.g.value, dut.addr.value = hd, g, row0
        dut.cmd_valid.value = 1
        await RisingEdge(dut.clk)
        dut.cmd_valid.value = 0
        while True:
            await RisingEdge(dut.clk)
            await ReadOnly()
            if not dut.busy.value:
                break
        await NextTimeStep()
        bad = []
        if op == Op.KVSTORE:
            want = m.mem.read(KV_BASE + row0, stride)
            got = b''.join(int(0).to_bytes(0, 'little') for _ in [])
            for k in range(stride // 16):
                dut.h_mem_addr.value = row0 // 16 + k
                await ReadOnly()
                got += int(dut.h_mem_rdata.value).to_bytes(16, 'little')
                await NextTimeStep()
            if got != bytes(want):
                bad.append(('row', got[:8].hex(), bytes(want[:8]).hex()))
        else:
            want = m.sp[:SPW].view(np.uint32)
            for k in list(range(0, 2048)):
                dut.h_sp_addr.value = k
                await ReadOnly()
                if int(dut.h_sp_rdata.value) != int(want[k]):
                    bad.append((k, hex(int(dut.h_sp_rdata.value)), hex(int(want[k]))))
                await NextTimeStep()
        assert not bad, f'{op.name} hd={hd} g={g} n={n}: {len(bad)} mismatches, first {bad[:4]}'
    dut._log.info('40 random BF16 KVSTORE/KVDOT/KVAXPY ops bit-exact with the reference machine')


def test_kv_unit():
    from cocotb_tools.runner import get_runner
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / 'fp32.sv', ROOT / 'rtl' / 'fp_pipe.sv', ROOT / 'rtl' / 'kv_unit.sv', ROOT / 'tb' / 'kv_top.sv'], includes=[ROOT / 'rtl'],
                 hdl_toplevel='kv_top', build_dir=ROOT / 'build' / 'kv_unit', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='kv_top', test_module='test_kv_unit', test_dir=Path(__file__).parent)


if __name__ == '__main__':
    test_kv_unit()
