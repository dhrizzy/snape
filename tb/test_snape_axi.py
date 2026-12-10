"""cocotb end-to-end test of the FPGA shell: snape_axi (core + AXI DDR masters + AXI-Lite registers) runs a compiled
tiny model with the image RELOCATED to a non-zero DDR address, all memory behind AXI RAM models with random
backpressure, driven only through AXI-Lite like the host runtime will. ARGMAX tokens must equal the reference.
Run: python tb/test_snape_axi.py [model]   (needs env.ps1 tools + cocotbext-axi)
"""
import itertools
import logging
import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from cocotbext.axi import AxiBus, AxiReadBus, AxiLiteBus, AxiRam, AxiRamRead, AxiLiteMaster, SparseMemoryRegion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_snape_core import MODELS, TOKENS, ROOT, build, Machine  # noqa: E402

IMG, KVB = 0x8000_0000, 0x7000_0000           # DDR placement used by the host runtime


def bus(cls, dut, prefix):
    # cocotb 2.x leaves absent optional AXI signals (ids, user) as None; cocotbext-axi expects them absent
    def prune(o, depth=0):
        for k, v in list(vars(o).items()):
            if v is None:
                delattr(o, k)
            elif depth < 3 and hasattr(v, '__dict__') and not hasattr(v, 'value'):
                prune(v, depth + 1)
    b = cls.from_prefix(dut, prefix)
    prune(b)
    return b


@cocotb.test()
async def tokens_over_axi(dut):
    model = cocotb.plusargs.get('MODEL', 'llama')
    img, _ = build(True, model)
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    mem = SparseMemoryRegion(2 ** 40)
    blob = bytes(img.regions[0][1])
    await mem.write(IMG, blob)
    rams = [AxiRam(bus(AxiBus, dut, 'm_axi_c'), dut.clk, dut.rst_n, reset_active_level=False, mem=mem)]
    for j in range(4):
        rams.append(AxiRamRead(bus(AxiReadBus, dut, f'm_axi_l{j}'), dut.clk, dut.rst_n,
                               reset_active_level=False, mem=mem))
    rng = random.Random(7)
    for r in rams[1:]:   # random stalls on lane address/data channels: lanes must tolerate variable latency
        r.ar_channel.set_pause_generator(itertools.cycle([rng.random() < 0.3 for _ in range(97)]))
        r.r_channel.set_pause_generator(itertools.cycle([rng.random() < 0.3 for _ in range(89)]))
    for name in ['m_axi_c', 's_axil'] + [f'm_axi_l{j}' for j in range(4)]:   # per-beat logs grew to 260 MB
        logging.getLogger(f'cocotb.{dut._name}.{name}').setLevel(logging.WARNING)
    host = AxiLiteMaster(bus(AxiLiteBus, dut, 's_axil'), dut.clk, dut.rst_n, reset_active_level=False)
    dut.rst_n.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)

    async def wr(a, v):
        await host.write_dword(a, v & 0xFFFFFFFF)
    pb = IMG + img.prog_base
    for a, v in ((0x08, pb), (0x0C, pb >> 32), (0x10, IMG), (0x14, 0), (0x18, KVB), (0x1C, 0)):
        await wr(a, v)
    m = Machine(img)
    for pos, t in enumerate(TOKENS):
        want = m.run(t, pos)[0]
        await wr(0x20, pos)
        await wr(0x24, t)
        await wr(0x00, 1)
        for _ in range(200_000):
            if await host.read_dword(0x04) & 1:
                break
        else:
            raise AssertionError(f'pos {pos}: no done')
        got, cyc, stall = [await host.read_dword(a) for a in (0x28, 0x2C, 0x30)]
        assert got == want, f'pos {pos}: token {got}, want {want}'
        dut._log.info(f'pos {pos}: next token {got} == reference ({cyc} cycles, {stall} stalled on control port)')


def test_snape_axi(model='llama'):
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    srcs = ['fp32.sv', 'fp32_div.sv', 'fp32_sqrt.sv', 'fp_conv.sv', 'smath_exp.sv', 'smath_tanh.sv', 'smath_log.sv', 'a16_quant.sv',
            'mac_block_dot.sv', 'stream_lane.sv', 'stream_engine.sv', 'vpu_core.sv', 'kv_unit.sv', 'snape_core.sv', 'snape_axi.sv']
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in srcs], hdl_toplevel='snape_axi', includes=[ROOT / 'rtl'],
                 build_dir=ROOT / 'build' / f'snape_axi_{model}', timescale=('1ns', '1ps'), always=True)
    runner.test(hdl_toplevel='snape_axi', test_module='test_snape_axi', test_dir=Path(__file__).parent,
                plusargs=[f'+MODEL={model}'])


if __name__ == '__main__':
    test_snape_axi(sys.argv[1] if len(sys.argv) > 1 else 'llama')
