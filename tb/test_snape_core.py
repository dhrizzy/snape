"""cocotb end-to-end test: snape_core runs a whole compiled model (tiny random Llama from tests/test_decoder.py)
token by token; logits in the scratchpad and the ARGMAX next token must equal the reference machine bit-exactly.
Run: python tb/test_snape_core.py   (needs env.ps1 tools on PATH)
"""
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, NextTimeStep

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
sys.path.insert(0, str(ROOT / 'compiler' / 'tests'))
from potionmaster.decoder import compile_decoder     # noqa: E402
from potionmaster.ref import Machine                 # noqa: E402
from test_decoder import CFG, GEMMA, random_weights  # noqa: E402

MODELS = {'llama': (CFG, {}), 'gemma': (GEMMA, dict(qk_norm=True, sandwich=True))}

CTX = 16
TOKENS = [17, 404, 999, 3, 512, 77]          # 6 positions: Gemma's window-4 ring wraps


def build(lm_argmax, model='llama'):
    cfg, extra = MODELS[model]
    img = compile_decoder(cfg, random_weights(cfg, **extra), CTX, lm_argmax=lm_argmax)
    blob = bytes(img.regions[0][1])
    blob += bytes(-len(blob) % 16)
    out = ROOT / 'build' / f'snape_img_{model}_{int(lm_argmax)}.hex'
    out.write_text('\n'.join(blob[i:i + 16][::-1].hex() for i in range(0, len(blob), 16)) + '\n')
    return img, out


async def run_token(dut, t, pos):
    dut.pos.value, dut.token.value, dut.start.value = pos, t, 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    last_pc, stuck = -1, 0
    for cyc in range(3_000_000):
        await RisingEdge(dut.clk)
        await ReadOnly()
        if dut.done.value:
            await NextTimeStep()
            return cyc
        if cyc % 20000 == 0 and cyc:
            iv = lambda h: int(h.value) if h.value.is_resolvable else -1   # X/Z -> -1
            pc, st, ins = iv(dut.core.pc), iv(dut.core.st), iv(dut.core.ins)
            op = ins >> 120 if ins >= 0 else -1
            dut._log.info(f'  cyc {cyc}: pc {pc} state {st} op {op:#04x}')
            stuck = stuck + 1 if pc == last_pc else 0
            last_pc = pc
            if stuck >= 5:
                raise AssertionError(f'hang at pc {pc} (op {op:#04x}, state {st}) for 100k cycles')
    raise AssertionError('token did not finish within 3M cycles')


async def read_sp(dut, a, n):
    out = []
    for k in range(a, a + n):
        dut.h_addr.value = k
        await ReadOnly()
        out.append(int(dut.h_rdata.value))
        await NextTimeStep()
    return out


@cocotb.test()
async def tiny_llama_tokens(dut):
    lm_argmax = bool(int(cocotb.plusargs.get('ARGMAX', '0')))
    model = cocotb.plusargs.get('MODEL', 'llama')
    img, _ = build(lm_argmax, model)
    dut._log.info(f'model {model}, argmax {lm_argmax}')
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.start.value = dut.h_we.value = 0
    dut.prog_base.value = img.prog_base
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    m = Machine(img)
    L, V = img.meta['logits'], MODELS[model][0]['vocab_size']
    for pos, t in enumerate(TOKENS):
        want_tok = m.run(t, pos)[0]
        cyc = await run_token(dut, t, pos)
        if lm_argmax:
            got = int(dut.next_token.value)
            assert got == want_tok, f'pos {pos}: token {got}, want {want_tok}'
            dut._log.info(f'pos {pos}: next token {got} == reference ({cyc} cycles)')
        else:
            got = await read_sp(dut, L, V)
            want = [int(v) for v in m.sp[L:L + V].view(np.uint32)]
            bad = [k for k in range(V) if got[k] != want[k]]
            assert not bad, f'pos {pos}: {len(bad)} of {V} logits differ, first {bad[:5]}'
            dut._log.info(f'pos {pos}: all {V} logits bit-exact ({cyc} cycles)')


def test_snape_core(argmax=False, model='llama'):
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    _, hexfile = build(argmax, model)
    srcs = ['fp32.sv', 'fp32_div.sv', 'fp32_sqrt.sv', 'fp_conv.sv', 'smath_exp.sv', 'smath_tanh.sv', 'a16_quant.sv',
            'mac_block_dot.sv', 'stream_lane.sv', 'stream_engine.sv', 'vpu_core.sv', 'kv_unit.sv', 'snape_core.sv']
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in srcs] + [ROOT / 'tb' / 'snape_top.sv'], hdl_toplevel='snape_top',
                 includes=[ROOT / 'rtl'], build_dir=ROOT / 'build' / 'snape_core', timescale=('1ns', '1ps'),
                 always=True)
    runner.test(hdl_toplevel='snape_top', test_module='test_snape_core', test_dir=Path(__file__).parent,
                plusargs=[f'+WMEM={hexfile}', f'+ARGMAX={int(argmax)}', f'+MODEL={model}'])


if __name__ == '__main__':
    test_snape_core(argmax='--argmax' in sys.argv, model='gemma' if '--gemma' in sys.argv else 'llama')
