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
from test_decoder import CFG, GEMMA, GRANITE, HYBRID, random_weights  # noqa: E402

MODELS = {'llama': (CFG, {}), 'gemma': (GEMMA, dict(qk_norm=True, sandwich=True)), 'granite': (GRANITE, {}), 'hybrid': (HYBRID, {})}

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
        await RisingEdge(dut.clk)                         # synchronous scratchpad: data after the next edge
        await ReadOnly()
        v = dut.h_rdata.value
        out.append(int(v) if v.is_resolvable else -1)    # never-written (X) words read as -1
        await NextTimeStep()
    return out


@cocotb.test()
async def tiny_llama_tokens(dut):
    if cocotb.plusargs.get('BISECT', '0') == '1':
        return
    lm_argmax = bool(int(cocotb.plusargs.get('ARGMAX', '0')))
    model = cocotb.plusargs.get('MODEL', 'llama')
    img, _ = build(lm_argmax, model)
    dut.dbg_stop.value = 0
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
            if bad:   # same program on both machines: every scratch word must match; report diverged buffers
                top = img.meta['sp_top']
                full = await read_sp(dut, 0, top)
                ref = [int(v) for v in m.sp[:top].view(np.uint32)]
                for name, (base, size) in sorted(img.meta['sp_map'].items(), key=lambda kv: kv[1][0]):
                    nd = sum(full[base + k] != ref[base + k] for k in range(size))
                    if nd:
                        k0 = next(k for k in range(size) if full[base + k] != ref[base + k])
                        dut._log.info(f'  DIVERGED {name:10s} @{base}: {nd}/{size} words, first +{k0}: '
                                      f'rtl {full[base + k0]:#010x} ref {ref[base + k0]:#010x}')
            assert not bad, f'pos {pos}: {len(bad)} of {V} logits differ, first {bad[:5]}'
        if pos == len(TOKENS) - 1:   # cycle profile of the last token, grouped by unit
            pf = [int(dut.core.perf[k].value) for k in range(29)]   # indices = snape_core st_t order
            grp = {'fetch+decode': pf[1] + pf[2] + pf[9] + pf[19], 'gemv (stream)': pf[3] + pf[20], 'vpu': pf[4],
                   'kv': pf[5], 'rows': pf[6] + pf[7] + pf[10] + pf[21] + pf[24], 'argmax wr': pf[8],
                   'scan': sum(pf[11:19]) + pf[22] + pf[23] + sum(pf[25:29])}
            tot = sum(grp.values())
            dut._log.info('PROFILE ' + ', '.join(f'{k} {v} ({100 * v / tot:.0f}%)' for k, v in grp.items() if v)
                          + f' | total {tot}, instr {pf[2]}, weight beats {int(dut.core.wbeats.value)}'
                          + f' ({100 * int(dut.core.wbeats.value) / (4 * max(pf[3], 1)):.0f}% of 4 lanes during gemv), x load {int(dut.core.xload.value)}')
            dut._log.info(f'pos {pos}: all {V} logits bit-exact ({cyc} cycles)')


def test_snape_core(argmax=False, model='llama', bisect=False, at=0):
    from cocotb_tools.runner import get_runner
    (ROOT / 'build').mkdir(exist_ok=True)
    _, hexfile = build(argmax, model)
    srcs = sorted(p.name for p in (ROOT / 'rtl').glob('*.sv') if p.name != 'snape_axi.sv')   # every RTL module
    runner = get_runner('icarus')
    runner.build(sources=[ROOT / 'rtl' / f for f in srcs] + [ROOT / 'tb' / 'snape_top.sv'], hdl_toplevel='snape_top',
                 includes=[ROOT / 'rtl'], build_dir=ROOT / 'build' / f'snape_core_{model}', timescale=('1ns', '1ps'),
                 always=True)
    runner.test(hdl_toplevel='snape_top', test_module='test_snape_core', test_dir=Path(__file__).parent,
                plusargs=[f'+WMEM={hexfile}', f'+ARGMAX={int(argmax)}', f'+MODEL={model}', f'+BISECT={int(bisect)}', f'+AT={at}'])


if __name__ == '__main__':
    test_snape_core(argmax='--argmax' in sys.argv,
                    model=next((m for m in MODELS if f'--{m}' in sys.argv), 'llama'), bisect='--bisect' in sys.argv,
                    at=next((int(a[5:]) for a in sys.argv if a.startswith('--at=')), 0))


def ref_steps(img, t, pos, nsteps):
    """Reference machine run of one token stopped after nsteps instructions (mirrors Machine._program)."""
    from potionmaster.isa import decode, Op
    m = Machine(img)
    m.r = [0] * 16
    for k, v in m.base_regs.items():
        m.r[k] = v
    m.r[1], m.r[2] = pos, t
    pc = 0
    for _ in range(nsteps):
        ins = decode(m.mem.read(m.prog_base + 16 * pc, 16))
        pc += 1
        if ins.op == Op.HALT:
            break
        j = m._exec(ins)
        if j is not None:
            pc = j
    return m, ins


@cocotb.test()
async def find_first_divergence(dut):
    """Binary search over the instruction count of token 0 for the first instruction whose effect differs."""
    if cocotb.plusargs.get('BISECT', '0') != '1':
        return
    model = cocotb.plusargs.get('MODEL', 'llama')
    img, _ = build(False, model)
    cocotb.start_soon(Clock(dut.clk, 4, unit='ns').start())
    dut.rst_n.value = 0
    dut.start.value = dut.h_we.value = 0
    dut.dbg_stop.value = 0
    dut.prog_base.value = img.prog_base
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    top, spm, t0 = img.meta['sp_top'], img.meta['sp_map'], TOKENS[0]

    async def differs(n):
        dut.h_wdata.value, dut.h_we.value = 0, 1      # reference starts from an all-zero scratchpad: so must the RTL
        for k in range(top):
            dut.h_addr.value = k
            await RisingEdge(dut.clk)
        dut.h_we.value = 0
        dut.dbg_stop.value = n
        await run_token(dut, t0, 0)
        full = await read_sp(dut, 0, top)
        m, ins = ref_steps(img, t0, 0, n)
        ref = [int(v) for v in m.sp[:top].view(np.uint32)]
        bad = [k for k in range(top) if full[k] != -1 and full[k] != ref[k]]
        return bad, ins

    lo, hi = 0, img.meta['n_instr']          # invariant: lo instructions agree, hi instructions differ
    at = int(cocotb.plusargs.get('AT', '0'))   # known divergent count: skip the search
    if at:
        lo, hi = at - 1, at
    else:
        bad, _ = await differs(hi)
        assert bad, 'no divergence at the end of token 0'
    while hi - lo > 1:
        mid = (lo + hi) // 2
        bad, _ = await differs(mid)
        dut._log.info(f'  bisect: {mid} instructions -> {"DIFF" if bad else "same"}')
        lo, hi = (lo, mid) if bad else (mid, hi)
    bad, ins = await differs(hi)
    names = [n for n, (b, s) in spm.items() if any(b <= k < b + s for k in bad)]
    dut._log.info(f'FIRST DIVERGENT INSTRUCTION #{hi - 1}: {ins}  -> buffers {names}, words {bad[:6]}')
    full = await read_sp(dut, 0, top)
    m, _ = ref_steps(img, t0, 0, hi)
    dut._log.info(f'  rtl {[hex(full[k]) for k in bad[:4]]} ref {[hex(int(m.sp[k:k+1].view(np.uint32)[0])) for k in bad[:4]]}'
                  f' ref R{ins.rb}={m.r[ins.rb]}')
    if ins.rb:   # which base register value reproduces the RTL result? (wrong address vs wrong datapath)
        m0, _ = ref_steps(img, t0, 0, hi - 1)
        rv, sp0 = m0.r[ins.rb], m0.sp.copy()
        st_ = m0.r[12]                                   # R_ESTRIDE: try every expert id and a few odd bases
        for cand in sorted({rv + d * st_ for d in range(-64, 65)} | {0, m0.r[3]} | {rv + d * 16 for d in range(-64, 65)}):
            if cand < 0:
                continue
            m0.sp[:] = sp0
            m0.r[ins.rb] = cand
            try:
                m0._exec(ins)
            except IndexError:
                continue
            if all(int(m0.sp[k:k+1].view(np.uint32)[0]) == full[k] for k in bad[:8]):
                dut._log.info(f'  RTL result matches reference with R{ins.rb}={cand} (true {rv}, diff {cand - rv})')
                break
        else:
            dut._log.info('  no nearby base value reproduces the RTL result: datapath, not address')
    seen = []
    async def spy():   # what address does the core hand the stream engine at GEMV start?
        while True:
            await RisingEdge(dut.clk)
            await ReadOnly()
            if dut.core.se_go.value == 1:
                seen.append((int(dut.core.maddr.value), int(dut.core.R[11].value), int(dut.core.ins.value) >> 120))
    sp_task = cocotb.start_soon(spy())
    await differs(hi)
    sp_task.cancel()
    dut._log.info(f'  GEMV starts (maddr, R11, op): {seen[-3:]}')
