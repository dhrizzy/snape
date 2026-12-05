"""Potionmaster: compile a decoder-only transformer (HF config + weight names) into a Snape image.

One code path, switched by the config:
  Llama / SmolLM / TinyLlama   RMSNorm, rotate-half RoPE, GQA, SwiGLU
  Qwen3                        + per-head q/k RMSNorm
  Gemma 3                      + (1+w) RMSNorm, sqrt(H) embedding scale, sandwich norms, GELU-tanh,
                                 sliding-window layers (ring-buffer KV) with their own RoPE base
  Granite MoE                  + embedding/residual/attention/logit multipliers, top-k MoE: BF16 router GEMV,
                                 VTOPK, softmax over the k picks, expert base = LDS index * stride (no host work)
The per-token program is fully unrolled over layers and heads. Not yet: scaled RoPE, biases, logit soft-capping.
"""
import numpy as np

from .build import Builder, R_POS, R_TOK, R_W, R_KV
from .formats import F32, QK, W4, W8, W16, FP32, row_bytes, kv_stride
from .hbprince import pack_rows
from .isa import Op, ACC, ARGMAX

# constant-table slots; RoPE gather indices start at C_PERM
C_NEG1, C_EPS, C_INV_H, C_ATT, C_INV_HD, C_EMB, C_GC, C_GS, C_HALF, C_ONE, C_RES, C_LOGIT, C_PERM = range(13)
R_KVROW, R_RING, R_NWIN = 8, 9, 10        # this position's KV row offset; ring row offset; window length
R_EXP, R_ESTRIDE = 11, 12                 # chosen expert's base address; bytes per expert


def dims(cfg):
    if cfg.get('attention_bias') or cfg.get('mlp_bias'):
        raise NotImplementedError('projection biases not supported yet')
    if cfg.get('final_logit_softcapping') or cfg.get('attn_logit_softcapping'):
        raise NotImplementedError('logit soft-capping not supported yet')
    H, nH, L = cfg['hidden_size'], cfg['num_attention_heads'], cfg['num_hidden_layers']
    hd = cfg.get('head_dim') or H // nH
    gemma = cfg['model_type'].startswith('gemma')
    types = cfg.get('layer_types') or ['full_attention'] * L
    rp = cfg.get('rope_parameters') or cfg.get('rope_scaling') or {}
    theta = {}
    for t in set(types):   # transformers >= 5: rope_parameters is either flat or keyed by layer type
        p = rp.get(t, rp) if isinstance(rp.get(t), dict) else rp
        if p.get('rope_type', 'default') != 'default':
            raise NotImplementedError(f"rope_type {p['rope_type']!r} (scaled RoPE) not supported yet")
        theta[t] = p.get('rope_theta', cfg.get('rope_theta', 10000.0))
    win = cfg.get('sliding_window') if 'sliding_attention' in types else None
    return dict(H=H, L=L, nH=nH, nKV=cfg.get('num_key_value_heads', nH), hd=hd, F=cfg['intermediate_size'],
                V=cfg['vocab_size'], eps=cfg.get('rms_norm_eps', 1e-6), types=types, theta=theta, win=win,
                gemma=gemma, act=cfg.get('hidden_activation') or cfg.get('hidden_act', 'silu'),
                att_scale=cfg.get('attention_multiplier') or cfg.get('query_pre_attn_scalar', hd) ** -0.5,
                emb_mult=np.sqrt(H) if gemma else cfg.get('embedding_multiplier', 1.0),
                res_mult=cfg.get('residual_multiplier', 1.0), logit_div=cfg.get('logits_scaling', 1.0),
                E=cfg.get('num_local_experts') or cfg.get('num_experts') or 0, topk=cfg.get('num_experts_per_tok', 0))


def rope_table(hd, theta, ctx):
    """Row per position: [cos (hd) | sin with the rotate-half sign folded in (hd)]."""
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    ang = np.outer(np.arange(ctx), inv)
    ang = np.concatenate([ang, ang], axis=1)
    sin = np.sin(ang)
    sin[:, :hd // 2] *= -1
    return np.concatenate([np.cos(ang), sin], axis=1).astype(F32)


def compile_decoder(cfg, W, ctx, wfmt=W4, lm_argmax=True):
    d = dims(cfg)
    H, L, nH, nKV, hd, F, V, win = (d[k] for k in ('H', 'L', 'nH', 'nKV', 'hd', 'F', 'V', 'win'))
    assert H % QK == 0 and F % QK == 0 and hd % QK == 0 and nH % nKV == 0
    assert d['act'] in ('silu', 'gelu_pytorch_tanh'), d['act']
    ring = win is not None and win < ctx            # sliding layers only need a ring once ctx exceeds the window
    assert not ring or win & (win - 1) == 0, 'ring buffer needs a power-of-two window'
    b = Builder()
    nw = (lambda w: w + 1) if d['gemma'] else (lambda w: w)   # Gemma RMSNorm scales by (1 + weight)

    # ---- DDR plan (offsets from R3)
    perm = np.r_[np.arange(hd // 2, hd), np.arange(hd // 2)]          # rotate-half source index
    consts = np.r_[-1.0, d['eps'], 1.0 / H, d['att_scale'], 1.0 / hd, d['emb_mult'],
                   0.044715, np.sqrt(2 / np.pi), 0.5, 1.0, d['res_mult'], 1.0 / d['logit_div'], perm].astype(F32)
    o_const = b.table(consts)
    emb = W['model.embed_tokens.weight']
    o_emb, emb_rb = b.place(pack_rows(W8, emb)), row_bytes(W8, H)   # one row read per token, so W8 is cheap
    o_rope = {t: b.table(rope_table(hd, th, ctx)) for t, th in d['theta'].items()}
    rope_rb = row_bytes(FP32, 2 * hd)
    names = dict(n1='input_layernorm', q='self_attn.q_proj', k='self_attn.k_proj', v='self_attn.v_proj',
                 o='self_attn.o_proj', g='mlp.gate_proj', u='mlp.up_proj', dn='mlp.down_proj',
                 qn='self_attn.q_norm', kn='self_attn.k_norm', pa='post_attention_layernorm',
                 pf='pre_feedforward_layernorm', pff='post_feedforward_layernorm')
    lay = []
    for l in range(L):
        p = f'model.layers.{l}.'
        lay.append({k: (b.table(nw(W[p + n + '.weight'])) if 'norm' in n else b.matrix(wfmt, W[p + n + '.weight']))
                    for k, n in names.items() if p + n + '.weight' in W})
        moe = p + 'block_sparse_moe.'
        if moe + 'router.layer.weight' in W:   # Granite MoE: input_linear = [gate | up] per expert
            gu, dn = W[moe + 'input_linear.weight'], W[moe + 'output_linear.weight']
            Fe = dn.shape[2]
            ex = []
            for e in range(d['E']):   # expert e = [gate | up | down]; same size for all -> uniform stride
                ex.append((b.matrix(wfmt, gu[e, :Fe]), b.matrix(wfmt, gu[e, Fe:]), b.matrix(wfmt, dn[e])))
            stride = ex[1][0] - ex[0][0] if len(ex) > 1 else 0
            assert all(e[0] - ex[0][0] == i * stride and e[1] - e[0] == ex[0][1] - ex[0][0] and
                       e[2] - e[0] == ex[0][2] - ex[0][0] for i, e in enumerate(ex)), 'experts must be uniform'
            lay[-1].update(router=b.matrix(W16, W[moe + 'router.layer.weight']),   # routers stay BF16 (spec 3)
                           experts=ex[0], Fe=Fe, stride=stride)
    o_norm = b.table(nw(W['model.norm.weight']))
    o_lm = b.matrix(wfmt, W.get('lm_head.weight', emb))
    kvs = kv_stride(hd)
    rows = [win if ring and t == 'sliding_attention' else ctx for t in d['types']]
    kv_base = np.cumsum([0] + [2 * nKV * r * kvs for r in rows])
    kv_off = lambda l, kh, which: int(kv_base[l] + (kh * 2 + which) * rows[l] * kvs)   # which: 0 = K, 1 = V

    # ---- scratchpad plan
    C = b.alloc(len(consts))
    X, XN, NW, AO = b.alloc(H), b.alloc(H), b.alloc(max(H, hd)), b.alloc(H)
    Q, K, Vv, ATT = b.alloc(nH * hd), b.alloc(nKV * hd), b.alloc(nKV * hd), b.alloc(nH * hd)
    S, T = b.alloc(ctx), b.alloc(max(F, ctx, H))
    ROPE = {t: b.alloc(2 * hd) for t in o_rope}
    G, U, s = b.alloc(F), b.alloc(F), b.alloc(16)
    RL, TK, MO = (b.alloc(d['E']), b.alloc(2 * d['topk']), b.alloc(H)) if d['E'] else (None, None, None)
    ONES = b.alloc(F) if d['act'] != 'silu' else None
    LOGITS = b.alloc(V if not lm_argmax else 2)

    def rmsnorm(x, y, off, n=H, inv=C_INV_H, load=True):
        if load:
            b.loadrow(FP32, NW, off, n)
        b.v(Op.VMUL, T, x, x, n=n)
        b.v(Op.VSUM, s, T, n=n)
        b.v(Op.VSCALE, s, s, C + inv)
        b.v(Op.VADD, s, s, C + C_EPS)
        b.v(Op.VRSQRT, s, s)
        b.v(Op.VSCALE, y, x, s, n=n)
        b.v(Op.VMUL, y, y, NW, n=n)

    def head_norm(base, heads, off):   # one norm-weight load, applied to every head in place
        b.loadrow(FP32, NW, off, hd)
        for h in range(heads):
            rmsnorm(base + h * hd, base + h * hd, None, n=hd, inv=C_INV_HD, load=False)

    def rope(x, R):
        b.v(Op.VGATHER, T, x, C + C_PERM, n=hd)
        b.v(Op.VMUL, T, T, R + hd, n=hd)
        b.v(Op.VMUL, x, x, R, n=hd)
        b.v(Op.VADD, x, x, T, n=hd)

    def softmax(x, n, nreg=0, scale=True):
        dyn = dict(n=n, nreg=nreg)
        if scale:
            b.v(Op.VSCALE, x, x, C + C_ATT, **dyn)
        b.v(Op.VMAX, s + 1, x, **dyn)
        b.v(Op.VSCALE, s + 1, s + 1, C + C_NEG1)
        b.v(Op.VBCAST, T, s + 1, **dyn)
        b.v(Op.VADD, x, x, T, **dyn)
        b.v(Op.VEXP, x, x, **dyn)
        b.v(Op.VSUM, s + 2, x, **dyn)
        b.v(Op.VRECIP, s + 2, s + 2)
        b.v(Op.VSCALE, x, x, s + 2, **dyn)

    def residual(src):   # X += res_mult * src
        if d['res_mult'] != 1:
            b.v(Op.VSCALE, src, src, C + C_RES, n=H)
        b.v(Op.VADD, X, X, src, n=H)

    def ffn(y, x, offs, Fn, rb=R_W, flags=0):   # y (+)= down(act(gate x) * up x)
        b.gemv(wfmt, G, x, offs[0], Fn, H, rb=rb)
        b.gemv(wfmt, U, x, offs[1], Fn, H, rb=rb)
        if d['act'] == 'silu':
            b.v(Op.VSIGMOID, T, G, n=Fn)
            b.v(Op.VMUL, T, T, G, n=Fn)
        else:
            gelu_tanh(T, G, Fn)
        b.v(Op.VMUL, T, T, U, n=Fn)
        b.gemv(wfmt, y, T, offs[2], H, Fn, rb=rb, flags=flags)

    def moe(y, x, w):   # y = sum_j p_j expert_{idx_j}(x); routing and expert choice run entirely on chip
        k = d['topk']
        b.gemv(W16, RL, x, w['router'], d['E'], H)
        b.v(Op.VTOPK, TK, RL, n=d['E'], aux=k)           # TK[0:k] logits, TK[k:2k] expert ids
        softmax(TK, k, scale=False)                       # Granite: softmax over the k picked logits
        for j in range(k):
            b.emit(Op.LDS, ra=R_EXP, a=TK + k + j)
            b.emit(Op.MUL, ra=R_EXP, rb=R_EXP, c=R_ESTRIDE)
            b.emit(Op.ADD, ra=R_EXP, rb=R_EXP, c=R_W)
            dst = y if j == 0 else AO
            ffn(dst, x, w['experts'], w['Fe'], rb=R_EXP)
            b.v(Op.VSCALE, dst, dst, TK + j, n=H)
            if j:
                b.v(Op.VADD, y, y, AO, n=H)

    def gelu_tanh(y, x, F=F):   # 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
        b.v(Op.VMUL, y, x, x, n=F)
        b.v(Op.VMUL, y, y, x, n=F)
        b.v(Op.VSCALE, y, y, C + C_GC, n=F)
        b.v(Op.VADD, y, y, x, n=F)
        b.v(Op.VSCALE, y, y, C + C_GS, n=F)
        b.v(Op.VTANH, y, y, n=F)
        b.v(Op.VADD, y, y, ONES, n=F)
        b.v(Op.VMUL, y, y, x, n=F)
        b.v(Op.VSCALE, y, y, C + C_HALF, n=F)

    # ---- per-token program
    b.loadrow(FP32, C, o_const, len(consts))
    if ONES is not None:
        b.v(Op.VBCAST, ONES, C + C_ONE, n=F)
    b.li(6, emb_rb); b.emit(Op.MUL, ra=5, rb=R_TOK, c=6); b.emit(Op.ADD, ra=5, rb=5, c=R_W)
    b.loadrow(W8, X, o_emb, H, rb=5)
    if d['emb_mult'] != 1:
        b.v(Op.VSCALE, X, X, C + C_EMB, n=H)
    if d['E']:
        b.li(R_ESTRIDE, lay[0]['stride'])
    b.li(6, rope_rb); b.emit(Op.MUL, ra=7, rb=R_POS, c=6); b.emit(Op.ADD, ra=7, rb=7, c=R_W)
    for t, off in o_rope.items():
        b.loadrow(FP32, ROPE[t], off, 2 * hd, rb=7)
    b.li(6, kvs); b.emit(Op.MUL, ra=R_KVROW, rb=R_POS, c=6); b.emit(Op.ADD, ra=R_KVROW, rb=R_KVROW, c=R_KV)
    if ring:   # ring row = (pos mod win) * stride; window length = min(pos + 1, win)
        b.emit(Op.ANDI, ra=R_RING, rb=R_POS, imm=win - 1)
        b.emit(Op.MUL, ra=R_RING, rb=R_RING, c=6); b.emit(Op.ADD, ra=R_RING, rb=R_RING, c=R_KV)
        b.emit(Op.ADDI, ra=R_NWIN, rb=R_POS, imm=1); b.emit(Op.MINI, ra=R_NWIN, rb=R_NWIN, imm=win)
    for l, w in enumerate(lay):
        sliding = ring and d['types'][l] == 'sliding_attention'
        row_reg, (n, nreg) = (R_RING, (0, R_NWIN)) if sliding else (R_KVROW, (1, R_POS))
        b.emit(Op.MARK, imm=l)
        rmsnorm(X, XN, w['n1'])
        b.gemv(wfmt, Q, XN, w['q'], nH * hd, H)
        b.gemv(wfmt, K, XN, w['k'], nKV * hd, H)
        b.gemv(wfmt, Vv, XN, w['v'], nKV * hd, H)
        if 'qn' in w:   # Qwen3 / Gemma 3: RMSNorm over each q/k head before RoPE
            head_norm(Q, nH, w['qn'])
            head_norm(K, nKV, w['kn'])
        R = ROPE[d['types'][l]]
        for h in range(nH):
            rope(Q + h * hd, R)
        for kh in range(nKV):
            rope(K + kh * hd, R)
            b.emit(Op.KVSTORE, b=K + kh * hd, aux=hd // QK, rb=row_reg, imm=kv_off(l, kh, 0))
            b.emit(Op.KVSTORE, b=Vv + kh * hd, aux=hd // QK, rb=row_reg, imm=kv_off(l, kh, 1))
        for h in range(nH):   # shortcut: one KVDOT per query head re-reads K for GQA groups; add grouping if KV-bound
            kh = h // (nH // nKV)
            b.emit(Op.KVDOT, a=S, b=Q + h * hd, c=n, ra=nreg, aux=hd // QK, rb=R_KV, imm=kv_off(l, kh, 0))
            softmax(S, n, nreg)
            b.emit(Op.KVAXPY, a=ATT + h * hd, b=S, c=n, ra=nreg, aux=hd // QK, rb=R_KV, imm=kv_off(l, kh, 1))
        if 'pf' in w:   # Gemma sandwich: norm the attention output, add, then a separate pre-FFN norm
            b.gemv(wfmt, AO, ATT, w['o'], H, nH * hd)
            rmsnorm(AO, AO, w['pa'])
            b.v(Op.VADD, X, X, AO, n=H)
            rmsnorm(X, XN, w['pf'])
        elif d['res_mult'] != 1:
            b.gemv(wfmt, AO, ATT, w['o'], H, nH * hd)
            residual(AO)
            rmsnorm(X, XN, w['pa'])
        else:
            b.gemv(wfmt, X, ATT, w['o'], H, nH * hd, flags=ACC)
            rmsnorm(X, XN, w['pa'])
        dense = (w.get('g'), w.get('u'), w.get('dn'))
        if 'router' in w:
            moe(MO, XN, w)
            residual(MO)
        elif 'pff' in w:
            ffn(AO, XN, dense, F)
            rmsnorm(AO, AO, w['pff'])
            b.v(Op.VADD, X, X, AO, n=H)
        elif d['res_mult'] != 1:
            ffn(AO, XN, dense, F)
            residual(AO)
        else:
            ffn(X, XN, dense, F, flags=ACC)   # plain residual: the down GEMV accumulates into X
    b.emit(Op.MARK, imm=L)
    rmsnorm(X, XN, o_norm)
    if d['logit_div'] != 1:   # logits / logits_scaling, folded into the LM-head input
        b.v(Op.VSCALE, XN, XN, C + C_LOGIT, n=H)
    b.gemv(wfmt, LOGITS, XN, o_lm, V, H, flags=ARGMAX if lm_argmax else 0)
    return b.image(int(kv_base[-1]), meta=dict(arch=cfg['model_type'], ctx=ctx, logits=LOGITS,
                                               **{k: v for k, v in d.items() if k != 'theta'}))
