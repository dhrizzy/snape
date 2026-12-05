"""Compile a Llama-style dense decoder (HF config + weight names) into an MPU image.

Covers Llama / TinyLlama / Qwen2-style GQA with RMSNorm, rotate-half RoPE and SwiGLU. The per-token program is
fully unrolled over layers and heads. Not yet: rope_scaling, qk-norm (Qwen3), sliding window (Gemma 3).
"""
import numpy as np

from .build import Builder, R_POS, R_TOK, R_W, R_KV
from .formats import F32, QK, W4, W8, FP32, row_bytes, kv_stride
from .hbprince import pack_rows
from .isa import Op, ACC, ARGMAX

C_NEG1, C_EPS, C_INV_H, C_ATT, C_PERM = range(5)    # constant-table slots; RoPE gather indices start at C_PERM


def dims(cfg):
    H, nH = cfg['hidden_size'], cfg['num_attention_heads']
    rp = cfg.get('rope_parameters') or cfg.get('rope_scaling') or {}   # transformers >= 5 nests rope_theta here
    if rp.get('rope_type', 'default') != 'default':
        raise NotImplementedError(f"rope_type {rp['rope_type']!r} (scaled RoPE) not supported yet")
    if cfg.get('attention_bias') or cfg.get('mlp_bias'):
        raise NotImplementedError('projection biases not supported yet')
    return dict(H=H, L=cfg['num_hidden_layers'], nH=nH, nKV=cfg.get('num_key_value_heads', nH),
                hd=cfg.get('head_dim') or H // nH, F=cfg['intermediate_size'], V=cfg['vocab_size'],
                eps=cfg.get('rms_norm_eps', 1e-6), theta=rp.get('rope_theta', cfg.get('rope_theta', 10000.0)))


def rope_table(hd, theta, ctx):
    """Row per position: [cos (hd) | sin with the rotate-half sign folded in (hd)]."""
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    ang = np.outer(np.arange(ctx), inv)
    ang = np.concatenate([ang, ang], axis=1)
    sin = np.sin(ang)
    sin[:, :hd // 2] *= -1
    return np.concatenate([np.cos(ang), sin], axis=1).astype(F32)


def compile_llama(cfg, W, ctx, wfmt=W4, lm_argmax=True):
    d = dims(cfg)
    H, L, nH, nKV, hd, F, V = (d[k] for k in ('H', 'L', 'nH', 'nKV', 'hd', 'F', 'V'))
    assert H % QK == 0 and F % QK == 0 and hd % QK == 0 and nH % nKV == 0
    b = Builder()

    # ---- DDR plan (offsets from R3)
    perm = np.r_[np.arange(hd // 2, hd), np.arange(hd // 2)]          # rotate-half source index
    consts = np.r_[-1.0, d['eps'], 1.0 / H, 1.0 / np.sqrt(hd), perm].astype(F32)
    o_const = b.table(consts)
    emb = W['model.embed_tokens.weight']
    o_emb, emb_rb = b.place(pack_rows(W8, emb)), row_bytes(W8, H)   # one row read per token, so W8 is cheap
    o_rope, rope_rb = b.table(rope_table(hd, d['theta'], ctx)), row_bytes(FP32, 2 * hd)
    lay = []
    for l in range(L):
        p = f'model.layers.{l}.'
        lay.append({k: (b.table(W[p + n]) if 'norm' in n else b.matrix(wfmt, W[p + n])) for k, n in (
            ('n1', 'input_layernorm.weight'), ('q', 'self_attn.q_proj.weight'), ('k', 'self_attn.k_proj.weight'),
            ('v', 'self_attn.v_proj.weight'), ('o', 'self_attn.o_proj.weight'),
            ('n2', 'post_attention_layernorm.weight'), ('g', 'mlp.gate_proj.weight'),
            ('u', 'mlp.up_proj.weight'), ('d', 'mlp.down_proj.weight'))})
    o_norm = b.table(W['model.norm.weight'])
    o_lm = b.matrix(wfmt, W.get('lm_head.weight', emb))
    kvs = kv_stride(hd)
    kv_off = lambda l, kh, which: ((l * nKV + kh) * 2 + which) * ctx * kvs   # which: 0 = K, 1 = V

    # ---- scratchpad plan
    C = b.alloc(len(consts))
    X, XN, NW = b.alloc(H), b.alloc(H), b.alloc(H)
    Q, K, Vv, ATT = b.alloc(nH * hd), b.alloc(nKV * hd), b.alloc(nKV * hd), b.alloc(nH * hd)
    S, ROPE, T = b.alloc(ctx), b.alloc(2 * hd), b.alloc(max(F, ctx, H))
    G, U, s = b.alloc(F), b.alloc(F), b.alloc(16)
    LOGITS = b.alloc(V if not lm_argmax else 2)

    def rmsnorm(x, y, off):
        b.loadrow(FP32, NW, off, H)
        b.v(Op.VMUL, T, x, x, n=H)
        b.v(Op.VSUM, s, T, n=H)
        b.v(Op.VSCALE, s, s, C + C_INV_H)
        b.v(Op.VADD, s, s, C + C_EPS)
        b.v(Op.VRSQRT, s, s)
        b.v(Op.VSCALE, y, x, s, n=H)
        b.v(Op.VMUL, y, y, NW, n=H)

    def rope(x):
        b.v(Op.VGATHER, T, x, C + C_PERM, n=hd)
        b.v(Op.VMUL, T, T, ROPE + hd, n=hd)
        b.v(Op.VMUL, x, x, ROPE, n=hd)
        b.v(Op.VADD, x, x, T, n=hd)

    def softmax(x):   # length = 1 + POS
        dyn = dict(n=1, nreg=R_POS)
        b.v(Op.VSCALE, x, x, C + C_ATT, **dyn)
        b.v(Op.VMAX, s + 1, x, **dyn)
        b.v(Op.VSCALE, s + 1, s + 1, C + C_NEG1)
        b.v(Op.VBCAST, T, s + 1, **dyn)
        b.v(Op.VADD, x, x, T, **dyn)
        b.v(Op.VEXP, x, x, **dyn)
        b.v(Op.VSUM, s + 2, x, **dyn)
        b.v(Op.VRECIP, s + 2, s + 2)
        b.v(Op.VSCALE, x, x, s + 2, **dyn)

    # ---- per-token program
    b.loadrow(FP32, C, o_const, len(consts))
    b.li(6, emb_rb); b.emit(Op.MUL, ra=5, rb=R_TOK, c=6); b.emit(Op.ADD, ra=5, rb=5, c=R_W)
    b.loadrow(W8, X, o_emb, H, rb=5)
    b.li(6, rope_rb); b.emit(Op.MUL, ra=7, rb=R_POS, c=6); b.emit(Op.ADD, ra=7, rb=7, c=R_W)
    b.loadrow(FP32, ROPE, o_rope, 2 * hd, rb=7)
    b.li(6, kvs); b.emit(Op.MUL, ra=8, rb=R_POS, c=6); b.emit(Op.ADD, ra=8, rb=8, c=R_KV)   # R8 = this position's KV row
    for l, w in enumerate(lay):
        b.emit(Op.MARK, imm=l)
        rmsnorm(X, XN, w['n1'])
        b.gemv(wfmt, Q, XN, w['q'], nH * hd, H)
        b.gemv(wfmt, K, XN, w['k'], nKV * hd, H)
        b.gemv(wfmt, Vv, XN, w['v'], nKV * hd, H)
        for h in range(nH):
            rope(Q + h * hd)
        for kh in range(nKV):
            rope(K + kh * hd)
            b.emit(Op.KVSTORE, b=K + kh * hd, aux=hd // QK, rb=8, imm=kv_off(l, kh, 0))
            b.emit(Op.KVSTORE, b=Vv + kh * hd, aux=hd // QK, rb=8, imm=kv_off(l, kh, 1))
        for h in range(nH):   # shortcut: one KVDOT per query head re-reads K for GQA groups; add grouping if KV-bound
            kh = h // (nH // nKV)
            b.emit(Op.KVDOT, a=S, b=Q + h * hd, c=1, ra=R_POS, aux=hd // QK, rb=R_KV, imm=kv_off(l, kh, 0))
            softmax(S)
            b.emit(Op.KVAXPY, a=ATT + h * hd, b=S, c=1, ra=R_POS, aux=hd // QK, rb=R_KV, imm=kv_off(l, kh, 1))
        b.gemv(wfmt, X, ATT, w['o'], H, nH * hd, flags=ACC)
        rmsnorm(X, XN, w['n2'])
        b.gemv(wfmt, G, XN, w['g'], F, H)
        b.gemv(wfmt, U, XN, w['u'], F, H)
        b.v(Op.VSIGMOID, T, G, n=F)
        b.v(Op.VMUL, T, T, G, n=F)
        b.v(Op.VMUL, T, T, U, n=F)
        b.gemv(wfmt, X, T, w['d'], H, F, flags=ACC)
    b.emit(Op.MARK, imm=L)
    rmsnorm(X, XN, o_norm)
    b.gemv(wfmt, LOGITS, XN, o_lm, V, H, flags=ARGMAX if lm_argmax else 0)
    return b.image(L * nKV * 2 * ctx * kvs, meta=dict(arch='llama', ctx=ctx, logits=LOGITS, **d))
