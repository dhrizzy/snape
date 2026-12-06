"""Potionmaster: compile a decoder-only transformer (HF config + weight names) into a Snape image.

One code path, switched by the config:
  Llama / SmolLM / TinyLlama   RMSNorm, rotate-half RoPE, GQA, SwiGLU
  Qwen3                        + per-head q/k RMSNorm
  Gemma 3                      + (1+w) RMSNorm, sqrt(H) embedding scale, sandwich norms, GELU-tanh,
                                 sliding-window layers (ring-buffer KV) with their own RoPE base
  Granite MoE                  + embedding/residual/attention/logit multipliers, top-k MoE: BF16 router GEMV,
                                 VTOPK, softmax over the k picks, expert base = LDS index * stride (no host work)
  Granite 4.0-H                + Mamba-2 layers (conv state + SSM state in PL DDR via LOADROW/STOREROW and
                                 STUPD/STDOT), NoPE attention layers, shared MLP
The per-token program is fully unrolled over layers and heads. Not yet: scaled RoPE, biases, logit soft-capping.
"""
import numpy as np

from .build import Builder, R_POS, R_TOK, R_W, R_KV
from .formats import F32, QK, W4, W8, W16, FP32, pad_to, row_bytes, kv_stride
from .hbprince import smooth_kv
from .isa import Op, ACC, ARGMAX, SCALE

# constant-table slots; RoPE gather indices start at C_PERM
(C_NEG1, C_EPS, C_INV_H, C_ATT, C_INV_HD, C_EMB, C_GC, C_GS, C_HALF, C_ONE, C_RES, C_LOGIT, C_INV_DIN, C_ZERO,
 C_PERM) = range(15)
ATTN = ('full_attention', 'sliding_attention')
R_KVROW, R_RING, R_NWIN = 8, 9, 10        # this position's KV row offset; ring row offset; window length
R_EXP, R_ESTRIDE = 11, 12                 # chosen expert's base address; bytes per expert
R_PW = 14                                 # routing-weight address (also STSCAN's dt pointer: both reload it before use)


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
    theta, rope = {}, {}
    nope = cfg.get('position_embedding_type') == 'nope'   # Granite 4.0-H: attention layers have no RoPE
    for t in ({} if nope else set(types) & set(ATTN)):   # rope_parameters is flat or keyed by layer type
        p = rp.get(t, rp) if isinstance(rp.get(t), dict) else rp
        if p.get('rope_type', 'default') not in ('default', 'llama3', 'linear'):
            raise NotImplementedError(f"rope_type {p['rope_type']!r} (scaled RoPE) not supported yet")
        theta[t], rope[t] = p.get('rope_theta', cfg.get('rope_theta', 10000.0)), p
    win = cfg.get('sliding_window') if 'sliding_attention' in types else None
    return dict(H=H, L=L, nH=nH, nKV=cfg.get('num_key_value_heads', nH), hd=hd, F=cfg['intermediate_size'],
                V=cfg['vocab_size'], eps=cfg.get('rms_norm_eps', 1e-6), types=types, theta=theta, win=win,
                gemma=gemma, act=cfg.get('hidden_activation') or cfg.get('hidden_act', 'silu'),
                att_scale=cfg.get('attention_multiplier') or cfg.get('query_pre_attn_scalar', hd) ** -0.5,
                emb_mult=np.sqrt(H) if gemma else cfg.get('embedding_multiplier', 1.0),
                res_mult=cfg.get('residual_multiplier', 1.0), logit_div=cfg.get('logits_scaling', 1.0),
                E=cfg.get('num_local_experts') or cfg.get('num_experts') or 0, topk=cfg.get('num_experts_per_tok', 0),
                nope=nope, rope=rope, **mamba_dims(cfg, types))


def mamba_dims(cfg, types):
    if not set(types) - set(ATTN):
        return dict(mh=0)
    assert not cfg.get('mamba_proj_bias'), 'Mamba projection bias not supported yet'
    mh, mhd, N, G = cfg['mamba_n_heads'], cfg['mamba_d_head'], cfg['mamba_d_state'], cfg['mamba_n_groups']
    assert G == 1, 'shortcut: gated RMSNorm over one group only; per-group norm needed for n_groups > 1'
    assert mhd % 16 == 0 and N % 16 == 0 and mhd // 16 < 256 and N // 16 < 256, 'STDOT/STUPD shape fields'
    return dict(mh=mh, mhd=mhd, N=N, G=G, dconv=cfg['mamba_d_conv'], din=mh * mhd, conv=mh * mhd + 2 * G * N)


def rope_table(hd, theta, ctx, p=None):
    """Row per position: [cos (hd) | sin with the rotate-half sign folded in (hd)]. p: HF rope parameters."""
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    if p and p.get('rope_type') == 'linear':   # HF _compute_linear_scaling_rope_parameters
        inv = inv / p['factor']
    if p and p.get('rope_type') == 'llama3':   # HF _compute_llama3_parameters
        fac, lo, hi, old = p['factor'], p['low_freq_factor'], p['high_freq_factor'], p['original_max_position_embeddings']
        wl = 2 * np.pi / inv
        scaled = np.where(wl > old / lo, inv / fac, inv)
        sm = (old / wl - lo) / (hi - lo)
        medium = ~(wl < old / hi) & ~(wl > old / lo)
        inv = np.where(medium, (1 - sm) * scaled / fac + sm * scaled, scaled)
    ang = np.outer(np.arange(ctx), inv)
    ang = np.concatenate([ang, ang], axis=1)
    sin = np.sin(ang)
    sin[:, :hd // 2] *= -1
    return np.concatenate([np.cos(ang), sin], axis=1).astype(F32)


def compile_decoder(cfg, W, ctx, wfmt=W4, lm_argmax=True, kv_smooth=None, dry=False, kv_stats=None, kv_fmt=W16):
    """kv_fmt: W16 = BF16 K/V (default: no block-scale outliers, ~exact attention; ~1.9x KV bytes, a few % of chip
    time thanks to grouped GQA). 0 = KV8 (int8 + fp16 scale per 32, + KV smoothing) for KV-bandwidth-starved targets."""
    d = dims(cfg)
    kv_smooth = kv_fmt != W16 if kv_smooth is None else kv_smooth   # only KV8 needs it; BF16 KV has no block outliers
    if kv_smooth and not dry:   # exact reparameterisation that conditions K/V for KV8 (hbprince.smooth_kv)
        W = smooth_kv(W, d, gemma=d['gemma'], stats=kv_stats)
    H, L, nH, nKV, hd, F, V, win = (d[k] for k in ('H', 'L', 'nH', 'nKV', 'hd', 'F', 'V', 'win'))
    assert H % QK == 0 and F % QK == 0 and hd % QK == 0 and nH % nKV == 0
    assert d['act'] in ('silu', 'gelu_pytorch_tanh'), d['act']
    ring = win is not None and win < ctx            # sliding layers only need a ring once ctx exceeds the window
    assert not ring or win & (win - 1) == 0, 'ring buffer needs a power-of-two window'
    b = Builder(dry=dry)
    nw = (lambda w: w + 1) if d['gemma'] else (lambda w: w)   # Gemma RMSNorm scales by (1 + weight)

    # ---- DDR plan (offsets from R3)
    perm = np.r_[np.arange(hd // 2, hd), np.arange(hd // 2)]          # rotate-half source index
    mh = d['mh']
    din, conv, dconv, mhd, N = (d.get(k, 1) for k in ('din', 'conv', 'dconv', 'mhd', 'N'))
    consts = np.r_[-1.0, d['eps'], 1.0 / H, d['att_scale'], 1.0 / hd, d['emb_mult'], 0.044715, np.sqrt(2 / np.pi),
                   0.5, 1.0, d['res_mult'], 1.0 / d['logit_div'], 1.0 / din, 0.0, perm].astype(F32)
    o_const = b.table(consts)
    npar = np.zeros(48, F32)
    npar[[0, 1, 16, 17, 32, 33]] = [1.0 / H, d['eps'], 1.0 / hd, d['eps'], 1.0 / din, d['eps']]
    o_np = b.table(npar)
    emb = W['model.embed_tokens.weight']
    o_rope = {t: b.table(rope_table(hd, th, ctx, d['rope'].get(t))) for t, th in d['theta'].items()}
    o_emb, emb_rb = b.rows(W8, emb), row_bytes(W8, H)   # one row read per token, so W8 is cheap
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
        if p + 'self_attn.snape.v_unscale' in W:   # KV smoothing: per-channel scale that undoes V / s_v
            lay[-1]['vs'] = b.table(W[p + 'self_attn.snape.v_unscale'])
        # MoE: Granite (block_sparse_moe.router[.layer]) or Qwen3-MoE (mlp.gate + mlp.experts), checkpoint or
        # transformers >= 5 in-memory names; gate_up = [gate | up] per expert. Qwen3's softmax-all -> top-k ->
        # renormalise equals a softmax over the k picked logits, i.e. the same on-chip sequence as Granite.
        moe = p + ('mlp.' if p + 'mlp.experts.gate_up_proj' in W else 'block_sparse_moe.')
        rk = next((moe + k for k in ('router.layer.weight', 'router.weight', 'gate.weight') if moe + k in W), None)
        if rk:
            assert cfg.get('norm_topk_prob', True), 'shortcut: un-renormalised top-k routing not supported yet'
            new = moe + 'experts.gate_up_proj' in W
            gu = W[moe + ('experts.gate_up_proj' if new else 'input_linear.weight')]
            dn = W[moe + ('experts.down_proj' if new else 'output_linear.weight')]
            Fe = dn.shape[2]
            ex = []
            for e in range(d['E']):   # expert e = [gate | up | down]; same size for all -> uniform stride
                ex.append((b.matrix(wfmt, gu[e, :Fe]), b.matrix(wfmt, gu[e, Fe:]), b.matrix(wfmt, dn[e])))
            stride = ex[1][0] - ex[0][0] if len(ex) > 1 else 0
            assert all(e[0] - ex[0][0] == i * stride and e[1] - e[0] == ex[0][1] - ex[0][0] and
                       e[2] - e[0] == ex[0][2] - ex[0][0] for i, e in enumerate(ex)), 'experts must be uniform'
            lay[-1].update(router=b.matrix(W16, W[rk]),   # routers stay BF16 (spec 3)
                           experts=ex[0], Fe=Fe, stride=stride)
        sm = p + 'shared_mlp.'
        if sm + 'input_linear.weight' in W:   # Granite 4.0-H shared MLP: input_linear = [gate | up]
            gu = W[sm + 'input_linear.weight']
            lay[-1].update(g=b.matrix(wfmt, gu[:F]), u=b.matrix(wfmt, gu[F:]),
                           dn=b.matrix(wfmt, W[sm + 'output_linear.weight']))
        mm = p + 'mamba.'
        if mm + 'in_proj.weight' in W:   # Mamba-2 mixer; SSM input projections need 8-bit (sim finding)
            cw = W[mm + 'conv1d.weight'][:, 0, :]                                   # [conv, dconv]
            lay[-1].update(
                in_proj=b.matrix(W8, W[mm + 'in_proj.weight']), out=b.matrix(wfmt, W[mm + 'out_proj.weight']),
                convw=b.table(np.r_[cw.T, W[mm + 'conv1d.bias'][None]]), crb=row_bytes(FP32, conv),
                A=b.table(-np.exp(W[mm + 'A_log'].astype(np.float64)).astype(F32)),
                dtb=b.table(W[mm + 'dt_bias']), Dx=b.table(np.repeat(W[mm + 'D'], mhd)),
                mnorm=b.table(W[mm + 'norm.weight']))
    o_norm = b.table(nw(W['model.norm.weight']))
    o_lm = b.matrix(wfmt, W.get('lm_head.weight', emb))
    kvs = kv_stride(hd, kv_fmt)
    rows = [win if ring and t == 'sliding_attention' else ctx if t in ATTN else 0 for t in d['types']]
    # PL DDR per layer: attention -> K/V rows; Mamba -> (dconv-1) F32 conv-state rows + mh F32 [mhd x N] states
    ssm_bytes = (dconv - 1) * row_bytes(FP32, conv) + mh * mhd * N * 4 if mh else 0
    kv_base = np.cumsum([0] + [2 * nKV * r * kvs if t in ATTN else ssm_bytes for r, t in zip(rows, d['types'])])
    kv_off = lambda l, kh, which: int(kv_base[l] + (kh * 2 + which) * rows[l] * kvs)   # which: 0 = K, 1 = V
    conv_off = lambda l, k: int(kv_base[l] + k * row_bytes(FP32, conv))
    ssm_off = lambda l, h: int(kv_base[l] + (dconv - 1) * row_bytes(FP32, conv) + h * mhd * N * 4)

    # ---- scratchpad plan
    C = b.alloc(len(consts))
    X, XN, NW, AO = b.alloc(H), b.alloc(H), b.alloc(max(H, hd, din if mh else 0)), b.alloc(H)
    Q, K, Vv, ATT = b.alloc(nH * hd), b.alloc(nKV * hd), b.alloc(nKV * hd), b.alloc(nH * hd)
    g = nH // nKV
    gc = max(c for c in range(1, 17) if g % c == 0)  # query heads per grouped KV op (aux[11:8] holds gc-1)
    S, T = b.alloc(gc * pad_to(ctx, 16)), b.alloc(max(F, ctx, H, nH * hd, (conv + din) if mh else 0))
    NP = b.alloc(48)                                 # VNORM param blocks [1/n, eps] for n = H, hd, din
    if mh:   # Mamba scratch: in_proj output [z | xBC | dt], conv window, per-head vectors, output
        IP, CS, CW, XC = b.alloc(din + conv + mh), b.alloc((dconv - 1) * conv), b.alloc(conv), b.alloc(conv)
        DTA, AT, Y = b.alloc(2 * mh), b.alloc(mh), b.alloc(din)
        DT, DA = DTA, DTA + mh
    ROPE = {t: b.alloc(2 * hd) for t in o_rope}
    G, U, s = b.alloc(F), b.alloc(F), b.alloc(16)
    RL, TK, MO = (b.alloc(d['E']), b.alloc(2 * d['topk']), b.alloc(H)) if d['E'] else (None, None, None)
    Fe_max = max([w['Fe'] for w in lay if 'Fe' in w] or [0])
    EB = b.alloc(d['topk'] * 3 * Fe_max) if Fe_max else None   # per-expert G|U|T: experts pipeline, no WAR stalls
    LOGITS = b.alloc(V if not lm_argmax else 2)

    def rmsnorm(x, y, off, n=H, pblk=0, rows=1):   # VNORM; pblk 0/1/2 = params for n = H / hd / din
        if off is not None:
            b.loadrow(FP32, NW, off, n)
        par = NP + 16 * pblk
        assert par % 16 == 0 and par // 16 < 1 << 14
        b.emit(Op.VNORM, a=y, b=x, c=NW, imm=n | (par // 16) << 18, aux=rows)

    def head_norm(base, heads, off):   # Qwen3 / Gemma 3 q/k norm: one VNORM over all heads
        rmsnorm(base, base, off, n=hd, pblk=1, rows=heads)

    def rope(x, R, rows):
        b.emit(Op.VROPE, a=x, b=R, imm=hd, aux=rows)

    def softmax(x, n, nreg=0, scale=True, rows=1):
        b.emit(Op.VSOFTMAX, a=x, b=x, c=C + C_ATT, imm=n, ra=nreg, aux=rows, flags=1 if scale else 0)

    def residual(src):   # X += res_mult * src
        if d['res_mult'] != 1:
            b.v(Op.VSCALE, src, src, C + C_RES, n=H)
        b.v(Op.VADD, X, X, src, n=H)

    def ffn(y, x, offs, Fn, rb=None, flags=0):   # y (+)= down(act(gate x) * up x)
        b.gemv(wfmt, G, x, offs[0], Fn, H, rb=rb)
        b.gemv(wfmt, U, x, offs[1], Fn, H, rb=rb)
        b.v(Op.VSWIGLU if d['act'] == 'silu' else Op.VGEGLU, T, G, U, n=Fn)
        b.gemv(wfmt, y, T, offs[2], H, Fn, rb=rb, flags=flags)

    def moe(y, x, w):   # y = sum_j p_j expert_{idx_j}(x); routing and expert choice run entirely on chip
        k = d['topk']
        b.gemv(W16, RL, x, w['router'], d['E'], H)
        b.v(Op.VTOPK, TK, RL, n=d['E'], aux=k)           # TK[0:k] logits, TK[k:2k] expert ids
        softmax(TK, k, scale=False)                       # Granite: softmax over the k picked logits
        rbase, off0 = b.seg(w['experts'][0])             # expert block may sit past 2 GB
        rel = tuple(o - (w['experts'][0] - off0) for o in w['experts'])
        b.v(Op.VSCALE, y, x, C + C_ZERO, n=H)             # y = 0 (x * 0.0); experts accumulate into it
        def expert_base(j):   # R_EXP = expert id * stride + segment base (3 scalar ops, recomputed per phase)
            b.emit(Op.LDS, ra=R_EXP, a=TK + k + j)
            b.emit(Op.MUL, ra=R_EXP, rb=R_EXP, c=R_ESTRIDE)
            b.emit(Op.ADD, ra=R_EXP, rb=R_EXP, c=rbase)
        bufs = [(EB + j * 3 * Fe_max, EB + (j * 3 + 1) * Fe_max, EB + (j * 3 + 2) * Fe_max) for j in range(k)]
        # three phases so the stream engine fetches all experts back-to-back while the VPU works behind it;
        # the y accumulation order (j = 0..k-1) is unchanged, so results are bit-identical
        for j, (Gj, Uj, _) in enumerate(bufs):
            expert_base(j)
            b.gemv(wfmt, Gj, x, rel[0], w['Fe'], H, rb=R_EXP)
            b.gemv(wfmt, Uj, x, rel[1], w['Fe'], H, rb=R_EXP)
        for Gj, Uj, Tj in bufs:
            b.v(Op.VSWIGLU if d['act'] == 'silu' else Op.VGEGLU, Tj, Gj, Uj, n=w['Fe'])
        for j, (_, _, Tj) in enumerate(bufs):
            expert_base(j)
            b.li(R_PW, TK + j)                            # this expert's routing weight
            b.emit(Op.GEMV, flags=SCALE | wfmt << 2, aux=w['Fe'] // QK, imm=rel[2], a=y, b=Tj, c=H, ra=R_PW,
                   rb=R_EXP)                              # y += p_j * down(.)

    # ---- per-token program
    b.loadrow(FP32, C, o_const, len(consts))
    b.loadrow(FP32, NP, o_np, 48)
    b.li(6, emb_rb); b.emit(Op.MUL, ra=5, rb=R_TOK, c=6); b.emit(Op.ADD, ra=5, rb=5, c=R_W)
    b.loadrow(W8, X, o_emb, H, rb=5)
    if d['emb_mult'] != 1:
        b.v(Op.VSCALE, X, X, C + C_EMB, n=H)
    if d['E']:
        assert 'stride' in lay[0], 'config has experts but no MoE weights were recognised'
        b.li(R_ESTRIDE, lay[0]['stride'])
    b.li(6, rope_rb); b.emit(Op.MUL, ra=7, rb=R_POS, c=6); b.emit(Op.ADD, ra=7, rb=7, c=R_W)
    for t, off in o_rope.items():
        b.loadrow(FP32, ROPE[t], off, 2 * hd, rb=7)
    b.li(6, kvs); b.emit(Op.MUL, ra=R_KVROW, rb=R_POS, c=6); b.emit(Op.ADD, ra=R_KVROW, rb=R_KVROW, c=R_KV)
    if ring:   # ring row = (pos mod win) * stride; window length = min(pos + 1, win)
        b.emit(Op.ANDI, ra=R_RING, rb=R_POS, imm=win - 1)
        b.emit(Op.MUL, ra=R_RING, rb=R_RING, c=6); b.emit(Op.ADD, ra=R_RING, rb=R_RING, c=R_KV)
        b.emit(Op.ADDI, ra=R_NWIN, rb=R_POS, imm=1); b.emit(Op.MINI, ra=R_NWIN, rb=R_NWIN, imm=win)
    def attention(l, w):   # attention, o_proj, residual add, pre-MLP norm into XN
        heads(l, w)
        if 'vs' in w:   # undo the V smoothing: ATT *= s_v (one VPU op per layer)
            b.loadrow(FP32, T, w['vs'], nH * hd)
            b.v(Op.VMUL, ATT, ATT, T, n=nH * hd)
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

    def heads(l, w):   # q/k/v, RoPE, KV append, per-head attention -> ATT
        sliding = ring and d['types'][l] == 'sliding_attention'
        row_reg, (n, nreg) = (R_RING, (0, R_NWIN)) if sliding else (R_KVROW, (1, R_POS))
        b.gemv(wfmt, Q, XN, w['q'], nH * hd, H)
        b.gemv(wfmt, K, XN, w['k'], nKV * hd, H)
        b.gemv(wfmt, Vv, XN, w['v'], nKV * hd, H)
        if 'qn' in w:   # Qwen3 / Gemma 3: RMSNorm over each q/k head before RoPE
            head_norm(Q, nH, w['qn'])
            head_norm(K, nKV, w['kn'])
        R = None if d['nope'] else ROPE[d['types'][l]]
        if R:
            rope(Q, R, nH)
            rope(K, R, nKV)
        for kh in range(nKV):
            b.emit(Op.KVSTORE, b=K + kh * hd, aux=hd // QK, rb=row_reg, imm=kv_off(l, kh, 0), flags=kv_fmt << 2)
            b.emit(Op.KVSTORE, b=Vv + kh * hd, aux=hd // QK, rb=row_reg, imm=kv_off(l, kh, 1), flags=kv_fmt << 2)
        for h0 in range(0, nH, gc):   # grouped GQA: one K/V read serves gc query heads
            kh, aux = h0 // g, hd // QK | (gc - 1) << 8
            b.emit(Op.KVDOT, a=S, b=Q + h0 * hd, c=n, ra=nreg, aux=aux, rb=R_KV, imm=kv_off(l, kh, 0),
                   flags=kv_fmt << 2)
            softmax(S, n, nreg, rows=gc)
            b.emit(Op.KVAXPY, a=ATT + h0 * hd, b=S, c=n, ra=nreg, aux=aux, rb=R_KV, imm=kv_off(l, kh, 1),
                   flags=kv_fmt << 2)

    def mamba(l, w):   # Mamba-2 decode step; writes the mixer output (before out_proj) to Y
        z, xbc, dtr = IP, IP + din, IP + din + conv
        b.gemv(W8, IP, XN, w['in_proj'], din + conv + mh, H)
        # depthwise causal conv over [state rows 0..dconv-2 | new xBC]; conv state lives in PL DDR
        for k in range(dconv - 1):
            b.loadrow(FP32, CS + k * conv, conv_off(l, k), conv, rb=R_KV)
        for k in range(dconv):
            b.loadrow(FP32, CW, w['convw'] + k * w['crb'], conv)
            src = xbc if k == dconv - 1 else CS + k * conv
            b.v(Op.VMUL, XC if k == 0 else T, src, CW, n=conv)
            if k:
                b.v(Op.VADD, XC, XC, T, n=conv)
        b.loadrow(FP32, CW, w['convw'] + dconv * w['crb'], conv)
        b.v(Op.VADD, XC, XC, CW, n=conv)
        for k in range(dconv - 1):   # shift the window: rows 1.. and the new input move down one
            b.emit(Op.STOREROW, b=xbc if k == dconv - 2 else CS + (k + 1) * conv, c=conv, rb=R_KV, imm=conv_off(l, k))
        b.v(Op.VSIGMOID, T, XC, n=conv)
        b.v(Op.VMUL, XC, XC, T, n=conv)
        x, B, Cm = XC, XC + din, XC + din + d['G'] * N
        # dt = softplus(dt + dt_bias); dA = exp(dt * A), A = -exp(A_log) precomputed
        b.loadrow(FP32, AT, w['dtb'], mh)
        b.v(Op.VADD, DT, dtr, AT, n=mh)
        b.v(Op.VSOFTPLUS, DT, DT, n=mh)
        b.loadrow(FP32, AT, w['A'], mh)
        b.v(Op.VMUL, DA, DT, AT, n=mh)
        b.v(Op.VEXP, DA, DA, n=mh)
        shape = (N // 16) << 8 | (mhd // 16)
        assert mh < 256 and Cm == B + N
        b.li(14, DTA)   # STSCAN: all heads in one pass over the state; dt | dA at R14
        b.emit(Op.STSCAN, a=Y, b=x, c=B, ra=14, flags=mh, aux=shape, rb=R_KV, imm=ssm_off(l, 0))
        b.loadrow(FP32, CW, w['Dx'], din)                # + D * x (D repeated per head at compile time)
        b.v(Op.VMUL, T, x, CW, n=din)
        b.v(Op.VADD, Y, Y, T, n=din)
        b.v(Op.VSWIGLU, Y, z, Y, n=din)                 # gated RMSNorm: norm(silu(z) * y)
        rmsnorm(Y, Y, w['mnorm'], n=din, pblk=2)
        b.gemv(wfmt, AO, Y, w['out'], H, din)

    for l, w in enumerate(lay):
        b.emit(Op.MARK, imm=l)
        rmsnorm(X, XN, w['n1'])
        if 'in_proj' in w:   # Granite 4.0-H Mamba layer: x += res_mult * out_proj(mixer)
            mamba(l, w)
            residual(AO)
            rmsnorm(X, XN, w['pa'])
        else:
            attention(l, w)
        dense = (w.get('g'), w.get('u'), w.get('dn'))
        if 'router' in w:
            moe(MO, XN, w)
            if 'g' in w:   # Granite 4.0-H: experts + always-on shared MLP, summed
                ffn(AO, XN, dense, F)
                b.v(Op.VADD, MO, MO, AO, n=H)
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
    # scratchpad buffer map (debug/verification: lets RTL tests say which buffer diverged)
    spm = dict(C=(C, len(consts)), NP=(NP, 48), X=(X, H), XN=(XN, H), NW=(NW, max(H, hd)), AO=(AO, H), Q=(Q, nH * hd),
               K=(K, nKV * hd), V=(Vv, nKV * hd), ATT=(ATT, nH * hd), S=(S, gc * pad_to(ctx, 16)), G=(G, F), U=(U, F),
               s=(s, 16), LOGITS=(LOGITS, V if not lm_argmax else 2), **{f'ROPE_{t}': (r, 2 * hd) for t, r in ROPE.items()})
    if d['E']:
        spm.update(RL=(RL, d['E']), TK=(TK, 2 * d['topk']), MO=(MO, H), EB=(EB, d['topk'] * 3 * Fe_max))
    return b.image(int(kv_base[-1]), meta=dict(arch=cfg['model_type'], ctx=ctx, logits=LOGITS, sp_map=spm,
                                               sp_top=b.sp_top,
                                               **{k: v for k, v in d.items() if k != 'theta'}))
