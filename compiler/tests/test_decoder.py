"""End to end: compile tiny random Llama / Qwen3 / Gemma 3 models, run it on the reference machine, compare with a float64 model.

The float model uses the same quantised weights, so the remaining differences are only activation A8, KV8 and
FP32 rounding: logits must agree closely and greedy tokens must match wherever the float top-2 gap is clear.
"""
import numpy as np
import pytest

from potionmaster.formats import F32, W4, W8, W16
from potionmaster.hbprince import fake_quant
from potionmaster.decoder import compile_decoder, dims, rope_table
from potionmaster.ref import Machine

CFG = dict(model_type='llama', hidden_size=320, num_hidden_layers=2, num_attention_heads=5, num_key_value_heads=1, head_dim=64,
           intermediate_size=864, vocab_size=1003, rms_norm_eps=1e-5, rope_theta=10000.0)
CTX = 24
GEMMA = dict(CFG, model_type='gemma3_text', hidden_activation='gelu_pytorch_tanh', query_pre_attn_scalar=48,
             sliding_window=4, layer_types=['sliding_attention', 'full_attention'],
             rope_parameters={'sliding_attention': {'rope_type': 'default', 'rope_theta': 10000.0},
                              'full_attention': {'rope_type': 'default', 'rope_theta': 1000000.0}})
GRANITE = dict(CFG, model_type='granitemoe', intermediate_size=96, num_local_experts=6, num_experts_per_tok=2,
               embedding_multiplier=12.0, attention_multiplier=0.0625, residual_multiplier=0.22, logits_scaling=6.0)
HYBRID = dict(CFG, model_type='granitemoehybrid', intermediate_size=96, embedding_multiplier=12.0,
              attention_multiplier=0.0625, residual_multiplier=0.22, logits_scaling=6.0, position_embedding_type='nope',
              layer_types=['linear_attention', 'full_attention', 'linear_attention'], num_hidden_layers=3,
              mamba_n_heads=4, mamba_d_head=32, mamba_d_state=32, mamba_n_groups=1, mamba_d_conv=4)


def random_weights(cfg, seed=0, qk_norm=False, sandwich=False):
    r = np.random.default_rng(seed)
    d = dims(cfg)
    H, hd, F = d['H'], d['hd'], d['F']
    W = {'model.embed_tokens.weight': r.normal(size=(d['V'], H)),
         'model.norm.weight': 1 + 0.1 * r.normal(size=H),
         'lm_head.weight': r.normal(size=(d['V'], H)) * 0.2}
    for l in range(d['L']):
        p = f'model.layers.{l}.'
        hybrid = cfg['model_type'] == 'granitemoehybrid'
        mlp = (() if d['E'] else (('shared_mlp.input_linear', (2 * F, H)), ('shared_mlp.output_linear', (H, F)))
               if hybrid else (('mlp.gate_proj', (F, H)), ('mlp.up_proj', (F, H)), ('mlp.down_proj', (H, F))))
        attn = (('self_attn.q_proj', (d['nH'] * hd, H)), ('self_attn.k_proj', (d['nKV'] * hd, H)),
                ('self_attn.v_proj', (d['nKV'] * hd, H)), ('self_attn.o_proj', (H, d['nH'] * hd)))
        if d['types'][l] == 'linear_attention':   # Mamba-2 mixer
            din, conv, mh = d['din'], d['conv'], d['mh']
            m = p + 'mamba.'
            attn = (('mamba.in_proj', (din + conv + mh, H)), ('mamba.out_proj', (H, din)))
            W[m + 'conv1d.weight'] = 0.5 * r.normal(size=(conv, 1, d['dconv']))
            W[m + 'conv1d.bias'] = 0.1 * r.normal(size=conv)
            W[m + 'A_log'] = np.log(r.uniform(1, 16, size=mh))
            W[m + 'D'] = 1 + 0.1 * r.normal(size=mh)
            W[m + 'dt_bias'] = np.log(np.expm1(r.uniform(0.01, 0.1, size=mh)))
            W[m + 'norm.weight'] = 1 + 0.1 * r.normal(size=din)
        for n, shape in attn + mlp:
            W[p + n + '.weight'] = r.normal(size=shape) / np.sqrt(shape[1])
        if d['E']:   # Granite MoE: input_linear = [gate | up] per expert
            m = p + 'block_sparse_moe.'
            W[m + 'router.layer.weight'] = r.normal(size=(d['E'], H))
            W[m + 'input_linear.weight'] = r.normal(size=(d['E'], 2 * F, H)) / np.sqrt(H)
            W[m + 'output_linear.weight'] = r.normal(size=(d['E'], H, F)) / np.sqrt(F)
        W[p + 'input_layernorm.weight'] = 1 + 0.1 * r.normal(size=H)
        W[p + 'post_attention_layernorm.weight'] = 1 + 0.1 * r.normal(size=H)
        if sandwich:
            W[p + 'pre_feedforward_layernorm.weight'] = 0.1 * r.normal(size=H)
            W[p + 'post_feedforward_layernorm.weight'] = 0.1 * r.normal(size=H)
        if qk_norm:
            W[p + 'self_attn.q_norm.weight'] = 1 + 0.1 * r.normal(size=hd)
            W[p + 'self_attn.k_norm.weight'] = 1 + 0.1 * r.normal(size=hd)
    return {k: v.astype(F32) for k, v in W.items()}


def float_logits(cfg, W, tokens):
    """Plain float64 Llama forward over the quantised weights (teacher-forced), logits per position."""
    d = dims(cfg)
    H, nH, nKV, hd = d['H'], d['nH'], d['nKV'], d['hd']
    q = lambda n: fake_quant(W4, W[n]).astype(np.float64)
    g = d['gemma']
    wt = lambda w: W[w] + 1 if g else W[w]                          # Gemma RMSNorm scales by (1 + weight)
    norm = lambda x, w: x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + d['eps']) * wt(w)
    rts = {t: rope_table(hd, th, len(tokens)).astype(np.float64) for t, th in d['theta'].items()}
    perm = np.r_[np.arange(hd // 2, hd), np.arange(hd // 2)]
    rope = lambda v, pos, rt: v * rt[pos, :hd] + v[..., perm] * rt[pos, hd:]
    emb = fake_quant(W8, W['model.embed_tokens.weight']).astype(np.float64)
    Ks, Vs, out = [[] for _ in range(d['L'])], [[] for _ in range(d['L'])], []
    silu = lambda v: v / (1 + np.exp(-v))
    if d['mh']:
        mh, mhd, N, din, cv = d['mh'], d['mhd'], d['N'], d['din'], d['conv']
        cstate = [np.zeros((d['dconv'] - 1, cv)) for _ in range(d['L'])]
        sstate = [np.zeros((mh, mhd, N)) for _ in range(d['L'])]
    for pos, t in enumerate(tokens):
        x = emb[t] * np.float64(np.float32(d['emb_mult']))
        rm = d['res_mult']
        for l in range(d['L']):
            p = f'model.layers.{l}.'
            xn = norm(x, p + 'input_layernorm.weight')
            if d['types'][l] == 'linear_attention':   # Mamba-2 decode step (HF torch_forward, seq_len 1)
                m = p + 'mamba.'
                zxd = fake_quant(W8, W[m + 'in_proj.weight']).astype(np.float64) @ xn
                z, xbc, dt = zxd[:din], zxd[din:din + cv], zxd[din + cv:]
                win = np.vstack([cstate[l], xbc])                       # [dconv, conv]
                cstate[l] = win[1:]
                xc = silu((win.T * W[m + 'conv1d.weight'][:, 0, :]).sum(1) + W[m + 'conv1d.bias'])
                xs, B, Cm = xc[:din].reshape(mh, mhd), xc[din:din + N], xc[din + N:]
                dt = np.logaddexp(0, dt + W[m + 'dt_bias'])
                dA = np.exp(dt * -np.exp(W[m + 'A_log'].astype(np.float64)))
                sstate[l] = sstate[l] * dA[:, None, None] + (dt[:, None] * xs)[:, :, None] * B[None, None, :]
                y = (sstate[l] @ Cm + W[m + 'D'][:, None] * xs).reshape(-1) * silu(z)
                y = y / np.sqrt(np.mean(y * y) + d['eps']) * W[m + 'norm.weight']
                x = x + q(m + 'out_proj.weight') @ y * rm
                xn = norm(x, p + 'post_attention_layernorm.weight')
                F = d['F']
                gu = q(p + 'shared_mlp.input_linear.weight')
                x = x + q(p + 'shared_mlp.output_linear.weight') @ (silu(gu[:F] @ xn) * (gu[F:] @ xn)) * rm
                continue
            Q = (q(p + 'self_attn.q_proj.weight') @ xn).reshape(nH, hd)
            Kn = (q(p + 'self_attn.k_proj.weight') @ xn).reshape(nKV, hd)
            if p + 'self_attn.q_norm.weight' in W:
                Q, Kn = norm(Q, p + 'self_attn.q_norm.weight'), norm(Kn, p + 'self_attn.k_norm.weight')
            typ = d['types'][l]
            if not d['nope']:
                Q, Kn = rope(Q, pos, rts[typ]), rope(Kn, pos, rts[typ])
            Ks[l].append(Kn)
            Vs[l].append((q(p + 'self_attn.v_proj.weight') @ xn).reshape(nKV, hd))
            first = max(0, pos + 1 - d['win']) if typ == 'sliding_attention' else 0
            K, V = np.stack(Ks[l][first:]), np.stack(Vs[l][first:])  # [n, nKV, hd]
            att = np.empty((nH, hd))
            for h in range(nH):
                kh = h // (nH // nKV)
                s = K[:, kh] @ Q[h] * d['att_scale']
                pr = np.exp(s - s.max())
                att[h] = (pr / pr.sum()) @ V[:, kh]
            ao = q(p + 'self_attn.o_proj.weight') @ att.reshape(-1)
            if g:
                x = x + norm(ao, p + 'post_attention_layernorm.weight')
                xn = norm(x, p + 'pre_feedforward_layernorm.weight')
            else:
                x = x + ao * rm
                xn = norm(x, p + 'post_attention_layernorm.weight')
            if p + 'shared_mlp.input_linear.weight' in W:   # Granite 4.0-H attention layer + shared MLP
                F = d['F']
                gu = q(p + 'shared_mlp.input_linear.weight')
                x = x + q(p + 'shared_mlp.output_linear.weight') @ (silu(gu[:F] @ xn) * (gu[F:] @ xn)) * rm
            elif d['E']:   # top-k on router logits, softmax over the k picks (Granite)
                m = p + 'block_sparse_moe.'
                rl = fake_quant(W16, W[m + 'router.layer.weight']).astype(np.float64) @ xn
                top = np.argsort(-rl)[:d['topk']]
                pr = np.exp(rl[top] - rl[top].max()); pr /= pr.sum()
                gu = fake_quant(W4, W[m + 'input_linear.weight'].reshape(-1, H)).reshape(d['E'], -1, H)
                dn = fake_quant(W4, W[m + 'output_linear.weight'].reshape(-1, d['F'])).reshape(d['E'], H, -1)
                mo = sum(pj * (dn[e] @ (silu(gu[e, :d['F']] @ xn) * (gu[e, d['F']:] @ xn))) for pj, e in zip(pr, top))
                x = x + mo * rm
            else:
                gt, u = q(p + 'mlp.gate_proj.weight') @ xn, q(p + 'mlp.up_proj.weight') @ xn
                if g:
                    act = 0.5 * gt * (1 + np.tanh(np.sqrt(2 / np.pi) * (gt + 0.044715 * gt ** 3)))
                else:
                    act = silu(gt)
                mo = q(p + 'mlp.down_proj.weight') @ (act * u)
                x = x + (norm(mo, p + 'post_feedforward_layernorm.weight') if g else mo * rm)
        out.append(q('lm_head.weight') @ norm(x, 'model.norm.weight') / d['logit_div'])
    return np.array(out)


@pytest.mark.parametrize('cfg,extra', [(CFG, {}), (CFG, dict(qk_norm=True)),
                                       (GEMMA, dict(qk_norm=True, sandwich=True)), (GRANITE, {}), (HYBRID, {})],
                         ids=['llama', 'qwen3-qknorm', 'gemma3-sliding', 'granite-moe', 'granite4h-mamba2'])
def test_tiny_decoder_logits_and_greedy(cfg, extra):
    W = random_weights(cfg, **extra)
    tokens = [17, 404, 999, 3, 512, 77, 1002, 250]

    mpu = []
    img = compile_decoder(cfg, W, CTX, lm_argmax=False)
    m = Machine(img)
    for pos, t in enumerate(tokens):
        m.run(t, pos)
        mpu.append(m.sp[img.meta['logits']:img.meta['logits'] + CFG['vocab_size']].copy())
    mpu, ref = np.array(mpu, np.float64), float_logits(cfg, W, tokens)

    cos = (mpu * ref).sum(1) / np.linalg.norm(mpu, axis=1) / np.linalg.norm(ref, axis=1)
    rel = np.abs(mpu - ref).max(1) / np.abs(ref).max(1)
    print('cosine per position', np.round(cos, 6), 'max rel err', np.round(rel, 4))
    assert cos.min() > 0.999 and rel.max() < 0.05

    top2 = np.sort(ref, axis=1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 0.05 * ref.std(axis=1)
    assert (mpu.argmax(1) == ref.argmax(1))[clear].all()

    # On-device greedy loop (ARGMAX + token feedback) must equal argmax of the same machine's logits.
    gm = Machine(compile_decoder(cfg, W, CTX))
    lm = Machine(img)
    for pos, t in enumerate(tokens[:-1]):
        gm.run(t, pos)
        lm.run(t, pos)
    gen = gm.run(tokens[-1], len(tokens) - 1, n_tokens=6)
    want, t = [], tokens[-1]
    for pos in range(len(tokens) - 1, len(tokens) + 5):
        lm.run(t, pos)
        t = int(np.argmax(lm.sp[img.meta['logits']:img.meta['logits'] + CFG['vocab_size']]))
        want.append(t)
    assert gen == want
    assert [i for i, _ in gm.trace[:3]] == [0, 1, 2]                 # MARK per layer boundary


def test_bf16_kv_cache_tracks_float_closer():
    """KV format option: BF16 K/V must also match the float model (it has no block-scale outliers)."""
    from potionmaster.formats import W16
    W = random_weights(CFG, qk_norm=True)
    tokens = [17, 404, 999, 3, 512, 77]
    img = compile_decoder(CFG, W, CTX, lm_argmax=False, kv_fmt=W16)
    m, out = Machine(img), []
    for pos, t in enumerate(tokens):
        m.run(t, pos)
        out.append(m.sp[img.meta['logits']:img.meta['logits'] + CFG['vocab_size']].astype(np.float64))
    ref = float_logits(CFG, W, tokens)
    cos = [(a @ b) / np.linalg.norm(a) / np.linalg.norm(b) for a, b in zip(out, ref)]
    assert min(cos) > 0.9999, cos
