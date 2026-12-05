"""End to end: compile a tiny random Llama, run it on the reference machine, compare with a float64 model.

The float model uses the same quantised weights, so the remaining differences are only activation A8, KV8 and
FP32 rounding: logits must agree closely and greedy tokens must match wherever the float top-2 gap is clear.
"""
import numpy as np

from potionmaster.formats import F32, W4, W8
from potionmaster.hbprince import fake_quant
from potionmaster.llama import compile_llama, dims, rope_table
from potionmaster.ref import Machine

CFG = dict(hidden_size=320, num_hidden_layers=2, num_attention_heads=5, num_key_value_heads=1, head_dim=64,
           intermediate_size=864, vocab_size=1003, rms_norm_eps=1e-5, rope_theta=10000.0)
CTX = 24


def random_weights(cfg, seed=0):
    r = np.random.default_rng(seed)
    d = dims(cfg)
    H, hd, F = d['H'], d['hd'], d['F']
    W = {'model.embed_tokens.weight': r.normal(size=(d['V'], H)),
         'model.norm.weight': 1 + 0.1 * r.normal(size=H),
         'lm_head.weight': r.normal(size=(d['V'], H)) * 0.2}
    for l in range(d['L']):
        p = f'model.layers.{l}.'
        for n, shape in (('self_attn.q_proj', (d['nH'] * hd, H)), ('self_attn.k_proj', (d['nKV'] * hd, H)),
                         ('self_attn.v_proj', (d['nKV'] * hd, H)), ('self_attn.o_proj', (H, d['nH'] * hd)),
                         ('mlp.gate_proj', (F, H)), ('mlp.up_proj', (F, H)), ('mlp.down_proj', (H, F))):
            W[p + n + '.weight'] = r.normal(size=shape) / np.sqrt(shape[1])
        W[p + 'input_layernorm.weight'] = 1 + 0.1 * r.normal(size=H)
        W[p + 'post_attention_layernorm.weight'] = 1 + 0.1 * r.normal(size=H)
    return {k: v.astype(F32) for k, v in W.items()}


def float_logits(cfg, W, tokens):
    """Plain float64 Llama forward over the quantised weights (teacher-forced), logits per position."""
    d = dims(cfg)
    H, nH, nKV, hd = d['H'], d['nH'], d['nKV'], d['hd']
    q = lambda n: fake_quant(W4, W[n]).astype(np.float64)
    norm = lambda x, w: x / np.sqrt(np.mean(x * x) + d['eps']) * W[w]
    rt = rope_table(hd, d['theta'], len(tokens)).astype(np.float64)
    perm = np.r_[np.arange(hd // 2, hd), np.arange(hd // 2)]
    rope = lambda v, pos: v * rt[pos, :hd] + v[..., perm] * rt[pos, hd:]
    emb = fake_quant(W8, W['model.embed_tokens.weight']).astype(np.float64)
    Ks, Vs, out = [[] for _ in range(d['L'])], [[] for _ in range(d['L'])], []
    for pos, t in enumerate(tokens):
        x = emb[t].copy()
        for l in range(d['L']):
            p = f'model.layers.{l}.'
            xn = norm(x, p + 'input_layernorm.weight')
            Q = rope((q(p + 'self_attn.q_proj.weight') @ xn).reshape(nH, hd), pos)
            Ks[l].append(rope((q(p + 'self_attn.k_proj.weight') @ xn).reshape(nKV, hd), pos))
            Vs[l].append((q(p + 'self_attn.v_proj.weight') @ xn).reshape(nKV, hd))
            K, V = np.stack(Ks[l]), np.stack(Vs[l])                  # [pos+1, nKV, hd]
            att = np.empty((nH, hd))
            for h in range(nH):
                kh = h // (nH // nKV)
                s = K[:, kh] @ Q[h] / np.sqrt(hd)
                pr = np.exp(s - s.max())
                att[h] = (pr / pr.sum()) @ V[:, kh]
            x = x + q(p + 'self_attn.o_proj.weight') @ att.reshape(-1)
            xn = norm(x, p + 'post_attention_layernorm.weight')
            g, u = q(p + 'mlp.gate_proj.weight') @ xn, q(p + 'mlp.up_proj.weight') @ xn
            x = x + q(p + 'mlp.down_proj.weight') @ (g / (1 + np.exp(-g)) * u)
        out.append(q('lm_head.weight') @ norm(x, 'model.norm.weight'))
    return np.array(out)


def test_tiny_llama_logits_and_greedy():
    W = random_weights(CFG)
    tokens = [17, 404, 999, 3, 512, 77, 1002, 250]

    mpu = []
    img = compile_llama(CFG, W, CTX, lm_argmax=False)
    m = Machine(img)
    for pos, t in enumerate(tokens):
        m.run(t, pos)
        mpu.append(m.sp[img.meta['logits']:img.meta['logits'] + CFG['vocab_size']].copy())
    mpu, ref = np.array(mpu, np.float64), float_logits(CFG, W, tokens)

    cos = (mpu * ref).sum(1) / np.linalg.norm(mpu, axis=1) / np.linalg.norm(ref, axis=1)
    rel = np.abs(mpu - ref).max(1) / np.abs(ref).max(1)
    print('cosine per position', np.round(cos, 6), 'max rel err', np.round(rel, 4))
    assert cos.min() > 0.999 and rel.max() < 0.05

    top2 = np.sort(ref, axis=1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 0.05 * ref.std(axis=1)
    assert (mpu.argmax(1) == ref.argmax(1))[clear].all()

    # On-device greedy loop (ARGMAX + token feedback) must equal argmax of the same machine's logits.
    gm = Machine(compile_llama(CFG, W, CTX))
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
