"""MPU feasibility test, part 1: can ONE fixed-compute chip with reloadable stacked DRAM
run today's real model architectures, and how fast for a single user?

Reads real Hugging Face config.json files from ./configs. Pure stdlib.
Run: python mpu_fit.py
"""
import json, random, sys
from pathlib import Path

# Chip under test. Per-die numbers come from published 3D-DRAM work (ATLAS arXiv 2604.08044,
# Helios arXiv 2603.04797, d-Matrix Raptor @ Hot Chips 2026). Everything else is an assumption.
CHIPS = {
    "conservative": dict(dies=8, dram_tbs=16.0, dram_gb=80.0, sram_tbs=100.0, mac_tflops=1000,
                         dyn_tflops=100, sync_us=0.25, layer_us=0.10),
    "aggressive":   dict(dies=8, dram_tbs=32.0, dram_gb=80.0, sram_tbs=150.0, mac_tflops=2000,
                         dyn_tflops=200, sync_us=0.10, layer_us=0.05),
}
W_BYTES = 4.25 / 8   # 4-bit weights + block scales
KV_BYTES = 1.0       # 8-bit KV cache (lives in stacked DRAM)
STATE_BYTES = 2.0    # bf16 recurrent state for linear-attention/SSM layers (lives in SRAM)
SPEC_K, SPEC_ALPHA = 3, 0.8   # draft 3 tokens, 80% per-token acceptance (EAGLE/MTP-class)


# ---------- architecture parsing: config.json -> per-layer description ----------
def std_attn(c, h, gated_q=False):
    nh = c["num_attention_heads"]; nkv = c.get("num_key_value_heads", nh)
    hd = c.get("head_dim") or h // nh
    p = 2 * h * nh * hd + 2 * h * nkv * hd + (h * nh * hd if gated_q else 0)
    return dict(attn="full", attn_p=p, kv=2 * nkv * hd, dyn_ctx=4 * nh * hd, state=0, dyn_fix=0)

def mla(c, h):
    nh, qr, r = c["num_attention_heads"], c.get("q_lora_rank"), c["kv_lora_rank"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    q = h * qr + qr * nh * (nope + rope) if qr else h * nh * (nope + rope)
    p = q + h * (r + rope) + r * nh * (nope + v) + nh * v * h
    # absorbed decode: attention runs in the shared latent space, so KV per token is tiny
    return dict(attn="mla", attn_p=p, kv=r + rope, dyn_ctx=2 * nh * (2 * r + rope), state=0, dyn_fix=0)

def delta_rule(h, nk, nv, dk, dv, extra_p=0):
    p = h * (2 * nk * dk + 2 * nv * dv) + 2 * h * nv + nv * dv * h + extra_p
    return dict(attn="linear", attn_p=p, kv=0, dyn_ctx=0, state=nv * dk * dv, dyn_fix=6 * nv * dk * dv)

def mamba2(c, h):
    di = c["mamba_expand"] * h; ds = c["mamba_d_state"]; ng = c["mamba_n_groups"]
    p = h * (2 * di + 2 * ng * ds + c["mamba_n_heads"]) + di * h
    return dict(attn="ssm", attn_p=p, kv=0, dyn_ctx=0, state=di * ds, dyn_fix=6 * di * ds)

def dense(inter, mats=3): return ("dense", 0, 0, inter, 0, mats)              # mats=3 gated MLP, 2 plain MLP
def moe(n, k, inter, shared=0, mats=3): return ("moe", n, k, inter, shared, mats)

def parse(c):
    c = c.get("text_config", c)
    t, h, L = c["model_type"], c["hidden_size"], c["num_hidden_layers"]
    out = []
    for i in range(L):
        if t in ("llama", "qwen3"):
            a, f = std_attn(c, h), dense(c["intermediate_size"])
        elif t == "qwen3_moe":
            a, f = std_attn(c, h), moe(c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"])
        elif t == "gpt_oss":
            a = std_attn(c, h)
            if c["layer_types"][i] == "sliding_attention": a["window"] = c["sliding_window"]
            f = moe(c["num_local_experts"], c["experts_per_token"], c["intermediate_size"])
        elif t in ("deepseek_v3", "kimi_k2"):
            a = mla(c, h)
            f = (dense(c["intermediate_size"]) if i < c["first_k_dense_replace"] else
                 moe(c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"],
                     c["n_shared_experts"] * c["moe_intermediate_size"]))
        elif t == "glm4_moe":
            a = std_attn(c, h)
            f = (dense(c["intermediate_size"]) if i < c["first_k_dense_replace"] else
                 moe(c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"],
                     c["n_shared_experts"] * c["moe_intermediate_size"]))
        elif t == "gemma3_text":
            a = std_attn(c, h)
            if (i + 1) % c["sliding_window_pattern"]: a["window"] = c["sliding_window"]
            f = dense(c["intermediate_size"])
        elif t == "qwen3_next":
            a = (std_attn(c, h, gated_q=True) if (i + 1) % c["full_attention_interval"] == 0 else
                 delta_rule(h, c["linear_num_key_heads"], c["linear_num_value_heads"],
                            c["linear_key_head_dim"], c["linear_value_head_dim"]))
            f = moe(c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"],
                    c["shared_expert_intermediate_size"])
        elif t == "kimi_linear":
            la = c["linear_attn_config"]; nh, hd = la["num_heads"], la["head_dim"]
            # KDA: delta rule + per-channel gates (q,k,v,o + output gate); layer ids are 1-based
            a = mla(c, h) if (i + 1) in la["full_attn_layers"] else delta_rule(h, nh, nh, hd, hd, h * nh * hd)
            f = (dense(c["intermediate_size"]) if i < c["first_k_dense_replace"] else
                 moe(c["num_experts"], c["num_experts_per_token"], c["moe_intermediate_size"],
                     c["num_shared_experts"] * c["moe_intermediate_size"]))
        elif t == "ergo":
            a = std_attn(c, h)
            if (i + 1) % c["global_attention_every_n_layers"]: a["window"] = c["local_attention_window"]
            a["hi_bytes"] = 1.0  # ships attention/shared/dense FFN in BF16; MPU stores them 8-bit
            f = (dense(c["first_dense_intermediate_size"], mats=2) if i < c["num_dense_blocks"] else
                 moe(c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"],
                     c["shared_intermediate_size"], mats=2))
        elif t == "granitemoehybrid":
            a = mamba2(c, h) if c["layer_types"][i] == "mamba" else std_attn(c, h)
            f = moe(c["num_local_experts"], c["num_experts_per_tok"], c["intermediate_size"],
                    c["shared_intermediate_size"])
        else:
            raise ValueError(f"unsupported model_type {t}")
        a["ffn"] = f
        out.append(a)
    head = c["vocab_size"] * h
    return out, h, head, (0 if c.get("tie_word_embeddings") else head)

def ffn_params(f, h):
    kind, n, k, inter, shared, mats = f
    if kind == "dense": return mats * h * inter, mats * h * inter
    per = mats * h * inter
    return n * per + mats * h * shared + h * n, k * per + mats * h * shared + h * n

def model_gb(layers, h, head, embed):
    """Stored size: routed experts at W_BYTES, attention/shared/dense at the layer's hi_bytes."""
    b = (head + embed) * W_BYTES
    for l in layers:
        kind, n, k, inter, shared, mats = l["ffn"]
        experts = n * mats * h * inter if kind == "moe" else 0
        hi = l["attn_p"] + (mats * h * shared + h * n if kind == "moe" else mats * h * inter)
        b += experts * W_BYTES + hi * l.get("hi_bytes", W_BYTES)
    return b / 1e9

def totals(layers, h, head, embed):
    tot = act = head + embed
    act -= embed  # embedding is a single-row lookup per token
    for l in layers:
        ft, fa = ffn_params(l["ffn"], h)
        tot += l["attn_p"] + ft; act += l["attn_p"] + fa
    return tot, act


# ---------- performance model: one user, decode, model split across all dies ----------
def moe_max_die_experts(n, k, tokens, dies, rng, samples=300):
    """Experts placed round-robin on dies; each token picks k random experts.
    Returns mean over samples of the busiest die's distinct-expert count (die time = slowest die)."""
    tot = 0
    for _ in range(samples):
        used = set()
        for _ in range(tokens): used.update(rng.sample(range(n), k))
        per = [0] * dies
        for e in used: per[e % dies] += 1
        tot += max(per)
    return tot / samples

def moe_union(n, k, tokens, rng, samples=300):
    """Expected distinct experts touched by `tokens` tokens (spec decoding verifies several at once)."""
    return sum(len(set().union(*(rng.sample(range(n), k) for _ in range(tokens))))
               for _ in range(samples)) / samples

def pass_time_us(layers, h, head, chip, ctx, tokens, rng, striped=True, unified=True, topk_attn=None, users=1):
    """striped: compiler stripes every expert across all dies (else one expert per die).
    unified: attention core runs on the idle 8-bit MAC arrays (else a separate dyn engine).
    topk_attn: sparse attention reads only this many past tokens per layer (DSA-style).
    users: concurrent users batched in one pass (weights read once, KV/state per user)."""
    d = chip["dies"]; bw = chip["dram_tbs"] * 1e12; mac = chip["mac_tflops"] * 1e12
    dyn = (mac / 2 if unified else chip["dyn_tflops"] * 1e12); sram = chip["sram_tbs"] * 1e12
    t = dict(weights=0.0, kv=0.0, compute=0.0, state=0.0, sync=0.0)
    tu = tokens * users
    # recurrent state lives in SRAM only if every user's state fits; otherwise it spills to stacked DRAM
    if users * sum(l["state"] for l in layers) * STATE_BYTES > chip.get("sram_gb", float("inf")) * 1e9 * d:
        sram = bw
    cache = {}
    for l in layers:
        kind, n, k, inter, shared, mats = l["ffn"]
        if kind == "moe":
            key = (n, k)
            if key not in cache:
                cache[key] = (moe_union(n, k, tu, rng) / d if striped
                              else moe_max_die_experts(n, k, tu, d, rng))
            exp_w, hi_w = cache[key] * mats * h * inter, (mats * h * shared + h * n) / d
            ffn_flops = 2 * tu * (k * mats * h * inter + mats * h * shared) / d
        else:
            exp_w, hi_w = 0, mats * h * inter / d
            ffn_flops = 2 * tu * mats * h * inter / d
        w_bytes = exp_w * W_BYTES + (l["attn_p"] / d + hi_w) * l.get("hi_bytes", W_BYTES)
        ctx_eff = min(ctx, l.get("window", ctx), topk_attn or ctx)
        kv_bytes = users * l["kv"] * ctx_eff * KV_BYTES / d   # KV read once per pass, shared by all draft tokens
        macs = (2 * tu * l["attn_p"] / d + ffn_flops) / mac
        t["weights"] += max(w_bytes / bw, macs)
        t["kv"] += kv_bytes / bw
        t["compute"] += tu * (l["dyn_ctx"] * ctx_eff + l["dyn_fix"]) / d / dyn
        t["state"] += users * 2 * l["state"] * STATE_BYTES / d / sram
        t["sync"] += (2 * chip["sync_us"] + chip["layer_us"]) * 1e-6
    t["weights"] += max(head * W_BYTES / d / bw, 2 * tu * head / d / mac)
    return {k: v * 1e6 for k, v in t.items()}

def tokens_per_s(layers, h, head, chip, ctx, spec, rng, **opts):
    """Per-user tokens/s (multiply by opts['users'] for aggregate)."""
    if not spec:
        t = pass_time_us(layers, h, head, chip, ctx, 1, rng, **opts)
        return 1e6 / sum(t.values()), t
    t = pass_time_us(layers, h, head, chip, ctx, SPEC_K + 1, rng, **opts)
    draft = SPEC_K * sum(t.values()) / len(layers)           # MTP-style draft ~ one layer per drafted token
    accepted = (1 - SPEC_ALPHA ** (SPEC_K + 1)) / (1 - SPEC_ALPHA)
    t["draft"] = draft
    return accepted * 1e6 / sum(t.values()), t


# ---------- self-check: parameter counts must match published model sizes ----------
PUBLISHED = {  # (total B, active B) from model cards; tolerance 10%
    "unsloth_Llama-3.1-8B-Instruct": (8.0, 7.5), "Qwen_Qwen3-30B-A3B": (30.5, 3.3),
    "openai_gpt-oss-120b": (117, 5.1), "deepseek-ai_DeepSeek-V3": (671, 37),
    "Qwen_Qwen3-Next-80B-A3B-Instruct": (80, 3.0), "moonshotai_Kimi-Linear-48B-A3B-Instruct": (48, 3.0),
    "zai-org_GLM-4.5-Air": (106, 12), "moonshotai_Kimi-K2-Instruct": (1000, 32),
    "ibm-granite_granite-4.0-h-small": (32, 9), "unsloth_Llama-3.2-1B-Instruct": (1.24, 1.24),
    "Qwen_Qwen3-32B": (32.8, 32.8), "unsloth_Llama-3.3-70B-Instruct": (70.6, 70.6),
    "Qwen_Qwen3-235B-A22B": (235, 22), "NousResearch_Hermes-3-Llama-3.1-405B": (405, 405),
    "Amazon-FMR_Ergo": (1100, 55),
}

def main():
    rng = random.Random(0)
    models = {}
    for f in sorted(Path(__file__).with_name("configs").glob("*.json")):
        layers, h, head, embed = parse(json.loads(f.read_text()))
        tot, act = totals(layers, h, head, embed)
        models[f.stem] = (layers, h, head, tot, act, model_gb(layers, h, head, embed))
        if f.stem in PUBLISHED:
            pt, pa = PUBLISHED[f.stem]
            assert abs(tot / 1e9 - pt) / pt < 0.10, (f.stem, "total", tot / 1e9, pt)
            # "A3B"-style labels are rounded and often exclude the output head, so allow 20%
            assert abs(act / 1e9 - pa) / pa < 0.20, (f.stem, "active", act / 1e9, pa)
    print(f"self-check passed: parameter counts match published sizes for {len(PUBLISHED)} models\n")

    # Ablation ladder at 32K context, conservative hardware: what each fix is worth.
    chip = CHIPS["conservative"]
    ladder = [("baseline", False, dict(striped=False, unified=False)),
              ("+stripe", False, dict(striped=True, unified=False)),
              ("+unified", False, dict(striped=True, unified=True)),
              ("+spec", True, dict(striped=True, unified=True)),
              ("+top2048", True, dict(striped=True, unified=True, topk_attn=2048))]
    print("=== fix ladder: single-user tok/s at 32K context, conservative chip (128 TB/s, 640 GB)")
    print(f"{'model':42s}" + "".join(f"{s:>10s}" for s, _, _ in ladder))
    for name, (layers, h, head, tot, act, gb) in models.items():
        print(f"{name[:41]:42s}" + "".join(
            f"{tokens_per_s(layers, h, head, chip, 32768, spec, rng, **o)[0]:10.0f}" for _, spec, o in ladder))
    print()

    for cname, chip in CHIPS.items():
        cap = chip["dies"] * chip["dram_gb"]
        print(f"=== all fixes, chip: {cname}  ({chip['dies']*chip['dram_tbs']:.0f} TB/s weight BW, {cap:.0f} GB)")
        print(f"{'model':42s}{'total B':>8s}{'act B':>7s}{'GB':>6s}{'fits':>5s}"
              f"{'4K':>8s}{'32K':>8s}{'128K':>8s}{'128K dense-attn':>16s}  limiter@128K")
        for name, (layers, h, head, tot, act, gb) in models.items():
            r = [tokens_per_s(layers, h, head, chip, ctx, True, rng, topk_attn=2048)
                 for ctx in (4096, 32768, 131072)]
            dense_attn = tokens_per_s(layers, h, head, chip, 131072, True, rng)[0]
            lim = max(r[-1][1], key=r[-1][1].get)
            share = r[-1][1][lim] / sum(r[-1][1].values())
            print(f"{name[:41]:42s}{tot/1e9:8.1f}{act/1e9:7.1f}{gb:6.0f}{'yes' if gb < cap*0.9 else 'NO':>5s}"
                  + "".join(f"{x[0]:8.0f}" for x in r) + f"{dense_attn:16.0f}  {lim} {share:.0%}")
        print()

if __name__ == "__main__":
    sys.exit(main())
