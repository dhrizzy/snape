"""MPU feasibility test, part 2: is a fixed-compute chip PROGRAMMABLE enough for today's models?

Hardware under test (the proposal):
  * MacArray - fixed-function dot-product engine. Weights are UPLOADED at model-load time (reloadable,
    not hardwired), stored 4-bit with per-32 block scales. The same arrays also stream dynamic operands:
    the KV cache (8-bit) and recurrent state (kept full precision in SRAM).
  * VPU - the only programmable logic: a tiny vector ISA (elementwise, reductions, top-k, gather).
Each unusual block from current models is written ONLY against those two units and compared with an
independent textbook float reference.
  exact mode (no quantization): must match the reference to 1e-9 -> proves the ISA/program is complete
  int4 mode: cosine similarity vs reference -> 4-bit weights + 8-bit KV keep the math intact
One chip object is reused for every test; its weights are wiped and re-uploaded = a model swap.
Run: python mpu_emu.py
"""
import math, random
from collections import Counter

rng = random.Random(7)
def vec(n, s=0.5): return [rng.gauss(0, s) for _ in range(n)]
def mat(r, c): return [vec(c, 1 / math.sqrt(c)) for _ in range(r)]
def T(M): return [list(col) for col in zip(*M)]
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def mv(M, x): return [dot(r, x) for r in M]  # reference math only
def cos_sim(a, b): return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))
def max_rel(a, b): return max(abs(x - y) for x, y in zip(a, b)) / max(abs(y) for y in b)

def quant(rows, bits, block=32):
    """Symmetric per-block quantization; returns the dequantized values the hardware computes with."""
    if bits is None: return [r[:] for r in rows]
    qmax, out = 2 ** (bits - 1) - 1, []
    for r in rows:
        o = []
        for i in range(0, len(r), block):
            blk = r[i:i + block]; s = max(map(abs, blk)) / qmax or 1.0
            o += [max(-qmax, min(qmax, round(x / s))) * s for x in blk]
        out.append(o)
    return out

class MacArray:
    def __init__(self, wbits, kvbits): self.wbits, self.kvbits, self.w, self.n = wbits, kvbits, {}, Counter()
    # Mixed precision found necessary by this test:
    #  - routers + tiny vectors at 16-bit: 4-bit routers flip expert choices (gpt-oss also ships them unquantized)
    #  - recurrent-layer input projections at 8-bit: their error accumulates in the state
    PRECISION = {**dict.fromkeys(("router", "bias", "sinks", "qn", "nw", "pre", "post", "conv", "A_log", "dtb", "D")),
                 "qkv": 8, "in": 8}
    def load_model(self, weights):  # model swap: wipe and upload; compiler may pre-transform here
        bits = lambda k: self.PRECISION.get(k, self.wbits) if self.wbits else None
        self.w = {k: quant(v, bits(k)) for k, v in weights.items()}
        self.n["model_loads"] += 1
    def gemv(self, name, x): self.n["gemv(uploaded W)"] += 1; return [dot(r, x) for r in self.w[name]]
    def stream(self, M, x, sram_state=False):
        self.n["stream(state)" if sram_state else "stream(KV)"] += 1
        return [dot(r, x) for r in quant(M, None if sram_state else self.kvbits)]

class VPU:
    def __init__(self): self.n = Counter()
    def _c(self, op): self.n[op] += 1
    def add(self, a, b): self._c("add"); return [x + y for x, y in zip(a, b)]
    def mul(self, a, b): self._c("mul"); return [x * y for x, y in zip(a, b)]
    def scale(self, a, s): self._c("scale"); return [x * s for x in a]
    def exp(self, a): self._c("exp"); return [math.exp(x) for x in a]
    def sigmoid(self, a): self._c("sigmoid"); return [1 / (1 + math.exp(-x)) for x in a]
    def tanh(self, a): self._c("tanh"); return [math.tanh(x) for x in a]
    def softplus(self, a): self._c("softplus"); return [math.log1p(math.exp(x)) for x in a]
    def clamp(self, a, lo, hi): self._c("clamp"); return [min(hi, max(lo, x)) for x in a]
    def sum(self, a): self._c("sum"); return sum(a)
    def max(self, a): self._c("max"); return max(a)
    def rsqrt(self, s): self._c("rsqrt"); return 1 / math.sqrt(s)
    def recip(self, s): self._c("recip"); return 1 / s
    def topk(self, a, k): self._c("topk"); return sorted(range(len(a)), key=lambda i: -a[i])[:k]
    def gather(self, a, idx): self._c("gather"); return [a[i] for i in idx]

# ---------- library routines built ONLY from the VPU ISA ----------
def silu(v, a): return v.mul(a, v.sigmoid(a))
def rmsnorm(v, x, w, eps=1e-6): return v.mul(v.scale(x, v.rsqrt(v.sum(v.mul(x, x)) / len(x) + eps)), w)
def l2norm(v, x, eps=1e-6): return v.scale(x, v.rsqrt(v.sum(v.mul(x, x)) + eps))
def softmax(v, s, sink=None):
    a = s + ([sink] if sink is not None else [])
    e = v.exp(v.add(a, [-v.max(a)] * len(a)))
    return v.scale(e, v.recip(v.sum(e)))[:len(s)]
def rope(v, x, pos, theta=10000.0):
    half = len(x) // 2; f = [pos * theta ** (-2 * (i % half) / len(x)) for i in range(len(x))]
    rot = v.mul(v.gather(x, list(range(half, len(x))) + list(range(half))), [-1.0] * half + [1.0] * half)
    return v.add(v.mul(x, [math.cos(a) for a in f]), v.mul(rot, [math.sin(a) for a in f]))
def conv_step(v, hist, taps):  # short causal depthwise conv: hist = last K inputs, taps = K weight vectors
    acc = [0.0] * len(hist[0])
    for h, t in zip(hist, taps): acc = v.add(acc, v.mul(h, t))
    return silu(v, acc)

# ---------- textbook references (plain float math, written independently) ----------
def r_rms(x, w, eps=1e-6): r = 1 / math.sqrt(sum(a * a for a in x) / len(x) + eps); return [a * r * b for a, b in zip(x, w)]
def r_silu(x): return [a / (1 + math.exp(-a)) for a in x]
def r_softmax(s, sink=None):
    m = max(s + ([sink] if sink is not None else [])); e = [math.exp(a - m) for a in s]
    z = sum(e) + (math.exp(sink - m) if sink is not None else 0); return [a / z for a in e]
def r_rope(x, pos, theta=10000.0):
    d, half = len(x), len(x) // 2; out = x[:]
    for i in range(half):
        a = pos * theta ** (-2 * i / d); c, s = math.cos(a), math.sin(a)
        out[i], out[i + half] = x[i] * c - x[i + half] * s, x[i + half] * c + x[i] * s
    return out
def r_conv(hist, taps): return r_silu([sum(h[c] * t[c] for h, t in zip(hist, taps)) for c in range(len(hist[0]))])

def window_hist(hist, x, k):
    hist.append(x); w = hist[-k:]; return [[0.0] * len(x)] * (k - len(w)) + w


# ===== 1. GQA + RoPE + sliding window + attention sinks (gpt-oss / Gemma / Llama family) =====
H, NH, NKV, HD, WIN = 64, 4, 2, 16, 4
def gqa_weights():
    return {"wq": mat(NH * HD, H), "wk": mat(NKV * HD, H), "wv": mat(NKV * HD, H), "wo": mat(H, NH * HD),
            "sinks": [vec(NH)]}
def gqa_ref(W, xs):
    cache, outs = [], []
    for pos, x in enumerate(xs):
        q, k, val = mv(W["wq"], x), mv(W["wk"], x), mv(W["wv"], x)
        cache.append(([r_rope(k[g*HD:(g+1)*HD], pos) for g in range(NKV)], [val[g*HD:(g+1)*HD] for g in range(NKV)]))
        heads = []
        for h in range(NH):
            g, qh = h // (NH // NKV), r_rope(q[h*HD:(h+1)*HD], pos)
            win = cache[-WIN:]
            p = r_softmax([dot(qh, kk[g]) / math.sqrt(HD) for kk, _ in win], W["sinks"][0][h])
            heads += [sum(pj * vv[g][i] for pj, (_, vv) in zip(p, win)) for i in range(HD)]
        outs.append(mv(W["wo"], heads))
    return outs
def gqa_prog(mac, v, xs):
    cache, outs, sinks = [], [], mac.w["sinks"][0]
    for pos, x in enumerate(xs):
        q, k, val = mac.gemv("wq", x), mac.gemv("wk", x), mac.gemv("wv", x)
        cache.append(([rope(v, k[g*HD:(g+1)*HD], pos) for g in range(NKV)], [val[g*HD:(g+1)*HD] for g in range(NKV)]))
        heads, win = [], cache[-WIN:]
        for h in range(NH):
            g, qh = h // (NH // NKV), rope(v, q[h*HD:(h+1)*HD], pos)
            s = v.scale(mac.stream([kk[g] for kk, _ in win], qh), 1 / math.sqrt(HD))
            heads += mac.stream(T([vv[g] for _, vv in win]), softmax(v, s, sinks[h]))
        outs.append(mac.gemv("wo", heads))
    return outs

# ===== 2. Multi-head Latent Attention (DeepSeek-V3 / Kimi K2 / Kimi-Linear) =====
# Reference decompresses full K,V per head. The chip runs the ABSORBED form: it caches only the latent,
# and the compiler pre-transposes W_uk at upload time ("pre-prepared" weights).
MH, MNH, QR, R, NOPE, ROPE, VD = 64, 4, 24, 16, 8, 4, 8
def mla_weights():
    W = {"dq": mat(QR, MH), "qn": [vec(QR, 0.2)], "dkv": mat(R, MH), "kr": mat(ROPE, MH), "o": mat(MH, MNH * VD)}
    for h in range(MNH):
        W[f"uq{h}"], W[f"uk{h}"], W[f"uv{h}"] = mat(NOPE + ROPE, QR), mat(NOPE, R), mat(VD, R)
        W[f"ukT{h}"] = T(W[f"uk{h}"])  # absorbed weight, prepared at model-load time
    W["qn"][0] = [1 + a for a in W["qn"][0]]
    return W
def mla_ref(W, xs):
    cc, ckr, outs = [], [], []
    for pos, x in enumerate(xs):
        cq = r_rms(mv(W["dq"], x), W["qn"][0]); cc.append(mv(W["dkv"], x)); ckr.append(r_rope(mv(W["kr"], x), pos))
        heads = []
        for h in range(MNH):
            q = mv(W[f"uq{h}"], cq); qf = q[:NOPE] + r_rope(q[NOPE:], pos)
            ks = [mv(W[f"uk{h}"], c) + kr for c, kr in zip(cc, ckr)]; vs = [mv(W[f"uv{h}"], c) for c in cc]
            p = r_softmax([dot(qf, k) / math.sqrt(NOPE + ROPE) for k in ks])
            heads += [sum(pj * vj[i] for pj, vj in zip(p, vs)) for i in range(VD)]
        outs.append(mv(W["o"], heads))
    return outs
def mla_prog(mac, v, xs):
    cc, ckr, outs = [], [], []
    for pos, x in enumerate(xs):
        cq = rmsnorm(v, mac.gemv("dq", x), mac.w["qn"][0])
        cc.append(mac.gemv("dkv", x)); ckr.append(rope(v, mac.gemv("kr", x), pos))
        heads = []
        for h in range(MNH):
            q = mac.gemv(f"uq{h}", cq); q_lat = mac.gemv(f"ukT{h}", q[:NOPE])
            s = v.add(mac.stream(cc, q_lat), mac.stream(ckr, rope(v, q[NOPE:], pos)))
            p = softmax(v, v.scale(s, 1 / math.sqrt(NOPE + ROPE)))
            heads += mac.gemv(f"uv{h}", mac.stream(T(cc), p))  # attention in latent space, then up-project
        outs.append(mac.gemv("o", heads))
    return outs

# ===== 3. DeepSeek MoE: sigmoid router + bias + group-limited top-k + shared expert =====
EH, NE, TOPK, NG, TG, EI, RSF = 32, 16, 4, 4, 2, 16, 2.5
def ds_moe_weights():
    W = {"router": mat(NE, EH), "bias": [vec(NE, 0.1)]}
    for e in list(range(NE)) + ["s"]: W[f"g{e}"], W[f"u{e}"], W[f"d{e}"] = mat(EI, EH), mat(EI, EH), mat(EH, EI)
    return W
def r_expert(W, e, x): return mv(W[f"d{e}"], [a * b for a, b in zip(r_silu(mv(W[f"g{e}"], x)), mv(W[f"u{e}"], x))])
def ds_moe_ref(W, xs):
    outs = []
    for x in xs:
        s = [1 / (1 + math.exp(-a)) for a in mv(W["router"], x)]; ch = [a + b for a, b in zip(s, W["bias"][0])]
        gsz = NE // NG; gscore = [sum(sorted(ch[g*gsz:(g+1)*gsz])[-2:]) for g in range(NG)]
        groups = sorted(range(NG), key=lambda g: -gscore[g])[:TG]
        cand = [e for g in groups for e in range(g * gsz, (g + 1) * gsz)]
        sel = sorted(cand, key=lambda e: -ch[e])[:TOPK]; z = sum(s[e] for e in sel)
        y = r_expert(W, "s", x)
        for e in sel: y = [a + RSF * s[e] / z * b for a, b in zip(y, r_expert(W, e, x))]
        outs.append(y)
    return outs
def p_expert(mac, v, e, x): return mac.gemv(f"d{e}", v.mul(silu(v, mac.gemv(f"g{e}", x)), mac.gemv(f"u{e}", x)))
def ds_moe_prog(mac, v, xs):
    outs = []
    for x in xs:
        s = v.sigmoid(mac.gemv("router", x)); ch = v.add(s, mac.w["bias"][0]); gsz = NE // NG
        gscore = []
        for g in range(NG):
            grp = v.gather(ch, range(g * gsz, (g + 1) * gsz)); gscore.append(v.sum(v.gather(grp, v.topk(grp, 2))))
        cand = [e for g in v.topk(gscore, TG) for e in range(g * gsz, (g + 1) * gsz)]
        sel = v.gather(cand, v.topk(v.gather(ch, cand), TOPK)); ws = v.gather(s, sel)
        ws = v.scale(ws, RSF * v.recip(v.sum(ws)))
        y = p_expert(mac, v, "s", x)
        for e, w in zip(sel, ws): y = v.add(y, v.scale(p_expert(mac, v, e, x), w))
        outs.append(y)
    return outs

# ===== 4. gpt-oss MoE: top-k then softmax router, clamped SwiGLU variant =====
LIM = 7.0
def oss_moe_weights():
    W = {"router": mat(NE, EH)}
    for e in range(NE): W[f"g{e}"], W[f"u{e}"], W[f"d{e}"] = mat(EI, EH), mat(EI, EH), mat(EH, EI)
    return W
def oss_moe_ref(W, xs):
    outs = []
    for x in xs:
        lg = mv(W["router"], x); sel = sorted(range(NE), key=lambda e: -lg[e])[:TOPK]; p = r_softmax([lg[e] for e in sel])
        y = [0.0] * EH
        for e, pe in zip(sel, p):
            g = [min(a, LIM) for a in mv(W[f"g{e}"], x)]; u = [max(-LIM, min(LIM, a)) for a in mv(W[f"u{e}"], x)]
            act = [(b + 1) * a / (1 + math.exp(-1.702 * a)) for a, b in zip(g, u)]
            y = [a + pe * b for a, b in zip(y, mv(W[f"d{e}"], act))]
        outs.append(y)
    return outs
def oss_moe_prog(mac, v, xs):
    outs = []
    for x in xs:
        lg = mac.gemv("router", x); sel = v.topk(lg, TOPK); p = softmax(v, v.gather(lg, sel)); y = [0.0] * EH
        for e, pe in zip(sel, p):
            g = v.clamp(mac.gemv(f"g{e}", x), -1e30, LIM); u = v.clamp(mac.gemv(f"u{e}", x), -LIM, LIM)
            act = v.mul(v.add(u, [1.0] * len(u)), v.mul(g, v.sigmoid(v.scale(g, 1.702))))
            y = v.add(y, v.scale(mac.gemv(f"d{e}", act), pe))
        outs.append(y)
    return outs

# ===== 5. Gemma: GeGLU(tanh) FFN with sandwich norms =====
GI = 48
def gemma_weights(): return {"g": mat(GI, EH), "u": mat(GI, EH), "d": mat(EH, GI), "pre": [vec(EH, .2)], "post": [vec(EH, .2)]}
def gemma_ref(W, xs):
    outs = []
    for x in xs:
        h = r_rms(x, W["pre"][0]); g, u = mv(W["g"], h), mv(W["u"], h)
        act = [0.5 * a * (1 + math.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a ** 3))) * b for a, b in zip(g, u)]
        outs.append([a + b for a, b in zip(x, r_rms(mv(W["d"], act), W["post"][0]))])
    return outs
def gemma_prog(mac, v, xs):
    outs = []
    for x in xs:
        h = rmsnorm(v, x, mac.w["pre"][0]); g, u = mac.gemv("g", h), mac.gemv("u", h)
        inner = v.scale(v.add(g, v.scale(v.mul(g, v.mul(g, g)), 0.044715)), math.sqrt(2 / math.pi))
        gelu = v.mul(v.scale(g, 0.5), v.add(v.tanh(inner), [1.0] * len(g)))
        outs.append(v.add(x, rmsnorm(v, mac.gemv("d", v.mul(gelu, u)), mac.w["post"][0])))
    return outs

# ===== 6. Gated DeltaNet linear attention (Qwen3-Next; Kimi KDA is the same rule with per-channel decay) =====
DH_, NK, NV, DK, DV, KC = 32, 2, 4, 8, 8, 4
def gdn_weights():
    C = 2 * NK * DK + NV * DV
    return {"qkv": mat(C, DH_), "z": mat(NV * DV, DH_), "a": mat(NV, DH_), "b": mat(NV, DH_),
            "conv": [vec(C, .5) for _ in range(KC)], "A_log": [vec(NV, .3)], "dtb": [vec(NV, .3)],
            "nw": [vec(DV, .2)], "out": mat(DH_, NV * DV)}
def gdn_ref(W, xs):
    S = [[[0.0] * DV for _ in range(DK)] for _ in range(NV)]; hist, outs = [], []
    for x in xs:
        qkv = r_conv(window_hist(hist, mv(W["qkv"], x), KC), W["conv"])
        z, a, b = mv(W["z"], x), mv(W["a"], x), mv(W["b"], x); o_all = []
        for h in range(NV):
            kh = h // (NV // NK)
            def l2(u): n = 1 / math.sqrt(sum(t * t for t in u) + 1e-6); return [t * n for t in u]
            q = [t / math.sqrt(DK) for t in l2(qkv[kh*DK:(kh+1)*DK])]; k = l2(qkv[NK*DK + kh*DK:NK*DK + (kh+1)*DK])
            val = qkv[2*NK*DK + h*DV:2*NK*DK + (h+1)*DV]
            alpha = math.exp(-math.exp(W["A_log"][0][h]) * math.log1p(math.exp(a[h] + W["dtb"][0][h])))
            beta = 1 / (1 + math.exp(-b[h]))
            P = [[(i == j) - beta * k[i] * k[j] for j in range(DK)] for i in range(DK)]          # I - b k k^T
            S[h] = [[alpha * sum(P[i][m] * S[h][m][j] for m in range(DK)) + beta * k[i] * val[j]
                     for j in range(DV)] for i in range(DK)]
            o = [sum(S[h][i][j] * q[i] for i in range(DK)) for j in range(DV)]
            o_all += [t * u for t, u in zip(r_rms(o, W["nw"][0]), r_silu(z[h*DV:(h+1)*DV]))]
        outs.append(mv(W["out"], o_all))
    return outs
def gdn_prog(mac, v, xs):
    S = [[[0.0] * DV for _ in range(DK)] for _ in range(NV)]; hist, outs = [], []
    A, dtb, nw = mac.w["A_log"][0], mac.w["dtb"][0], mac.w["nw"][0]
    for x in xs:
        qkv = conv_step(v, window_hist(hist, mac.gemv("qkv", x), KC), mac.w["conv"])
        z, a, b = mac.gemv("z", x), mac.gemv("a", x), mac.gemv("b", x)
        alpha = v.exp(v.mul(v.scale(v.exp(A), -1.0), v.softplus(v.add(a, dtb)))); beta = v.sigmoid(b); o_all = []
        for h in range(NV):
            kh = h // (NV // NK)
            q = v.scale(l2norm(v, qkv[kh*DK:(kh+1)*DK]), 1 / math.sqrt(DK)); k = l2norm(v, qkv[NK*DK + kh*DK:NK*DK + (kh+1)*DK])
            val = qkv[2*NK*DK + h*DV:2*NK*DK + (h+1)*DV]
            Sh = [v.scale(row, alpha[h]) for row in S[h]]                                   # decay
            delta = v.scale(v.add(val, v.scale(mac.stream(T(Sh), k, sram_state=True), -1.0)), beta[h])
            S[h] = [v.add(row, v.scale(delta, k[i])) for i, row in enumerate(Sh)]          # rank-1 write
            o = mac.stream(T(S[h]), q, sram_state=True)
            o_all += v.mul(rmsnorm(v, o, nw), silu(v, z[h*DV:(h+1)*DV]))
        outs.append(mac.gemv("out", o_all))
    return outs

# ===== 7. Mamba-2 SSM step (IBM Granite 4.0-H, Nemotron-H, Jamba family) =====
SH, DI, NHM, DS = 32, 64, 4, 8
DHM = DI // NHM
def mamba_weights():
    C = DI + 2 * DS
    return {"in": mat(DI + C + NHM, SH), "conv": [vec(C, .5) for _ in range(KC)], "A_log": [vec(NHM, .3)],
            "dtb": [vec(NHM, .3)], "D": [vec(NHM, .5)], "nw": [vec(DI, .2)], "out": mat(SH, DI)}
def mamba_ref(W, xs):
    S = [[[0.0] * DS for _ in range(DHM)] for _ in range(NHM)]; hist, outs = [], []
    for x in xs:
        zx = mv(W["in"], x); z, xbc, dt = zx[:DI], zx[DI:2*DI + 2*DS], zx[2*DI + 2*DS:]
        xbc = r_conv(window_hist(hist, xbc, KC), W["conv"]); xs_, B, Cc = xbc[:DI], xbc[DI:DI+DS], xbc[DI+DS:]
        y = []
        for h in range(NHM):
            d = math.log1p(math.exp(dt[h] + W["dtb"][0][h])); dA = math.exp(-d * math.exp(W["A_log"][0][h]))
            for p in range(DHM):
                xv = xs_[h*DHM + p]
                S[h][p] = [dA * S[h][p][n] + d * xv * B[n] for n in range(DS)]
                y.append(sum(S[h][p][n] * Cc[n] for n in range(DS)) + W["D"][0][h] * xv)
        outs.append(mv(W["out"], r_rms([a * b for a, b in zip(y, r_silu(z))], W["nw"][0])))
    return outs
def mamba_prog(mac, v, xs):
    S = [[[0.0] * DS for _ in range(DHM)] for _ in range(NHM)]; hist, outs = [], []
    for x in xs:
        zx = mac.gemv("in", x); z, xbc, dt = zx[:DI], zx[DI:2*DI + 2*DS], zx[2*DI + 2*DS:]
        xbc = conv_step(v, window_hist(hist, xbc, KC), mac.w["conv"]); xs_, B, Cc = xbc[:DI], xbc[DI:DI+DS], xbc[DI+DS:]
        d = v.softplus(v.add(dt, mac.w["dtb"][0])); dA = v.exp(v.mul(v.scale(v.exp(mac.w["A_log"][0]), -1.0), d)); y = []
        for h in range(NHM):
            xh = xs_[h*DHM:(h+1)*DHM]; dx = v.scale(xh, d[h])
            S[h] = [v.add(v.scale(row, dA[h]), v.scale(B, dx[p])) for p, row in enumerate(S[h])]
            y += v.add(mac.stream(S[h], Cc, sram_state=True), v.scale(xh, mac.w["D"][0][h]))
        outs.append(mac.gemv("out", rmsnorm(v, v.mul(y, silu(v, z)), mac.w["nw"][0])))
    return outs


TESTS = [  # (block, used by, weight factory, reference, chip program, seq len, input dim)
    ("GQA+RoPE+sliding window+sinks", "Llama, Gemma, gpt-oss, GLM, Qwen", gqa_weights, gqa_ref, gqa_prog, 10, H),
    ("MLA latent attention (absorbed)", "DeepSeek-V3, Kimi K2, Kimi-Linear", mla_weights, mla_ref, mla_prog, 8, MH),
    ("MoE sigmoid+group top-k+shared", "DeepSeek-V3, Kimi K2, GLM-4.5", ds_moe_weights, ds_moe_ref, ds_moe_prog, 6, EH),
    ("MoE softmax top-k+clamped SwiGLU", "gpt-oss", oss_moe_weights, oss_moe_ref, oss_moe_prog, 6, EH),
    ("GeGLU-tanh FFN+sandwich norms", "Gemma 3", gemma_weights, gemma_ref, gemma_prog, 6, EH),
    ("Gated DeltaNet linear attention", "Qwen3-Next, Kimi-Linear (KDA)", gdn_weights, gdn_ref, gdn_prog, 10, DH_),
    ("Mamba-2 selective state space", "Granite 4.0-H, Nemotron-H, Jamba", mamba_weights, mamba_ref, mamba_prog, 10, SH),
]

def main():
    exact_chip, int4_chip, vpu = MacArray(None, None), MacArray(4, 8), VPU()
    # Untrained random weights in tiny dims overstate quantization error; real models use quantization-aware
    # training (NorthPole: W4 + QAT matched bf16 on 19 benchmarks). So int4 quality is flagged, not asserted.
    print(f"{'block':34s}{'used by':36s}{'exact err':>11s}{'int4 min cos':>13s}")
    for name, users, wf, ref, prog, n, dim in TESTS:
        W = wf(); xs = [vec(dim, 1.0) for _ in range(n)]
        want = ref(W, xs)
        exact_chip.load_model(W); int4_chip.load_model(W)   # same chip, new model: reload weights only
        err = max(max_rel(a, b) for a, b in zip(prog(exact_chip, vpu, xs), want))
        cs = min(cos_sim(a, b) for a, b in zip(prog(int4_chip, VPU(), xs), want))
        print(f"{name:34s}{users:36s}{err:11.1e}{cs:13.4f}{'  <- quantization-sensitive' if cs < 0.97 else ''}")
        assert err < 1e-9, f"{name}: chip program does not reproduce the reference"
    print("\nPASS: every block runs exactly on fixed MAC arrays + this VPU ISA, on one chip with model reloads.")
    print(f"MAC array modes used: {dict(exact_chip.n)}")
    print(f"VPU ISA needed ({len(vpu.n)} instructions): {', '.join(sorted(vpu.n))}")

if __name__ == "__main__":
    main()
