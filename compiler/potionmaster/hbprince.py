"""HBPrince: the offline quantiser. Turns float weights into the formats Snape reads (GGML Q4_0 / Q8_0, BF16, F32)
and packs them into the DDR layouts of docs/spec.md section 4. Runs once per model, never on the chip."""
import numpy as np

from .formats import F32, QK, SB, W4, W8, W16, FP32, cdiv, pad_to, round_half_away, row_bytes


def quant_w(fmt, w):
    """GGML Q4_0 / Q8_0 rules. w: f32 [rows, cols], cols % 32 == 0.
    Returns q int8 [rows, nb, 32] as SIGNED weight values (Q4: nibble - 8) and d float16 [rows, nb]."""
    wb = np.asarray(w, F32).reshape(len(w), -1, QK)
    if fmt == W4:
        i = np.abs(wb).argmax(axis=2)[..., None]
        d = np.take_along_axis(wb, i, 2)[..., 0] / F32(-8)
        inv = np.divide(F32(1), d, out=np.zeros_like(d), where=d != 0)
        q = np.minimum(15, np.floor(wb * inv[..., None] + F32(8.5))).astype(np.int8) - 8
    else:
        d = np.abs(wb).max(axis=2) / F32(127)
        inv = np.divide(F32(1), d, out=np.zeros_like(d), where=d != 0)
        q = np.clip(round_half_away(wb * inv[..., None]), -127, 127).astype(np.int8)
    return q, d.astype(np.float16)


def to_bf16(w):
    u = np.ascontiguousarray(w, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype('<u2')   # round to nearest even


def fake_quant(fmt, w):
    """What Snape sees after quantising w, as f32 [rows, cols]. For float reference models."""
    w = np.atleast_2d(np.asarray(w, F32))
    if fmt == FP32:
        return w
    if fmt == W16:
        return (to_bf16(w).astype(np.uint32) << 16).view(F32)
    cols = w.shape[1]
    wp = np.zeros((len(w), pad_to(cols, QK)), F32)
    wp[:, :cols] = w
    q, d = quant_w(fmt, wp)
    return (q.astype(F32) * d.astype(F32)[..., None]).reshape(len(w), -1)[:, :cols]


def pack_rows(fmt, w):
    """Row-major DDR image, each row padded (spec 4.2). Used for embeddings and F32 tables. -> uint8 [rows, row_bytes]"""
    w = np.ascontiguousarray(np.atleast_2d(np.asarray(w, F32)))   # transposed inputs would break .view()
    rows, cols = w.shape
    if fmt in (W4, W8):
        cp = pad_to(cols, SB)
        wp = np.zeros((rows, cp), F32)
        wp[:, :cols] = w
        q, d16 = quant_w(fmt, wp)
        nsb = cp // SB
        if fmt == W4:   # GGML Q4_0: byte j = element j (low nibble) | element j+16 (high nibble)
            u = (q + 8).astype(np.uint8).reshape(rows, nsb, 8, QK)
            data = (u[..., :16] | (u[..., 16:] << 4)).reshape(rows, nsb, 128)
        else:
            data = q.view(np.uint8).reshape(rows, nsb, 256)
        scales = d16.astype('<f2').view(np.uint8).reshape(rows, nsb, 16)
        return np.concatenate([data, scales], axis=2).reshape(rows, -1)
    raw = (to_bf16(w) if fmt == W16 else w.astype('<f4')).view(np.uint8).reshape(rows, -1)
    out = np.zeros((rows, row_bytes(fmt, cols)), np.uint8)
    out[:, :raw.shape[1]] = raw
    return out


def pack_matrix(fmt, w):
    """GEMV layout (spec 4.2): row-set j holds rows j, j+4, j+8, ... contiguously; each row-set is padded to
    ceil(rows/4) rows, so lane j starts at base + j * ceil(rows/4) * row_bytes."""
    p = pack_rows(fmt, w)
    out = np.zeros((4, cdiv(len(p), 4), p.shape[1]), np.uint8)
    for j in range(4):
        out[j, :len(p[j::4])] = p[j::4]
    return out.reshape(-1)


def quantised_formats(W, wfmt):
    """{weight name: format} for every matrix Snape quantises. Embeddings and SSM input projections are W8,
    MoE routers BF16 (4-bit routers break expert choice), other projections and experts (3-D) wfmt.
    Norms, SSM scalars and depthwise conv weights stay F32."""
    pick = lambda k: W8 if 'embed' in k or 'in_proj' in k else W16 if 'router' in k else wfmt
    out = {k: pick(k) for k, v in W.items() if v.ndim in (2, 3) and 'conv1d' not in k}
    out.setdefault('lm_head.weight', wfmt)      # tied models: the LM head copy still gets wfmt
    return out
