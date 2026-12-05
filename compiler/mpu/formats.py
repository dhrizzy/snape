"""Number formats and DDR layouts (docs/spec.md sections 3-4).

One definition shared by the compiler (packing), the reference machine (unpacking) and the RTL testbenches.
Everything the hardware does in FP32 is done here in numpy float32, one IEEE rounding per operation, so the
reference is bit-exact with the RTL.
"""
import numpy as np

F32 = np.float32
QK = 32                          # elements per block
SB = 256                         # elements per super-block (8 blocks)
BEAT = 16                        # bytes per HP-port beat
W4, W8, W16, FP32 = 0, 1, 2, 3   # format codes (instruction flags[3:2])


def cdiv(a, b):
    return -(-a // b)


def pad_to(n, m):
    return cdiv(n, m) * m


def round_half_away(v):
    # float64 keeps |v|+0.5 exact for f32 inputs; in f32, 0.49999997+0.5 rounds to 1.0.
    v = np.asarray(v, np.float64)
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def quant_a8(x):
    """Activation/KV quantisation (spec 3), per 32-block: d = amax/127, q = rha(x * (127/amax)), d=0 -> q=0.
    x: f32 vector, length a multiple of 32. Returns q int8 [nb, 32], d f32 [nb]."""
    xb = np.asarray(x, F32).reshape(-1, QK)
    amax = np.abs(xb).max(axis=1)
    d = amax / F32(127)
    inv = np.divide(F32(127), amax, out=np.zeros_like(amax), where=amax > 0)
    q = np.clip(round_half_away(xb * inv[:, None]), -127, 127).astype(np.int8)
    return q, d


def quant_w(fmt, w):
    """Offline weight quantisation with GGML Q4_0 / Q8_0 rules. w: f32 [rows, cols], cols % 32 == 0.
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


def fake_quant(fmt, w):
    """What the hardware sees after quantising w offline, as f32 [rows, cols]. For float reference models."""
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


def to_bf16(w):
    u = np.asarray(w, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype('<u2')   # round to nearest even


def row_bytes(fmt, cols):
    if fmt == W4:
        return cdiv(cols, SB) * 144     # 128 B nibbles + 8 fp16 scales = 9 beats
    if fmt == W8:
        return cdiv(cols, SB) * 272     # 256 B int8 + 8 fp16 scales = 17 beats
    return pad_to(cols * (2 if fmt == W16 else 4), BEAT)


def pack_rows(fmt, w):
    """Row-major DDR image, each row padded (spec 4.2). Used for embeddings and F32 tables. -> uint8 [rows, row_bytes]"""
    w = np.atleast_2d(np.asarray(w, F32))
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


def unpack_rows(fmt, buf, rows, cols):
    """Inverse of pack_rows for `rows` consecutive rows in buf.
    W4/W8 -> (q int8 [rows, nb, 32], d f32 [rows, nb]); W16/FP32 -> f32 [rows, padded cols]."""
    rb = row_bytes(fmt, cols)
    b = np.asarray(buf, np.uint8)[: rows * rb].reshape(rows, rb)
    if fmt in (W4, W8):
        nsb = cdiv(cols, SB)
        b = b.reshape(rows, nsb, -1)
        if fmt == W4:
            nib = b[..., :128].reshape(rows, nsb, 8, 16)
            q = np.concatenate([nib & 15, nib >> 4], axis=3).astype(np.int8) - 8
            scales = b[..., 128:]
        else:
            q = b[..., :256].view(np.int8)
            scales = b[..., 256:]
        d = scales.copy().view('<f2').astype(F32).reshape(rows, nsb * 8)
        return q.reshape(rows, nsb * 8, QK), d
    if fmt == W16:
        return (b.copy().view('<u2').astype(np.uint32) << 16).view(F32)
    return b.copy().view('<f4').astype(F32)


def dot_q(qw, dw, qx, dx):
    """Spec 3: exact int32 dot per block, then acc += f32(sum) * (d_w * d_x) in FP32, in block order.
    qw int [rows, nb, 32], dw f32 [rows, nb], qx int [nb, 32], dx f32 [nb] -> f32 [rows]."""
    s = np.einsum('rbk,bk->rb', qw.astype(np.int32), qx.astype(np.int32))
    acc = np.zeros(len(qw), F32)
    for b in range(qw.shape[1]):
        acc = acc + s[:, b].astype(F32) * (dw[:, b] * dx[b])
    return acc


def dot_w16(w, x):
    """BF16 GEMV: per 16-byte beat, 8 F32 products summed as a fixed pairwise tree; acc += beat sum in beat order."""
    p = (w * x).reshape(len(w), -1, 8)
    while p.shape[2] > 1:
        p = p[..., 0::2] + p[..., 1::2]
    acc = np.zeros(len(w), F32)
    for b in range(p.shape[1]):
        acc = acc + p[:, b, 0]
    return acc


def kv_stride(hd):
    """KV row (spec 4.3): hd int8 values, then hd/32 fp16 scales inline, padded to a beat."""
    return pad_to(hd + hd // 16, BEAT)


def kv_pack(x):
    q, d = quant_a8(x)
    raw = np.concatenate([q.view(np.uint8).reshape(-1), d.astype('<f2').view(np.uint8)])
    out = np.zeros(kv_stride(len(x)), np.uint8)
    out[:len(raw)] = raw
    return out


def kv_unpack(buf, n, hd):
    b = np.asarray(buf, np.uint8)[: n * kv_stride(hd)].reshape(n, -1)
    q = b[:, :hd].view(np.int8).reshape(n, hd // QK, QK)
    d = b[:, hd: hd + hd // 16].copy().view('<f2').astype(F32)
    return q, d
