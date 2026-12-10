"""Number formats and DDR layouts (docs/spec.md sections 3-4).

What Snape itself defines: formats, layouts, unpacking and on-chip arithmetic. Offline quantisation and
packing live in hbprince.py.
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








A16_MAX = 32767


def quant_a16(x):
    """GEMV activation quantisation (v1, replaces A8 for GEMV): per 32-block, d = amax/32767,
    q = rha(x * (32767/amax)) in int16; d = 0 -> q = 0. A8 broke outlier tokens (Qwen3 first-token cosine 0.953 vs
    0.999998). int8 weight x int16 activation fits one DSP48 (27x18); a 32-wide block dot stays exact in int32."""
    xb = np.asarray(x, F32).reshape(-1, QK)
    amax = np.abs(xb).max(axis=1)
    d = amax / F32(A16_MAX)
    inv = np.divide(F32(A16_MAX), amax, out=np.zeros_like(amax), where=amax > 0)
    q = np.clip(round_half_away(xb * inv[:, None]), -A16_MAX, A16_MAX).astype(np.int16)
    return q, d


def row_bytes(fmt, cols):
    if fmt == W4:
        return cdiv(cols, SB) * 144     # 128 B nibbles + 8 fp16 scales = 9 beats
    if fmt == W8:
        return cdiv(cols, SB) * 272     # 256 B int8 + 8 fp16 scales = 17 beats
    return pad_to(cols * (2 if fmt == W16 else 4), BEAT)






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


PSUMS = 4   # spec 3 v2: blocks/beats fold into PSUMS interleaved partial sums so hardware can pipeline its adder


def fold_psums(terms):
    """terms f32 [rows, n] in order -> partial sum k = in-order sum of terms k, k+4, ... from +0, combined at the
    end as (p0 + p1) + (p2 + p3). Each partial is updated every 4th term, so the accumulator add may take 4 cycles."""
    p = np.zeros((PSUMS, terms.shape[0]), F32)
    for b in range(terms.shape[1]):
        p[b % PSUMS] = p[b % PSUMS] + terms[:, b]
    return (p[0] + p[1]) + (p[2] + p[3])


def dot_q(qw, dw, qx, dx):
    """Spec 3: exact int32 dot per block, term_b = f32(sum) * (d_w * d_x) in FP32, folded by fold_psums.
    qw int [rows, nb, 32], dw f32 [rows, nb], qx int [nb, 32], dx f32 [nb] -> f32 [rows]."""
    s = np.einsum('rbk,bk->rb', qw.astype(np.int32), qx.astype(np.int32))
    return fold_psums(s.astype(F32) * (dw * dx[None, :]))


def dot_w16(w, x):
    """BF16 GEMV: per 16-byte beat, 8 F32 products summed as a fixed pairwise tree; beat sums folded by fold_psums."""
    p = (w * x).reshape(len(w), -1, 8)
    while p.shape[2] > 1:
        p = p[..., 0::2] + p[..., 1::2]
    return fold_psums(p[..., 0])


def to_bf16(w):
    u = np.ascontiguousarray(w, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype('<u2')   # round to nearest even


def kv_stride(hd, fmt=0):
    """KV row (spec 4.3). fmt 0 = KV8: hd int8 values, then hd/32 fp16 scales inline; fmt W16 = BF16 values.
    Padded to a beat. The KV ops carry fmt in flags[3:2]; K and V may use different formats."""
    return pad_to(hd * 2 if fmt == W16 else hd + hd // 16, BEAT)


def kv_pack(x, fmt=0):
    raw = to_bf16(x).view(np.uint8) if fmt == W16 else None
    if raw is None:
        q, d = quant_a8(x)
        raw = np.concatenate([q.view(np.uint8).reshape(-1), d.astype('<f2').view(np.uint8)])
    out = np.zeros(kv_stride(len(x), fmt), np.uint8)
    out[:len(raw)] = raw
    return out


def kv_unpack(buf, n, hd, fmt=0):
    """KV8 -> (q int8 [n, nb, 32], d f32 [n, nb]);  BF16 -> f32 [n, hd]."""
    b = np.asarray(buf, np.uint8)[: n * kv_stride(hd, fmt)].reshape(n, -1)
    if fmt == W16:
        return (b[:, :2 * hd].copy().view('<u2').astype(np.uint32) << 16).view(F32)
    q = b[:, :hd].view(np.int8).reshape(n, hd // QK, QK)
    d = b[:, hd: hd + hd // 16].copy().view('<f2').astype(F32)
    return q, d
