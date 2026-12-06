"""Snape transcendentals (spec 6.2): each function is a fixed sequence of IEEE-754 binary32 operations (every
step rounded to nearest-even, no fused ops), so the reference and the VPU RTL produce identical bits by
construction. Measured vs float64: exp <= 2.9 ulp (normal results), log <= 2.3 ulp, tanh/sigmoid/softplus
abs error <= 1.4e-7 / 9.2e-8 / 6.9e-7 on [-10, 10].

exp(x):  n = rne(x * log2e);  r = (x - n*LN2_HI) - n*LN2_LO  (n*LN2_HI exact);  p = Horner degree-6 Taylor on r;
         result = p * 2^n  (two-step scaling so subnormal results round once).
log(x):  x = m * 2^e with m in [sqrt(1/2), sqrt(2));  s = (m-1)/(m+1);  log m = 2s(1 + s^2/3 + s^4/5 + s^6/7 + s^8/9);
         result = e*LN2_HI + (log m + e*LN2_LO).
"""
import numpy as np

F32 = np.float32
LOG2E = F32(1.4426950408889634)
LN2_HI = F32(0.693359375)                     # 355/512: n * LN2_HI is exact for |n| < 2^15
LN2_LO = F32(-2.12194440e-4)                  # ln2 - LN2_HI
MAGIC = F32(12582912.0)                       # 1.5 * 2^23: x + MAGIC - MAGIC rounds x to an integer (RNE)
EXP_C = [F32(1 / 720), F32(1 / 120), F32(1 / 24), F32(1 / 6), F32(0.5), F32(1.0), F32(1.0)]
LOG_C = [F32(1 / 9), F32(1 / 7), F32(1 / 5), F32(1 / 3), F32(1.0)]
X_MAX, X_MIN = F32(88.72283), F32(-103.97208)


def _pow2(n):
    """2^n as float32 for integer n in [-126, 127] (exact)."""
    return ((n.astype(np.int32) + 127).astype(np.uint32) << 23).view(F32)


def exp(x):
    x = np.asarray(x, F32)
    with np.errstate(all='ignore'):
        n = (x * LOG2E + MAGIC) - MAGIC                           # nearest integer, as float32
        r = (x - n * LN2_HI) - n * LN2_LO
        p = EXP_C[0]
        for c in EXP_C[1:]:
            p = p * r + c
        ni = np.clip(n, -252, 128).astype(np.int32)
        a = np.clip(ni, -126, 127)                                # 2^ni = 2^a * 2^(ni-a): first scale is exact,
        y = (p * _pow2(a)) * _pow2(np.clip(ni - a, -126, 1))      # the second rounds once (subnormal) or x2 (n=128)
        y = np.where(x > X_MAX, F32(np.inf), y)
        y = np.where(x < X_MIN, F32(0), y)
        return np.where(np.isnan(x), x, y).astype(F32)


def log(x):
    x = np.asarray(x, F32)
    with np.errstate(all='ignore'):
        u = x.view(np.uint32).astype(np.int64)
        sub = (u & 0x7F800000) == 0
        xs = np.where(sub, x * F32(2.0 ** 24), x)                # normalise subnormals (exact)
        u = xs.view(np.uint32).astype(np.int64)
        e = ((u >> 23) & 0xFF) - 127 - np.where(sub, 24, 0)
        m = ((u & 0x7FFFFF) | 0x3F800000).astype(np.uint32).view(F32)
        big = m > F32(1.4142135)
        m = np.where(big, m * F32(0.5), m)
        e = (e + big).astype(F32)
        s = (m - F32(1)) / (m + F32(1))
        s2 = s * s
        p = LOG_C[0]
        for c in LOG_C[1:]:
            p = p * s2 + c
        lm = (F32(2) * s) * p
        y = e * LN2_HI + (lm + e * LN2_LO)
        y = np.where(x == 0, F32(-np.inf), y)
        y = np.where((x < 0) | np.isnan(x), F32(np.nan), y)
        return np.where(np.isinf(x) & (x > 0), F32(np.inf), y).astype(F32)


def sigmoid(x):
    x = np.asarray(x, F32)
    return F32(1) / (F32(1) + exp(-x))


def tanh(x):
    """sign(x) * (1 - 2 / (exp(2|x|) + 1)); |x| < 2^-12 returns x (the formula would cancel)."""
    x = np.asarray(x, F32)
    ax = np.abs(x)
    t = F32(1) - F32(2) / (exp(F32(2) * ax) + F32(1))
    t = np.where(ax < F32(2.0 ** -12), ax, t)
    return np.copysign(t, x).astype(F32)


def softplus(x):
    """log(1 + exp(x)); x > 20 returns x, x < -15 returns exp(x) (log1p(e) = e to float32 precision there)."""
    x = np.asarray(x, F32)
    ex = exp(x)
    return np.where(x > F32(20), x, np.where(x < F32(-15), ex, log(F32(1) + ex))).astype(F32)
