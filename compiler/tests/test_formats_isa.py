"""Unit checks for formats, layouts, encoding and single ops of the reference machine."""
import numpy as np
import pytest

from potionmaster.build import Builder
from potionmaster.formats import F32, W4, W8, W16, FP32, quant_a8, quant_a16, unpack_rows, round_half_away
from potionmaster.hbprince import quant_w, pack_rows, fake_quant
from potionmaster.isa import Op, Instr, LAYOUT, ARGMAX, ACC, encode, decode
from potionmaster.ref import Machine, lane_reduce

rng = np.random.default_rng(1)


def test_round_half_away_edges():
    assert list(round_half_away([2.5, -2.5, 0.5, -0.5, 1.4999999])) == [3, -3, 1, -1, 1]
    assert round_half_away(np.float32(0.49999997)) == 0          # the f32 x+0.5 trap


def test_quant_a8_rules():
    x = np.zeros(64, F32)
    x[:32] = np.linspace(-1, 1, 32, dtype=F32)
    q, d = quant_a8(x)
    assert d[0] == F32(1) / F32(127) and q[0].max() == 127 and q[0].min() == -127
    assert d[1] == 0 and not q[1].any()                          # all-zero block -> q = 0


def test_w4_bytes_are_ggml_q4_0():
    w = np.zeros((1, 256), F32)
    w[0, :32] = np.r_[np.arange(-8, 8), np.arange(-8, 8)]        # d = -8/-8 = 1 -> nibble = value + 8
    row = pack_rows(W4, w)[0]
    assert len(row) == 144
    assert list(row[:16]) == [j | (j << 4) for j in range(16)]   # byte j = elem j (lo) | elem j+16 (hi)
    assert np.frombuffer(row[128:130].tobytes(), '<f2')[0] == 1.0


@pytest.mark.parametrize('fmt', [W4, W8, W16, FP32])
def test_pack_unpack_roundtrip(fmt):
    w = rng.normal(size=(7, 300)).astype(F32)
    out = unpack_rows(fmt, pack_rows(fmt, w).reshape(-1), 7, 300)
    if fmt in (W4, W8):
        q, d = out
        got = (q.astype(F32) * d[..., None]).reshape(7, -1)[:, :300]
    else:
        got = out[:, :300]
    np.testing.assert_array_equal(got, fake_quant(fmt, w))


def test_encode_decode():
    assert sum(w for _, w in LAYOUT.values()) == 126             # 2 spare bits
    bits = sorted((lsb, lsb + w) for lsb, w in LAYOUT.values())
    assert all(e <= s for (_, e), (s, _) in zip(bits, bits[1:]))  # no overlaps
    for _ in range(200):
        ins = Instr(Op(int(rng.choice([o.value for o in Op]))),
                    **{f: int(rng.integers(0, 1 << w)) for f, (_, w) in LAYOUT.items() if f != 'op'})
        assert decode(encode(ins)) == ins
    with pytest.raises(ValueError):
        encode(Instr(Op.GEMV, a=1 << 18))


def run_one(build, setup=None):
    """Assemble a tiny program, run one token, return the machine."""
    b = Builder()
    extra = build(b)
    m = Machine(b.image(0))
    if setup:
        setup(m)
    m.run(token=0, pos=0)
    return m, extra


@pytest.mark.parametrize('fmt', [W4, W8, W16])
@pytest.mark.parametrize('rows,cols', [(13, 320), (4, 256), (1, 32)])
def test_gemv_matches_independent_math(fmt, rows, cols):
    w = rng.normal(size=(rows, cols)).astype(F32)
    x = rng.normal(size=cols).astype(F32)
    y0 = rng.normal(size=rows).astype(F32)

    def build(b):
        off = b.matrix(fmt, w)
        b.gemv(fmt, 0, 1000, off, rows, cols)
        b.gemv(fmt, 3000, 1000, off, rows, cols, flags=ACC)
        b.gemv(fmt, 2000, 1000, off, rows, cols, flags=ARGMAX)

    def setup(m):
        m.sp[1000:1000 + cols] = x
        m.sp[3000:3000 + rows] = y0

    m, _ = run_one(build, setup)
    got = m.sp[:rows].copy()
    np.testing.assert_array_equal(m.sp[3000:3000 + rows], y0 + got)
    if fmt == W16:
        want = fake_quant(W16, w).astype(np.float64) @ x
    else:   # independent path: float64 dot of the dequantised weights and the dequantised A8 activations
        q, d = quant_a16(np.r_[x, np.zeros(-cols % 256, F32)])
        want = fake_quant(fmt, w).astype(np.float64) @ (q.astype(np.float64) * d[:, None]).reshape(-1)[:cols]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.abs(want).max())
    k = m.next_token
    assert k == int(np.argmax(got)) and m.sp[2000] == got[k] and m.sp[2001] == k


def test_lane_reduce_and_topk():
    v = np.arange(1, 101, dtype=F32)
    assert lane_reduce(v, np.add, F32(0)) == 5050
    assert lane_reduce(v, np.maximum, F32(-np.inf)) == 100

    def build(b):
        b.v(Op.VTOPK, 100, 0, n=6, aux=3)

    m, _ = run_one(build, lambda m: m.sp.__setitem__(slice(0, 6), [1, 5, 3, 5, 0, 4]))
    assert list(m.sp[100:106]) == [5, 5, 4, 1, 3, 5]             # ties keep the lower index first


def test_scalar_loop_and_dynamic_count():
    def build(b):
        b.li(5, 3)                                               # loop 3 times: R6 += 7
        b.emit(Op.ADDI, ra=6, rb=6, imm=7)
        b.emit(Op.LOOP, ra=5, imm=1)
        b.emit(Op.STS, a=50, rb=6)
        b.emit(Op.ADDI, ra=0, rb=0, imm=99)                      # writes to R0 are dropped
        b.emit(Op.STS, a=51, rb=0)
        b.li(9, 2)
        b.v(Op.VBCAST, 60, 50, n=1, nreg=9)                      # n = 1 + R9 = 3

    m, _ = run_one(build)
    assert m.sp[50] == 21 and m.sp[51] == 0 and list(m.sp[60:64]) == [21, 21, 21, 0]
