"""Bit-exact reference machine for the MPU v1 ISA (docs/spec.md sections 5-6).

It fetches encoded instructions from its DDR model, so the compiler's encoding, the memory layout and the
arithmetic are all checked together. The RTL must match it word for word.
"""
import numpy as np

from .formats import (F32, QK, W4, W8, W16, cdiv, pad_to, row_bytes, unpack_rows, quant_a8, quant_a16, dot_q,
                      dot_w16, kv_stride, kv_pack, kv_unpack)
from . import smath
from .isa import Op, ACC, ARGMAX, SCALE, decode, sext32

SP_WORDS = 1 << 18               # 1 MB scratchpad of F32 words
MASK64 = (1 << 64) - 1
MAX_STEPS = 10_000_000           # runaway-program guard


class Mem:
    """Sparse 40-bit DDR: a list of (base, bytearray) regions."""

    def __init__(self, regions=()):
        self.regions = [(base, bytearray(data)) for base, data in regions]

    def _at(self, addr, n):
        for base, buf in self.regions:
            if base <= addr and addr + n <= base + len(buf):
                return buf, addr - base
        raise IndexError(f'DDR access {addr:#x}+{n} outside every region')

    def read(self, addr, n):
        buf, o = self._at(addr, n)
        return np.frombuffer(buf, np.uint8, n, o).copy()

    def write(self, addr, data):
        data = bytes(np.asarray(data, np.uint8))
        buf, o = self._at(addr, len(data))
        buf[o:o + len(data)] = data


def lane_reduce(v, fn, init):
    """16-lane VPU reduction: lane l folds elements i = l mod 16 in order, then a pairwise tree over lanes."""
    p = np.full(pad_to(len(v), 16), init, F32)
    p[:len(v)] = v
    acc = np.full(16, init, F32)
    for row in p.reshape(-1, 16):
        acc = fn(acc, row)
    while len(acc) > 1:
        acc = fn(acc[0::2], acc[1::2])
    return acc[0]


def lane_reduce_rows(P):
    """lane_reduce(row, np.add, 0) for every row of P at once (same rounding order)."""
    p = np.zeros((len(P), pad_to(P.shape[1], 16)), F32)
    p[:, :P.shape[1]] = P
    p = p.reshape(len(P), -1, 16)
    acc = np.zeros((len(P), 16), F32)
    for k in range(p.shape[1]):
        acc = acc + p[:, k]
    while acc.shape[1] > 1:
        acc = acc[:, 0::2] + acc[:, 1::2]
    return acc[:, 0]


class Machine:
    def __init__(self, image):
        self.mem = Mem(image.regions)
        self.prog_base = image.prog_base
        self.base_regs = dict(image.regs)
        self.sp = np.zeros(SP_WORDS, F32)
        self.trace = []                    # MARK buffer: (id, instructions retired)
        self.retired = 0
        self.next_token = None

    def run(self, token, pos, n_tokens=1):
        """Host START: run the per-token program n_tokens times, feeding each ARGMAX result back (spec 5)."""
        out = []
        for t in range(n_tokens):
            self.r = [0] * 16
            for k, v in self.base_regs.items():
                self.r[k] = v & MASK64
            self.r[1], self.r[2] = pos + t, token
            self.next_token = None
            self._program()
            token = self.next_token
            out.append(token)
        return out

    def R(self, i):
        return 0 if i == 0 else self.r[i]

    def _set(self, i, v):
        if i:
            self.r[i] = v & MASK64

    def _program(self):
        pc = 0
        for _ in range(MAX_STEPS):
            ins = decode(self.mem.read(self.prog_base + 16 * pc, 16))
            pc += 1
            self.retired += 1
            if ins.op == Op.HALT:
                return
            jump = self._exec(ins)
            if jump is not None:
                pc = jump
        raise RuntimeError('program did not HALT')

    def _exec(self, i):
        op, sp, R = i.op, self.sp, self.R
        fmt = (i.flags >> 2) & 3
        addr = R(i.rb) + i.imm
        sx = sext32(i.imm)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            if op == Op.GEMV:   # with SCALE, ra names the scale word's register, so rows = c only
                self._gemv(i, fmt, i.c if i.flags & SCALE else R(i.ra) + i.c, i.aux * QK, addr)
            elif op in (Op.KVDOT, Op.KVAXPY):
                # v0.3 grouped GQA: one K/V row read serves g query heads; head h's scores/probs at h * pad16(n)
                n, hd, g = R(i.ra) + i.c, (i.aux & 0xFF) * QK, ((i.aux >> 8) & 15) + 1
                ns = pad_to(n, 16)
                kv = kv_unpack(self.mem.read(addr, n * kv_stride(hd, fmt)), n, hd, fmt)
                if op == Op.KVDOT:
                    for h in range(g):
                        qh = sp[i.b + h * hd:i.b + (h + 1) * hd]
                        if fmt == W16:   # BF16 keys: F32 query, beat-tree dot like a W16 GEMV
                            sp[i.a + h * ns:i.a + h * ns + n] = dot_w16(kv, qh.copy())
                        else:
                            qx, dx = quant_a8(qh)
                            sp[i.a + h * ns:i.a + h * ns + n] = dot_q(kv[0], kv[1], qx, dx)
                else:   # positions folded in order, per head
                    v = kv if fmt == W16 else (kv[0].astype(F32) * kv[1][..., None]).reshape(n, hd)
                    P = np.stack([sp[i.b + h * ns:i.b + h * ns + n] for h in range(g)])   # [g, n]
                    acc = np.zeros((g, hd), F32)
                    for j in range(n):
                        acc = acc + P[:, j, None] * v[j]
                    sp[i.a:i.a + g * hd] = acc.reshape(-1)
            elif op == Op.STSCAN:   # = per head: VSCALE u=x_h*dt_h; STUPD; STDOT (same roundings, one state pass)
                rows, cols, heads = (i.aux & 0xFF) * 16, (i.aux >> 8) * 16, i.flags
                dtp = R(i.ra)
                B, Cv = sp[i.c:i.c + cols].copy(), sp[i.c + cols:i.c + 2 * cols].copy()
                for h in range(heads):
                    sa = addr + h * rows * cols * 4
                    S = self.mem.read(sa, rows * cols * 4).view('<f4').astype(F32).reshape(rows, cols)
                    u = sp[i.b + h * rows:i.b + (h + 1) * rows] * sp[dtp + h]
                    S = sp[dtp + heads + h] * S + u[:, None] * B[None, :]
                    self.mem.write(sa, S.astype('<f4').view(np.uint8))
                    sp[i.a + h * rows:i.a + (h + 1) * rows] = lane_reduce_rows(S * Cv)
            elif op == Op.KVSTORE:
                self.mem.write(addr, kv_pack(sp[i.b:i.b + (i.aux & 0xFF) * QK], fmt))
            elif op == Op.LOADROW:
                n = R(i.ra) + i.c
                raw = self.mem.read(addr, row_bytes(fmt, n))
                if fmt in (W4, W8):
                    q, d = unpack_rows(fmt, raw, 1, n)
                    row = (q.astype(F32) * d[..., None]).reshape(-1)
                else:
                    row = unpack_rows(fmt, raw, 1, n)[0]
                sp[i.a:i.a + n] = row[:n]
            elif op == Op.STOREROW:
                n = R(i.ra) + i.c
                self.mem.write(addr, sp[i.b:i.b + n].astype('<f4').view(np.uint8))
            elif op in (Op.STDOT, Op.STUPD):
                rows, cols = (i.aux & 0xFF) * 16, (i.aux >> 8) * 16
                S = self.mem.read(addr, rows * cols * 4).view('<f4').astype(F32).reshape(rows, cols)
                if op == Op.STUPD:   # two IEEE roundings per product, one for the add
                    S = sp[i.a] * S + sp[i.b:i.b + rows, None] * sp[None, i.c:i.c + cols]
                    self.mem.write(addr, S.astype('<f4').view(np.uint8))
                elif i.flags & 1:    # y[j] = sum_i x[i] S[i, j], rows folded in order
                    x, acc = sp[i.b:i.b + rows].copy(), np.zeros(cols, F32)
                    for r in range(rows):
                        acc = acc + x[r] * S[r]
                    sp[i.a:i.a + cols] = acc
                else:                # y[i] = S[i, :] . x with the VPU's 16-lane reduction order per row
                    sp[i.a:i.a + rows] = lane_reduce_rows(S * sp[i.b:i.b + cols])
            elif op >= Op.VADD:   # VPU count = imm[17:0] + R[ra]; v0.3 macros use imm[31:18] as a param address
                self._vpu(i, op, R(i.ra) + (i.imm & 0x3FFFF))
            elif op == Op.LI:
                self._set(i.ra, sx)
            elif op == Op.ADDI:
                self._set(i.ra, R(i.rb) + sx)
            elif op == Op.ADD:
                self._set(i.ra, R(i.rb) + R(i.c & 15))
            elif op == Op.MUL:
                self._set(i.ra, R(i.rb) * R(i.c & 15))
            elif op == Op.SHL:
                self._set(i.ra, R(i.rb) << (i.imm & 63))
            elif op == Op.ANDI:
                self._set(i.ra, R(i.rb) & (sx & MASK64))
            elif op == Op.MINI:
                self._set(i.ra, min(R(i.rb), sx & MASK64))
            elif op == Op.LDS:   # scratch integers are stored as exact F32 values (< 2^24); truncate toward zero
                self._set(i.ra, int(sp[i.a]))
            elif op == Op.STS:
                sp[i.a] = F32(R(i.rb))
            elif op == Op.LOOP:
                self._set(i.ra, R(i.ra) - 1)
                if R(i.ra):
                    return i.imm
            elif op == Op.BNZ:
                if R(i.ra):
                    return i.imm
            elif op == Op.MARK:
                self.trace.append((i.imm, self.retired))
            elif op in (Op.NOP, Op.WAIT):
                pass
            else:
                raise NotImplementedError(op.name)
        return None

    def _gemv(self, i, fmt, rows, cols, base):
        sp, y = self.sp, self._gemv_y(i, fmt, rows, cols, base)
        if i.flags & ARGMAX:   # lanes keep the first max; ties resolve to the lowest row
            k = int(np.argmax(y))
            sp[i.a], sp[i.a + 1] = y[k], F32(k)
            self.next_token = k
        elif i.flags & SCALE:   # v0.3: y += p * (W x), p = word at R[ra] (= VSCALE then VADD, same roundings)
            sp[i.a:i.a + rows] = sp[i.a:i.a + rows] + y * sp[self.R(i.ra)]
        elif i.flags & ACC:
            sp[i.a:i.a + rows] = sp[i.a:i.a + rows] + y
        else:
            sp[i.a:i.a + rows] = y

    def _gemv_y(self, i, fmt, rows, cols, base):
        """W x for one GEMV, bit-exact (spec 3)."""
        sp = self.sp
        rb, per_lane = row_bytes(fmt, cols), cdiv(rows, 4)
        if fmt in (W4, W8):   # x is quantised once at issue time; blocks past cols are q=0
            xp = np.zeros(cdiv(cols, 256) * 256, F32)
            xp[:cols] = sp[i.b:i.b + cols]
            qx, dx = quant_a16(xp)   # v1: A16 activations for GEMV (spec 3)
        else:
            xp = np.zeros(rb // (2 if fmt == W16 else 4), F32)
            xp[:cols] = sp[i.b:i.b + cols]
        y = np.empty(rows, F32)
        for lane in range(4):
            idx = np.arange(lane, rows, 4)
            if not len(idx):   # fewer than 4 rows: this lane idles
                continue
            raw = self.mem.read(base + lane * per_lane * rb, len(idx) * rb)
            if fmt in (W4, W8):
                q, d = unpack_rows(fmt, raw, len(idx), cols)
                y[idx] = dot_q(q, d, qx, dx)
            elif fmt == W16:
                y[idx] = dot_w16(unpack_rows(fmt, raw, len(idx), cols), xp)
            else:
                raise ValueError('GEMV has no FP32 weight format')
        return y

    def _macro(self, i, op, n):
        """ISA v0.3 fused, row-batched VPU ops. Each is defined as exactly the micro-op sequence it replaces
        (same IEEE roundings, same order), so a v0.3 program is bit-identical to its v0.2 expansion."""
        sp, one = self.sp, F32(1)
        rows = max(i.aux, 1)
        if op == Op.VNORM:       # VMUL, VSUM, VSCALE 1/n, VADD eps, VRSQRT, VSCALE, VMUL w   (rows contiguous)
            par = (i.imm >> 18) * 16
            inv, eps, w = sp[par], sp[par + 1], sp[i.c:i.c + n].copy()
            for r in range(rows):
                x = sp[i.b + r * n:i.b + (r + 1) * n].copy()
                s = one / np.sqrt(lane_reduce(x * x, np.add, F32(0)) * inv + eps)
                sp[i.a + r * n:i.a + (r + 1) * n] = (x * s) * w
        elif op == Op.VSOFTMAX:  # [VSCALE c], VMAX, VSCALE -1, VBCAST, VADD, VEXP, VSUM, VRECIP, VSCALE
            st = pad_to(n, 16)   # row stride = pad16(n), matching grouped KVDOT/KVAXPY
            for r in range(rows):
                x = sp[i.b + r * st:i.b + r * st + n].copy()
                if i.flags & 1:
                    x = x * sp[i.c]
                x = smath.exp(x + lane_reduce(x, np.maximum, F32(-np.inf)) * F32(-1))
                sp[i.a + r * st:i.a + r * st + n] = x * (one / lane_reduce(x, np.add, F32(0)))
        elif op == Op.VROPE:     # VGATHER rotate-half, VMUL sin, VMUL cos, VADD   (in place at a, table at b)
            half, cos, sin = n // 2, sp[i.b:i.b + n].copy(), sp[i.b + n:i.b + 2 * n].copy()
            for r in range(rows):
                x = sp[i.a + r * n:i.a + (r + 1) * n].copy()
                sp[i.a + r * n:i.a + (r + 1) * n] = x * cos + np.r_[x[half:], x[:half]] * sin
        elif op == Op.VSWIGLU:   # VSIGMOID, VMUL g, VMUL u
            g = sp[i.b:i.b + n].copy()
            sp[i.a:i.a + n] = (smath.sigmoid(g) * g) * sp[i.c:i.c + n]
        elif op == Op.VGEGLU:    # the 9-op tanh-GELU sequence, then VMUL u
            x = sp[i.b:i.b + n].copy()
            y = smath.tanh((x * x * x * F32(0.044715) + x) * F32(np.sqrt(2 / np.pi)))
            sp[i.a:i.a + n] = (((y + one) * x) * F32(0.5)) * sp[i.c:i.c + n]
        else:
            raise NotImplementedError(op.name)

    def _vpu(self, i, op, n):
        sp = self.sp
        s0 = sp[i.b:i.b + n].copy()
        s1 = sp[i.c:i.c + n]
        one = F32(1)
        # exp/sigmoid/tanh/softplus: Snape's own fixed FP32 op sequences (smath.py), so RTL matches bit for bit
        res = {
            Op.VADD: lambda: s0 + s1,
            Op.VMUL: lambda: s0 * s1,
            Op.VSCALE: lambda: s0 * sp[i.c],
            Op.VEXP: lambda: smath.exp(s0),
            Op.VSIGMOID: lambda: smath.sigmoid(s0),
            Op.VTANH: lambda: smath.tanh(s0),
            Op.VSOFTPLUS: lambda: smath.softplus(s0),
            Op.VCLAMP: lambda: np.minimum(np.maximum(s0, sp[i.c]), sp[i.c + 1]),
            Op.VRSQRT: lambda: one / np.sqrt(s0),     # two IEEE roundings: sqrt, then divide
            Op.VRECIP: lambda: one / s0,
            Op.VMOV: lambda: s0,
            Op.VBCAST: lambda: np.full(n, sp[i.b], F32),
            Op.VGATHER: lambda: sp[i.b + s1.astype(np.int64)],
        }
        if op in res:
            sp[i.a:i.a + n] = res[op]()
        elif op >= Op.VNORM:
            self._macro(i, op, n)
        elif op == Op.VSUM:
            sp[i.a] = lane_reduce(s0, np.add, F32(0))
        elif op == Op.VMAX:
            sp[i.a] = lane_reduce(s0, np.maximum, F32(-np.inf))
        elif op == Op.VTOPK:   # values to dst[0:k], indices (as F32) to dst[k:2k]; ties -> lower index
            k = i.aux
            o = np.argsort(-s0, kind='stable')[:k]
            sp[i.a:i.a + k], sp[i.a + k:i.a + 2 * k] = s0[o], o.astype(F32)
        else:
            raise NotImplementedError(op.name)
