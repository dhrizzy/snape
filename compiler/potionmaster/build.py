"""Model image and the small assembler the model compilers share."""
from dataclasses import dataclass, field

import numpy as np

from .formats import QK, FP32, cdiv, pad_to, row_bytes
from .hbprince import pack_rows, pack_matrix
from .isa import Op, Instr, encode
from .ref import SP_WORDS

W_BASE = 0x00_0000_0000          # PS DDR: program, weights, tables (via HP0..3)
KV_BASE = 0x10_0000_0000         # PL DDR: KV cache, recurrent state (via MIG)
R_POS, R_TOK, R_W, R_KV = 1, 2, 3, 4     # R1/R2 preset per token; R3/R4 preset by the host (REG_BASE)
R_SEG = 13                                # weight segment base for offsets past 2 GB (Builder.seg)


@dataclass
class Image:
    regions: list                # [(base, bytes)]
    prog_base: int
    regs: dict                   # initial scalar registers
    meta: dict = field(default_factory=dict)


class Builder:
    def __init__(self, dry=False):
        """dry=True lays out the image and program from tensor shapes only (no packing, no weight bytes):
        what snape-perf needs to model 400B-parameter models on a 16 GB machine."""
        self.dry = dry
        self.blob = bytearray()
        self.size = 0
        self.prog = []
        self.sp_top = 0

    def place(self, data, align=64):
        """Append bytes (or, when dry, just reserve len(data) / an int byte count); returns the offset from R3."""
        off = pad_to(self.size, align)
        n = data if isinstance(data, int) else len(data) if isinstance(data, bytes) else np.asarray(data).size
        if not self.dry:
            self.blob += bytes(off - len(self.blob))
            self.blob += data if isinstance(data, bytes) else np.asarray(data, np.uint8).tobytes()
        self.size = off + n
        return off

    def table(self, rows):
        if self.dry:
            r2 = np.atleast_2d(rows)
            return self.place(len(r2) * row_bytes(FP32, r2.shape[1]))
        return self.place(pack_rows(FP32, rows))

    def matrix(self, fmt, w):
        if self.dry:
            return self.place(cdiv(w.shape[0], 4) * 4 * row_bytes(fmt, w.shape[1]))
        return self.place(pack_matrix(fmt, w))

    def rows(self, fmt, w):
        """Row-major image (embeddings): one row per token id."""
        if self.dry:
            return self.place(w.shape[0] * row_bytes(fmt, w.shape[1]))
        return self.place(pack_rows(fmt, w))

    def alloc(self, n):
        """Bump-allocate n scratchpad words (16-word aligned for the VPU)."""
        a = self.sp_top
        self.sp_top = pad_to(a + n, 16)
        assert self.sp_top <= SP_WORDS, 'scratchpad overflow'
        return a

    def emit(self, op, **kw):
        self.prog.append(Instr(op, **kw))

    # --- helpers that keep the field conventions in one place
    def li(self, rd, v):
        self.emit(Op.LI, ra=rd, imm=v)

    def seg(self, off):
        """(base register, imm) for weight offset `off`. imm is 32-bit, so tensors past 2 GB go through R13 =
        R_W + 1 GB-aligned segment, reloaded (3 instructions) only when the segment changes. Straight-line
        programs only: the cached segment assumes no branch skips the reload."""
        if off < 1 << 31:
            return R_W, off
        seg = off >> 30 << 30
        if getattr(self, 'cur_seg', None) != seg:
            self.li(R_SEG, seg >> 20)
            self.emit(Op.SHL, ra=R_SEG, rb=R_SEG, imm=20)
            self.emit(Op.ADD, ra=R_SEG, rb=R_SEG, c=R_W)
            self.cur_seg = seg
        return R_SEG, off - seg

    def gemv(self, fmt, y, x, off, rows, cols, flags=0, rb=None):
        assert cols % QK == 0
        rb, off = self.seg(off) if rb is None else (rb, off)
        assert 0 <= off < 1 << 32
        ra, c = 0, rows
        if rows >= 1 << 18:                     # e.g. a 262144-entry vocabulary
            self.li(15, rows)
            ra, c = 15, 0
        self.emit(Op.GEMV, flags=flags | fmt << 2, aux=cols // QK, imm=off, a=y, b=x, c=c, ra=ra, rb=rb)

    def loadrow(self, fmt, dst, off, n, rb=None):
        rb, off = self.seg(off) if rb is None else (rb, off)
        self.emit(Op.LOADROW, flags=fmt << 2, imm=off, a=dst, c=n, rb=rb)

    def v(self, op, dst, s0=0, s1=0, n=1, nreg=0, aux=0):
        self.emit(op, a=dst, b=s0, c=s1, imm=n, ra=nreg, aux=aux)

    def image(self, kv_bytes, meta=None):
        self.emit(Op.HALT)
        code = b''.join(encode(i) for i in self.prog)
        prog = self.place(code)
        meta = dict(meta or {}, n_instr=len(self.prog), weight_bytes=prog, kv_bytes=kv_bytes)
        if self.dry:   # shapes only: keep just the program bytes, at their real address
            return Image([(W_BASE + prog, code)], W_BASE + prog, {R_W: W_BASE, R_KV: KV_BASE}, meta)
        return Image([(W_BASE, bytes(self.blob)), (KV_BASE, bytes(kv_bytes))], W_BASE + prog,
                     {R_W: W_BASE, R_KV: KV_BASE}, meta)
