"""Model image and the small assembler the model compilers share."""
from dataclasses import dataclass, field

import numpy as np

from .formats import QK, FP32, pad_to
from .hbprince import pack_rows, pack_matrix
from .isa import Op, Instr, encode
from .ref import SP_WORDS

W_BASE = 0x00_0000_0000          # PS DDR: program, weights, tables (via HP0..3)
KV_BASE = 0x10_0000_0000         # PL DDR: KV cache, recurrent state (via MIG)
R_POS, R_TOK, R_W, R_KV = 1, 2, 3, 4     # R1/R2 preset per token; R3/R4 preset by the host (REG_BASE)


@dataclass
class Image:
    regions: list                # [(base, bytes)]
    prog_base: int
    regs: dict                   # initial scalar registers
    meta: dict = field(default_factory=dict)


class Builder:
    def __init__(self):
        self.blob = bytearray()
        self.prog = []
        self.sp_top = 0

    def place(self, data, align=64):
        """Append bytes to the weight region; returns the offset from R3."""
        self.blob += bytes(pad_to(len(self.blob), align) - len(self.blob))
        off = len(self.blob)
        self.blob += data if isinstance(data, bytes) else np.asarray(data, np.uint8).tobytes()
        return off

    def table(self, rows):
        return self.place(pack_rows(FP32, rows))

    def matrix(self, fmt, w):
        return self.place(pack_matrix(fmt, w))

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

    def gemv(self, fmt, y, x, off, rows, cols, flags=0, rb=R_W):
        assert cols % QK == 0 and 0 <= off < 1 << 32
        ra, c = 0, rows
        if rows >= 1 << 18:                     # e.g. a 262144-entry vocabulary
            self.li(15, rows)
            ra, c = 15, 0
        self.emit(Op.GEMV, flags=flags | fmt << 2, aux=cols // QK, imm=off, a=y, b=x, c=c, ra=ra, rb=rb)

    def loadrow(self, fmt, dst, off, n, rb=R_W):
        self.emit(Op.LOADROW, flags=fmt << 2, imm=off, a=dst, c=n, rb=rb)

    def v(self, op, dst, s0=0, s1=0, n=1, nreg=0, aux=0):
        self.emit(op, a=dst, b=s0, c=s1, imm=n, ra=nreg, aux=aux)

    def image(self, kv_bytes, meta=None):
        self.emit(Op.HALT)
        prog = self.place(b''.join(encode(i) for i in self.prog))
        return Image([(W_BASE, bytes(self.blob)), (KV_BASE, bytes(kv_bytes))], W_BASE + prog,
                     {R_W: W_BASE, R_KV: KV_BASE}, dict(meta or {}, n_instr=len(self.prog)))
