"""MPU v1 instruction encoding (docs/spec.md section 6). Shared by the compiler, the reference and RTL decoder tests.

128-bit word, little-endian in DDR:
  [127:120] op  [119:112] flags  [111:96] aux  [95:64] imm  [63:46] a  [45:28] b  [27:10] c  [9:6] ra  [5:2] rb  [1:0] 0

Per-op meaning of the fields:
  GEMV     y=a x=b rows=c+R[ra] cols=aux*32 addr=R[rb]+imm  flags: ACC, ARGMAX, fmt<<2
  KVDOT    y=a q=b n=c+R[ra] hd=aux*32 row0=R[rb]+imm         y[j] = K_j . q
  KVAXPY   y=a p=b n=c+R[ra] hd=aux*32 row0=R[rb]+imm         y = sum_j p[j] V_j
  KVSTORE  src=b hd=aux*32 row=R[rb]+imm
  LOADROW  dst=a n=c+R[ra] addr=R[rb]+imm  flags: fmt<<2      (dequantised to F32)
  STOREROW src=b n=c+R[ra] addr=R[rb]+imm                     (F32 row back to DDR, e.g. Mamba conv state)
  STDOT    y=a x=b S at R[rb]+imm, rows=aux[7:0]*16 cols=aux[15:8]*16 (F32 row-major)
           flags bit0 = 0: y[i] = sum_j S[i,j] x[j]   1: y[j] = sum_i x[i] S[i,j]
  STUPD    S at R[rb]+imm, rows/cols as STDOT: S[i,j] = sp[a] * S[i,j] + u[i] * w[j],  u=b w=c
  VPU      dst=a src0=b src1=c n=imm+R[ra] aux=k (topk)
  scalar   R[ra] = f(R[rb], R[c & 15], sext(imm));  LDS/STS use scratch word a
  LOOP     R[ra] -= 1; if R[ra] != 0: pc = imm        BNZ: if R[ra] != 0: pc = imm
Counts are "static part + register", so a count can depend on POS (R1) without self-modifying code.

v0.3 (fused, row-batched; each = the exact micro-op sequence it replaces, so results are bit-identical):
  KVDOT/KVAXPY  aux[7:0] = hd/32, aux[11:8] = g-1: one K/V read serves g query heads (GQA); head h's
                scores/probs live at y/p + h * pad16(n)
  VNORM    y=a x=b w=c n=imm[17:0]+R[ra] rows=aux; param words [1/n, eps] at imm[31:18]*16   (RMSNorm)
  VSOFTMAX y=a x=b n=imm[17:0]+R[ra] rows=aux, row stride pad16(n); flags bit0: scale by word c first
  VROPE    x=a (in place) table=b ([cos | sin, rotate-half sign folded]) n=hd rows=aux
  VSWIGLU  y=a g=b u=c n        y = silu(g) * u          VGEGLU  y = gelu_tanh(g) * u
  STSCAN   y=a x=b B|C=c heads=flags, dt at R[ra], dA at R[ra]+heads; per head: u = x_h*dt_h,
           S_h = dA_h S_h + u B^T, y_h = S_h C  (one read + one write of the state; shape in aux as STDOT)
"""
from dataclasses import dataclass, fields
from enum import IntEnum

LAYOUT = {'op': (120, 8), 'flags': (112, 8), 'aux': (96, 16), 'imm': (64, 32),
          'a': (46, 18), 'b': (28, 18), 'c': (10, 18), 'ra': (6, 4), 'rb': (2, 4)}
ACC, ARGMAX = 1, 2               # GEMV flag bits; flags[3:2] = format (formats.W4..FP32)
SCALE = 16                       # GEMV v0.3: y += word[R[ra]] * (W x)  (MoE expert combine); rows = c


class Op(IntEnum):
    NOP = 0x00; HALT = 0x01; WAIT = 0x02; MARK = 0x03; LOOP = 0x04; BNZ = 0x05
    LI = 0x08; ADDI = 0x09; ADD = 0x0A; MUL = 0x0B; SHL = 0x0C; ANDI = 0x0D; MINI = 0x0E; LDS = 0x0F; STS = 0x10
    GEMV = 0x20; KVDOT = 0x21; KVAXPY = 0x22; KVSTORE = 0x23; STDOT = 0x24; STUPD = 0x25; LOADROW = 0x26
    STOREROW = 0x27; STSCAN = 0x28
    VNORM = 0x50; VSOFTMAX = 0x51; VROPE = 0x52; VSWIGLU = 0x53; VGEGLU = 0x54     # v0.3 fused, row-batched
    VADD = 0x40; VMUL = 0x41; VSCALE = 0x42; VEXP = 0x43; VSIGMOID = 0x44; VTANH = 0x45; VSOFTPLUS = 0x46
    VCLAMP = 0x47; VSUM = 0x48; VMAX = 0x49; VRSQRT = 0x4A; VRECIP = 0x4B; VTOPK = 0x4C; VGATHER = 0x4D
    VMOV = 0x4E; VBCAST = 0x4F


@dataclass
class Instr:
    op: Op
    flags: int = 0
    aux: int = 0
    imm: int = 0
    a: int = 0
    b: int = 0
    c: int = 0
    ra: int = 0
    rb: int = 0


def encode(ins):
    w = 0
    for f in fields(Instr):
        lsb, width = LAYOUT[f.name]
        v = int(getattr(ins, f.name))
        if f.name == 'imm':
            v &= 0xFFFFFFFF          # signed immediates are stored two's complement
        if not 0 <= v < 1 << width:
            raise ValueError(f'{ins}: field {f.name}={v} does not fit {width} bits')
        w |= v << lsb
    return w.to_bytes(16, 'little')


def decode(raw):
    w = int.from_bytes(bytes(raw), 'little')
    v = {f: (w >> lsb) & ((1 << width) - 1) for f, (lsb, width) in LAYOUT.items()}
    v['op'] = Op(v['op'])
    return Instr(**v)


def sext32(v):
    return v - (1 << 32) if v & (1 << 31) else v
