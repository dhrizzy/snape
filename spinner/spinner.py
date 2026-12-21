"""Spinner: host runtime for Snape. Loads a compiled model image into DDR, drives the token loop through the AXI-Lite
registers of rtl/snape_axi.sv, and returns next tokens (on-chip ARGMAX images).

Devices:
  DevMem(regs_phys, img_phys, kv_phys)  ZCU102 under Linux: /dev/mem maps the AXI-Lite window and two reserved DDR
                                        buffers (reserve them in the device tree so Linux never touches them).
  RefDev()                              the bit-exact reference machine (potionmaster.ref), for testing without a board.
  FastDev()                             same program with float32 BLAS GEMVs: much faster, not bit-exact.
Usage:
  python spinner/spinner.py model.snp --tokens 17,404,999 --n 16 [--board REGS,IMG,KV] [--tokenizer hf/path]
  python spinner/spinner.py model.snp --export DIR      (for spinner/board.py on a board without numpy)
"""
import argparse
import json
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'compiler'))
from potionmaster.build import Image, W_BASE, KV_BASE   # noqa: E402

# AXI-Lite register offsets (rtl/snape_axi.sv)
CTRL, STATUS, PROG_LO, PROG_HI, REG3_LO, REG3_HI, REG4_LO, REG4_HI = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C
POS, TOKEN, NEXT_TOKEN, CYCLES, STALLS, SP_ADDR, SP_DATA = 0x20, 0x24, 0x28, 0x2C, 0x30, 0x34, 0x38


def save_image(img, path):
    """Image -> .snp (npz): regions, prog_base, base registers and compiler meta."""
    arrs = {f'r{k}': np.frombuffer(bytes(b), np.uint8) for k, (_, b) in enumerate(img.regions)}
    hdr = dict(bases=[b for b, _ in img.regions], prog_base=img.prog_base,
               regs={str(k): v for k, v in img.regs.items()}, meta=img.meta)
    np.savez(path, hdr=np.frombuffer(json.dumps(hdr, default=int).encode(), np.uint8), **arrs)


def export_image(img, d):
    """Image -> directory of raw regions + hdr.json for the stdlib-only board runner (spinner/board.py)."""
    os.makedirs(d, exist_ok=True)
    for k, (_, b) in enumerate(img.regions):
        with open(os.path.join(d, f'r{k}.bin'), 'wb') as f:
            f.write(bytes(b))
    with open(os.path.join(d, 'hdr.json'), 'w') as f:
        json.dump(dict(bases=[b for b, _ in img.regions], prog_base=img.prog_base, w_base=W_BASE, kv_base=KV_BASE,
                       regs={str(k): v for k, v in img.regs.items()}, meta=img.meta), f, default=int)


def load_image(path):
    z = np.load(path)
    hdr = json.loads(bytes(z['hdr']).decode())
    regions = [(b, z[f'r{k}'].tobytes()) for k, b in enumerate(hdr['bases'])]
    return Image(regions, hdr['prog_base'], {int(k): v for k, v in hdr['regs'].items()}, hdr['meta'])


class RefDev:
    """Reference machine behind the same interface as the board."""
    def load(self, img):
        from potionmaster.ref import Machine
        self.m = Machine(img)

    def step(self, token, pos):
        return int(self.m.run(token, pos)[0]), {}


class FastDev(RefDev):
    """Fast mode: the same program on the reference machine, but every weight matrix is dequantised once and each GEMV
    is a float32 BLAS product (no A16 activation rounding). Tokens usually match; this is not the bit-exact check."""
    def load(self, img):
        from potionmaster.ref import Machine
        from potionmaster.formats import W16, cdiv, row_bytes, unpack_rows
        cache = {}

        class Fast(Machine):
            def _gemv_y(m, i, fmt, rows, cols, base):
                W = cache.get((base, fmt, rows, cols))
                if W is None:   # shortcut: float32 copy of all weights (4x a W8 image in RAM); fp16 if that is too big
                    rb, per_lane, W = row_bytes(fmt, cols), cdiv(rows, 4), np.empty((rows, cols), np.float32)
                    for lane in range(4):
                        idx = np.arange(lane, rows, 4)
                        if len(idx):
                            u = unpack_rows(fmt, m.mem.read(base + lane * per_lane * rb, len(idx) * rb), len(idx), cols)
                            w = u if fmt == W16 else (u[0] * u[1][..., None]).reshape(len(idx), -1)
                            W[idx] = w[:, :cols]
                    cache[(base, fmt, rows, cols)] = W
                return W @ m.sp[i.b:i.b + cols]

        self.m = Fast(img)


class DevMem:
    """ZCU102: AXI-Lite registers + two physically contiguous reserved DDR buffers through /dev/mem."""
    def __init__(self, regs_phys, img_phys, kv_phys):
        self.fd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
        self.regs = mmap.mmap(self.fd, 4096, offset=regs_phys)
        self.img_phys, self.kv_phys = img_phys, kv_phys

    def _w(self, off, v):
        self.regs[off:off + 4] = int(v & 0xFFFFFFFF).to_bytes(4, 'little')

    def _r(self, off):
        return int.from_bytes(self.regs[off:off + 4], 'little')

    def load(self, img):
        for base, data in img.regions:   # weights/program region -> img buffer, KV/state region -> kv buffer
            phys = (self.kv_phys + base - KV_BASE) if base >= KV_BASE else (self.img_phys + base - W_BASE)
            page = phys & ~(mmap.PAGESIZE - 1)
            buf = mmap.mmap(self.fd, len(data) + phys - page, offset=page)
            buf[phys - page:phys - page + len(data)] = data
            buf.close()
        pb = self.img_phys + img.prog_base - W_BASE
        for off, v in ((PROG_LO, pb), (PROG_HI, pb >> 32), (REG3_LO, self.img_phys), (REG3_HI, self.img_phys >> 32),
                       (REG4_LO, self.kv_phys), (REG4_HI, self.kv_phys >> 32)):
            self._w(off, v)

    def step(self, token, pos, timeout=10.0):
        self._w(POS, pos)
        self._w(TOKEN, token)
        self._w(CTRL, 1)
        t0 = time.monotonic()
        while not self._r(STATUS) & 1:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f'token at pos {pos} did not finish (status {self._r(STATUS):#x})')
        return self._r(NEXT_TOKEN), dict(cycles=self._r(CYCLES), stalls=self._r(STALLS))


def generate(dev, img, prompt, n):
    """Feed the prompt, then n greedy tokens. Returns (generated tokens, per-token stats)."""
    assert img.meta.get('lm_argmax', True), 'Spinner needs an on-chip ARGMAX image (compile with lm_argmax=True)'
    dev.load(img)
    out, stats, nxt = [], [], None
    for pos in range(len(prompt) + n - 1):
        t = prompt[pos] if pos < len(prompt) else nxt
        nxt, st = dev.step(t, pos)
        stats.append(st)
        if pos >= len(prompt) - 1:
            out.append(nxt)
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--tokens', default='')
    ap.add_argument('--text', default='')
    ap.add_argument('--tokenizer', default='')
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--fast', action='store_true', help='fast mode (float32 GEMVs, not bit-exact)')
    ap.add_argument('--board', default='', help='REGS,IMG,KV physical addresses, e.g. 0xA0000000,0x60000000,0x70000000')
    ap.add_argument('--export', default='', help='write DIR for spinner/board.py (raw regions + hdr.json) and exit')
    a = ap.parse_args()
    img = load_image(a.image)
    if a.export:
        export_image(img, a.export)
        print(f'exported {len(img.regions)} regions to {a.export}')
        return
    tok = None
    if a.tokenizer or img.meta.get('hf'):
        from hfio import tokenizer
        tok = tokenizer(a.tokenizer or img.meta['hf'])
    prompt = tok.encode(a.text).ids if a.text else [int(x) for x in a.tokens.split(',') if x]
    dev = DevMem(*(int(x, 0) for x in a.board.split(','))) if a.board else FastDev() if a.fast else RefDev()
    t0 = time.monotonic()
    out, stats = generate(dev, img, prompt, a.n)
    dt = time.monotonic() - t0
    print(tok.decode(out) if tok else out)
    cyc = [s['cycles'] for s in stats if 'cycles' in s]
    print(f'{len(stats)} tokens in {dt:.2f}s' + (f', {sum(cyc) / len(cyc):.0f} cycles/token on chip' if cyc else ''))


if __name__ == '__main__':
    main()
