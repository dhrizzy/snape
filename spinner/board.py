"""Spinner board runner: Python standard library only, for the ZCU102's own Linux (no numpy needed there).
Loads an image exported on the PC with `python spinner/spinner.py model.snp --export DIR`, drives rtl/snape_axi.sv
through /dev/mem and prints the generated token ids with on-chip cycles. Tokenise and detokenise on the PC.

  sudo python3 board.py DIR --regs 0xA0000000 --img 0x800000000 --kv 0x860000000 --tokens 9707,6722 --n 16
                        [--ps-setup] [--fclk 150]

--img / --kv: physical DDR that Linux does not use (boot with mem=2G: 0x8_0000_0000 and up is free on the ZCU102).
--ps-setup: only for a bitstream loaded at runtime (fpgautil) on an image whose boot firmware was built for another
design: sets the PS-PL port widths this design needs (HP0-3 + HPC0 128-bit, HPM0_FPD 128-bit). Booting from our own
XSA (its FSBL) already does this. --fclk sets PL clock 0 from IOPLL. Register map: Zynq UltraScale+ TRM / UG1087.
"""
import argparse
import json
import mmap
import os
import time

# AXI-Lite register offsets (rtl/snape_axi.sv)
CTRL, STATUS, PROG_LO, PROG_HI, REG3_LO, REG3_HI, REG4_LO, REG4_HI = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C
POS, TOKEN, NEXT_TOKEN, CYCLES, STALLS = 0x20, 0x24, 0x28, 0x2C, 0x30

AFIFM = {'HPC0': 0xFD360000, 'HP0': 0xFD380000, 'HP1': 0xFD390000, 'HP2': 0xFD3A0000, 'HP3': 0xFD3B0000}
AFI_RDCTRL, AFI_WRCTRL = 0x00, 0x14          # FABRIC_WIDTH [1:0]: 0 = 128-bit
FPD_AFI_FS = 0xFD615000                      # DW_SS0_SEL [9:8], M_AXI_HPM0_FPD width: 2 = 128-bit
PL0_REF_CTRL, IOPLL_CTRL = 0xFF5E00C0, 0xFF5E0020
PS_REF_MHZ = 33.333
CHUNK = 64 << 20


def load_export(d):
    """Exported image dir -> (header dict, [(base, bytes)])."""
    hdr = json.load(open(os.path.join(d, 'hdr.json')))
    regions = []
    for k, base in enumerate(hdr['bases']):
        with open(os.path.join(d, f'r{k}.bin'), 'rb') as f:
            regions.append((base, f.read()))
    return hdr, regions


def pl0_divisors(iopll_mhz, want_mhz):
    """Best (DIVISOR0, DIVISOR1) in 1..63 for IOPLL / (d0 * d1) ~= want."""
    return min(((d0, d1) for d0 in range(1, 64) for d1 in range(1, 64)),
               key=lambda d: (abs(iopll_mhz / (d[0] * d[1]) - want_mhz), d[1]))


class Board:
    def __init__(self, regs, img, kv, dev='/dev/mem'):
        self.fd = os.open(dev, os.O_RDWR | getattr(os, 'O_SYNC', 0))   # O_SYNC: uncached on Linux
        self.regs = mmap.mmap(self.fd, 4096, offset=regs)
        self.img, self.kv = img, kv

    def w(self, off, v):
        self.regs[off:off + 4] = (v & 0xFFFFFFFF).to_bytes(4, 'little')

    def r(self, off):
        return int.from_bytes(self.regs[off:off + 4], 'little')

    def rw32(self, phys, val=None, mask=0xFFFFFFFF):
        page = phys & ~(mmap.ALLOCATIONGRANULARITY - 1)
        m = mmap.mmap(self.fd, phys - page + 4, offset=page)
        off = phys - page
        old = int.from_bytes(m[off:off + 4], 'little')
        if val is not None:
            m[off:off + 4] = ((old & ~mask) | (val & mask)).to_bytes(4, 'little')
        m.close()
        return old

    def ps_setup(self, fclk_mhz=None):
        for name, base in AFIFM.items():
            for reg, rw in ((AFI_RDCTRL, 'RD'), (AFI_WRCTRL, 'WR')):
                old = self.rw32(base + reg, 0, 0x3)
                print(f'{name} {rw} width field {old & 3} -> 0 (128-bit)')
        old = self.rw32(FPD_AFI_FS, 2 << 8, 3 << 8)
        print(f'HPM0_FPD width field {(old >> 8) & 3} -> 2 (128-bit)')
        if not fclk_mhz:
            return None
        io = self.rw32(IOPLL_CTRL)
        iopll = PS_REF_MHZ * ((io >> 8) & 0x7F) / (2 if (io >> 16) & 1 else 1)
        d0, d1 = pl0_divisors(iopll, fclk_mhz)
        self.rw32(PL0_REF_CTRL, (1 << 24) | (d1 << 16) | (d0 << 8))           # CLKACT, IOPLL source
        got = iopll / (d0 * d1)
        print(f'PL0 clock: IOPLL {iopll:.1f} MHz / {d0} / {d1} = {got:.2f} MHz')
        return got

    def load(self, hdr, regions):
        for base, data in regions:
            phys = (self.kv + base - hdr['kv_base']) if base >= hdr['kv_base'] else (self.img + base - hdr['w_base'])
            for off in range(0, len(data), CHUNK):                  # page-aligned chunks keep each mapping small
                part = data[off:off + CHUNK]
                start = phys + off
                page = start & ~(mmap.ALLOCATIONGRANULARITY - 1)
                m = mmap.mmap(self.fd, len(part) + start - page, offset=page)
                m[start - page:start - page + len(part)] = part
                m.close()
        pb = self.img + hdr['prog_base'] - hdr['w_base']
        for off, v in ((PROG_LO, pb), (PROG_HI, pb >> 32), (REG3_LO, self.img), (REG3_HI, self.img >> 32),
                       (REG4_LO, self.kv), (REG4_HI, self.kv >> 32)):
            self.w(off, v)

    def step(self, token, pos, timeout=30.0):
        self.w(POS, pos)
        self.w(TOKEN, token)
        self.w(CTRL, 1)
        t0 = time.monotonic()
        while not self.r(STATUS) & 1:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f'token at pos {pos} did not finish (status {self.r(STATUS):#x})')
        return self.r(NEXT_TOKEN), self.r(CYCLES), self.r(STALLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image_dir')
    ap.add_argument('--regs', required=True)
    ap.add_argument('--img', required=True)
    ap.add_argument('--kv', required=True)
    ap.add_argument('--tokens', required=True, help='prompt token ids, comma separated')
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--ps-setup', action='store_true')
    ap.add_argument('--fclk', type=float, default=0, help='set PL clock 0 (MHz); also used for tok/s')
    a = ap.parse_args()
    hdr, regions = load_export(a.image_dir)
    assert hdr['meta'].get('lm_argmax', True), 'needs an on-chip ARGMAX image'
    b = Board(int(a.regs, 0), int(a.img, 0), int(a.kv, 0))
    fclk = (b.ps_setup(a.fclk or None) if a.ps_setup else None) or a.fclk
    t0 = time.monotonic()
    b.load(hdr, regions)
    print(f'loaded {sum(len(r) for _, r in regions) / 1e6:.0f} MB in {time.monotonic() - t0:.1f}s')
    prompt = [int(x) for x in a.tokens.split(',') if x]
    out, cyc, nxt = [], [], None
    t0 = time.monotonic()
    for pos in range(len(prompt) + a.n - 1):
        t = prompt[pos] if pos < len(prompt) else nxt
        nxt, c, s = b.step(t, pos)
        cyc.append((c, s))
        if pos >= len(prompt) - 1:
            out.append(nxt)
    dt = time.monotonic() - t0
    print('tokens', ','.join(map(str, out)))
    mean = sum(c for c, _ in cyc) / len(cyc)
    print(f'{len(cyc)} steps in {dt:.2f}s wall; {mean:.0f} cycles/token on chip (stalls {sum(s for _, s in cyc) / len(cyc):.0f})'
          + (f' = {fclk * 1e6 / mean:.2f} tok/s at {fclk:.1f} MHz' if fclk else ''))


if __name__ == '__main__':
    main()
