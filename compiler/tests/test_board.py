"""spinner/board.py (stdlib-only board runner): export -> load parity, region placement through a file standing in
for /dev/mem, and the PL clock divisor search."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'spinner'))
from spinner import export_image                                # noqa: E402
from board import Board, load_export, pl0_divisors, PROG_LO, REG3_LO, REG4_LO   # noqa: E402
from potionmaster.decoder import compile_decoder               # noqa: E402
from test_decoder import CFG, random_weights                    # noqa: E402


def test_export_load_and_place(tmp_path):
    img = compile_decoder(CFG, random_weights(CFG), 16, lm_argmax=True)
    export_image(img, tmp_path / 'm')
    hdr, regions = load_export(tmp_path / 'm')
    assert hdr['prog_base'] == img.prog_base and [b for b, _ in regions] == [b for b, _ in img.regions]
    assert [bytes(d) for _, d in regions] == [bytes(d) for _, d in img.regions]
    mem = tmp_path / 'mem.bin'                                   # stands in for /dev/mem: regs, img, kv windows
    regs, imgp, kvp = 0x0, 0x10000, 0x800000
    with open(mem, 'wb') as f:
        f.truncate(kvp + 0x800000)
    b = Board(regs, imgp, kvp, dev=str(mem))
    b.load(hdr, regions)
    assert b.r(PROG_LO) == imgp + img.prog_base - hdr['w_base'] and b.r(REG3_LO) == imgp and b.r(REG4_LO) == kvp
    b.regs.close()
    os.close(b.fd)
    raw = mem.read_bytes()
    for base, data in regions:
        phys = kvp + base - hdr['kv_base'] if base >= hdr['kv_base'] else imgp + base - hdr['w_base']
        assert raw[phys:phys + len(data)] == data


def test_pl0_divisors():
    d0, d1 = pl0_divisors(1500.0, 150.0)
    assert abs(1500.0 / (d0 * d1) - 150.0) < 1e-9
    d0, d1 = pl0_divisors(1499.985, 100.0)
    assert d0 * d1 == 15
