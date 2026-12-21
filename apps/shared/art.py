"""Render the sprites of art.json to PNG (stdlib only): app icons and site images.

    python apps/shared/art.py OUTDIR [--scale 32]     -> OUTDIR/<name>.png, square, transparent padding
"""
import json
import struct
import sys
import zlib
from pathlib import Path

ART = json.loads((Path(__file__).parent / 'art.json').read_text())


def rgba(c):
    return bytes(int(c[i:i + 2], 16) for i in (1, 3, 5)) + b'\xff'


def png(w, h, px):
    raw = b''.join(b'\0' + b''.join(px[y * w:(y + 1) * w]) for y in range(h))
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)) + \
        chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')


def render(name, scale=32, pad=1):
    s = ART[name]
    rows, pal = s['rows'], s['palette']
    n = max(len(rows), max(map(len, rows))) + 2 * pad          # square canvas, sprite centred
    clear = b'\0\0\0\0'
    grid = [[clear] * n for _ in range(n)]
    oy, ox = (n - len(rows)) // 2, (n - max(map(len, rows))) // 2
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != '.':
                grid[oy + y][ox + x] = rgba(pal[ch])
    px = [grid[y // scale][x // scale] for y in range(n * scale) for x in range(n * scale)]
    return png(n * scale, n * scale, px)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    scale = int(sys.argv[sys.argv.index('--scale') + 1]) if '--scale' in sys.argv else 32
    out.mkdir(parents=True, exist_ok=True)
    for name in (k for k in ART if not k.startswith('_')):
        bad = {ch for row in ART[name]['rows'] for ch in row} - set(ART[name]['palette']) - {'.'}
        assert not bad, f'{name}: colours missing from palette: {bad}'
        (out / f'{name}.png').write_bytes(render(name, scale))
        print(out / f'{name}.png')
