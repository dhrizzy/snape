"""Render the sprites of art.json to PNG (stdlib only): app icons and site images.

    python apps/shared/art.py OUTDIR [--scale 32]     -> OUTDIR/<name>.png, square, transparent padding
    python apps/shared/art.py --icons NAME DIR         -> the Tauri icon set (32/128/256 PNG, .ico, .icns) for NAME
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


def render_size(name, size):
    """PNG of exactly size x size: the largest whole-pixel scale that fits, centred."""
    s = ART[name]
    n = max(len(s['rows']), max(map(len, s['rows']))) + 2
    scale = max(1, size // n)
    big = render(name, scale)
    w = n * scale
    rows = _decode(big, w)
    clear = b'\0\0\0\0'
    off = (size - w) // 2
    px = [clear] * (size * size)
    for y in range(w):
        for x in range(w):
            px[(y + off) * size + x + off] = rows[y][x]
    return png(size, size, px)


def _decode(data, w):
    import zlib as z
    i, idat = 8, b''
    while i < len(data):
        n = struct.unpack('>I', data[i:i + 4])[0]
        if data[i + 4:i + 8] == b'IDAT':
            idat += data[i + 8:i + 8 + n]
        i += 12 + n
    raw = z.decompress(idat)
    return [[raw[y * (w * 4 + 1) + 1 + 4 * x: y * (w * 4 + 1) + 5 + 4 * x] for x in range(w)] for y in range(w)]


def icons(name, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    p32, p128, p256 = (render_size(name, s) for s in (32, 128, 256))
    (d / '32x32.png').write_bytes(p32)
    (d / '128x128.png').write_bytes(p128)
    (d / '128x128@2x.png').write_bytes(p256)
    (d / 'icon.png').write_bytes(p256)
    ico = struct.pack('<HHH', 0, 1, 1) + struct.pack('<BBBBHHII', 0, 0, 0, 0, 1, 32, len(p256), 22) + p256
    (d / 'icon.ico').write_bytes(ico)
    ent = lambda t, b: t + struct.pack('>I', 8 + len(b)) + b
    body = ent(b'ic07', p128) + ent(b'ic08', p256)
    (d / 'icon.icns').write_bytes(b'icns' + struct.pack('>I', 8 + len(body)) + body)


if __name__ == '__main__':
    if sys.argv[1] == '--icons':
        icons(sys.argv[2], sys.argv[3])
        sys.exit(0)
    out = Path(sys.argv[1])
    scale = int(sys.argv[sys.argv.index('--scale') + 1]) if '--scale' in sys.argv else 32
    out.mkdir(parents=True, exist_ok=True)
    for name in (k for k in ART if not k.startswith('_')):
        bad = {ch for row in ART[name]['rows'] for ch in row} - set(ART[name]['palette']) - {'.'}
        assert not bad, f'{name}: colours missing from palette: {bad}'
        (out / f'{name}.png').write_bytes(render(name, scale))
        print(out / f'{name}.png')
