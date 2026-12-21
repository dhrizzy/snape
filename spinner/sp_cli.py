"""Spinner JSON-lines backend for the desktop app: one JSON command per stdin line, JSON events on stdout.

    {"cmd": "load", "image": "path.snp.npz", "mode": "fast" | "exact"}  -> {"loaded": ..., "meta": {...}}
    {"cmd": "gen", "text": "...", "n": 64}  -> {"tok": "text piece", "id": 17, "ms": 41.2} ... then {"done": ...}
    {"cmd": "images"}                        -> {"images": [...]}  (from $SNAPE_IMAGES)
The KV cache is kept between gen calls, so a chat continues from where it stopped. Errors -> {"error": "..."}.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
sys.path.insert(0, str(ROOT / 'spinner'))
IMAGES = Path(os.environ.get('SNAPE_IMAGES', ROOT / 'build' / 'images'))


def say(**kw):
    print(json.dumps(kw), flush=True)


def main():
    import spinner
    import hfio
    dev = img = tok = None
    pos, pending = 0, None
    for line in sys.stdin:
        try:
            c = json.loads(line)
            if c['cmd'] == 'images':
                say(images=[dict(file=p.name, path=str(p), mb=round(p.stat().st_size / 1e6, 1))
                            for p in sorted(IMAGES.glob('*.snp.npz'), key=lambda p: -p.stat().st_mtime)]
                    if IMAGES.exists() else [])
            elif c['cmd'] == 'load':
                t0 = time.time()
                img = spinner.load_image(c['image'])
                if not img.meta.get('lm_argmax', True):
                    raise ValueError('image was compiled without on-chip ARGMAX')
                dev = spinner.FastDev() if c.get('mode') == 'fast' else spinner.RefDev()
                dev.load(img)
                tok = hfio.tokenizer(c.get('tokenizer') or img.meta['hf'])
                pos, pending = 0, None
                say(loaded=Path(c['image']).name, mode=c.get('mode', 'exact'), secs=round(time.time() - t0, 1),
                    meta={k: img.meta.get(k) for k in ('arch', 'hf', 'L', 'H', 'V', 'ctx')})
            elif c['cmd'] == 'gen':
                if dev is None:
                    raise ValueError('load an image first')
                ids = tok.encode(c['text'], add_special_tokens=pos == 0).ids
                feed = ([pending] if pending is not None else []) + ids   # pending: shown but not yet in the KV
                ctx, n = img.meta.get('ctx', 0), int(c.get('n', 64))
                if not feed:
                    raise ValueError('empty prompt')
                if pos + len(feed) + n > ctx:
                    raise ValueError(f'context full ({ctx} positions); reload the image to start over')
                stops = {tok.token_to_id(s) for s in ('<|im_end|>', '<|endoftext|>', '<eos>', '</s>', '<end_of_turn>')}
                out, t_all, pending, shown = [], time.time(), None, ''
                for t in feed:
                    nxt, _ = dev.step(t, pos)
                    pos += 1
                for _ in range(n):
                    out.append(nxt)
                    text = tok.decode(out)   # decode the whole reply: multi-token characters come out whole
                    say(tok=text[len(shown):], id=nxt, pos=pos)
                    shown = text
                    if nxt in stops:
                        pending = nxt
                        break
                    t1 = time.time()
                    nxt, _ = dev.step(nxt, pos)
                    pos += 1
                    say(ms=round(1000 * (time.time() - t1), 1))
                secs = time.time() - t_all
                say(done=tok.decode(out), tokens=len(out), secs=round(secs, 2), tok_s=round(len(out) / secs, 2), pos=pos)
            else:
                raise ValueError(f"unknown cmd {c['cmd']!r}")
        except Exception as e:
            say(error=f'{type(e).__name__}: {e}')


if __name__ == '__main__':
    main()
