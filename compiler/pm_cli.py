"""Potionmaster JSON CLI: the backend of the desktop app (app/). Every command prints one JSON object on stdout.

    python compiler/pm_cli.py plan    <hf-id> [--fmt w4|w8|w16] [--ctx N] [--kv8]
    python compiler/pm_cli.py compile <hf-id> [--fmt ...] [--ctx N]       -> $SNAPE_IMAGES (default build/images)
    python compiler/pm_cli.py images
compile also prints {"progress": file, "done": bytes, "total": bytes} lines while downloading.
Errors print {"error": "..."} and exit 1. No torch/transformers: models are read by compiler/hfio.py.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FMTS = {'w4': 0, 'w8': 1, 'w16': 2}
sys.path.insert(0, str(ROOT / 'compiler'))
sys.path.insert(0, str(ROOT / 'spinner'))
IMAGES = Path(os.environ.get('SNAPE_IMAGES', ROOT / 'build' / 'images'))


def plan(model, ctx, fmt, kv8, fpga='zynqmp'):
    import hfio
    from potionmaster.models import compile_model, COMPILERS
    from potionmaster.perf import FPGAS, CHIP, CHIP_AGGR, report
    if model.endswith('.json'):   # bare config (sim/configs): shapes need transformers' meta device (dev installs only)
        from perf_run import load_config, shapes
        cfg = load_config(model)
        d, W = cfg.to_dict(), shapes(cfg)
    else:
        d, W = hfio.config(model), hfio.shapes(model)
    if d.get('model_type') not in COMPILERS:
        raise ValueError(f"model_type {d.get('model_type')!r} not supported yet; supported: {sorted(COMPILERS)}")
    t0 = time.time()
    img = compile_model(d, W, ctx, wfmt=FMTS[fmt], dry=True, kv_fmt=0 if kv8 else 2)
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):   # report() prints a table; stdout carries only JSON
        fp = list(FPGAS.values()) if fpga == 'all' else [FPGAS[fpga]]
        res = report(img, (*fp, CHIP, CHIP_AGGR), sorted({0, ctx - 1}))
    for hw, pos, cyc, busy in res:
        tot = sum(busy.values()) or 1
        rows.append(dict(hw=hw.name, chip=hw.name.startswith('Snape chip'), pos=pos, tok_s=round(hw.f_hz / cyc, 1), cycles=int(cyc),
                         busy={k: round(100 * v / tot, 1) for k, v in sorted(busy.items(), key=lambda kv: -kv[1])[:6]}))
    return dict(model=model, family=d['model_type'], layers=d.get('num_hidden_layers'), hidden=d.get('hidden_size'),
                experts=d.get('num_experts') or d.get('num_local_experts'), fmt=fmt, ctx=ctx,
                weight_gb=round(img.meta['weight_bytes'] / 1e9, 3), instr=img.meta['n_instr'],
                kv_mb=round(img.meta['kv_bytes'] / 1e6, 1) if isinstance(img.meta.get('kv_bytes'), int) else None,
                secs=round(time.time() - t0, 2), perf=rows)


def compile_real(model, ctx, fmt):
    import hfio
    from potionmaster.models import compile_model
    from spinner import save_image
    t0 = time.time()
    say = lambda f, done, total: print(json.dumps(dict(progress=f, done=done, total=total)), flush=True)
    W = hfio.weights(model, say)
    hfio.fetch(model, 'tokenizer.json')   # Spinner needs it next to the cached weights
    print(json.dumps(dict(progress='compiling', done=0, total=0)), flush=True)
    img = compile_model(hfio.config(model), W, ctx, wfmt=FMTS[fmt], lm_argmax=True)
    img.meta['lm_argmax'], img.meta['hf'] = True, model
    IMAGES.mkdir(parents=True, exist_ok=True)
    name = Path(model).name if Path(model).is_dir() else model.replace('/', '_')   # local folder: its own name
    out = IMAGES / f"{name}_{fmt}_ctx{ctx}.snp.npz"
    save_image(img, out)
    return dict(file=out.name, mb=round(out.stat().st_size / 1e6, 1), instr=img.meta['n_instr'],
                secs=round(time.time() - t0, 1))


def images():
    return [dict(file=p.name, mb=round(p.stat().st_size / 1e6, 1), when=time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime)))
            for p in sorted(IMAGES.glob('*.snp.npz'), key=lambda p: -p.stat().st_mtime)] if IMAGES.exists() else []



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'compile', 'images', 'fpgas'])
    ap.add_argument('model', nargs='?', default='')
    ap.add_argument('--fmt', choices=['w4', 'w8', 'w16'], default='w4')
    ap.add_argument('--ctx', type=int, default=2048)
    ap.add_argument('--kv8', action='store_true')
    ap.add_argument('--fpga', default='zynqmp', help='FPGA target key (potionmaster.perf.FPGAS) or all')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'images':
            out = images()
        elif a.cmd == 'fpgas':
            from potionmaster.perf import FPGAS
            out = [dict(key=k, name=h.name, open='open:' in h.name) for k, h in FPGAS.items()]
        elif not a.model or not 1 <= a.ctx <= 1 << 20:
            raise ValueError('need a model id/config and 1 <= ctx <= 1048576')
        elif a.cmd == 'plan':
            out = plan(a.model, a.ctx, a.fmt, a.kv8, a.fpga)
        else:
            out = compile_real(a.model, a.ctx, a.fmt)
    except Exception as e:
        print(json.dumps({'error': f'{type(e).__name__}: {e}'}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
