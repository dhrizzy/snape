"""Potionmaster JSON CLI: the backend of the desktop app (app/). Every command prints one JSON object on stdout.

    python compiler/pm_cli.py plan    <hf-id | config.json> [--fmt w4|w8|w16] [--ctx N] [--kv8]
    python compiler/pm_cli.py compile <hf-id>               [--fmt ...] [--ctx N]    -> build/images/*.snp.npz
    python compiler/pm_cli.py images
Errors print {"error": "..."} and exit 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'compiler'))
sys.path.insert(0, str(ROOT / 'spinner'))
IMAGES = ROOT / 'build' / 'images'


def plan(model, ctx, fmt, kv8):
    from perf_run import load_config, shapes
    from hf_check import FMTS
    from potionmaster.models import compile_model, COMPILERS
    from potionmaster.perf import ZCU102, CHIP, CHIP_AGGR, report
    cfg = load_config(model)
    d = cfg.to_dict()
    if d.get('model_type') not in COMPILERS:
        raise ValueError(f"model_type {d.get('model_type')!r} not supported yet; supported: {sorted(COMPILERS)}")
    t0 = time.time()
    img = compile_model(d, shapes(cfg), ctx, wfmt=FMTS[fmt], dry=True, kv_fmt=0 if kv8 else 2)
    rows = []
    for hw, pos, cyc, busy in report(img, (ZCU102, CHIP, CHIP_AGGR), sorted({0, ctx - 1})):
        tot = sum(busy.values()) or 1
        rows.append(dict(hw=hw.name, pos=pos, tok_s=round(hw.f_hz / cyc, 1), cycles=int(cyc),
                         busy={k: round(100 * v / tot, 1) for k, v in sorted(busy.items(), key=lambda kv: -kv[1])[:6]}))
    return dict(model=model, family=d['model_type'], layers=d.get('num_hidden_layers'), hidden=d.get('hidden_size'),
                experts=d.get('num_experts') or d.get('num_local_experts'), fmt=fmt, ctx=ctx,
                weight_gb=round(img.meta['weight_bytes'] / 1e9, 3), instr=img.meta['n_instr'],
                kv_mb=round(img.meta['kv_bytes'] / 1e6, 1) if isinstance(img.meta.get('kv_bytes'), int) else None,
                secs=round(time.time() - t0, 2), perf=rows)


def compile_real(model, ctx, fmt):
    import torch
    from transformers import AutoModelForCausalLM
    from hf_check import FMTS
    from potionmaster.models import compile_model
    from spinner import save_image
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
    W = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    img = compile_model(m.config.to_dict(), W, ctx, wfmt=FMTS[fmt], lm_argmax=True)
    img.meta['lm_argmax'] = True
    IMAGES.mkdir(parents=True, exist_ok=True)
    out = IMAGES / f"{model.replace('/', '_')}_{fmt}_ctx{ctx}.snp.npz"
    save_image(img, out)
    return dict(file=out.name, mb=round(out.stat().st_size / 1e6, 1), instr=img.meta['n_instr'],
                secs=round(time.time() - t0, 1))


def images():
    return [dict(file=p.name, mb=round(p.stat().st_size / 1e6, 1), when=time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime)))
            for p in sorted(IMAGES.glob('*.snp.npz'), key=lambda p: -p.stat().st_mtime)] if IMAGES.exists() else []



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'compile', 'images'])
    ap.add_argument('model', nargs='?', default='')
    ap.add_argument('--fmt', choices=['w4', 'w8', 'w16'], default='w4')
    ap.add_argument('--ctx', type=int, default=2048)
    ap.add_argument('--kv8', action='store_true')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'images':
            out = images()
        elif not a.model or not 1 <= a.ctx <= 1 << 20:
            raise ValueError('need a model id/config and 1 <= ctx <= 1048576')
        elif a.cmd == 'plan':
            out = plan(a.model, a.ctx, a.fmt, a.kv8)
        else:
            out = compile_real(a.model, a.ctx, a.fmt)
    except Exception as e:
        print(json.dumps({'error': f'{type(e).__name__}: {e}'}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
