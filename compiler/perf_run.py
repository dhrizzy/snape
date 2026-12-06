"""snape-perf runner: tokens/s of real model architectures on Snape (ZCU102 and chip configs).

    python compiler/perf_run.py [--ctx 4096] [--pos 0,1023,4095] [model ...]

Models are HF ids or config.json paths. Shapes come from instantiating the HF model on the 'meta' device (no
weights allocated); Potionmaster compiles in dry mode (layout + program, no packing); snape-perf charges cycles.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from potionmaster.formats import W4                               # noqa: E402
from potionmaster.models import compile_model                     # noqa: E402
from potionmaster.perf import ZCU102, CHIP, CHIP_AGGR, report     # noqa: E402

DEFAULT = ['HuggingFaceTB/SmolLM2-135M', 'Qwen/Qwen3-0.6B', 'unsloth/gemma-3-1b-it',
           'ibm-granite/granite-3.1-1b-a400m-instruct', 'ibm-granite/granite-4.0-h-1b']


def load_config(m):
    if m.endswith('.json'):
        raw = json.loads(Path(m).read_text())
        raw = raw.get('text_config', raw) | ({'model_type': 'gemma3_text'} if 'text_config' in raw else {})
        return AutoConfig.for_model(raw.pop('model_type'), **raw)
    c = AutoConfig.from_pretrained(m)
    return getattr(c, 'text_config', None) or c


def shapes(cfg):
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(cfg)
    zero = np.float32(0.01)
    return {k: np.broadcast_to(zero, tuple(v.shape)) for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=DEFAULT)
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--pos', default='0,1023,4095')
    ap.add_argument('--overlap', action='store_true', help='stream engine and VPU run concurrently')
    ap.add_argument('--kv8', action='store_true', help='8-bit KV cache instead of the BF16 default')
    ap.add_argument('--decoupled', action='store_true', help='run-ahead stream engine (prefetch all static fetches)')
    ap.add_argument('--sync-us', default='', help='chip only: comma list of per-layer sync+overhead times (us)')
    a = ap.parse_args()
    pos = [int(p) for p in a.pos.split(',')]
    hws = [replace(h, overlap=a.overlap, decoupled=a.decoupled) for h in (ZCU102, CHIP, CHIP_AGGR)]
    if a.sync_us:   # sensitivity sweep: chip variants with different per-layer sync cost
        hws = [replace(CHIP, overlap=a.overlap, decoupled=a.decoupled, layer_sync_s=float(s) * 1e-6,
                       name=f'chip, sync {s} us/layer')
               for s in a.sync_us.split(',')]
    for m in a.models:
        try:
            cfg = load_config(m)
            img = compile_model(cfg.to_dict(), shapes(cfg), a.ctx, wfmt=W4, dry=True, kv_fmt=0 if a.kv8 else 2)
        except Exception as e:   # unsupported family: say so and continue
            print(f'{Path(m).stem:<22} skipped: {type(e).__name__}: {str(e)[:90]}')
            continue
        name = Path(m).stem.split('_')[-1] if m.endswith('.json') else m.split('/')[-1]
        print(f'{name}: {img.meta["weight_bytes"] / 1e9:.2f} GB weights (W4), {img.meta["n_instr"]:,} instr/token')
        report(img, hws, pos, label=name[:22])


if __name__ == '__main__':
    main()
