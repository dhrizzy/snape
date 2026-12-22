"""Cross-check the Rust compiler (crates/potion) against the Python one (compiler/pm_cli.py).

    python crates/potion/xcheck.py POTION_EXE SNAPE_REF_EXE [model ...]

plan: instruction count, weight bytes and every modelled tok/s (all FPGA targets + chips) must be equal.
compile (W4, ctx 128): the images must be byte-identical; if not (Gemma 3 places its two RoPE tables in a
different order in Python, which follows set iteration), both images are run on the reference machine for 4
tokens and every logit buffer must match.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'compiler'), str(ROOT / 'spinner')]
MODELS = ['HuggingFaceTB/SmolLM2-135M', 'Qwen/Qwen3-0.6B', 'unsloth/gemma-3-1b-it',
          'ibm-granite/granite-3.1-1b-a400m-instruct', 'ibm-granite/granite-4.0-h-1b']


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})})
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    potion, ref = sys.argv[1], sys.argv[2]
    models = sys.argv[3:] or MODELS
    tmp = Path(tempfile.mkdtemp(prefix='xpotion_'))
    ok = True
    for m in models:
        a = run([sys.executable, str(ROOT / 'compiler' / 'pm_cli.py'), 'plan', m, '--ctx', '8192', '--fpga', 'all'])
        b = run([potion, 'plan', m, '--ctx', '8192', '--fpga', 'all'])
        same = a.get('instr') == b.get('instr') and a.get('weight_gb') == b.get('weight_gb') and \
            [(r['hw'], r['pos'], r['tok_s']) for r in a['perf']] == [(r['hw'], r['pos'], r['tok_s']) for r in b['perf']]
        print(f'{m}: plan {"SAME" if same else "DIFF"} (instr {a.get("instr")}/{b.get("instr")}, {len(a["perf"])} perf rows)')
        if not same:
            print('   py', json.dumps(a)[:300]); print('   rs', json.dumps(b)[:300])
        ok &= same
        pa, pb = tmp / 'py', tmp / 'rs'
        ca = run([sys.executable, str(ROOT / 'compiler' / 'pm_cli.py'), 'compile', m, '--fmt', 'w4', '--ctx', '128'], {'SNAPE_IMAGES': str(pa)})
        cb = run([potion, 'compile', m, '--fmt', 'w4', '--ctx', '128'], {'SNAPE_IMAGES': str(pb)})
        if 'error' in ca or 'error' in cb:
            print('   compile error', ca, cb); ok = False; continue
        za, zb = np.load(pa / ca['file']), np.load(pb / cb['file'])
        regions = [k for k in za.files if k != 'hdr']
        exact = all(np.array_equal(za[k], zb[k]) for k in regions)
        if exact:
            print(f'   compile: images byte-identical ({ca["mb"]} MB, {ca["instr"]} instr)')
            continue
        toks = '9707,6722,315,2'
        outs = []
        for p in (pa / ca['file'], pb / cb['file']):
            subprocess.run([ref, 'run', str(p), toks, str(tmp / 'o.bin')], check=True, capture_output=True)
            outs.append(np.fromfile(tmp / 'o.bin', '<f4'))
        hdr = json.loads(bytes(za['hdr']).decode())['meta']
        top, lg = hdr['sp_top'], hdr['logits']
        la = outs[0].reshape(4, -1)[:, lg:lg + 2]
        lb = outs[1].reshape(4, -1)[:, lg:lg + 2]
        same_run = np.array_equal(la.view(np.uint32), lb.view(np.uint32))
        print(f'   compile: bytes differ (layout order), run-equivalent: {"YES" if same_run else "NO"} (argmax {la[:, 1].astype(int).tolist()} / {lb[:, 1].astype(int).tolist()})')
        ok &= same_run
    print('POTION MATCHES PYTHON' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
