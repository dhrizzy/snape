"""Cross-check the Rust reference machine (crates/snape-core, bin snape-ref) against the Python oracle, bit for bit.

    python crates/snape-core/xcheck.py PATH/TO/snape-ref[.exe] [--ops N] [--image real.snp.npz ...]

1. ops: N random single VPU instructions (tb/test_vpu.py's generator), whole 4096-word scratchpad compared.
2. models: the tiny Llama / Gemma / Granite MoE / Mamba-2 hybrid test models (tb/test_snape_core.py), 6 tokens,
   the whole used scratchpad compared after every token.
3. --image: real compiled images, 3 tokens each, plus wall-clock time of both machines.
NaN words compare equal when both are NaN (payloads may differ between numpy and Rust).
"""
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'compiler'), str(ROOT / 'tb'), str(ROOT / 'spinner')]
from potionmaster.build import Builder        # noqa: E402
from potionmaster.isa import encode           # noqa: E402
from potionmaster.ref import Machine          # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix='xcheck_'))


def same(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    bad = (a.view(np.uint32) != b.view(np.uint32)) & ~(np.isnan(a) & np.isnan(b))
    return np.flatnonzero(bad)


def ops(exe, n):
    import test_vpu as T
    rng = random.Random(7)
    cases, want = bytearray(), []
    while len(want) < n:
        ins = T.instr(rng)
        sp = T.fill(rng, ins.op)
        m = Machine(Builder().image(0))
        m.sp[:T.SPW] = sp
        try:
            with np.errstate(all='ignore'):
                m._exec(ins)
        except ValueError:   # an invalid random instruction (e.g. top-k with k > n): the oracle rejects it too
            continue
        cases += sp.astype('<f4').tobytes() + encode(ins)
        want.append((ins, m.sp[:T.SPW].copy()))
    (TMP / 'cases.bin').write_bytes(bytes(cases))
    subprocess.run([exe, 'ops', str(TMP / 'cases.bin'), str(TMP / 'ops_out.bin')], check=True)
    got = np.fromfile(TMP / 'ops_out.bin', '<f4').reshape(n, -1)
    fails = [(ins.op.name, len(d), d[:3]) for (ins, w), g in zip(want, got) if len(d := same(g, w))]
    print(f'ops: {n - len(fails)}/{n} bit-exact' + (f'; first failures: {fails[:5]}' if fails else ''))
    return not fails


def run_image(exe, path, tokens, label):
    from spinner import load_image
    img = load_image(path)
    top = img.meta['sp_top']
    m, want, t0 = Machine(img), [], time.time()
    for pos, t in enumerate(tokens):
        m.run(t, pos)
        want.append(m.sp[:top].copy())
    t_py = time.time() - t0
    t0 = time.time()
    subprocess.run([exe, 'run', str(path), ','.join(map(str, tokens)), str(TMP / 'run_out.bin')], check=True, capture_output=True)
    t_rs = time.time() - t0
    got = np.fromfile(TMP / 'run_out.bin', '<f4').reshape(len(tokens), top)
    bad = [(pos, len(d)) for pos, (g, w) in enumerate(zip(got, want)) if len(d := same(g, w))]
    print(f'{label}: {len(tokens) - len(bad)}/{len(tokens)} positions bit-exact over {top} words; python {t_py:.2f}s, rust {t_rs:.2f}s'
          + (f'; diverged {bad}' if bad else ''))
    return not bad


def models(exe):
    import test_snape_core as T
    from spinner import save_image
    ok = True
    for model in ('llama', 'gemma', 'granite', 'hybrid'):
        img, _ = T.build(True, model)
        p = TMP / f'{model}.snp.npz'
        save_image(img, p)
        ok &= run_image(exe, p, [17, 404, 999, 3, 3, 250], f'model {model}')
    return ok


if __name__ == '__main__':
    exe = sys.argv[1]
    n = int(sys.argv[sys.argv.index('--ops') + 1]) if '--ops' in sys.argv else 2000
    ok = ops(exe, n) & models(exe)
    for k, a in enumerate(sys.argv):
        if a == '--image':
            ok &= run_image(exe, Path(sys.argv[k + 1]), [9707, 6722, 315], Path(sys.argv[k + 1]).name)
    print('ALL BIT-EXACT' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)
