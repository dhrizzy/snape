"""Compare the Snape reference machine with Hugging Face transformers on a real checkpoint.

    python compiler/hf_check.py HuggingFaceTB/SmolLM2-135M --gen 32

Two numbers per run, teacher-forced on HF's own greedy continuation:
  hw    top-1 agreement vs HF running the SAME quantised weights (isolates the hardware math: A8, KV8, FP32 order)
  total top-1 agreement vs HF with the original weights (adds the weight-quantisation loss)
Then the on-device greedy loop's free-running output is printed next to HF's.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from potionmaster.formats import W4, W8, W16                       # noqa: E402
from potionmaster.hbprince import fake_quant, quantised_formats     # noqa: E402
from potionmaster.models import compile_model                      # noqa: E402
from potionmaster.ref import Machine                               # noqa: E402

FMTS = {'w4': W4, 'w8': W8, 'w16': W16}


def hf_next(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0].argmax(-1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--prompt', default='The capital of France is Paris. The capital of Japan is')
    ap.add_argument('--gen', type=int, default=32)
    ap.add_argument('--fmt', choices=FMTS, default='w4')
    a = ap.parse_args()
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    cfg = model.config.to_dict()
    W = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    prompt = tok(a.prompt)['input_ids']
    with torch.no_grad():
        seq = model.generate(torch.tensor([prompt]), max_new_tokens=a.gen, do_sample=False)[0].tolist()
    ctx = len(seq) + 1
    print(f'{a.model}: {len(prompt)} prompt + {a.gen} generated tokens, weights {a.fmt}')

    want_orig = hf_next(model, seq)
    # Same model with every weight replaced by what the MPU sees after offline quantisation.
    # Setting a fresh Parameter per module also unties a tied LM head (W8 embedding, wfmt head, as on the MPU).
    for name, f in quantised_formats(W, FMTS[a.fmt]).items():
        src = W.get(name, W['model.embed_tokens.weight'])
        path, attr = name.rsplit('.', 1)
        fq = fake_quant(f, src.reshape(-1, src.shape[-1])).reshape(src.shape)   # 3-D experts: per row as well
        setattr(model.get_submodule(path), attr, torch.nn.Parameter(torch.from_numpy(fq), requires_grad=False))
    want_q = hf_next(model, seq)

    t0 = time.time()
    img = compile_model(cfg, W, ctx, wfmt=FMTS[a.fmt])
    print(f'compiled: {len(img.regions[0][1]) / 1e6:.1f} MB image, {img.meta["n_instr"]} instructions/token '
          f'({time.time() - t0:.1f} s)')
    m = Machine(img)
    got = []
    t0 = time.time()
    for pos, t in enumerate(seq):
        got += m.run(t, pos)
    dt = (time.time() - t0) / len(seq)
    hw = np.mean(np.array(got) == np.array(want_q))
    tot = np.mean(np.array(got) == np.array(want_orig))
    print(f'teacher-forced top-1 agreement: hw {hw:.3f}   total {tot:.3f}   ({dt:.2f} s/token in the reference)')

    m = Machine(img)
    for pos, t in enumerate(prompt[:-1]):
        m.run(t, pos)
    free = m.run(prompt[-1], len(prompt) - 1, n_tokens=a.gen)
    print('HF :', repr(tok.decode(seq[len(prompt):])))
    print('MPU:', repr(tok.decode(free)))
    print('first divergence at generated token',
          next((i for i, (x, y) in enumerate(zip(free, seq[len(prompt):])) if x != y), None))


if __name__ == '__main__':
    main()
