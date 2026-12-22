"""HuggingFace access without torch/transformers (what the desktop apps bundle): config.json, safetensors tensor
shapes (header bytes only, via HTTP range requests) and weights (BF16/F16/F32 -> float32 numpy).

Files are cached under $SNAPE_CACHE (default ~/.cache/snape/hf/<repo>/). Gated repos read $HF_TOKEN.
"""
import json
import re
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np

ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co')
CACHE = Path(os.environ.get('SNAPE_CACHE', Path.home() / '.cache' / 'snape')) / 'hf'
DT = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16, 'I64': np.int64, 'I32': np.int32, 'U8': np.uint8}


def _req(url, rng=None):
    r = urllib.request.Request(url, headers={'User-Agent': 'snape'})
    if os.environ.get('HF_TOKEN'):
        r.add_header('Authorization', f"Bearer {os.environ['HF_TOKEN']}")
    if rng:
        r.add_header('Range', f'bytes={rng[0]}-{rng[1]}')
    return urllib.request.urlopen(r, timeout=60)


def _local(repo):
    p = Path(repo)
    return p if p.is_dir() else None


def fetch(repo, name, progress=None):
    """Path of file `name` of `repo` (a local folder or an HF id), downloading it into the cache once."""
    if (d := _local(repo)) is not None:
        return d / name
    out = CACHE / repo.replace('/', '--') / name
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.part')
    with _req(f'{ENDPOINT}/{repo}/resolve/main/{name}') as r, open(tmp, 'wb') as f:
        total, done = int(r.headers.get('Content-Length') or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(name, done, total)
    tmp.replace(out)
    return out


def config(repo):
    """config.json as a dict; multimodal configs give their text_config (Gemma 3)."""
    p = Path(repo)
    raw = json.loads((p if p.suffix == '.json' else fetch(repo, 'config.json')).read_text())
    if 'text_config' in raw:
        raw = raw['text_config'] | ({'model_type': 'gemma3_text'} if raw.get('model_type') == 'gemma3' else {})
    # fields transformers derives when it loads these configs (the compiler reads the derived form)
    mt, L = raw.get('model_type'), raw.get('num_hidden_layers', 0)
    if mt == 'gemma3_text':
        pat = raw.get('sliding_window_pattern', 6)
        raw.setdefault('layer_types', ['full_attention' if (i + 1) % pat == 0 else 'sliding_attention' for i in range(L)])
        raw.setdefault('rope_parameters', {
            'sliding_attention': {'rope_type': 'default', 'rope_theta': raw.get('rope_local_base_freq', 10000.0)},
            'full_attention': {'rope_type': 'default', 'rope_theta': raw.get('rope_theta', 1e6)} | (raw.get('rope_scaling') or {})})
    if mt == 'granitemoehybrid':
        names = {'mamba': 'linear_attention', 'attention': 'full_attention'}
        raw['layer_types'] = [names.get(t, t) for t in raw.get('layer_types') or raw.get('layers_block_type') or []]
        raw.setdefault('time_step_limit', [0.0, float('inf')])
    return raw


def _shards(repo):
    try:
        idx = json.loads(fetch(repo, 'model.safetensors.index.json').read_text())
        return sorted(set(idx['weight_map'].values()))
    except Exception:
        return ['model.safetensors']


def _header(repo, shard):
    """Parsed safetensors header of one shard: from the cached file, or two small range requests."""
    if (d := _local(repo)) is not None or (CACHE / repo.replace('/', '--') / shard).exists():
        with open(fetch(repo, shard), 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            return json.loads(f.read(n)), 8 + n
    url = f'{ENDPOINT}/{repo}/resolve/main/{shard}'
    with _req(url, (0, 7)) as r:
        n = struct.unpack('<Q', r.read(8))[0]
    with _req(url, (8, 8 + n - 1)) as r:
        return json.loads(r.read()), 8 + n


def _alias(tensors, cfg):
    if 'lm_head.weight' not in tensors and 'model.embed_tokens.weight' in tensors:   # tied embeddings
        tensors['lm_head.weight'] = tensors['model.embed_tokens.weight']
    for k in [k for k in tensors if k.startswith('model.language_model.')]:           # multimodal checkpoints
        tensors['model.' + k[len('model.language_model.'):]] = tensors.pop(k)
    # per-expert checkpoint tensors (Qwen3-MoE: mlp.experts.<e>.gate_proj/up_proj/down_proj) -> the fused
    # transformers >= 5 layout the compiler reads: gate_up_proj [E, 2F, H], down_proj [E, H, F]
    groups = {}
    for k in list(tensors):
        m = re.match(r'(.*\.experts\.)(\d+)\.(gate|up|down)_proj\.weight$', k)
        if m:
            groups.setdefault(m[1], {}).setdefault(int(m[2]), {})[m[3]] = tensors.pop(k)
    for pre, ex in groups.items():
        E = len(ex)
        g0, d0 = ex[0]['gate'], ex[0]['down']
        if all(np.asarray(ex[e][p]).strides == (0, 0) for e in ex for p in ('gate', 'up', 'down')):   # shapes only
            tensors[pre + 'gate_up_proj'] = np.broadcast_to(np.float32(0.01), (E, 2 * g0.shape[0], g0.shape[1]))
            tensors[pre + 'down_proj'] = np.broadcast_to(np.float32(0.01), (E,) + d0.shape)
        else:
            tensors[pre + 'gate_up_proj'] = np.stack([np.concatenate([ex[e]['gate'], ex[e]['up']]) for e in range(E)])
            tensors[pre + 'down_proj'] = np.stack([ex[e]['down'] for e in range(E)])
    return tensors


def shapes(repo, cfg=None):
    """{name: zero-stride float32 array of the tensor's shape}: enough for a dry compile, no weights downloaded."""
    out = {}
    for s in _shards(repo):
        hdr, _ = _header(repo, s)
        for k, v in hdr.items():
            if k != '__metadata__':
                out[k] = np.broadcast_to(np.float32(0.01), tuple(v['shape']))
    return _alias(out, cfg)


def weights(repo, progress=None):
    """{name: float32 array}: every tensor of the checkpoint, downloading the shards if needed."""
    out = {}
    for s in _shards(repo):
        path = fetch(repo, s, progress)
        hdr, off = _header(repo, s)
        buf = np.memmap(path, np.uint8, 'r')
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            a, b = v['data_offsets']
            x = buf[off + a:off + b].view(DT[v['dtype']]).reshape(v['shape'])
            out[k] = (x.astype(np.uint32) << 16).view(np.float32) if v['dtype'] == 'BF16' else x.astype(np.float32)
    return _alias(out, None)


def tokenizer(repo):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(fetch(repo, 'tokenizer.json')))
    return t if hasattr(t, 'encode') else t.compile()   # tokenizers >= 1.0 encodes through a CompiledTokenizer


if __name__ == '__main__':   # self-check of the BF16 widening and header parsing on a synthetic file
    import tempfile
    d = Path(tempfile.mkdtemp())
    x = np.array([[1.0, -2.5], [3.0e-3, 65504.0]], np.float32)
    bf = (x.view(np.uint32) >> 16).astype(np.uint16)
    h = json.dumps({'model.embed_tokens.weight': {'dtype': 'BF16', 'shape': [2, 2], 'data_offsets': [0, 8]}}).encode()
    (d / 'model.safetensors').write_bytes(struct.pack('<Q', len(h)) + h + bf.tobytes())
    w = weights(str(d))
    assert np.array_equal(w['lm_head.weight'], (bf.astype(np.uint32) << 16).view(np.float32)), w
    assert shapes(str(d))['model.embed_tokens.weight'].shape == (2, 2)
    e = {f'model.layers.0.mlp.experts.{i}.{p}_proj.weight': np.full((3, 2) if p != 'down' else (2, 3), i + 1, np.float32) for i in range(2) for p in ('gate', 'up', 'down')}
    f = _alias(e, None)
    assert f['model.layers.0.mlp.experts.gate_up_proj'].shape == (2, 6, 2) and f['model.layers.0.mlp.experts.down_proj'].shape == (2, 2, 3)
    assert f['model.layers.0.mlp.experts.gate_up_proj'][1].min() == 2
    print('hfio self-check ok')
