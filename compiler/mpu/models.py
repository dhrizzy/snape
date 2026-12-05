"""Model-family dispatch: HF config -> compiler, and which format each weight gets."""
from .formats import W8
from .llama import compile_llama

COMPILERS = {'llama': compile_llama}


def compile_model(cfg, W, ctx, **kw):
    mt = cfg['model_type']
    if mt not in COMPILERS:
        raise NotImplementedError(f'model_type {mt!r}; supported: {sorted(COMPILERS)}')
    return COMPILERS[mt](cfg, W, ctx, **kw)


def quantised_formats(W, wfmt):
    """{weight name: format} for every matrix the MPU quantises. Embeddings are W8 (one row per token);
    an untied model's lm_head and all projections use wfmt; norms stay F32."""
    out = {}
    for k, v in W.items():
        if v.ndim != 2:
            continue
        out[k] = W8 if 'embed' in k else wfmt
    out.setdefault('lm_head.weight', wfmt)      # tied models: the LM head copy still gets wfmt
    return out
