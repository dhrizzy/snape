"""Model-family dispatch: HF config -> compiler, and which format each weight gets."""
from .llama import compile_llama

COMPILERS = {'llama': compile_llama}


def compile_model(cfg, W, ctx, **kw):
    mt = cfg['model_type']
    if mt not in COMPILERS:
        raise NotImplementedError(f'model_type {mt!r}; supported: {sorted(COMPILERS)}')
    return COMPILERS[mt](cfg, W, ctx, **kw)

