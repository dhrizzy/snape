"""Model-family dispatch: HF config -> compiler, and which format each weight gets."""
from .decoder import compile_decoder

# One decoder compiler; the config switches the per-family features (see decoder.py).
COMPILERS = {t: compile_decoder for t in ('llama', 'qwen3', 'qwen3_moe', 'gemma3_text', 'granitemoe',
                                         'granitemoehybrid')}


def compile_model(cfg, W, ctx, **kw):
    mt = cfg['model_type']
    if mt not in COMPILERS:
        raise NotImplementedError(f'model_type {mt!r}; supported: {sorted(COMPILERS)}')
    return COMPILERS[mt](cfg, W, ctx, **kw)

