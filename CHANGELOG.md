# Changelog

## v0 (2026-12-06): Phase 2 complete, one design runs five model families
- Snape ISA v0.2 + bit-exact reference machine (`compiler/potionmaster/ref.py`), incl. STDOT/STUPD/STOREROW.
- Potionmaster: one decoder compiler for Llama, Qwen3, Gemma 3 (sliding window, ring-buffer KV), Granite MoE
  (on-chip top-k routing via address arithmetic) and Granite 4.0-H (Mamba-2 hybrid, NoPE attention).
- HBPrince: GGML Q4_0/Q8_0, BF16 routers, W8 SSM input projections, exact KV smoothing for the 8-bit KV cache.
- Real checkpoints vs HF (same quantised weights, W8): Gemma-3-1B, Granite-3.1-1B-A400M and Granite-4.0-H-1B 100%
  top-1 with identical generated text; SmolLM2-135M 91%, Qwen3-0.6B 89% (8-bit KV/activation precision on small
  outlier-heavy models; KV smoothing lifts Qwen3 logit cosine 0.98 -> 0.998).
- 24 unit/integration tests; first RTL block (Q4_0 x Q8_0 MAC) verified with cocotb.
