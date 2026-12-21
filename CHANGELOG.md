# Changelog

## Unreleased (2026-12-22): v3 timing-ready RTL
- Synchronous-read banked scratchpad, pipelined FP library (fdiv/fsqrt at 2 bits per stage, pipelined exp/tanh/log/softplus),
  pipelined stream lane, KV unit, VPU and a16 quantiser; `synth_design -retiming` scripts in `vivado/scripts`.
- Spec 3 v2: GEMV, W16 and KV dot sums fold into 4 interleaved partials ((p0+p1)+(p2+p3)) so the accumulator pipelines.
- Shell: exact 256-byte AXI bursts sized by the stream engine's run-length hint.
- Fix: VPU flushes its micro-op valid pipe between phases (a softmax row whose length was a multiple of 16 folded
  two stale 1.0s into the sum; this was also the Mamba-2 hybrid mismatch).
- All bit-exact: 200 random VPU instructions, 4 whole models in the core (positions 0-5) and over AXI (6 tokens each).
  Cycles/token over AXI: Llama 75-78K, Gemma 85-88K, Granite 55-58K, hybrid 101-103K (hybrid up from 85-89K:
  the scan pays pipeline latency; v3's gain is the clock, not yet measured).

## Unreleased (2026-12-09): path to the board
- `rtl/snape_axi.sv`: ZCU102 shell. Weight lanes on 4 AXI read masters (HP0-3) with credit-limited FIFOs; the
  core's same-cycle control memory port goes over AXI (HPC0) by stopping the core clock (BUFGCE) until each beat
  lands; AXI-Lite registers for start/status/bases/pos/token/next token/cycle and stall counters/scratchpad.
- `tb/test_snape_axi.py`: whole tokens through the shell with the image relocated in DDR and random AXI stalls;
  all four families (Llama, Gemma, Granite MoE, Mamba-2 hybrid) pass, 6 tokens each.
- Control port: 8-beat burst-filled line buffer, write-through (Llama stalls 10.5K -> 6-8K cycles/token).
- Control port: posted write queue (8 deep; lanes and DONE wait for it to drain). Mamba-2 hybrid 94-98K -> 85-89K cycles/token (stalls ~20K -> 11-13K); all 4 families still PASS 6/6.
- Spinner host runtime (`spinner/spinner.py`) with `.snp` image files. Real Qwen3-0.6B W8 image (806 MB,
  1,670 instr/token) through Spinner: "The capital of France is" -> " Paris. The capital of Italy is Rome".
- `compiler/pm_cli.py` JSON CLI + `app/` desktop app (Rust) for plan/compile/images.
- `vivado/scripts/build_zcu102.tcl` (block design + bitstream + XSA), not yet run.

## v0 (2026-12-06): Phase 2 complete, one design runs five model families
- Snape ISA v0.2 + bit-exact reference machine (`compiler/potionmaster/ref.py`), incl. STDOT/STUPD/STOREROW.
- Potionmaster: one decoder compiler for Llama, Qwen3, Gemma 3 (sliding window, ring-buffer KV), Granite MoE
  (on-chip top-k routing via address arithmetic) and Granite 4.0-H (Mamba-2 hybrid, NoPE attention).
- HBPrince: GGML Q4_0/Q8_0, BF16 routers, W8 SSM input projections, exact KV smoothing for the 8-bit KV cache.
- Real checkpoints vs HF (same quantised weights, W8): Gemma-3-1B, Granite-3.1-1B-A400M and Granite-4.0-H-1B 100%
  top-1 with identical generated text; SmolLM2-135M 91%, Qwen3-0.6B 89% (8-bit KV/activation precision on small
  outlier-heavy models; KV smoothing lifts Qwen3 logit cosine 0.98 -> 0.998).
- 24 unit/integration tests; first RTL block (Q4_0 x Q8_0 MAC) verified with cocotb.
