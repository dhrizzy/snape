# Snape

*One chip, any model.*

Snape is an open-source NPU whose headline engine is the **MPU (Model Processing Unit)**: a token-generation core that runs
dense, mixture-of-experts and Mamba-hybrid LLMs from **one hardware design**. Models are compiled images uploaded to
memory; nothing in the hardware is model-specific.

| Part | Name | Where |
|---|---|---|
| The chip (MPU RTL) | **Snape** | `rtl/`, `vivado/` |
| Compiler (HF model -> `.mpub` image) | **Potionmaster** | `compiler/potionmaster/` |
| Quantiser (weights -> Q4_0/Q8_0/BF16, DDR packing) | **HBPrince** | `compiler/potionmaster/hbprince.py` |
| Host runtime (loads images, runs the token loop) | **Spinner** | planned |

## Model families (bit-exact reference + Potionmaster, Phase 2)

| Family | Example | Special parts | Tiny-model test | Real checkpoint vs HF (same weights) |
|---|---|---|---|---|
| Llama | SmolLM2-135M | GQA, RoPE, SwiGLU | ✅ | W8 91%, W4 94% top-1 |
| Qwen3 | Qwen3-0.6B | per-head q/k norm | ✅ | W8 89%, W4 94% top-1 (before KV smoothing) |
| Gemma 3 | Gemma-3-1B | sliding window (ring KV), sandwich norms, GELU | ✅ | **W8 100%**, identical text |
| Granite MoE | Granite-3.1-1B-A400M | 32 experts, top-8, on-chip routing | ✅ | **W8 100%**, identical text |
| Granite 4.0-H | Granite-4.0-H-1B | Mamba-2 + NoPE attention hybrid | ✅ | **W8 100%**, identical text |

Position 0 (no attention history) matches HF to cosine 0.999999 with BF16 weights; the remaining gap is 8-bit
activation/KV precision on small models (see `context.md`).

Target: Xilinx ZCU102 (Zynq UltraScale+ XCZU9EG). Status: **v0**: Phase 2 complete (bit-exact reference + compiler, 5 model families on real checkpoints).

| Folder | Contents |
|---|---|
| `docs/spec.md` | Architecture and ISA spec |
| `compiler/` | Potionmaster: bit-exact Snape reference (`potionmaster/ref.py`), formats, ISA encoding, HBPrince, the Llama compiler and `hf_check.py`; `pytest compiler/tests` |
| `rtl/`, `tb/` | SystemVerilog blocks and their cocotb tests |
| `vivado/` | FPGA-only sources, constraints, Tcl build scripts |
| `sim/` | Performance model (`mpu_fit.py`) and functional ISA proof (`mpu_emu.py`) on real Hugging Face configs |
| `context.md` | Project log and decisions |
