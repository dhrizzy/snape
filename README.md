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

Target: Xilinx ZCU102 (Zynq UltraScale+ XCZU9EG). Status: Phase 2 (bit-exact reference + compiler).

| Folder | Contents |
|---|---|
| `docs/spec.md` | Architecture and ISA spec |
| `compiler/` | Potionmaster: bit-exact Snape reference (`potionmaster/ref.py`), formats, ISA encoding, HBPrince, the Llama compiler and `hf_check.py`; `pytest compiler/tests` |
| `rtl/`, `tb/` | SystemVerilog blocks and their cocotb tests |
| `vivado/` | FPGA-only sources, constraints, Tcl build scripts |
| `sim/` | Performance model (`mpu_fit.py`) and functional ISA proof (`mpu_emu.py`) on real Hugging Face configs |
| `context.md` | Project log and decisions |
