# Reconfigurable MPU

An open-source NPU whose headline engine is the **MPU (Model Processing Unit)**: a token-generation core that runs
dense, mixture-of-experts and Mamba-hybrid LLMs from **one hardware design**. Models are compiled images uploaded to
memory; nothing in the hardware is model-specific.

Target: Xilinx ZCU102 (Zynq UltraScale+ XCZU9EG). Status: Phase 2 (bit-exact reference + compiler).

| Folder | Contents |
|---|---|
| `docs/spec.md` | Architecture and ISA spec |
| `compiler/` | Bit-exact reference machine (`mpu/ref.py`), formats, ISA encoding and the Llama compiler; `pytest compiler/tests` |
| `rtl/`, `tb/` | SystemVerilog blocks and their cocotb tests |
| `vivado/` | FPGA-only sources, constraints, Tcl build scripts |
| `sim/` | Performance model (`mpu_fit.py`) and functional ISA proof (`mpu_emu.py`) on real Hugging Face configs |
| `context.md` | Project log and decisions |
