# Reconfigurable MPU

An open-source NPU whose headline engine is the **MPU (Model Processing Unit)**: a token-generation core that runs
dense, mixture-of-experts and Mamba-hybrid LLMs from **one hardware design**. Models are compiled images uploaded to
memory; nothing in the hardware is model-specific.

Target: Xilinx ZCU102 (Zynq UltraScale+ XCZU9EG). Status: Phase 1 (architecture spec).

| Folder | Contents |
|---|---|
| `docs/spec.md` | Architecture and ISA spec |
| `sim/` | Performance model (`mpu_fit.py`) and functional ISA proof (`mpu_emu.py`) on real Hugging Face configs |
| `context.md` | Project log and decisions |
