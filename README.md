# Snape

*One chip, any model.*

Snape is an open-source NPU whose headline engine is the **MPU (Model Processing Unit)**: a token-generation core that runs
dense, mixture-of-experts and Mamba-hybrid LLMs from **one hardware design**. Models are compiled images uploaded to
memory; nothing in the hardware is model-specific.

| Part | Name | Where |
|---|---|---|
| The chip (MPU RTL) | **Snape** | `rtl/`, `vivado/` |
| ISA, formats, Snape math, bit-exact reference machine | **snape-core** (Rust) | `crates/snape-core` |
| Compiler (HF model -> `.snp` image) + speed model | **Potionmaster** (Rust) | `crates/potion` |
| Quantiser (weights -> Q4_0/Q8_0/BF16, DDR packing) | **HBPrince** (Rust) | `crates/snape-core/src/hbprince.rs` |
| Host runtime / chat engine | **Spinner** (Rust) | `crates/spin` |
| HuggingFace access (config, safetensors, tokenizers) | **snape-hf** (Rust) | `crates/snape-hf` |
| Desktop apps (launcher, compiler UI, chat) | **SNAPE / Potionmaster / Spinner** | `apps/` (Tauri, link the crates above) |
| Executable spec and test oracle | Python reference | `compiler/potionmaster/`, `spinner/` |

Everything users run is Rust. The Python package is the executable specification: the Rust crates are checked
against it bit for bit (`crates/snape-core/xcheck.py`: 3000 random vector ops and whole models; `crates/potion/xcheck.py`:
identical plans and byte-identical images for SmolLM2, Qwen3, Granite MoE, Granite-4.0-H), and the RTL tests use it as
their golden model. RTL simulation runs on **Verilator** (cocotb; `SIM=icarus` still works).

| Tool | Command |
|---|---|
| Plan / compile a model | `cargo run --release -p potion -- plan Qwen/Qwen3-0.6B --fpga all` / `... compile Qwen/Qwen3-0.6B --fmt w8` |
| Chat on the reference machine | `echo '{"cmd":"load","image":"images/x.snp.npz"}' \| cargo run --release -p spin` (JSON lines) |
| Run an image, dump the scratchpad | `cargo run --release -p snape-core --bin snape-ref -- run IMAGE 17,404 out.bin` |
| RTL tests (Verilator) | `python tb/test_vpu.py`, `python tb/test_snape_core.py --hybrid` |

## Model families (bit-exact reference + Potionmaster, Phase 2)

| Family | Example | Special parts | Tiny-model test | Real checkpoint vs HF (same weights) |
|---|---|---|---|---|
| Llama | SmolLM2-135M | GQA, RoPE, SwiGLU | ✅ | W8 91%, W4 94% top-1 |
| Qwen3 | Qwen3-0.6B | per-head q/k norm | ✅ | W8 89%, W4 94% top-1 (before KV smoothing) |
| Gemma 3 | Gemma-3-1B | sliding window (ring KV), sandwich norms, GELU | ✅ | **W8 100%**, identical text |
| Granite MoE | Granite-3.1-1B-A400M | 32 experts, top-8, on-chip routing | ✅ | **W8 100%**, identical text |
| Granite 4.0-H | Granite-4.0-H-1B | Mamba-2 + NoPE attention hybrid | ✅ | **W8 100%**, identical text |

Position 0 (no attention history) matches HF to cosine 0.999999 with BF16 weights; the remaining gap is 8-bit
activation/KV precision on small models.

## RTL status (v3, SystemVerilog, each block bit-exact against the Potionmaster reference machine)

v3 is the timing-ready version: synchronous-read banked scratchpad (`rtl/spad.sv`), pipelined FP operators
(`rtl/fp_pipe.sv`, `rtl/smath_pipe.sv`, latencies in `rtl/fp_lat.svh`) and one micro-op per cycle in every unit.

| Block | File | Verified by |
|---|---|---|
| MAC block (W4/W8 x A16, exact int) | `rtl/mac_block_dot.sv` | 2,718 random/edge blocks |
| IEEE-754 FP32 mul / add / div / sqrt (RNE, subnormals) | `rtl/fp32*.sv` | 40,225 + 20,000 vectors vs numpy |
| fp16->fp32, int->fp32 converters | `rtl/fp_conv.sv` | via GEMV lane tests |
| Pipelined fadd / fmul / fdiv / fsqrt, exp / tanh / log / softplus | `rtl/fp_pipe.sv`, `rtl/smath_pipe.sv` | 1,500 inputs per unit vs the combinational versions |
| A16 activation quantiser (pipelined) | `rtl/a16_quant.sv` | 20,000 divides + 3,000 blocks vs `quant_a16` |
| Snape `exp` (fixed FP32 op sequence) | `rtl/smath_exp.sv` | 22,019 inputs vs `smath.exp` |
| Snape `log` / `softplus` | `rtl/smath_log.sv` | 12,223 / 12,023 inputs vs `smath` |
| Stream lane (real DDR layout) | `rtl/stream_lane.sv` | 600 rows; packed matrices vs reference GEMV |
| 4-lane stream engine (whole GEMV) | `rtl/stream_engine.sv` | 4 GEMVs through a random-latency memory model |
| Vector unit (19 ops incl. RMSNorm, softmax, RoPE, SwiGLU, GeGLU, top-k, softplus) | `rtl/vpu_core.sv` | 200 random instructions vs reference `_exec` |
| BF16 KV unit (store, grouped dot, combine) | `rtl/kv_unit.sv` | 40 random ops vs reference `_exec` |
| FPGA shell: AXI DDR masters (4 lanes + control), AXI-Lite registers, clock-gated stall for DDR latency | `rtl/snape_axi.sv` | tiny Llama, Gemma, Granite MoE and Mamba-2 hybrid: 6 tokens each equal the reference (v3: Llama 75-78K, Gemma 85-88K, Granite 55-58K, hybrid 101-103K cycles/token), image relocated to DDR 0x8000_0000, AXI RAM with random stalls, driven via registers |
| Whole core: sequencer + all units (GEMV W4/W8/W16, KV, rows, Mamba-2 scan) | `rtl/snape_core.sv` | tiny Llama, Gemma-style, Granite MoE and Mamba-2 hybrid: all 1003 logits bit-exact, positions 0-5 |

Tests: `tb/test_*.py` (cocotb + Icarus); run with the toolchain from `env.ps1`.

Targets: the RTL is vendor-neutral SystemVerilog for any FPGA with enough fabric, through open (Yosys + nextpnr) or vendor flows (AMD Vivado, Intel Quartus, ...); a reference board build lives in `vivado/`. Status: **v0** tagged (reference + compiler, 5 model families on real checkpoints); v1 architecture (ISA v0.3, run-ahead stream engine, A16 activations, BF16 KV) and v2 RTL in progress.

| Folder | Contents |
|---|---|
| `docs/spec.md` | Architecture and ISA spec |
| `crates/` | Rust: `snape-core` (ISA, formats, reference machine, compiler core, speed model), `snape-hf`, `potion` (compiler CLI), `spin` (chat engine) |
| `compiler/` | Python executable spec / test oracle: reference machine, formats, compiler, `hf_check.py` (vs HF transformers); `pytest compiler/tests` |
| `rtl/`, `tb/` | SystemVerilog blocks and their cocotb tests |
| `vivado/` | Reference board build for AMD Vivado (PS + 4 AXI lanes + control port -> bitstream) |
| `spinner/` | Python host runtime (spec) and `board.py`, the stdlib-only runner for an FPGA board's Linux |
| `apps/` | Desktop apps (Tauri, Windows/macOS/Linux): Launcher, Potionmaster, Spinner; shared pixel kit in `apps/shared` |
| `site/` | Project website (GitHub Pages) |
| `sim/` | Performance model (`mpu_fit.py`) and functional ISA proof (`mpu_emu.py`) on real Hugging Face configs |

## Desktop apps

Three native apps in a green-phosphor pixel style, installed from the latest GitHub Release:

- **SNAPE** (launcher): installs, updates, starts and removes the other two, per user, no admin rights.
- **Potionmaster**: pick a HuggingFace model, see weight size, instructions/token and modelled tok/s on a chosen FPGA target
  (open or vendor toolchains) and the Snape chip, compare models, compile a `.snp` image, hand it to Spinner.
- **Spinner**: chat with an image on the bit-exact reference machine (Qwen3-0.6B: ~14 tokens/s on a desktop CPU), with an
  X-ray of what the MPU did per reply (instructions, weight bytes streamed, vector work, KV rows).

| | |
|---|---|
| ![Potionmaster model browser](site/shots/potionmaster-browser.png) | ![Potionmaster Lab](site/shots/potionmaster-lab.png) |
| ![Potionmaster Compare](site/shots/potionmaster-compare.png) | ![Site: Potionmaster page](site/shots/site-potionmaster.png) |
| ![Potionmaster Cauldron](site/shots/potionmaster-cauldron.png) | ![Any panel opens big](site/shots/potionmaster-focus.png) |
| ![Spinner chat](site/shots/spinner-chat.png) | ![Spinner session opened big](site/shots/spinner-focus.png) |
| ![Launcher](site/shots/launcher.png) | ![Boot sequence](site/shots/boot.png) |
| ![Website](site/shots/site-home.png) | ![Website terminal](site/shots/site-terminal.png) |

Screenshots: the real app UIs, driven by recorded SNAPE output (`site/data`: Potionmaster plans and Qwen3-0.6B replies).

The apps link the Rust engines directly: a 2-7 MB binary each, nothing else installed, no Python. Models are read
straight from HuggingFace (`crates/snape-hf`). Installers come from `.github/workflows/apps.yml`; to build locally:
`python apps/build.py` (shared UI kit + icons), then `npx @tauri-apps/cli@2 build` inside `apps/<app>`. Images live in
the per-user `SNAPE/images` data folder.

## Licence

MIT, see [LICENSE](LICENSE). Fonts in `apps/shared/fonts` are under the SIL Open Font License.
