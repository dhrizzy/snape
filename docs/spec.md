# MPU v1 architecture spec (ZCU102 edition), draft 0.1

Status: draft for review. Items marked **[OPEN]** are decided in Phase 2/3. Numbers marked *(verify)* come from memory of
vendor docs and must be checked against UG1182/UG1085 before RTL depends on them.

## 1. Purpose and scope

The MPU (Model Processing Unit) is a token-generation engine that runs **any** decoder LLM from one hardware design.
A model is a compiled image (weights + a per-token program) uploaded to DRAM; nothing in the hardware is model-specific.
The v1 target is the Xilinx ZCU102 (XCZU9EG). The NPU wrapper adds a prompt-processing array (Phase 6, spec later).

v1 must run, on one bitstream: dense GQA transformers (Llama, Qwen3, TinyLlama), sliding-window + GeGLU (Gemma 3),
MoE (Granite MoE), and Mamba-2 hybrids (Granite 4.0-H). Batch size 1, greedy decoding on-device.

Non-goals for v1: multi-user batching, sparse (top-k) attention, speculative decoding, MLA, multi-die sync.

## 2. Top level

```
 PS (4x A53, Linux)                         PL (MPU @ 250 MHz target)
 ┌───────────────┐  AXI-Lite (regs, IRQ)   ┌──────────────────────────────────────────────┐
 │ runtime + app │────────────────────────▶│ Sequencer + scalar unit + perf counters      │
 └───────┬───────┘                         │   │ issues                                   │
         │                                 │   ▼                                          │
 PS DDR4 4 GB ◀── HP0..HP3 (4x128-bit) ────│ Stream engine ─▶ MAC array (4 lanes)         │
 (program, weights, tables)                │                  VPU (16 x FP32)             │
 PL DDR4 512 MB ◀── MIG ───────────────────│ KV / state port  Scratchpad (1 MB, FP32)     │
 (KV cache, recurrent state)               └──────────────────────────────────────────────┘
```

| Interface | Width / rate | Use |
|---|---|---|
| S_AXI_LITE (from PS) | 32-bit | Control/status registers, counters |
| M_AXI_HP0..3 (to PS DDR) | 128-bit each, 4 GB/s each @250 MHz | Weight streams, one lane per port |
| PL DDR4 via MIG | 16-bit DDR4-2400, ~4.8 GB/s *(verify)* | KV cache and recurrent state |
| IRQ to PS | 1 | HALT / error |

Peak PS DDR4 bandwidth is ~17–19 GB/s *(verify)*; Phase 0 measures the real figure with a traffic bitstream.

## 3. Number formats

| Name | Encoding | Used for |
|---|---|---|
| W4 | GGML **Q4_0** semantics: block of 32, `value = d·(q−8)`, q∈[0,15], d = FP16 | Default weights |
| W8 | GGML **Q8_0**: block of 32, `value = d·q`, q∈[−127,127], d = FP16 | Sensitive tensors (SSM/linear-attn input projections) |
| W16 | BF16 | Routers, norms, biases, small vectors |
| A8 | Q8_0 applied to the MAC input vector at issue time | Activations into the MAC array |
| KV8 | Q8_0 per 32 elements of a head row | KV cache |
| F32 | IEEE binary32 | Scratchpad, VPU, recurrent state, accumulators |

Choosing GGML block formats means GGUF Q4_0/Q8_0 checkpoints load without requantising, and llama.cpp on the A53s
is an exact-format baseline.

Activation quantisation (hardware, per 32-block of x): `amax = max|x|`, `d = amax/127` (FP32, IEEE division),
`q = round_half_away(x · (127/amax))` with `127/amax` computed once per block; `d = 0 ⇒ q = 0`.
Block dot product: `int32 Σ q_w·q_x` (exact), then `acc += float(sum) · (d_w · d_x)` in FP32, **in block order**.

## 4. Memory

### 4.1 Address space
40-bit physical addresses. Scalar registers are 64-bit. The compiler places every region; hardware never allocates.

### 4.2 Weight layout (W4/W8): super-blocks, one lane per port
- A super-block is 8 blocks = 256 weights of one row: W4 = 128 B nibbles + 16 B scales = **144 B = 9 beats**;
  W8 = 256 B + 16 B = **272 B = 17 beats** (beat = 16 B, the HP port width).
- Rows are padded to a multiple of 256 weights.
- A matrix is split into 4 row-sets by `row mod 4`; row-set j is stored contiguously and streamed by lane j on HP port j.
  Each lane therefore reads one long linear region (best DDR efficiency) and accumulates whole rows sequentially,
  so the result is deterministic and easy to mirror bit-exactly in the reference.
- W16 rows are plain BF16, padded to 16 B.

### 4.3 KV cache (PL DDR)
Per layer, per KV head: K rows and V rows, one row per position, `head_dim` int8 values + `head_dim/32` FP16 scales,
row stride padded to 16 B. Sliding-window layers use a ring buffer of `window` rows (row = pos mod window).
**[OPEN]** inline vs separate scale array; decided by measured KV bandwidth in Phase 3.

### 4.4 Recurrent state (PL DDR)
Mamba-2 / DeltaNet state is F32 in PL DDR (Granite-4.0-H-1B state is several MB per layer, too big for BRAM).
Updated in place by `STUPD` (read-modify-write stream).

### 4.5 Scratchpad
1 MB on-chip (≈256 BRAM36), F32 words, word-addressed (18-bit address). Holds the residual stream, activations,
scores, small tables. VPU and MAC outputs read/write it. Two read ports + one write port per cycle **[OPEN]** banking.

## 5. Execution model

- The host loads a **model image** and writes `PROG_BASE`, `TOKEN`, `POS`, `N_TOKENS`, then sets `START`.
- The sequencer fetches 128-bit instructions from DDR (through a small instruction cache) and runs the per-token
  program `N_TOKENS` times: embedding lookup → layers → LM head with on-the-fly argmax → next token fed back.
  **No CPU involvement per layer or per token.** Generated token ids are written to a ring buffer the host reads.
- Units run in order with a scoreboard on scratchpad ranges, so a stream op and an independent VPU op can overlap.
  `WAIT` forces completion. **[OPEN]** whether v1 needs overlap at all (decode is bandwidth-bound).
- Prefetch: the stream engine may begin the next `GEMV`'s DDR reads while the current one drains, to hide DRAM
  latency at layer boundaries (this is what the per-layer overhead counters measure).

## 6. Instruction set (v0.1)

128-bit fixed format: `[127:120] opcode | [119:112] flags | [111:96] fmt/aux | [95:64] imm32 | [63:46] dst | [45:28] src0 | [27:10] src1 | [9:0] reg fields`.
Scratchpad operands are 18-bit word addresses; DDR addresses are `R[rb] + imm32`. Exact bit packing **[OPEN]** until
the RTL decoder is written; the compiler and reference share one Python definition.

### 6.1 Stream/MAC ops (the only ops that touch weights, KV or state)
| Op | Semantics | Covers |
|---|---|---|
| `GEMV fmt, y, x, [rb+off], rows, cols` | `y[r] = Σ_c W[r,c]·x[c]`, fmt ∈ {W4, W8, W16}; flags: `ACC` (y +=), `ARGMAX` (keep only running max + index, for LM head) | All projections, experts, router, LM head |
| `KVDOT y, q, [rb+off], n, hd` | `y[j] = K_j · q` for j < n rows (DOT mode) | Attention scores |
| `KVAXPY y, p, [rb+off], n, hd` | `y = Σ_j p[j]·V_j` (AXPY mode) | Attention output |
| `KVSTORE src, [rb+off], hd` | Quantise `src` to KV8 and write one row | Append K/V for this position |
| `STDOT y, x, [rb+off], rows, cols, mode` | F32 state matrix, DOT or AXPY mode | Mamba `S·C`, DeltaNet `Sᵀk`, `Sᵀq` |
| `STUPD [rb+off], rows, cols, α, u, w` | `S[i,:] = α·S[i,:] + u[i]·w` (read-modify-write) | Mamba and DeltaNet state update |
| `LOADROW dst, [rb+off], n, fmt` | Copy one row from DDR to scratchpad, converting to F32 | Embedding lookup, RoPE cos/sin row, norm weights |

### 6.2 VPU ops (the 14 proven in `sim/mpu_emu.py`), on scratchpad vectors, 16 lanes F32
`add mul scale exp sigmoid tanh softplus clamp sum max rsqrt recip topk gather`, plus data movement `mov` and
`bcast` (scalar → vector). `scale` takes its scalar from a scratchpad word. `topk` writes indices (as integers) and
values. Transcendentals use a fixed range-reduction + polynomial algorithm, defined in Phase 2 and mirrored
bit-exactly by the reference **[OPEN]**.

### 6.3 Scalar / control ops
`LI, ADDI, ADD, MUL, SHL` on 16 × 64-bit registers; `LDS/STS` (scalar ↔ scratchpad word, e.g. read a top-k expert
index); `LOOP rc, target` (decrement and branch if non-zero); `BNZ`; `WAIT unit-mask`; `MARK id` (timestamp into the
trace buffer); `HALT`. Registers `R0=0`, `R1=POS`, `R2=TOKEN` are preset by hardware.

MoE example: router `GEMV W16` → `topk` → `softmax` (VPU) → for each of k experts: `LDS r5, idx[j]`;
`MUL r6, r5, EXPERT_STRIDE`; `GEMV W4, ..., [r6+gate_off]` … — expert choice is just address arithmetic.

## 7. Performance counters (required, not optional)
Per lane: busy cycles, stall-on-DDR cycles, bytes read. Per unit (sequencer, VPU, stream): busy and idle cycles.
Global: total cycles, instructions retired. `MARK` writes `{id, cycle}` into a 4K-entry trace buffer; the runtime puts
a `MARK` at every layer boundary, so the **per-layer overhead in cycles** is measured directly. These numbers feed the
calibration of `sim/mpu_fit.py` (Phase 7).

## 8. Host interface (AXI-Lite registers, draft)
`CTRL` (start, soft reset), `STATUS` (busy, halted, error code), `PROG_BASE`, `TOKEN`, `POS`, `N_TOKENS`, `OUT_BASE`,
`TRACE_BASE`, counter block (read-only), `REG_BASE[0..15]` (initial scalar registers: model region bases).

## 9. Model image (`.mpub`)
Header (magic, version, ISA version, arch string), memory plan (region sizes and relative offsets), per-token
program, weights (repacked super-blocks), tables (embeddings, RoPE cos/sin per position), metadata JSON
(HF model id, tokenizer, layer map). Two 1B-class images fit in 4 GB at once, so **hot swap = rewrite `PROG_BASE` and
the base registers**, no bitstream reload.

## 10. Resource budget (XCZU9EG: 274k LUT, 2,520 DSP, 912 BRAM36, no URAM *(verify)*)
| Block | Estimate |
|---|---|
| Stream engine + 4 MAC lanes (128 int4×int8 MAC/cycle) | ~40k LUT, ~64 DSP |
| VPU 16-lane F32 | ~35k LUT, ~80 DSP |
| Scratchpad 1 MB | ~256 BRAM36 |
| Sequencer, scalar unit, counters, I-cache | ~10k LUT, ~20 BRAM36 |
| MIG (PL DDR) | ~15k LUT *(verify)* |
| **MPU total** | **~100k LUT (~37%), ~150 DSP (~6%)** — leaves room for the NPU prompt array |

128 MAC/cycle × 250 MHz consumes 16 GB/s of W4 weights: just enough to saturate PS DDR. Compute is deliberately small.

## 11. Verification
1. `compiler/ref`: bit-exact integer/F32 reference of every op above (Phase 2), checked against HF transformers
   (≥95% top-1 agreement on greedy decode) and against `sim/mpu_emu.py` semantics.
2. cocotb unit tests per RTL block, driven by vectors from the reference; exact match required.
3. Full-layer and full-model tests in Verilator/Icarus with the compiled image of a tiny random model.
4. On board: token-for-token match with the reference on real models.

## 12. Open questions
- PS DDR4 real bandwidth and HP-port efficiency (Phase 0 measurement).
- KV scale layout; scratchpad banking; whether unit overlap is needed in v1.
- Exact transcendental algorithm; instruction bit packing.
- Verify model names/sizes: TinyLlama-1.1B, Llama-3.2-1B, Qwen3-0.6B, Gemma-3-1B, Granite-3.1-1B-A400M, Granite-4.0-H-1B.
