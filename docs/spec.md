# Snape: MPU v1 architecture spec (ZCU102 edition), draft 0.2

Status: draft for review. 0.2 records the Phase 2 decisions made while writing the bit-exact reference
(`compiler/potionmaster/`); the reference is the executable form of this document. Items marked **[OPEN]** are decided in Phase 2/3. Numbers marked *(verify)* come from memory of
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
| A16 (v1) | int16 per 32-block, F32 scale `amax/32767`, applied to the GEMV input at issue time | Activations into the MAC array (was A8: measured to break outlier tokens) |
| A8 | Q8_0 rule, F32 scale | Query into KV8 `KVDOT` only |
| KV8 | Q8_0 per 32 elements of a head row | KV cache |
| F32 | IEEE binary32 | Scratchpad, VPU, recurrent state, accumulators |

Choosing GGML block formats means GGUF Q4_0/Q8_0 checkpoints load without requantising, and llama.cpp on the A53s
is an exact-format baseline.

Activation quantisation (hardware, per 32-block of x): `amax = max|x|`, `d = amax/127` (FP32, IEEE division),
`q = round_half_away(x · (127/amax))` with `127/amax` computed once per block; `d = 0 ⇒ q = 0`.
Block dot product: `int32 Σ q_w·q_x` (exact), then `acc += float(sum) · (d_w · d_x)` in FP32, **in block order**.
Blocks past `cols` (row padding) get `q_x = 0`, so they add exactly zero.
W16 (BF16) GEMV takes x in F32 unquantised: per 16-byte beat the 8 products are summed as a fixed pairwise tree
`((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))`, then `acc += beat_sum` in beat order.
Integers stored in the scratchpad (top-k and argmax indices) are exact F32 values (< 2^24).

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
v0.2 decision (provisional until the Phase 3 KV bandwidth measurement): scales **inline**, row =
`hd` int8 | `hd/32` FP16 | pad to 16 B (hd 64 → 80 B, 128 → 144 B, 256 → 272 B). `KVSTORE` quantises with the A8
rule and rounds `d` to FP16 (round to nearest even).
**v1 decision (measured): BF16 is the default KV format.** The KV ops carry the format in flags[3:2] (0 = KV8,
W16 = BF16; K and V can differ). 8-bit blocks have a precision ceiling on outlier-heavy keys (Qwen3-0.6B logit cosine
0.998 even with exact KV smoothing and calibration; BF16 0.99997-0.99999). After grouped GQA, KV reads are only
2-8% of chip time, so BF16 costs 2-6% tokens/s. KV8 + `hbprince.smooth_kv` stays available for KV-bandwidth-starved
targets (ZCU102 at long context). BF16 KVDOT uses the F32 query and the W16 beat-tree dot order.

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
  Token loop (v0.2): before each run the sequencer clears R0–R15, loads `REG_BASE[]`, sets R1 = POS + t and
  R2 = token; `HALT` ends the token. A `GEMV` with `ARGMAX` latches its row index as NEXT_TOKEN, which is written to
  the output ring at HALT and becomes R2 of the next run. Prompt tokens are fed by the host one run at a time with
  `N_TOKENS = 1` until the prompt array exists (Phase 6).
- Units run in order with a scoreboard on scratchpad ranges, so a stream op and an independent VPU op can overlap.
  `WAIT` forces completion. **[OPEN]** whether v1 needs overlap at all (decode is bandwidth-bound).
- Prefetch: the stream engine may begin the next `GEMV`'s DDR reads while the current one drains, to hide DRAM
  latency at layer boundaries (this is what the per-layer overhead counters measure).

## 6. Instruction set (v0.1)

128-bit fixed format, little-endian in DDR (v0.2, defined in `compiler/potionmaster/isa.py`):

| Bits | 127:120 | 119:112 | 111:96 | 95:64 | 63:46 | 45:28 | 27:10 | 9:6 | 5:2 | 1:0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Field | op | flags | aux | imm | a | b | c | ra | rb | 0 |

| Op class | Field use |
|---|---|
| GEMV | y=a, x=b, rows = c + R[ra], cols = aux·32, addr = R[rb] + imm; flags: bit0 ACC, bit1 ARGMAX, [3:2] fmt (W4/W8/W16) |
| KVDOT / KVAXPY | y=a, q or p=b, n = c + R[ra], hd = aux·32, row 0 at R[rb] + imm |
| KVSTORE | src=b, hd = aux·32, row at R[rb] + imm |
| LOADROW | dst=a, n = c + R[ra], addr = R[rb] + imm, flags[3:2] fmt (W4/W8/W16/F32) |
| STOREROW | src=b, n = c + R[ra], addr = R[rb] + imm (F32) |
| STDOT / STUPD | y or alpha word=a, x or u=b, w=c, rows = aux[7:0]·16, cols = aux[15:8]·16, S (F32 row-major) at R[rb] + imm; STDOT flags bit0 = transposed |
| VPU | dst=a, src0=b, src1=c, n = imm + R[ra], aux = k (topk) |
| Scalar | R[ra] = f(R[rb], R[c & 15], sext(imm)); LDS/STS use scratch word a |
| LOOP / BNZ | counter or test register ra, absolute target imm |

Scratchpad operands are 18-bit word addresses. DDR offsets (`imm`) are unsigned 32-bit added to a 64-bit base
register; scalar immediates are sign-extended. Every count is **static part + register** (R0 = 0 for static), so
attention length `1 + POS` needs no self-modifying code. Writes to R0 are dropped.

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
| `STOREROW src, [rb+off], n` (v0.2) | Write one F32 scratchpad row back to DDR | Mamba conv state (too big for the scratchpad across 36 layers) |

### 6.2 VPU ops (the 14 proven in `sim/mpu_emu.py`), on scratchpad vectors, 16 lanes F32
`add mul scale exp sigmoid tanh softplus clamp sum max rsqrt recip topk gather`, plus data movement `mov` and
`bcast` (scalar → vector). `scale` takes its scalar from a scratchpad word. `topk` writes indices (as integers) and
values (ties → lower index first). Reductions (`sum`, `max`): lane l folds elements i ≡ l (mod 16) in order, then a
pairwise tree over the 16 lanes. `rsqrt` = IEEE `sqrt` then IEEE divide; `recip` = IEEE divide.
Transcendentals (v1, decided): fixed sequences of FP32 RNE operations defined in `compiler/potionmaster/smath.py`
(exp: Cody-Waite reduction + degree-6 Horner + two-step 2^n scaling; log: m in [sqrt(1/2), sqrt(2)), atanh series;
sigmoid = 1/(1+exp(-x)); tanh = sign*(1-2/(exp(2|x|)+1)), x below 2^-12 returns x; softplus with x>20 -> x, x<-15 -> exp(x)).
Reference and RTL are bit-identical by construction. Measured: exp <= 2.9 ulp, log <= 2.3 ulp.

### 6.3 Scalar / control ops
`LI, ADDI, ADD, MUL, SHL, ANDI, MINI` on 16 × 64-bit registers (ANDI/MINI added in v0.2 for ring-buffer
rows `pos mod window` and window length `min(pos+1, window)`); `LDS/STS` (scalar ↔ scratchpad word, e.g. read a top-k expert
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
1. `compiler/potionmaster/ref.py`: bit-exact integer/F32 reference of every op above (Phase 2), checked against HF transformers
   (≥95% top-1 agreement on greedy decode) and against `sim/mpu_emu.py` semantics.
   Status (v0.2): all ops except STDOT/STUPD; a tiny random Llama (GQA, padding, odd vocab) compiled by
   `compiler/potionmaster/llama.py` matches a float64 model at cosine ≥ 0.9999 per position, and the on-device greedy loop
   reproduces argmax decoding. HF comparison on a real checkpoint is next.
2. cocotb unit tests per RTL block, driven by vectors from the reference; exact match required.
3. Full-layer and full-model tests in Verilator/Icarus with the compiled image of a tiny random model.
4. On board: token-for-token match with the reference on real models.

## 12. Open questions
- PS DDR4 real bandwidth and HP-port efficiency (Phase 0 measurement).
- KV scale layout (inline chosen provisionally); scratchpad banking; whether unit overlap is needed in v1.
- Exact transcendental algorithm.
- GQA: v0.2 issues one KVDOT/KVAXPY per query head, so a K/V row is re-read once per head in its group. Add a
  grouped mode if the Phase 3 KV measurements show it matters.
- Verify model names/sizes: TinyLlama-1.1B, Llama-3.2-1B, Qwen3-0.6B, Gemma-3-1B, Granite-3.1-1B-A400M, Granite-4.0-H-1B.

## 13. ISA v0.3 and the decoupled stream engine (v1 work, 2026-12-06)

Measured with snape-perf (`compiler/potionmaster/perf.py`), which runs the real compiled programs:

1. **Instruction wall.** With v0.2 micro-ops the chip was bound by thousands of serial VPU instructions per token
   (55-70% of time). v0.3 adds fused, row-batched ops, each defined as the exact micro-op sequence it replaces
   (bit-identical results): `VNORM`, `VSOFTMAX`, `VROPE`, `VSWIGLU`, `VGEGLU`, grouped-GQA `KVDOT`/`KVAXPY`
   (one K/V read serves up to 16 query heads; head h's rows at `pad16(n)`), `STSCAN` (Mamba state update +
   readout, all heads, one state pass), and the `GEMV` `SCALE` flag (`y += p * (W x)`, MoE expert combine).
   Field encodings are in `isa.py`. Instructions per token fell 5-8x.
2. **Latency wall.** At 3D-DRAM bandwidth (~100 TB/s) streaming a typical matrix takes ~10 ns, but a dependent
   DRAM access costs ~60 ns, so the chip becomes latency-bound, not bandwidth-bound. Required microarchitecture:
   - **Run-ahead stream engine.** Every weight/KV/state address that is not computed from data is known ahead of
     time and is prefetched into staging SRAM. Only MoE expert fetches are data-dependent: all k experts are
     issued together right after top-k, so they pay one latency per layer.
   - **Per-unit instruction queues** (stream / VPU / scalar), so a unit waiting on a dependency doesn't block dispatch.
   - **Compiler scheduling.** MoE blocks are emitted in three phases (all gate/up fetches, all activations, all
     down-projections); y is still accumulated in the same order, so results are unchanged.
3. **Remaining limits (Qwen3-30B-A3B):** per-layer die-to-die sync (2 all-reduces ≈ 0.5 µs conservative) and a
   ~20-step dependent chain per layer (~12-15 cycles each). Hardware targets: an in-package reduction network
   ≤ 100 ns per all-reduce; shorter chains (fused residual+norm, fused attention).

Chip tokens/s at 4K context (conservative = 8 dies × 16 TB/s, 0.25 µs sync; aggressive = 8 × 32 TB/s, 0.10 µs):

| Model | Conservative | Aggressive | Bound by |
|---|---|---|---|
| Qwen3-0.6B | 30.7K | 47.7K | sync, VPU chain |
| Llama-3.1-8B | 13.6K | 23.9K | weights, sync |
| Qwen3-30B-A3B (MoE) | 14.2K | 21.6K | sync, VPU chain |
| Granite-4.0-H-Small (MoE hybrid) | 9.6K | 16.4K | weights (W4+W8), VPU |
| Qwen3-235B-A22B (MoE) | 4.1K | 6.5K | weights, VPU |
| Llama-3.3-70B (dense) | 2.1K | 3.9K | weights (bandwidth physics) |

These are model projections, to be calibrated against ZCU102 measurements in v3.
