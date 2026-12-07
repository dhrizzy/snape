# Novelty & prior-art assessment (Snape / MPU)

Written 2026-12-08. A web literature + surface patent pass on how new our core idea is. Honest, no hype.
This is a desk review from paper abstracts/intros and a few full reads — **not** a professional patent clearance.

## Verdict (blunt)

The **headline concept** — "one hardware design runs dense + MoE + Mamba-hybrid decoder LLMs" — is **no longer a
world-first**. In 2025–2026 several academic accelerators have targeted exactly the Attention+SSM(+MoE) union. We must
stop framing the *concept* as novel. What is still genuinely distinctive about our work is the **combination of**:
(1) a single ISA + compiler that runs *real, unmodified* HF model families, (2) **bit-exact** end-to-end RTL vs a
reference machine, and (3) **open-source + FPGA-executing** (not sim-only). No single competitor has all three.

## What is NOT novel anymore — the unified hybrid-LLM accelerator

Active, recent prior art on "one accelerator for transformer + Mamba/SSM (+ MoE)":

| Work | Venue / id | Covers | Substrate | Proof | MoE? |
|---|---|---|---|---|---|
| **NOVA** | MICRO 2026, KAIST, arXiv 2608.22613 | GQA + SSM + MoE, **decode phase** | Near-memory PIM on 4F2/HBM4 DRAM | Cycle-accurate sim (Ramulator2), BF16, synth @14nm | **Yes** |
| **HLX** | MICRO 2025, KAIST, 10.1145/3725843.3756115 | Transformer + Mamba (SSD), prefill | Unified pipelined datapath | Sim; claims "first unified accel for hybrid Transformer-Mamba" | No |
| **DUET** | arXiv 2603.15530 | Attention + SSM, prefill & decode split | Disaggregated chiplets (systolic+vector) | Sim; runtime-configurable | partial |
| **HCSAs** | 10.1145/3716368.3735187 | Matmul + SSM | Hybrid systolic arrays, unified SSM buffers | Sim/synth | No |
| **EpochCore** | arXiv 2507.21394 | Multiple SSMs (S4/H3/Mamba) + GEMM | Systolic | Sim, ~4.75x vs GPU | No |
| **HYDRA** | arXiv 2608.19395 | Dynamic hybrid LLM serving | Heterogeneous chiplet DSE | Design-space framework | — |

**NOVA is the closest to our pitch**: it explicitly unifies GQA+SSM+MoE for the memory-bound *decode* phase — the same
three primitives we cover, same phase. It even states "no existing accelerator provides unified support for all three
core operations required by state-of-the-art hybrid LLMs," i.e. it claims the gap we aimed at. So the *idea* is taken.

### But NOVA (and the others) differ from us in ways that still matter
- **Substrate:** NOVA is near-memory processing inside a custom DRAM stack (4F2 VCT + peri-over-cell). HLX/DUET are
  fixed/near-fixed dataflows. **Ours is a conventional logic datapath streaming weights from ordinary DDR, FPGA-ready
  on a ZCU102** — buildable today on commodity hardware, not a DRAM-process co-design.
- **Fixed-function vs programmable:** NOVA/HLX are fixed-function dataflows for specific hybrid models (NOVA has "three
  execution modes," not an ISA). **We run real HF checkpoints unmodified through one 128-bit ISA + one compiler** across
  6 families. That "programmable, run-any-decoder" framing is much less explored in hardware.
- **Correctness bar:** they report BF16 / accuracy on cycle-accurate *simulators*. **We are bit-exact vs a reference
  machine, end-to-end, in executing RTL.** Stronger, verifiable correctness claim.
- **Openness/measurement:** all closed, sim-only. **We are open-source and heading to measured FPGA tokens.**

## Programmable transformer ISAs (our "one ISA" angle)

Programmable transformer accelerators with custom ISAs exist — **TATAA** (arXiv 2411.03697), **TFA** (arXiv 2608.23582),
**FlightLLM** (arXiv 2401.03868, 6-instruction ISA), **ProTEA** (encoder-only), **EdgeLLM**. All are **transformer-only**;
none runs Mamba/SSM, and several list "run a true decoder-only LLM end-to-end" as *future work*. So "a compiler+ISA that
runs dense **and** MoE **and** Mamba decoders unmodified, bit-exact" is not demonstrated by these. This is our best
standalone novelty lever.

## The 3D-stacked-DRAM projection is a crowded, well-funded space

Our chip projection (3D-DRAM-on-logic, 15K+ tok/s) sits in an active field, including **real silicon**:
- **d-Matrix Raptor** — early-silicon 3D-DRAM generative-inference accelerator, ~105 TB/s/card claimed (ISCA paper,
  Hot Chips 2026). This is the commercial reality check: a funded company already has 3D-DRAM decode silicon.
- Academic: **DeepStack** (arXiv 2604.04750, ~13 TB/s 4-layer sim), **Tasa** (thermal-aware 3D stack, arXiv 2508.07252),
  **Tri-Stack-PIM** (arXiv 2611.13644), **ThAME** (3D memory MoE, arXiv 2607.17074).
Takeaway: our 3D projection is **plausible and in good company, but not differentiated** on its own. Treat it as a
calibrated what-if, not a claim.

## Engineering pieces — known prior art (do not claim as inventions)

- **Run-ahead / decoupled stream engine** = Decoupled Access/Execute, **J.E. Smith, ISCA 1982** (→ Astronautics ZS-1).
  44-year-old idea. Ours is a good application of it, not new.
- **Grouped-query attention / grouped GQA KV**, **MoE routing**, **BF16 KV**, **fused ops** — all standard model/serving
  techniques. Solid, measured choices; not novel.
- **Decode is memory-bandwidth-bound** — textbook roofline; the whole field agrees (HPIM, CASCADE, etc.).
- **Bit-exact RTL vs a Python golden model + cocotb** — common verification *practice* (many small GitHub NPUs do it).
  Novel *not* as a method, but notable as a *reported result* across a full multi-family LLM core.

## Open-source comparison

Only open-source RTL LLM accelerator found that is bit-exact vs a golden model: **apex-inference-chip** (FPGA) — runs
**one** model (Qwen2.5-0.5B) at 0.56 tok/s. Nothing open-source runs *multiple families* from one design. So on
"open + multi-family + bit-exact," we appear to be alone — worth stating carefully.

## Patent landscape (SURFACE pass only — not clearance)

Web search surfaced **no** patent squarely covering "one ISA/compiler + reconfigurable datapath running dense/MoE/SSM
decoder LLMs bit-exact." Adjacent filings exist (US 2024/0046088 ML accelerator with instruction decoder; US 12260219
multiple-ISA processor; US 2025/0238694 chunked-prefill+decode scheduling — software). **Caveat: web search is a poor
patent tool.** Before any IP/public novelty claim, do a real Google Patents + USPTO full-text search (ideally with a
patent attorney) on: reconfigurable accelerator, instruction set, mixture-of-experts, state-space model, token decode.

## How to position honestly

- **Do NOT say:** "first/only accelerator to run dense+MoE+Mamba." NOVA/HLX/DUET predate or parallel us.
- **DO say:** "an **open-source, programmable** token-generation core that runs **real, unmodified** decoder LLMs across
  dense, MoE and Mamba-hybrid families through **one ISA + compiler**, verified **bit-exact** in RTL and demonstrated on
  an FPGA." Each adjective is defensible and most competitors miss at least one.
- Strongest standalone claim for a paper: **programmable generality + bit-exact multi-family RTL + FPGA measurement**,
  not the hybrid-support concept itself.
- The one open *architectural* lever that could be genuinely new: closing the ~30% per-layer die-to-die sync wall in the
  projection — but that needs measurement and its own prior-art check.

## Key sources
NOVA arXiv 2608.22613 · HLX 10.1145/3725843.3756115 · DUET arXiv 2603.15530 · HCSAs 10.1145/3716368.3735187 ·
EpochCore arXiv 2507.21394 · HYDRA arXiv 2608.19395 · TATAA arXiv 2411.03697 · TFA arXiv 2608.23582 ·
FlightLLM arXiv 2401.03868 · d-Matrix Raptor (ISCA, ramyadhadidi.github.io/files/dMatrix-Raptor-ISCA.pdf) ·
DeepStack arXiv 2604.04750 · Smith "Decoupled Access/Execute", ISCA 1982 · apex-inference-chip (open-source FPGA).
