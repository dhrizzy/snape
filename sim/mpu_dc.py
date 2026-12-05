"""Datacenter comparison: MPU-8 vs black-box GPUs modelled from their PUBLIC specs, same simulator,
same models, same software tricks. GPUs get the best tensor-parallel width (1..72) for per-user speed.
One free GPU parameter (per-layer software overhead) is calibrated to a public measurement:
~1,000 tok/s/user on gpt-oss-120b on an 8 TB/s Blackwell GPU (NVIDIA InferenceMAX).
Run: python mpu_dc.py
"""
import json, random
from pathlib import Path
import mpu_fit as f

HBM_PJ, STACK_PJ = 3.5, 0.4   # pJ/bit: 2.5D microbump HBM vs hybrid-bonded 3D DRAM (Stanford DAM 2026 panel, d-Matrix)
GPU_SYNC_US = 3.0             # small-message all-reduce over NVLink / Infinity Fabric (assumption)
GPUS = {  # name: (HBM TB/s, usable GB, dense FP4 PFLOPS) from vendor pages / SemiAnalysis
    "B300":     (8.0, 268, 13.5),
    "MI355X":   (8.0, 288, 10.0),
    "Rubin":    (19.2, 288, 25.0),   # 50 PF is sparse; 19.2 TB/s is NVIDIA's revised figure
    "MI455X":   (19.6, 432, 40.0),   # AMD lists 19.6 and 23.3 TB/s; use the lower
}
MPU8 = dict(dies=8, dram_tbs=16.0, dram_gb=80, sram_tbs=100.0, sram_gb=0.25, mac_tflops=1000, dyn_tflops=100,
            sync_us=0.25, layer_us=0.10)
MEASURED = {  # published single-user results on SRAM machines, for reference only (not simulated)
    "Groq 3 LPX": "3,431 tok/s Gemma 4 31B @100K ctx (Artificial Analysis); rack of 256 chips, 128 GB SRAM",
    "Cerebras":   "~2,000 tok/s class on current models; CS-5 targets 10,000 (2027)",
    "d-Matrix Raptor": "~1,000 tok/s on 3T-class @1M ctx, ~3,000 on GLM 5.2 (vendor, Hot Chips 2026)",
}

def gpu_cfg(bw, gb, pf, n, layer_us):
    return dict(dies=n, dram_tbs=bw, dram_gb=gb, sram_tbs=bw, mac_tflops=pf * 1000, dyn_tflops=pf * 250,
                sync_us=GPU_SYNC_US if n > 1 else 0.0, layer_us=layer_us)

def best_gpu(model, spec, layer_us, rng, ctx=32768, sparse=None):
    layers, h, head, gb = model
    best = (0, 0)
    for n in (1, 2, 4, 8, 16, 32, 72):
        bw, cap, pf = spec
        if n * cap < gb * 1.05: continue
        tps = f.tokens_per_s(layers, h, head, gpu_cfg(bw, cap, pf, n, layer_us), ctx, False, rng, topk_attn=sparse)[0]
        best = max(best, (tps, n))
    return best

def calibrate(models, rng):
    """Find the per-layer GPU overhead that reproduces ~1,000 tok/s/user on gpt-oss-120b (8 TB/s GPU)."""
    lo, hi = 0.0, 100.0
    for _ in range(30):
        mid = (lo + hi) / 2
        tps = best_gpu(models["openai_gpt-oss-120b"], GPUS["B300"], mid, rng, ctx=4096)[0]
        lo, hi = (mid, hi) if tps > 1000 else (lo, mid)
    return lo

def main():
    rng = random.Random(0)
    names = ["unsloth_Llama-3.1-8B-Instruct", "unsloth_Llama-3.3-70B-Instruct", "openai_gpt-oss-120b",
             "Qwen_Qwen3-235B-A22B", "deepseek-ai_DeepSeek-V3", "moonshotai_Kimi-K2-Instruct", "Amazon-FMR_Ergo"]
    models = {}
    for n in names:
        layers, h, head, embed = f.parse(json.loads(Path("configs", n + ".json").read_text()))
        models[n] = (layers, h, head, f.model_gb(layers, h, head, embed))
    lu = calibrate(models, rng)
    print(f"calibrated GPU software overhead: {lu:.1f} us/layer (MPU assumes 0.10 us + 0.5 us on-package sync)\n")

    print("single-user tok/s @32K, no spec decoding, dense attention (same software for all). GPU: best TP width")
    print(f"{'model':24s}" + "".join(f"{g:>13s}" for g in GPUS) + f"{'MPU-8':>9s}{'vs best GPU':>13s}"
          f"{'mJ/tok HBM':>12s}{'mJ/tok MPU':>12s}")
    for n, m in models.items():
        layers, h, head, gb = m
        g = {k: best_gpu(m, s, lu, rng) for k, s in GPUS.items()}
        mpu = f.tokens_per_s(layers, h, head, MPU8, 32768, False, rng)[0] if gb < 640 * 0.97 else 0
        bytes_tok = sum(f.pass_time_us(layers, h, head, dict(MPU8, dies=1, dram_tbs=1.0, sync_us=0, layer_us=0,
                        mac_tflops=1e12, dyn_tflops=1e12, sram_tbs=1e9), 32768, 1, rng).get(k, 0)
                        for k in ("weights", "kv")) * 1e6
        best = max(t for t, _ in g.values())
        cells = "".join(f"{t:8,.0f} x{k:<3d}" if t else f"{'-':>13s}" for t, k in g.values())
        print(f"{n.split('_', 1)[1][:23]:24s}{cells}{mpu:9,.0f}{(mpu / best if best else 0):12.1f}x"
              f"{bytes_tok * 8 * HBM_PJ * 1e-9:12.0f}{bytes_tok * 8 * STACK_PJ * 1e-9:12.0f}")
    print("\n'x N' = number of GPUs used. Published SRAM-machine results (not simulated):")
    for k, v in MEASURED.items(): print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
