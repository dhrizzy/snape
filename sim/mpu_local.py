"""Local (desk/laptop) MPU vs today's local AI machines: speed ceiling and memory energy per token.
Uses mpu_fit's model of real HF configs. Run: python mpu_local.py
"""
import json, random
from pathlib import Path
import mpu_fit as f

# pJ per bit moved from memory (Stanford DAM 2026 panel: board ~12, 2.5D HBM ~3.5, 3D hybrid bond ~0.2;
# d-Matrix silicon 0.35). Board-level LPDDR/unified memory uses the ~12 figure.
PJ = {"stacked": 0.4, "board": 12.0}
CTX = 4096
LOCAL_MPU = {  # one logic die + DRAM stacked on it, plus an LPDDR tier for cold experts
    "MPU-L (laptop, 400mm2, 40GB stacked)": dict(dies=1, dram_tbs=8.0, dram_gb=40, sram_tbs=60, sram_gb=0.125,
                                                  mac_tflops=500, dyn_tflops=50, sync_us=0.05, layer_us=0.10),
    "MPU-W (desktop, 800mm2, 80GB stacked)": dict(dies=1, dram_tbs=16.0, dram_gb=80, sram_tbs=100, sram_gb=0.25,
                                                   mac_tflops=1000, dyn_tflops=100, sync_us=0.05, layer_us=0.10),
}
TODAY = {"DGX Spark (273 GB/s)": 273, "M5 Max (614 GB/s)": 614, "M5 Ultra (1.2 TB/s)": 1200}
LPDDR_GBS = 273  # cold-expert tier on the MPU-L board
PROBE = dict(dies=1, dram_tbs=1.0, dram_gb=1e9, sram_tbs=1e9, mac_tflops=1e12, dyn_tflops=1e12, sync_us=0, layer_us=0)

def bytes_per_token(layers, h, head, rng, no_experts=False):
    """Bytes read per generated token (weights + KV), via a 1 TB/s probe chip: t_us * 1e6 = bytes."""
    if no_experts:
        layers = [dict(l, ffn=(l["ffn"][0], l["ffn"][1], 0) + l["ffn"][3:]) if l["ffn"][0] == "moe" else l
                  for l in layers]
    t = f.pass_time_us(layers, h, head, PROBE, CTX, 1, rng)
    return (t["weights"] + t["kv"]) * 1e6

def main():
    rng = random.Random(0)
    names = ["unsloth_Llama-3.1-8B-Instruct", "Qwen_Qwen3-30B-A3B", "unsloth_gemma-3-27b-it",
             "Qwen_Qwen3-Next-80B-A3B-Instruct", "openai_gpt-oss-120b", "zai-org_GLM-4.5-Air", "Qwen_Qwen3-235B-A22B"]
    print(f"single user, {CTX//1024}K context. Today's machines: bandwidth ceiling (real systems reach ~60-70%).")
    print(f"{'model':30s}{'GB':>5s}{'MB/tok':>8s}" + "".join(f"{k.split(' (')[0]:>12s}" for k in TODAY)
          + f"{'MPU-L':>14s}{'MPU-W':>9s}{'mJ/tok board':>14s}{'mJ/tok MPU':>12s}")
    for n in names:
        layers, h, head, embed = f.parse(json.loads(Path("configs", n + ".json").read_text()))
        gb = f.model_gb(layers, h, head, embed)
        b = bytes_per_token(layers, h, head, rng)
        today = [bw * 1e9 / b for bw in TODAY.values()]
        mpu = []
        for cfg in LOCAL_MPU.values():
            tps = f.tokens_per_s(layers, h, head, cfg, CTX, False, rng)[0]  # no spec decoding, same as baselines
            if gb <= cfg["dram_gb"] * 0.9:
                mpu.append(f"{tps:,.0f}")
            else:  # experts don't fit: hot experts stacked, misses served from LPDDR (90% hit rate)
                miss = 0.10 * (b - bytes_per_token(layers, h, head, rng, no_experts=True))
                mpu.append(f"{1 / (1 / tps + miss / (LPDDR_GBS * 1e9)):,.0f}*")
        print(f"{n.split('_', 1)[1][:29]:30s}{gb:5.0f}{b/1e6:8.0f}" + "".join(f"{x:12,.0f}" for x in today)
              + f"{mpu[0]:>14s}{mpu[1]:>9s}{b*8*PJ['board']*1e-9:14.1f}{b*8*PJ['stacked']*1e-9:12.1f}")
    print("* model larger than stacked DRAM: 90% of expert reads hit stacked DRAM, 10% go to the LPDDR tier")
    print("mJ/tok = memory-traffic energy only; at 1,000 tok/s, 1 mJ/tok = 1 W")

if __name__ == "__main__":
    main()
