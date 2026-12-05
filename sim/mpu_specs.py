"""MPU product spec sheet generator. Every performance number comes from the mpu_fit model.
Run: python mpu_specs.py
"""
import json, math, random
from pathlib import Path
import mpu_fit as f

# Per-die building block (conservative, from published 3D-DRAM work; see mpu_fit.py)
DIE = dict(area_mm2=800, dram_gb=80, dram_tbs=16.0, sram_mb=256, sram_tbs=100.0, mac_pflops4=1.0, tdp_w=300)
SKUS = {"MPU-1": 1, "MPU-4": 4, "MPU-8": 8}
PCIE_GBS, HBF_GBS = 128, 2000   # host PCIe 6.0 x16; optional on-package High Bandwidth Flash model library
CTX, USERS = 32768, 32

def chip(dies):
    # shortcut: sync cost grows with all-reduce depth log2(dies); measure on silicon when available
    return dict(dies=dies, dram_tbs=DIE["dram_tbs"], dram_gb=DIE["dram_gb"], sram_tbs=DIE["sram_tbs"],
                sram_gb=DIE["sram_mb"] / 1024,
                mac_tflops=DIE["mac_pflops4"] * 1000, dyn_tflops=100,
                sync_us=0.05 + 0.067 * math.log2(dies) if dies > 1 else 0.05, layer_us=0.10)

def kv_bytes(layers, ctx):
    """Stored KV for one user: full-attention layers grow with ctx, sliding layers cap at their window."""
    return sum(l["kv"] * min(ctx, l.get("window", ctx)) for l in layers) * f.KV_BYTES

def max_ctx(layers, free_bytes):
    per_tok = sum(l["kv"] for l in layers if "window" not in l) * f.KV_BYTES
    return math.inf if per_tok == 0 else free_bytes / per_tok

def main():
    rng = random.Random(0)
    models = []
    for p in sorted(Path(__file__).with_name("configs").glob("*.json")):
        layers, h, head, embed = f.parse(json.loads(p.read_text()))
        tot, act = f.totals(layers, h, head, embed)
        models.append((p.stem.split("_", 1)[1], layers, h, head, tot, act, f.model_gb(layers, h, head, embed)))
    models.sort(key=lambda m: m[4])

    for sku, d in SKUS.items():
        c = chip(d); cap = d * DIE["dram_gb"]
        print(f"\n### {sku}: {d} die(s), {d*DIE['area_mm2']} mm2 logic, {cap} GB stacked DRAM, "
              f"{d*DIE['dram_tbs']:.0f} TB/s, {d*DIE['sram_mb']/1024:.2f} GB SRAM, "
              f"{d*DIE['mac_pflops4']:.0f} PFLOPS 4-bit, ~{d*DIE['tdp_w']/1000:.1f} kW")
        print(f"    max model: {cap*0.9/f.W_BYTES:.0f}B params @4-bit, {cap*0.9/1.0625:.0f}B @8-bit | "
              f"full reload: {cap/PCIE_GBS:.1f} s over PCIe 6, {cap/HBF_GBS:.2f} s from HBF")
        print(f"| model | total B | active B | GB @4b | max ctx/user | as-is | +draft | MPU-ready | "
              f"users @32K (max {USERS}) | each / total |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, layers, h, head, tot, act, gb in models:
            if gb + kv_bytes(layers, CTX) / 1e9 > cap * 0.97:  # weights + one user's 32K cache, 3% reserve
                print(f"| {name} | {tot/1e9:.0f} | {act/1e9:.1f} | {gb:.0f} | does not fit | | | | |"); continue
            mc = max_ctx(layers, (cap - gb) * 1e9 * 0.95)
            asis = f.tokens_per_s(layers, h, head, c, CTX, False, rng)[0]
            draft = f.tokens_per_s(layers, h, head, c, CTX, True, rng)[0]
            ready = f.tokens_per_s(layers, h, head, c, CTX, True, rng, topk_attn=2048)[0]
            # sparse attention cuts KV reads, not storage: every user's full 32K cache must fit
            per_user = kv_bytes(layers, CTX)
            u = USERS if per_user == 0 else min(USERS, int((cap - gb) * 1e9 * 0.95 // per_user))
            each = f.tokens_per_s(layers, h, head, c, CTX, True, rng, topk_attn=2048, users=u)[0] if u else 0
            ctx_s = ">1M" if mc > 1e6 else f"{mc/1e3:.0f}K"
            print(f"| {name} | {tot/1e9:.0f} | {act/1e9:.1f} | {gb:.0f} | {ctx_s} | {asis:,.0f} | {draft:,.0f} | "
                  f"{ready:,.0f} | {u} | {each:,.0f} / {each*u:,.0f} |")

if __name__ == "__main__":
    main()
