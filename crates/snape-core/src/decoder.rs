//! Potionmaster: compile a decoder-only transformer (HF config + tensor names) into a Snape image, mirroring
//! compiler/potionmaster/decoder.py statement for statement (same DDR placement order, same program), so images
//! match the Python compiler's byte for byte (Gemma 3's two RoPE tables are placed in a fixed order here; Python
//! orders them by set iteration).
//! Llama / SmolLM, Qwen3 (q/k norm), Gemma 3 (sandwich norms, GELU-tanh, sliding window), Granite MoE and Qwen3-MoE
//! (on-chip top-k routing), Granite 4.0-H (Mamba-2 + NoPE attention + shared MLP).
use crate::asm::*;
use crate::formats::*;
use crate::isa::{Op, ACC, ARGMAX, SCALE};
use crate::Image;
use serde_json::{json, Value};

const ATTN: [&str; 2] = ["full_attention", "sliding_attention"];
const C_ATT: usize = 3;   // constant-table slots (decoder.py): -1, eps, 1/H, att, 1/hd, emb, gelu c/s, 0.5, 1, res, 1/logit, 1/din, 0, perm...
const C_EMB: usize = 5;
const C_RES: usize = 10;
const C_LOGIT: usize = 11;
const C_ZERO: usize = 13;
const R_KVROW: u8 = 8;
const R_RING: u8 = 9;
const R_NWIN: u8 = 10;
const R_EXP: u8 = 11;
const R_ESTRIDE: u8 = 12;
const R_PW: u8 = 14;

fn num(cfg: &Value, k: &str) -> Option<f64> { cfg.get(k).and_then(|v| v.as_f64()).filter(|v| *v != 0.0) }
fn int(cfg: &Value, k: &str) -> Result<usize, String> { cfg.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| format!("config: {k} missing")) }
fn truthy(cfg: &Value, k: &str) -> bool { cfg.get(k).map(|v| !(v.is_null() || v == &json!(false) || v == &json!(0) || v == &json!(0.0))).unwrap_or(false) }

/// The model dimensions Potionmaster needs (decoder.dims).
#[derive(Clone, Debug)]
pub struct Dims {
    pub h: usize, pub l: usize, pub nh: usize, pub nkv: usize, pub hd: usize, pub f: usize, pub v: usize, pub eps: f64,
    pub types: Vec<String>, pub theta: Vec<(String, f64, Value)>, pub win: Option<usize>, pub gemma: bool, pub act: String,
    pub att_scale: f64, pub emb_mult: f64, pub res_mult: f64, pub logit_div: f64, pub e: usize, pub topk: usize, pub nope: bool,
    pub mh: usize, pub mhd: usize, pub n: usize, pub g: usize, pub dconv: usize, pub din: usize, pub conv: usize,
}

pub fn dims(cfg: &Value) -> Result<Dims, String> {
    if truthy(cfg, "attention_bias") || truthy(cfg, "mlp_bias") { return Err("projection biases not supported yet".into()); }
    if truthy(cfg, "final_logit_softcapping") || truthy(cfg, "attn_logit_softcapping") { return Err("logit soft-capping not supported yet".into()); }
    let (h, nh, l) = (int(cfg, "hidden_size")?, int(cfg, "num_attention_heads")?, int(cfg, "num_hidden_layers")?);
    let hd = cfg.get("head_dim").and_then(|v| v.as_u64()).map(|v| v as usize).filter(|v| *v > 0).unwrap_or(h / nh);
    let mt = cfg["model_type"].as_str().unwrap_or("");
    let gemma = mt.starts_with("gemma");
    let types: Vec<String> = cfg.get("layer_types").and_then(|v| v.as_array()).filter(|a| !a.is_empty())
        .map(|a| a.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect()).unwrap_or_else(|| vec!["full_attention".into(); l]);
    let rp = [cfg.get("rope_parameters"), cfg.get("rope_scaling")].into_iter().flatten().find(|v| v.is_object()).cloned().unwrap_or(json!({}));
    let nope = cfg["position_embedding_type"] == "nope";
    let mut theta = vec![];
    if !nope {
        for t in ATTN.iter().filter(|t| types.iter().any(|x| x == *t)) {
            let p = if rp.get(*t).map(|v| v.is_object()).unwrap_or(false) { rp[*t].clone() } else { rp.clone() };
            let rt = p.get("rope_type").and_then(|v| v.as_str()).unwrap_or("default");
            if !["default", "llama3", "linear"].contains(&rt) { return Err(format!("rope_type '{rt}' (scaled RoPE) not supported yet")); }
            let th = p.get("rope_theta").and_then(|v| v.as_f64()).or_else(|| num(cfg, "rope_theta")).unwrap_or(10000.0);
            theta.push((t.to_string(), th, p));
        }
    }
    let win = if types.iter().any(|t| t == "sliding_attention") { cfg.get("sliding_window").and_then(|v| v.as_u64()).map(|v| v as usize) } else { None };
    let act = cfg.get("hidden_activation").and_then(|v| v.as_str()).or_else(|| cfg.get("hidden_act").and_then(|v| v.as_str())).unwrap_or("silu").to_string();
    let att_scale = num(cfg, "attention_multiplier").unwrap_or_else(|| num(cfg, "query_pre_attn_scalar").unwrap_or(hd as f64).powf(-0.5));
    let mut d = Dims { h, l, nh, nkv: cfg.get("num_key_value_heads").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(nh), hd,
        f: int(cfg, "intermediate_size")?, v: int(cfg, "vocab_size")?, eps: cfg.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6),
        types, theta, win, gemma, act, att_scale,
        emb_mult: if gemma { (h as f64).sqrt() } else { cfg.get("embedding_multiplier").and_then(|v| v.as_f64()).unwrap_or(1.0) },
        res_mult: cfg.get("residual_multiplier").and_then(|v| v.as_f64()).unwrap_or(1.0),
        logit_div: cfg.get("logits_scaling").and_then(|v| v.as_f64()).unwrap_or(1.0),
        e: [cfg.get("num_local_experts"), cfg.get("num_experts")].into_iter().flatten().find_map(|v| v.as_u64().filter(|x| *x > 0)).unwrap_or(0) as usize,
        topk: cfg.get("num_experts_per_tok").and_then(|v| v.as_u64()).unwrap_or(0) as usize, nope,
        mh: 0, mhd: 1, n: 1, g: 1, dconv: 1, din: 1, conv: 1 };
    if d.types.iter().any(|t| !ATTN.contains(&t.as_str())) {
        if truthy(cfg, "mamba_proj_bias") { return Err("Mamba projection bias not supported yet".into()); }
        let (mh, mhd, n, g) = (int(cfg, "mamba_n_heads")?, int(cfg, "mamba_d_head")?, int(cfg, "mamba_d_state")?, int(cfg, "mamba_n_groups")?);
        if g != 1 { return Err("shortcut: gated RMSNorm over one group only; per-group norm needed for n_groups > 1".into()); }
        if mhd % 16 != 0 || n % 16 != 0 || mhd / 16 >= 256 || n / 16 >= 256 { return Err("STDOT/STUPD shape fields".into()); }
        d.mh = mh; d.mhd = mhd; d.n = n; d.g = g; d.dconv = int(cfg, "mamba_d_conv")?; d.din = mh * mhd; d.conv = mh * mhd + 2 * g * n;
    }
    Ok(d)
}

/// Row per position: [cos (hd) | sin with the rotate-half sign folded in (hd)], float64 then rounded to f32.
pub fn rope_table(hd: usize, theta: f64, ctx: usize, p: &Value) -> Vec<f32> {
    let mut inv: Vec<f64> = (0..hd).step_by(2).map(|k| 1.0 / theta.powf(k as f64 / hd as f64)).collect();
    match p.get("rope_type").and_then(|v| v.as_str()) {
        Some("linear") => { let f = p["factor"].as_f64().unwrap_or(1.0); for v in inv.iter_mut() { *v /= f; } }
        Some("llama3") => {
            let g = |k: &str| p[k].as_f64().unwrap_or(1.0);
            let (fac, lo, hi, old) = (g("factor"), g("low_freq_factor"), g("high_freq_factor"), g("original_max_position_embeddings"));
            for v in inv.iter_mut() {
                let wl = 2.0 * std::f64::consts::PI / *v;
                let scaled = if wl > old / lo { *v / fac } else { *v };
                let sm = (old / wl - lo) / (hi - lo);
                let medium = !(wl < old / hi) && !(wl > old / lo);
                *v = if medium { (1.0 - sm) * scaled / fac + sm * scaled } else { scaled };
            }
        }
        _ => {}
    }
    let mut out = Vec::with_capacity(ctx * 2 * hd);
    for pos in 0..ctx {
        let ang: Vec<f64> = inv.iter().chain(inv.iter()).map(|v| pos as f64 * v).collect();
        out.extend(ang.iter().map(|a| a.cos() as f32));
        out.extend(ang.iter().enumerate().map(|(k, a)| (if k < hd / 2 { -a.sin() } else { a.sin() }) as f32));
    }
    out
}

pub struct Options { pub wfmt: u8, pub lm_argmax: bool, pub dry: bool, pub kv_fmt: u8 }
impl Default for Options { fn default() -> Self { Options { wfmt: W4, lm_argmax: true, dry: false, kv_fmt: W16 } } }

#[derive(Default, Clone)]
struct Layer {
    m: std::collections::BTreeMap<&'static str, usize>,   // DDR offsets by role (n1, q, k, ... , in_proj, A, ...)
    experts: Option<(usize, usize, usize)>, fe: usize, stride: usize, crb: usize,
}
impl Layer { fn get(&self, k: &str) -> Option<usize> { self.m.get(k).copied() } fn at(&self, k: &str) -> usize { self.m[k] } }

pub fn compile_decoder(cfg: &Value, w: &dyn Tensors, ctx: usize, o: &Options) -> Result<Image, String> {
    let d = dims(cfg)?;
    if o.kv_fmt != W16 && !o.dry { return Err("KV8 (KV smoothing) is not ported to Rust yet: use BF16 KV".into()); }
    let (h, l, nh, nkv, hd, f, v) = (d.h, d.l, d.nh, d.nkv, d.hd, d.f, d.v);
    if h % QK != 0 || f % QK != 0 || hd % QK != 0 || nh % nkv != 0 { return Err("dimensions must be multiples of 32".into()); }
    if !["silu", "gelu_pytorch_tanh"].contains(&d.act.as_str()) { return Err(format!("activation {} not supported", d.act)); }
    let ring = d.win.map(|w| w < ctx).unwrap_or(false);
    if ring && !d.win.unwrap().is_power_of_two() { return Err("ring buffer needs a power-of-two window".into()); }
    let wf = o.wfmt;
    let mut b = Builder::new(o.dry);
    let get = |name: &str| -> Result<Vec<f32>, String> { if o.dry { Ok(vec![]) } else { w.get(name) } };
    let shape = |name: &str| -> Result<Vec<usize>, String> { w.shape(name).ok_or_else(|| format!("tensor {name} missing")) };
    let nw = |mut x: Vec<f32>| { if d.gemma { for e in x.iter_mut() { *e += 1.0; } } x };
    let (mh, din, conv, dconv, mhd, n_st) = (d.mh, d.din, d.conv, d.dconv, d.mhd, d.n);

    // ---- DDR plan (offsets from R3)
    let mut consts: Vec<f64> = vec![-1.0, d.eps, 1.0 / h as f64, d.att_scale, 1.0 / hd as f64, d.emb_mult, 0.044715,
        (2.0 / std::f64::consts::PI).sqrt(), 0.5, 1.0, d.res_mult, 1.0 / d.logit_div, 1.0 / din as f64, 0.0];
    consts.extend((hd / 2..hd).chain(0..hd / 2).map(|i| i as f64));
    let consts: Vec<f32> = consts.iter().map(|x| *x as f32).collect();
    let o_const = b.table1(&consts);
    let mut npar = vec![0f32; 48];
    for (i, x) in [(0, 1.0 / h as f64), (1, d.eps), (16, 1.0 / hd as f64), (17, d.eps), (32, 1.0 / din as f64), (33, d.eps)] { npar[i] = x as f32; }
    let o_np = b.table1(&npar);
    let emb_shape = shape("model.embed_tokens.weight")?;
    let emb = get("model.embed_tokens.weight")?;
    let o_rope: Vec<(String, usize)> = d.theta.iter().map(|(t, th, p)| {
        let tb = if o.dry { vec![] } else { rope_table(hd, *th, ctx, p) };
        (t.clone(), if o.dry { b.table(&[], ctx, 2 * hd) } else { b.table(&tb, ctx, 2 * hd) })
    }).collect();
    let o_emb = b.rows(W8, &emb, emb_shape[0], emb_shape[1]);
    let emb_rb = row_bytes(W8, h);
    let rope_rb = row_bytes(FP32, 2 * hd);
    let names: [(&str, &str); 13] = [("n1", "input_layernorm"), ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
        ("o", "self_attn.o_proj"), ("g", "mlp.gate_proj"), ("u", "mlp.up_proj"), ("dn", "mlp.down_proj"), ("qn", "self_attn.q_norm"),
        ("kn", "self_attn.k_norm"), ("pa", "post_attention_layernorm"), ("pf", "pre_feedforward_layernorm"), ("pff", "post_feedforward_layernorm")];
    let mut lay: Vec<Layer> = vec![];
    for li in 0..l {
        let p = format!("model.layers.{li}.");
        let mut ly = Layer::default();
        for (k, n) in names {
            let name = format!("{p}{n}.weight");
            let Some(s) = w.shape(&name) else { continue };
            let off = if n.contains("norm") { b.table1(&if o.dry { vec![0f32; s[0]] } else { nw(get(&name)?) }) } else { b.matrix(wf, &get(&name)?, s[0], s[1]) };
            ly.m.insert(k, off);
        }
        let moe = if w.has(&format!("{p}mlp.experts.gate_up_proj")) { format!("{p}mlp.") } else { format!("{p}block_sparse_moe.") };
        if let Some(rk) = ["router.layer.weight", "router.weight", "gate.weight"].iter().map(|k| format!("{moe}{k}")).find(|k| w.has(k)) {
            if cfg.get("norm_topk_prob").and_then(|v| v.as_bool()) == Some(false) { return Err("shortcut: un-renormalised top-k routing not supported yet".into()); }
            let new = w.has(&format!("{moe}experts.gate_up_proj"));
            let (gun, dnn) = if new { (format!("{moe}experts.gate_up_proj"), format!("{moe}experts.down_proj")) } else { (format!("{moe}input_linear.weight"), format!("{moe}output_linear.weight")) };
            let (gs, ds) = (shape(&gun)?, shape(&dnn)?);
            let fe = ds[2];
            let (gu, dn) = (get(&gun)?, get(&dnn)?);
            let mut ex = vec![];
            for e in 0..d.e {
                let (gb, db) = (e * 2 * fe * gs[2], e * ds[1] * fe);
                let sl = |v: &Vec<f32>, a: usize, n: usize| if o.dry { vec![] } else { v[a..a + n].to_vec() };
                let g_ = b.matrix(wf, &sl(&gu, gb, fe * gs[2]), fe, gs[2]);
                let u_ = b.matrix(wf, &sl(&gu, gb + fe * gs[2], fe * gs[2]), fe, gs[2]);
                let d_ = b.matrix(wf, &sl(&dn, db, ds[1] * fe), ds[1], fe);
                ex.push((g_, u_, d_));
            }
            let stride = if ex.len() > 1 { ex[1].0 - ex[0].0 } else { 0 };
            if !ex.iter().enumerate().all(|(i, e)| e.0 - ex[0].0 == i * stride && e.1 - e.0 == ex[0].1 - ex[0].0 && e.2 - e.0 == ex[0].2 - ex[0].0) {
                return Err("experts must be uniform".into());
            }
            let rs = shape(&rk)?;
            let r_ = b.matrix(W16, &get(&rk)?, rs[0], rs[1]);   // routers stay BF16 (spec 3)
            ly.m.insert("router", r_);
            ly.experts = Some(ex[0]); ly.fe = fe; ly.stride = stride;
        }
        let sm = format!("{p}shared_mlp.");
        if w.has(&format!("{sm}input_linear.weight")) {   // Granite 4.0-H shared MLP: input_linear = [gate | up]
            let gu = get(&format!("{sm}input_linear.weight"))?;
            let ds = shape(&format!("{sm}output_linear.weight"))?;
            let sl = |a: usize, n: usize| if o.dry { vec![] } else { gu[a..a + n].to_vec() };
            let g_ = b.matrix(wf, &sl(0, f * h), f, h);
            let u_ = b.matrix(wf, &sl(f * h, f * h), f, h);
            let d_ = b.matrix(wf, &get(&format!("{sm}output_linear.weight"))?, ds[0], ds[1]);
            ly.m.insert("g", g_); ly.m.insert("u", u_); ly.m.insert("dn", d_);
        }
        let mm = format!("{p}mamba.");
        if w.has(&format!("{mm}in_proj.weight")) {   // Mamba-2 mixer; SSM input projections need 8-bit
            let is = shape(&format!("{mm}in_proj.weight"))?;
            let os = shape(&format!("{mm}out_proj.weight"))?;
            let ip = b.matrix(W8, &get(&format!("{mm}in_proj.weight"))?, is[0], is[1]);
            let op = b.matrix(wf, &get(&format!("{mm}out_proj.weight"))?, os[0], os[1]);
            let (cw, cb) = (get(&format!("{mm}conv1d.weight"))?, get(&format!("{mm}conv1d.bias"))?);
            let mut ct = vec![];   // rows k < dconv: conv weight tap k over all channels; last row: bias
            if !o.dry { for k in 0..dconv { ct.extend((0..conv).map(|c| cw[c * dconv + k])); } ct.extend(&cb); }
            let convw = b.table(&ct, dconv + 1, conv);
            let a_log = get(&format!("{mm}A_log"))?;
            let at = b.table1(&if o.dry { vec![0f32; mh] } else { a_log.iter().map(|x| -((*x as f64).exp()) as f32).collect() });
            let dtb = b.table1(&if o.dry { vec![0f32; mh] } else { get(&format!("{mm}dt_bias"))? });
            let dd = get(&format!("{mm}D"))?;
            let dx = b.table1(&if o.dry { vec![0f32; mh * mhd] } else { dd.iter().flat_map(|x| std::iter::repeat_n(*x, mhd)).collect() });
            let mn = b.table1(&if o.dry { vec![0f32; din] } else { get(&format!("{mm}norm.weight"))? });
            for (k, x) in [("in_proj", ip), ("out", op), ("convw", convw), ("A", at), ("dtb", dtb), ("Dx", dx), ("mnorm", mn)] { ly.m.insert(k, x); }
            ly.crb = row_bytes(FP32, conv);
        }
        lay.push(ly);
    }
    let o_norm = b.table1(&if o.dry { vec![0f32; h] } else { nw(get("model.norm.weight")?) });
    let (lm_name, lm_rows) = if w.has("lm_head.weight") { ("lm_head.weight", shape("lm_head.weight")?[0]) } else { ("model.embed_tokens.weight", emb_shape[0]) };
    let o_lm = b.matrix(wf, &if o.dry { vec![] } else if lm_name == "lm_head.weight" { get(lm_name)? } else { emb.clone() }, lm_rows, h);
    let kvs = kv_stride(hd, o.kv_fmt);
    let rows: Vec<usize> = d.types.iter().map(|t| if ring && t == "sliding_attention" { d.win.unwrap() } else if ATTN.contains(&t.as_str()) { ctx } else { 0 }).collect();
    let ssm_bytes = if mh > 0 { (dconv - 1) * row_bytes(FP32, conv) + mh * mhd * n_st * 4 } else { 0 };
    let mut kv_base = vec![0usize];
    for (r, t) in rows.iter().zip(&d.types) { kv_base.push(kv_base.last().unwrap() + if ATTN.contains(&t.as_str()) { 2 * nkv * r * kvs } else { ssm_bytes }); }
    let kv_off = |li: usize, kh: usize, which: usize| kv_base[li] + (kh * 2 + which) * rows[li] * kvs;
    let conv_off = |li: usize, k: usize| kv_base[li] + k * row_bytes(FP32, conv);
    let ssm_off = |li: usize, hh: usize| kv_base[li] + (dconv - 1) * row_bytes(FP32, conv) + hh * mhd * n_st * 4;

    // ---- scratchpad plan
    let c0 = b.alloc(consts.len());
    let (x, xn, nwb, ao) = (b.alloc(h), b.alloc(h), b.alloc(h.max(hd).max(if mh > 0 { din } else { 0 })), b.alloc(h));
    let (q, k, vv, att) = (b.alloc(nh * hd), b.alloc(nkv * hd), b.alloc(nkv * hd), b.alloc(nh * hd));
    let g = nh / nkv;
    let gc = (1..=16).filter(|c| g % c == 0).max().unwrap();
    let s = b.alloc(gc * pad_to(ctx, 16));
    let t = b.alloc(f.max(ctx).max(h).max(nh * hd).max(if mh > 0 { conv + din } else { 0 }));
    let np_ = b.alloc(48);
    let (mut ipb, mut cs, mut cw, mut xc, mut dta, mut atb, mut y) = (0, 0, 0, 0, 0, 0, 0);
    if mh > 0 {
        ipb = b.alloc(din + conv + mh); cs = b.alloc((dconv - 1) * conv); cw = b.alloc(conv); xc = b.alloc(conv);
        dta = b.alloc(2 * mh); atb = b.alloc(mh); y = b.alloc(din);
    }
    let (dt, da) = (dta, dta + mh);
    let ropes: Vec<(String, usize)> = o_rope.iter().map(|(t, _)| (t.clone(), b.alloc(2 * hd))).collect();
    let rope_at = |t: &str| ropes.iter().find(|(x, _)| x == t).map(|r| r.1);
    let (gb, ub, sb) = (b.alloc(f), b.alloc(f), b.alloc(16));
    let (rl, tk, mo) = if d.e > 0 { (b.alloc(d.e), b.alloc(2 * d.topk), b.alloc(h)) } else { (0, 0, 0) };
    let fe_max = lay.iter().map(|w| w.fe).max().unwrap_or(0);
    let eb = if fe_max > 0 { b.alloc(d.topk * 3 * fe_max) } else { 0 };
    let logits = b.alloc(if o.lm_argmax { 2 } else { v });
    let act_op = if d.act == "silu" { Op::VSWIGLU } else { Op::VGEGLU };

    let rmsnorm = |b: &mut Builder, xs: usize, ys: usize, off: Option<usize>, n: usize, pblk: usize, rows: usize| {
        if let Some(off) = off { b.loadrow(FP32, nwb, off, n, None); }
        let par = np_ + 16 * pblk;
        b.op(Op::VNORM).a(ys).b(xs).c(nwb as u32).imm((n | (par / 16) << 18) as u32).aux(rows as u16).done();
    };
    let softmax = |b: &mut Builder, xs: usize, n: usize, nreg: u8, scale: bool, rows: usize| {
        b.op(Op::VSOFTMAX).a(xs).b(xs).c((c0 + C_ATT) as u32).imm(n as u32).ra(nreg).aux(rows as u16).flags(scale as u8).done();
    };
    let residual = |b: &mut Builder, src: usize| {
        if d.res_mult != 1.0 { b.v(Op::VSCALE, src, src, c0 + C_RES, h); }
        b.v(Op::VADD, x, x, src, h);
    };
    let ffn = |b: &mut Builder, ys: usize, xs: usize, offs: (usize, usize, usize), fnn: usize, flags: u8| {
        b.gemv(wf, gb, xs, offs.0, fnn, h, 0, None);
        b.gemv(wf, ub, xs, offs.1, fnn, h, 0, None);
        b.v(act_op, t, gb, ub, fnn);
        b.gemv(wf, ys, t, offs.2, h, fnn, flags, None);
    };

    // ---- per-token program
    b.loadrow(FP32, c0, o_const, consts.len(), None);
    b.loadrow(FP32, np_, o_np, 48, None);
    b.li(6, emb_rb as i64); b.op(Op::MUL).ra(5).rb(R_TOK).c(6).done(); b.op(Op::ADD).ra(5).rb(5).c(R_W as u32).done();
    b.loadrow(W8, x, o_emb, h, Some(5));
    if d.emb_mult != 1.0 { b.v(Op::VSCALE, x, x, c0 + C_EMB, h); }
    if d.e > 0 {
        let l0 = &lay[0];
        if l0.experts.is_none() { return Err("config has experts but no MoE weights were recognised".into()); }
        b.li(R_ESTRIDE, l0.stride as i64);
    }
    b.li(6, rope_rb as i64); b.op(Op::MUL).ra(7).rb(R_POS).c(6).done(); b.op(Op::ADD).ra(7).rb(7).c(R_W as u32).done();
    for (tn, off) in &o_rope { b.loadrow(FP32, rope_at(tn).unwrap(), *off, 2 * hd, Some(7)); }
    b.li(6, kvs as i64); b.op(Op::MUL).ra(R_KVROW).rb(R_POS).c(6).done(); b.op(Op::ADD).ra(R_KVROW).rb(R_KVROW).c(R_KV as u32).done();
    if ring {
        let wn = d.win.unwrap();
        b.op(Op::ANDI).ra(R_RING).rb(R_POS).imm((wn - 1) as u32).done();
        b.op(Op::MUL).ra(R_RING).rb(R_RING).c(6).done(); b.op(Op::ADD).ra(R_RING).rb(R_RING).c(R_KV as u32).done();
        b.op(Op::ADDI).ra(R_NWIN).rb(R_POS).imm(1).done(); b.op(Op::MINI).ra(R_NWIN).rb(R_NWIN).imm(wn as u32).done();
    }
    for (li, ly) in lay.iter().enumerate() {
        b.op(Op::MARK).imm(li as u32).done();
        rmsnorm(&mut b, x, xn, ly.get("n1"), h, 0, 1);
        if ly.get("in_proj").is_some() {   // Mamba-2 decode step -> Y, then out_proj -> AO
            let (z, xbc, dtr) = (ipb, ipb + din, ipb + din + conv);
            b.gemv(W8, ipb, xn, ly.at("in_proj"), din + conv + mh, h, 0, None);
            for kk in 0..dconv - 1 { b.loadrow(FP32, cs + kk * conv, conv_off(li, kk), conv, Some(R_KV)); }
            for kk in 0..dconv {
                b.loadrow(FP32, cw, ly.at("convw") + kk * ly.crb, conv, None);
                let src = if kk == dconv - 1 { xbc } else { cs + kk * conv };
                b.v(Op::VMUL, if kk == 0 { xc } else { t }, src, cw, conv);
                if kk > 0 { b.v(Op::VADD, xc, xc, t, conv); }
            }
            b.loadrow(FP32, cw, ly.at("convw") + dconv * ly.crb, conv, None);
            b.v(Op::VADD, xc, xc, cw, conv);
            for kk in 0..dconv - 1 {
                b.op(Op::STOREROW).b(if kk == dconv - 2 { xbc } else { cs + (kk + 1) * conv }).c(conv as u32).rb(R_KV).imm(conv_off(li, kk) as u32).done();
            }
            b.v(Op::VSIGMOID, t, xc, 0, conv);
            b.v(Op::VMUL, xc, xc, t, conv);
            let (xs, bm, cm) = (xc, xc + din, xc + din + d.g * n_st);
            b.loadrow(FP32, atb, ly.at("dtb"), mh, None);
            b.v(Op::VADD, dt, dtr, atb, mh);
            b.v(Op::VSOFTPLUS, dt, dt, 0, mh);
            b.loadrow(FP32, atb, ly.at("A"), mh, None);
            b.v(Op::VMUL, da, dt, atb, mh);
            b.v(Op::VEXP, da, da, 0, mh);
            let shp = ((n_st / 16) << 8 | (mhd / 16)) as u16;
            if mh >= 256 || cm != bm + n_st { return Err("Mamba scan shape".into()); }
            b.li(14, dta as i64);
            b.op(Op::STSCAN).a(y).b(xs).c(bm as u32).ra(14).flags(mh as u8).aux(shp).rb(R_KV).imm(ssm_off(li, 0) as u32).done();
            b.loadrow(FP32, cw, ly.at("Dx"), din, None);
            b.v(Op::VMUL, t, xs, cw, din);
            b.v(Op::VADD, y, y, t, din);
            b.v(Op::VSWIGLU, y, z, y, din);
            rmsnorm(&mut b, y, y, ly.get("mnorm"), din, 2, 1);
            b.gemv(wf, ao, y, ly.at("out"), h, din, 0, None);
            residual(&mut b, ao);
            rmsnorm(&mut b, x, xn, ly.get("pa"), h, 0, 1);
        } else {
            // heads: q/k/v, norms, RoPE, KV append, grouped attention -> ATT
            let sliding = ring && d.types[li] == "sliding_attention";
            let (row_reg, n, nreg) = if sliding { (R_RING, 0usize, R_NWIN) } else { (R_KVROW, 1, R_POS) };
            b.gemv(wf, q, xn, ly.at("q"), nh * hd, h, 0, None);
            b.gemv(wf, k, xn, ly.at("k"), nkv * hd, h, 0, None);
            b.gemv(wf, vv, xn, ly.at("v"), nkv * hd, h, 0, None);
            if ly.get("qn").is_some() {
                rmsnorm(&mut b, q, q, ly.get("qn"), hd, 1, nh);
                rmsnorm(&mut b, k, k, ly.get("kn"), hd, 1, nkv);
            }
            if !d.nope {
                let r = rope_at(&d.types[li]).ok_or("no RoPE table for layer type")?;
                b.op(Op::VROPE).a(q).b(r).imm(hd as u32).aux(nh as u16).done();
                b.op(Op::VROPE).a(k).b(r).imm(hd as u32).aux(nkv as u16).done();
            }
            for kh in 0..nkv {
                b.op(Op::KVSTORE).b(k + kh * hd).aux((hd / QK) as u16).rb(row_reg).imm(kv_off(li, kh, 0) as u32).flags(o.kv_fmt << 2).done();
                b.op(Op::KVSTORE).b(vv + kh * hd).aux((hd / QK) as u16).rb(row_reg).imm(kv_off(li, kh, 1) as u32).flags(o.kv_fmt << 2).done();
            }
            for h0 in (0..nh).step_by(gc) {
                let (kh, aux) = (h0 / g, (hd / QK) as u16 | ((gc - 1) as u16) << 8);
                b.op(Op::KVDOT).a(s).b(q + h0 * hd).c(n as u32).ra(nreg).aux(aux).rb(R_KV).imm(kv_off(li, kh, 0) as u32).flags(o.kv_fmt << 2).done();
                softmax(&mut b, s, n, nreg, true, gc);
                b.op(Op::KVAXPY).a(att + h0 * hd).b(s).c(n as u32).ra(nreg).aux(aux).rb(R_KV).imm(kv_off(li, kh, 1) as u32).flags(o.kv_fmt << 2).done();
            }
            if ly.get("pf").is_some() {   // Gemma sandwich norms
                b.gemv(wf, ao, att, ly.at("o"), h, nh * hd, 0, None);
                rmsnorm(&mut b, ao, ao, ly.get("pa"), h, 0, 1);
                b.v(Op::VADD, x, x, ao, h);
                rmsnorm(&mut b, x, xn, ly.get("pf"), h, 0, 1);
            } else if d.res_mult != 1.0 {
                b.gemv(wf, ao, att, ly.at("o"), h, nh * hd, 0, None);
                residual(&mut b, ao);
                rmsnorm(&mut b, x, xn, ly.get("pa"), h, 0, 1);
            } else {
                b.gemv(wf, x, att, ly.at("o"), h, nh * hd, ACC, None);
                rmsnorm(&mut b, x, xn, ly.get("pa"), h, 0, 1);
            }
        }
        let dense = (ly.get("g").unwrap_or(0), ly.get("u").unwrap_or(0), ly.get("dn").unwrap_or(0));
        if let Some(ex) = ly.experts {   // MoE: y = sum_j p_j expert_{idx_j}(x), routing on chip
            let kk = d.topk;
            b.gemv(W16, rl, xn, ly.at("router"), d.e, h, 0, None);
            b.op(Op::VTOPK).a(tk).b(rl).imm(d.e as u32).aux(kk as u16).done();
            softmax(&mut b, tk, kk, 0, false, 1);
            let (rbase, off0) = b.seg(ex.0);
            let rel = (ex.0 - (ex.0 - off0), ex.1 - (ex.0 - off0), ex.2 - (ex.0 - off0));
            b.v(Op::VSCALE, mo, xn, c0 + C_ZERO, h);
            let bufs: Vec<(usize, usize, usize)> = (0..kk).map(|j| (eb + j * 3 * fe_max, eb + (j * 3 + 1) * fe_max, eb + (j * 3 + 2) * fe_max)).collect();
            let expert_base = |b: &mut Builder, j: usize| {
                b.op(Op::LDS).ra(R_EXP).a(tk + kk + j).done();
                b.op(Op::MUL).ra(R_EXP).rb(R_EXP).c(R_ESTRIDE as u32).done();
                b.op(Op::ADD).ra(R_EXP).rb(R_EXP).c(rbase as u32).done();
            };
            for (j, (gj, uj, _)) in bufs.iter().enumerate() {
                expert_base(&mut b, j);
                b.gemv(wf, *gj, xn, rel.0, ly.fe, h, 0, Some(R_EXP));
                b.gemv(wf, *uj, xn, rel.1, ly.fe, h, 0, Some(R_EXP));
            }
            for (gj, uj, tj) in &bufs { b.v(act_op, *tj, *gj, *uj, ly.fe); }
            for (j, (_, _, tj)) in bufs.iter().enumerate() {
                expert_base(&mut b, j);
                b.li(R_PW, (tk + j) as i64);
                b.op(Op::GEMV).flags(SCALE | wf << 2).aux((ly.fe / QK) as u16).imm(rel.2 as u32).a(mo).b(*tj).c(h as u32).ra(R_PW).rb(R_EXP).done();
            }
            if ly.get("g").is_some() {   // Granite 4.0-H: experts + always-on shared MLP
                ffn(&mut b, ao, xn, dense, f, 0);
                b.v(Op::VADD, mo, mo, ao, h);
            }
            residual(&mut b, mo);
        } else if ly.get("pff").is_some() {
            ffn(&mut b, ao, xn, dense, f, 0);
            rmsnorm(&mut b, ao, ao, ly.get("pff"), h, 0, 1);
            b.v(Op::VADD, x, x, ao, h);
        } else if d.res_mult != 1.0 {
            ffn(&mut b, ao, xn, dense, f, 0);
            residual(&mut b, ao);
        } else {
            ffn(&mut b, x, xn, dense, f, ACC);
        }
    }
    b.op(Op::MARK).imm(l as u32).done();
    rmsnorm(&mut b, x, xn, Some(o_norm), h, 0, 1);
    if d.logit_div != 1.0 { b.v(Op::VSCALE, xn, xn, c0 + C_LOGIT, h); }
    b.gemv(wf, logits, xn, o_lm, v, h, if o.lm_argmax { ARGMAX } else { 0 }, None);
    let _ = sb;
    let meta = json!({"arch": cfg["model_type"], "ctx": ctx, "logits": logits, "sp_top": b.sp_top, "lm_argmax": o.lm_argmax,
        "H": h, "L": l, "nH": nh, "nKV": nkv, "hd": hd, "F": f, "V": v, "eps": d.eps, "win": d.win, "gemma": d.gemma, "act": d.act,
        "att_scale": d.att_scale, "emb_mult": d.emb_mult, "res_mult": d.res_mult, "logit_div": d.logit_div, "E": d.e, "topk": d.topk,
        "nope": d.nope, "mh": mh, "types": d.types});
    let kvb = *kv_base.last().unwrap();
    b.image(kvb, meta)
}
