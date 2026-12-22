//! potion: Potionmaster's backend in Rust (replaces compiler/pm_cli.py; same JSON). Used by the potion CLI and the
//! Potionmaster app.
//!
//!   potion plan    <hf-id | folder> [--fmt w4|w8|w16] [--ctx N] [--kv8] [--fpga KEY|all]
//!   potion compile <hf-id | folder> [--fmt ...] [--ctx N]      -> $SNAPE_IMAGES (default ./images)
//!   potion images | fpgas
//! compile also prints {"progress": file, "done": bytes, "total": bytes} lines. Errors: {"error": "..."}, exit 1.
use serde_json::{json, Value};
use snape_core::asm::Tensors;
use snape_core::decoder::{compile_decoder, Options};
use snape_core::formats::{W16, W4, W8};
use snape_core::perf::{chips, fpgas, program, token_cycles};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SUPPORTED: [&str; 6] = ["llama", "qwen3", "qwen3_moe", "gemma3_text", "granitemoe", "granitemoehybrid"];

struct Shapes(BTreeMap<String, Vec<usize>>);
impl Tensors for Shapes {
    fn shape(&self, n: &str) -> Option<Vec<usize>> { self.0.get(n).cloned() }
    fn get(&self, _: &str) -> Result<Vec<f32>, String> { Err("shapes only".into()) }
}
struct Real(snape_hf::Weights);
impl Tensors for Real {
    fn shape(&self, n: &str) -> Option<Vec<usize>> { self.0.shape(n) }
    fn get(&self, n: &str) -> Result<Vec<f32>, String> { self.0.get(n) }
}

pub fn images_dir() -> PathBuf { std::env::var_os("SNAPE_IMAGES").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("images")) }
fn fmt_code(s: &str) -> Result<u8, String> { match s { "w4" => Ok(W4), "w8" => Ok(W8), "w16" => Ok(W16), _ => Err(format!("unknown format {s}")) } }
fn r1(x: f64, d: i32) -> f64 { let p = 10f64.powi(d); (x * p).round() / p }

pub fn plan(model: &str, ctx: usize, fmt: &str, kv8: bool, fpga: &str) -> Result<Value, String> {
    let t0 = Instant::now();
    let repo = snape_hf::Repo::new(model);
    let cfg = repo.config()?;
    let mt = cfg["model_type"].as_str().unwrap_or("").to_string();
    if !SUPPORTED.contains(&mt.as_str()) { return Err(format!("model_type '{mt}' not supported yet; supported: {SUPPORTED:?}")); }
    let opts = Options { wfmt: fmt_code(fmt)?, lm_argmax: true, dry: true, kv_fmt: if kv8 { 0 } else { W16 } };
    let img = compile_decoder(&cfg, &Shapes(repo.shapes()?), ctx, &opts)?;
    let prog = program(&img)?;
    let fp = fpgas();
    let mut hws: Vec<_> = if fpga == "all" { fp } else { vec![fp.into_iter().find(|h| h.key == fpga).ok_or(format!("unknown fpga {fpga}"))?] };
    hws.extend(chips());
    let mut positions = vec![0u64];
    if ctx > 1 { positions.push(ctx as u64 - 1); }
    let mut rows = vec![];
    for hw in &hws {
        for &pos in &positions {
            let (cyc, busy) = token_cycles(&img, hw, pos, &prog);
            let tot: f64 = busy.values().sum::<f64>().max(1.0);
            let mut b: Vec<_> = busy.into_iter().collect();
            b.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
            let bm: serde_json::Map<String, Value> = b.into_iter().take(6).map(|(k, v)| (k, json!(r1(100.0 * v / tot, 1)))).collect();
            rows.push(json!({"hw": hw.name, "chip": hw.chip, "pos": pos, "tok_s": r1(hw.f_hz / cyc, 1), "cycles": cyc as u64, "busy": bm}));
        }
    }
    let m = &img.meta;
    Ok(json!({"model": model, "family": mt, "layers": cfg["num_hidden_layers"], "hidden": cfg["hidden_size"],
        "experts": cfg.get("num_experts").or(cfg.get("num_local_experts")).cloned().unwrap_or(Value::Null), "fmt": fmt, "ctx": ctx,
        "weight_gb": r1(m["weight_bytes"].as_f64().unwrap_or(0.0) / 1e9, 3), "instr": m["n_instr"],
        "kv_mb": r1(m["kv_bytes"].as_f64().unwrap_or(0.0) / 1e6, 1), "secs": r1(t0.elapsed().as_secs_f64(), 2), "perf": rows}))
}

pub fn compile(model: &str, ctx: usize, fmt: &str, progress: &mut dyn FnMut(Value)) -> Result<Value, String> {
    let t0 = Instant::now();
    let repo = snape_hf::Repo::new(model);
    let cfg = repo.config()?;
    let mut say = |f: &str, done: u64, total: u64| progress(json!({"progress": f, "done": done, "total": total}));
    let w = repo.weights(&mut say)?;
    repo.fetch("tokenizer.json", &mut say)?;   // Spinner needs it next to the weights
    progress(json!({"progress": "compiling", "done": 0, "total": 0}));
    let mut img = compile_decoder(&cfg, &Real(w), ctx, &Options { wfmt: fmt_code(fmt)?, ..Default::default() })?;
    img.meta["hf"] = json!(model);
    let dir = images_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let p = Path::new(model);
    let name = if p.is_dir() { p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or("model".into()) } else { model.replace('/', "_") };
    let out = dir.join(format!("{name}_{fmt}_ctx{ctx}.snp.npz"));
    img.save(&out)?;
    let mb = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0) as f64 / 1e6;
    Ok(json!({"file": out.file_name().unwrap().to_string_lossy(), "mb": r1(mb, 1), "instr": img.meta["n_instr"], "secs": r1(t0.elapsed().as_secs_f64(), 1)}))
}

/// Compiled images in `dir` (default: the images folder), newest first.
pub fn images(dir: Option<&str>) -> Value {
    let dir = dir.map(PathBuf::from).unwrap_or_else(images_dir);
    let mut v: Vec<(std::time::SystemTime, Value)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".snp.npz"))
        .filter_map(|e| { let m = e.metadata().ok()?; let t = m.modified().ok()?;
            let when = t.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
            Some((t, json!({"file": e.file_name().to_string_lossy(), "path": e.path(), "mb": r1(m.len() as f64 / 1e6, 1), "when": when}))) })
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    Value::Array(v.into_iter().map(|x| x.1).collect())
}

pub fn fpgas_json() -> Value { Value::Array(fpgas().iter().map(|h| json!({"key": h.key, "name": h.name, "open": h.open})).collect()) }

/// The CLI / app entry: argv-style arguments -> JSON result.
pub fn run(a: &[String], progress: &mut dyn FnMut(Value)) -> Result<Value, String> {
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let model = a.get(1).filter(|m| !m.starts_with("--")).cloned().unwrap_or_default();
    let fmt = flag("--fmt").unwrap_or("w4".into());
    let ctx: usize = flag("--ctx").and_then(|s| s.parse().ok()).unwrap_or(2048);
    match a.first().map(String::as_str) {
        Some("images") => Ok(images(a.get(1).map(String::as_str))),
        Some("fpgas") => Ok(fpgas_json()),
        Some(c @ ("plan" | "compile")) if !model.is_empty() && (1..=1 << 20).contains(&ctx) => {
            if c == "plan" { plan(&model, ctx, &fmt, a.iter().any(|x| x == "--kv8"), &flag("--fpga").unwrap_or("zynqmp".into())) } else { compile(&model, ctx, &fmt, progress) }
        }
        _ => Err("usage: potion plan|compile MODEL [--fmt w4|w8|w16] [--ctx N] [--kv8] [--fpga KEY|all] | potion images [DIR] | potion fpgas".into()),
    }
}
