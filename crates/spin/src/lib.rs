//! Spinner's engine (replaces spinner/sp_cli.py): chat sessions on the bit-exact Rust reference machine.
//! Commands and events are the JSON the Spinner UI already speaks:
//!   {"cmd": "images"}                        -> {"images": [...]}
//!   {"cmd": "load", "image": PATH}           -> {"loaded": ..., "meta": {...}}
//!   {"cmd": "gen", "text": "...", "n": 64}   -> {"tok", "id", "pos"} / {"ms"} per token, then {"done": ...}
//! plus an X-ray summary per reply: {"xray": {instructions, weight bytes, VPU elements, KV rows, per-layer marks}}.
use serde_json::{json, Value};
use snape_core::machine::Machine;
use snape_core::Image;
use std::path::Path;
use std::time::Instant;

pub struct Session { m: Machine, tok: tokenizers::Tokenizer, ctx: usize, pos: usize, pending: Option<u32>, name: String }

fn images(dir: &Path) -> Value {
    let mut v: Vec<(std::time::SystemTime, Value)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".snp.npz"))
        .filter_map(|e| { let m = e.metadata().ok()?; Some((m.modified().ok()?, json!({"file": e.file_name().to_string_lossy(), "path": e.path(),
            "mb": (m.len() as f64 / 1e5).round() / 10.0}))) }).collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    Value::Array(v.into_iter().map(|x| x.1).collect())
}

impl Session {
    pub fn load(path: &Path) -> Result<(Session, Value), String> {
        let t0 = Instant::now();
        let img = Image::load(path)?;
        if img.meta["lm_argmax"] == json!(false) { return Err("image was compiled without on-chip ARGMAX".into()); }
        let hf = img.meta["hf"].as_str().ok_or("image has no model id (meta.hf): recompile it with Potionmaster")?.to_string();
        let tok = snape_hf::Repo::new(&hf).tokenizer()?;
        let ctx = img.meta["ctx"].as_u64().unwrap_or(0) as usize;
        let meta = json!({"arch": img.meta["arch"], "hf": hf, "L": img.meta["L"], "H": img.meta["H"], "V": img.meta["V"], "ctx": ctx});
        let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let s = Session { m: Machine::new(&img)?, tok, ctx, pos: 0, pending: None, name: name.clone() };
        Ok((s, json!({"loaded": name, "mode": "exact", "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "meta": meta})))
    }

    /// Greedy reply to `text`, n tokens at most; every event goes to `emit`. The KV cache persists across calls.
    pub fn gen(&mut self, text: &str, n: usize, emit: &mut dyn FnMut(Value)) -> Result<(), String> {
        let enc = self.tok.encode(text, self.pos == 0).map_err(|e| e.to_string())?;
        let mut feed: Vec<u32> = self.pending.take().into_iter().collect();   // shown last time, not yet in the KV
        feed.extend(enc.get_ids());
        if feed.is_empty() { return Err("empty prompt".into()); }
        if self.pos + feed.len() + n > self.ctx { return Err(format!("context full ({} positions); reload the image to start over", self.ctx)); }
        let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<eos>", "</s>", "<end_of_turn>"].iter().filter_map(|s| self.tok.token_to_id(s)).collect();
        let (t_all, act0, marks0) = (Instant::now(), self.m.act.clone(), self.m.trace.len());
        let mut next = 0u32;
        for t in &feed {
            next = self.m.step(*t as usize, self.pos)?.ok_or("program produced no token")? as u32;
            self.pos += 1;
        }
        let (mut out, mut shown) = (Vec::<u32>::new(), String::new());
        for _ in 0..n {
            out.push(next);
            let text = self.tok.decode(&out, false).map_err(|e| e.to_string())?;
            emit(json!({"tok": text.get(shown.len()..).unwrap_or(""), "id": next, "pos": self.pos}));
            shown = text;
            if stops.contains(&next) { self.pending = Some(next); break; }
            let t1 = Instant::now();
            next = self.m.step(next as usize, self.pos)?.ok_or("program produced no token")? as u32;
            self.pos += 1;
            emit(json!({"ms": (t1.elapsed().as_secs_f64() * 1e4).round() / 10.0}));
        }
        let secs = t_all.elapsed().as_secs_f64();
        let a = &self.m.act;
        emit(json!({"xray": {"instr": a.instr - act0.instr, "weight_bytes": a.weight_bytes - act0.weight_bytes, "gemv_rows": a.gemv_rows - act0.gemv_rows,
            "vpu_elems": a.vpu_elems - act0.vpu_elems, "kv_rows": a.kv_rows - act0.kv_rows, "state_bytes": a.state_bytes - act0.state_bytes,
            "tokens": feed.len() + out.len(), "layers": self.m.trace[marks0..].len()}}));
        self.m.trace.truncate(marks0);
        emit(json!({"done": self.tok.decode(&out, false).unwrap_or_default(), "tokens": out.len(), "secs": (secs * 100.0).round() / 100.0,
            "tok_s": ((out.len() as f64 / secs.max(1e-9)) * 100.0).round() / 100.0, "pos": self.pos}));
        Ok(())
    }
    pub fn name(&self) -> &str { &self.name }
}

/// Command dispatcher for the app and the CLI: one JSON command, events through `emit`.
pub struct Engine { pub session: Option<Session>, pub images_dir: std::path::PathBuf }
impl Engine {
    pub fn handle(&mut self, c: &Value, emit: &mut dyn FnMut(Value)) {
        let r: Result<(), String> = (|| {
            match c["cmd"].as_str().unwrap_or("") {
                "images" => { emit(json!({"images": images(&self.images_dir)})); Ok(()) }
                "load" => {
                    let (s, ev) = Session::load(Path::new(c["image"].as_str().ok_or("load needs image")?))?;
                    self.session = Some(s);
                    emit(ev);
                    Ok(())
                }
                "gen" => {
                    let s = self.session.as_mut().ok_or("load an image first")?;
                    s.gen(c["text"].as_str().unwrap_or(""), c["n"].as_u64().unwrap_or(64) as usize, emit)
                }
                other => Err(format!("unknown cmd {other:?}")),
            }
        })();
        if let Err(e) = r { emit(json!({"error": e})); }
    }
}
