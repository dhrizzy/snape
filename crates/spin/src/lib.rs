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

pub struct Session { m: Machine, tok: tokenizers::Tokenizer, ctx: usize, pos: usize, pending: Option<u32>, name: String,
    chat: Option<Chat>, history: Vec<Value>, fed: String }

/// The model's own chat template (tokenizer_config.json / chat_template.jinja): instruct models answer only when the
/// prompt is wrapped the way they were trained; raw text just gets continued.
struct Chat { src: String, bos: String, eos: String }
impl Chat {
    fn load(repo: &snape_hf::Repo) -> Option<Chat> {
        let cfg: Value = repo.fetch("tokenizer_config.json", &mut |_, _, _| {}).ok()
            .and_then(|p| std::fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null);
        let tokstr = |v: &Value| v.as_str().or(v["content"].as_str()).unwrap_or("").to_string();
        let src = match &cfg["chat_template"] {
            Value::String(t) => Some(t.clone()),
            Value::Array(a) => a.iter().find(|t| t["name"] == "default").and_then(|t| t["template"].as_str()).map(String::from),
            _ => None,
        }.or_else(|| repo.fetch("chat_template.jinja", &mut |_, _, _| {}).ok().and_then(|p| std::fs::read_to_string(p).ok()))?;
        Some(Chat { src, bos: tokstr(&cfg["bos_token"]), eos: tokstr(&cfg["eos_token"]) })
    }
    fn render(&self, msgs: &[Value], gen: bool) -> Result<String, String> {
        let mut env = minijinja::Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |m: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, m)) });
        env.add_template("chat", &self.src).map_err(|e| format!("chat template: {e}"))?;
        env.get_template("chat").unwrap().render(minijinja::context! { messages => msgs, add_generation_prompt => gen,
            bos_token => &self.bos, eos_token => &self.eos, enable_thinking => false }).map_err(|e| format!("chat template: {e}"))
    }
}

/// Text to feed for the newest turn, given what the KV cache already holds (`fed`) and the full render.
/// Templates may re-render the previous answer differently once a new question follows (Qwen3 drops its empty
/// <think> block), so anchor on that answer: feed only what the template puts after it.
fn turn_delta(fed: &str, full: &str, last_reply: &str, user: &str) -> String {
    if full.starts_with(fed) { return full[fed.len()..].to_string(); }
    let head = &full[..full.rfind(user).unwrap_or(full.len())];   // the reply sits before the new question
    if let (false, Some(i), Some(j)) = (last_reply.is_empty(), head.rfind(last_reply), fed.rfind(last_reply)) {
        let (after, fed_after) = (&full[i + last_reply.len()..], &fed[j + last_reply.len()..]);
        return after.strip_prefix(fed_after).unwrap_or(after).to_string();
    }
    let lcp = full.char_indices().zip(fed.chars()).take_while(|((_, a), b)| a == b).last().map_or(0, |((i, a), _)| i + a.len_utf8());
    full[lcp..].to_string()
}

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
        let repo = snape_hf::Repo::new(&hf);
        let tok = repo.tokenizer()?;
        let chat = Chat::load(&repo);
        let ctx = img.meta["ctx"].as_u64().unwrap_or(0) as usize;
        let meta = json!({"arch": img.meta["arch"], "hf": hf, "L": img.meta["L"], "H": img.meta["H"], "V": img.meta["V"], "ctx": ctx, "chat": chat.is_some()});
        let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let s = Session { m: Machine::new(&img)?, tok, ctx, pos: 0, pending: None, name: name.clone(), chat, history: vec![], fed: String::new() };
        Ok((s, json!({"loaded": name, "mode": "exact", "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "meta": meta})))
    }

    /// Greedy reply to `text`, n tokens at most; every event goes to `emit`. The KV cache persists across calls.
    pub fn gen(&mut self, text: &str, n: usize, emit: &mut dyn FnMut(Value)) -> Result<(), String> {
        let enc = match &self.chat {
            Some(c) => {
                let last = self.history.last().and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
                let mut h = self.history.clone();
                h.push(json!({"role": "user", "content": text.trim()}));
                let full = c.render(&h, true)?;
                let delta = turn_delta(&self.fed, &full, &last, text.trim());
                self.history = h;
                self.fed.push_str(&delta);
                self.tok.encode(delta, false)   // the template already carries BOS
            }
            None => self.tok.encode(text, self.pos == 0),
        }.map_err(|e| e.to_string())?;
        let mut feed: Vec<u32> = self.pending.take().into_iter().collect();   // shown last time, not yet in the KV
        feed.extend(enc.get_ids());
        if feed.is_empty() { return Err("empty prompt".into()); }
        if self.pos + feed.len() + n > self.ctx { return Err(format!("context full ({} positions); reload the image to start over", self.ctx)); }
        let eos = self.chat.as_ref().map(|c| c.eos.clone()).unwrap_or_default();
        let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<eos>", "</s>", "<end_of_turn>", "<|eot_id|>", "<|end_of_text|>", "<|end|>", eos.as_str()]
            .iter().filter_map(|s| self.tok.token_to_id(s)).collect();
        let (t_all, act0, marks0) = (Instant::now(), self.m.act.clone(), self.m.trace.len());
        let mut next = 0u32;
        for t in &feed {
            next = self.m.step(*t as usize, self.pos)?.ok_or("program produced no token")? as u32;
            self.pos += 1;
        }
        let (mut out, mut shown) = (Vec::<u32>::new(), String::new());
        let mut stop = None;
        for _ in 0..n {
            if stops.contains(&next) { stop = Some(next); self.pending = stop; break; }   // end of turn: not shown, fed next time
            out.push(next);
            let text = self.tok.decode(&out, false).map_err(|e| e.to_string())?;
            emit(json!({"tok": text.get(shown.len()..).unwrap_or(""), "id": next, "pos": self.pos}));
            shown = text;
            let t1 = Instant::now();
            next = self.m.step(next as usize, self.pos)?.ok_or("program produced no token")? as u32;
            self.pos += 1;
            emit(json!({"ms": (t1.elapsed().as_secs_f64() * 1e4).round() / 10.0}));
        }
        if self.chat.is_some() {
            let all: Vec<u32> = out.iter().copied().chain(stop).collect();
            self.fed.push_str(&self.tok.decode(&all, false).unwrap_or_default());
            let reply = self.tok.decode(&out, true).unwrap_or_default();
            self.history.push(json!({"role": "assistant", "content": reply.trim()}));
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

#[cfg(test)]
mod tests {
    use super::turn_delta;
    #[test]
    fn deltas() {
        // template re-renders history identically: feed just the new part
        assert_eq!(turn_delta("<s>A: hi\nB: yo</s>", "<s>A: hi\nB: yo</s>A: x\nB:", "yo", "x"), "A: x\nB:");
        // Qwen3: the answer was generated after an empty think block the re-render drops; newline after the stop token
        let fed = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nyo<|im_end|>";
        let full = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(turn_delta(fed, full, "yo", "x"), "\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n");
        // reply cut off by the token limit: the end-of-turn marker still has to go in
        assert_eq!(turn_delta("Q\nyo", "Q2\nyo<e>\nU2", "yo", "U2"), "<e>\nU2");
        // the user repeating the answer must not move the anchor
        assert_eq!(turn_delta("[a]yo<e>", "[a]yo<e>[u]yo[a]", "yo", "yo"), "[u]yo[a]");
    }
}
