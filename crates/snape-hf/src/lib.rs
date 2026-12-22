//! HuggingFace access for SNAPE without Python, mirroring compiler/hfio.py:
//! config.json (with the fields transformers would derive), safetensors tensor shapes from header bytes only
//! (HTTP range requests: planning downloads nothing), memory-mapped weights converted to f32 on demand, and the
//! native tokenizers crate. Files are cached under $SNAPE_CACHE/hf/<org>--<name>/ (default ~/.cache/snape).
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub fn endpoint() -> String { std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()) }
pub fn cache_root() -> PathBuf {
    std::env::var_os("SNAPE_CACHE").map(PathBuf::from)
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_else(std::env::temp_dir).join(".cache").join("snape")).join("hf")
}

fn get(url: &str, range: Option<(u64, u64)>) -> Result<ureq::Response, String> {
    let mut r = ureq::get(url).set("User-Agent", "snape");
    if let Ok(t) = std::env::var("HF_TOKEN") { r = r.set("Authorization", &format!("Bearer {t}")); }
    if let Some((a, b)) = range { r = r.set("Range", &format!("bytes={a}-{b}")); }
    r.call().map_err(|e| match e {
        ureq::Error::Status(401 | 403, _) => format!("{url}: gated or private (set HF_TOKEN)"),
        ureq::Error::Status(404, _) => format!("{url}: not found"),
        e => format!("{url}: {e}"),
    })
}

/// A model source: an HF repo id or a local folder with config.json + *.safetensors.
#[derive(Clone, Debug)]
pub struct Repo { pub id: String, local: Option<PathBuf> }

impl Repo {
    pub fn new(id: &str) -> Repo {
        let p = Path::new(id);
        Repo { id: id.to_string(), local: p.is_dir().then(|| p.to_path_buf()) }
    }
    fn cache_dir(&self) -> PathBuf { cache_root().join(self.id.replace('/', "--")) }

    /// Path of `name`, downloading it into the cache once. `progress(file, done, total)`.
    pub fn fetch(&self, name: &str, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<PathBuf, String> {
        if let Some(d) = &self.local { return Ok(d.join(name)); }
        let out = self.cache_dir().join(name);
        if out.exists() { return Ok(out); }
        std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
        let r = get(&format!("{}/{}/resolve/main/{name}", endpoint(), self.id), None)?;
        let total: u64 = r.header("Content-Length").and_then(|s| s.parse().ok()).unwrap_or(0);
        let tmp = out.with_extension("part");
        let mut f = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let (mut rd, mut buf, mut done, mut last) = (r.into_reader(), vec![0u8; 1 << 20], 0u64, 0u64);
        loop {
            let n = rd.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 { break; }
            f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            done += n as u64;
            if done - last >= 8 << 20 || done == total { last = done; progress(name, done, total); }
        }
        drop(f);
        std::fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// config.json as JSON, with the fields transformers derives (the compiler reads the derived form).
    pub fn config(&self) -> Result<Value, String> {
        let p = if self.id.ends_with(".json") { PathBuf::from(&self.id) } else { self.fetch("config.json", &mut |_, _, _| {})? };
        let mut raw: Value = serde_json::from_slice(&std::fs::read(&p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        if let Some(tc) = raw.get("text_config").cloned() {
            let gemma3 = raw["model_type"] == "gemma3";
            raw = tc;
            if gemma3 { raw["model_type"] = json!("gemma3_text"); }
        }
        normalise(&mut raw);
        Ok(raw)
    }

    fn shard_names(&self) -> Vec<String> {
        let idx = self.fetch("model.safetensors.index.json", &mut |_, _, _| {}).ok()
            .and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        match idx {
            Some(v) => {
                let mut s: Vec<String> = v["weight_map"].as_object().map(|m| m.values().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                s.sort(); s.dedup(); s
            }
            None => vec!["model.safetensors".into()],
        }
    }

    /// Parsed header of one shard and where its data starts: from the file if present, else two range requests.
    fn header(&self, shard: &str) -> Result<(Value, u64), String> {
        let local = self.local.as_ref().map(|d| d.join(shard)).unwrap_or_else(|| self.cache_dir().join(shard));
        if local.exists() {
            let mut f = std::fs::File::open(&local).map_err(|e| e.to_string())?;
            let mut n8 = [0u8; 8];
            f.read_exact(&mut n8).map_err(|e| e.to_string())?;
            let n = u64::from_le_bytes(n8);
            let mut h = vec![0u8; n as usize];
            f.read_exact(&mut h).map_err(|e| e.to_string())?;
            return Ok((serde_json::from_slice(&h).map_err(|e| e.to_string())?, 8 + n));
        }
        let url = format!("{}/{}/resolve/main/{shard}", endpoint(), self.id);
        let mut n8 = [0u8; 8];
        get(&url, Some((0, 7)))?.into_reader().read_exact(&mut n8).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n8);
        let mut h = Vec::new();
        get(&url, Some((8, 8 + n - 1)))?.into_reader().read_to_end(&mut h).map_err(|e| e.to_string())?;
        Ok((serde_json::from_slice(&h).map_err(|e| e.to_string())?, 8 + n))
    }

    /// Tensor name -> shape, from headers only (nothing downloaded beyond a few KB).
    pub fn shapes(&self) -> Result<BTreeMap<String, Vec<usize>>, String> {
        let mut out = BTreeMap::new();
        for s in self.shard_names() {
            let (h, _) = self.header(&s)?;
            for (k, v) in h.as_object().ok_or("bad safetensors header")? {
                if k == "__metadata__" { continue; }
                out.insert(k.clone(), v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect());
            }
        }
        Ok(alias_shapes(out))
    }

    /// All tensors, memory-mapped (downloads the shards if needed); values convert to f32 on access.
    pub fn weights(&self, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<Weights, String> {
        let mut w = Weights::default();
        for s in self.shard_names() {
            let path = self.fetch(&s, progress)?;
            let (h, off) = self.header(&s)?;
            let f = std::fs::File::open(&path).map_err(|e| e.to_string())?;
            let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;   // read-only, file not modified
            let mi = w.maps.len();
            w.maps.push(map);
            for (k, v) in h.as_object().ok_or("bad safetensors header")? {
                if k == "__metadata__" { continue; }
                let o = v["data_offsets"].as_array().ok_or("offsets")?;
                w.tensors.insert(k.clone(), Tensor {
                    map: mi, start: off as usize + o[0].as_u64().unwrap_or(0) as usize, end: off as usize + o[1].as_u64().unwrap_or(0) as usize,
                    dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                    shape: v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
                });
            }
        }
        w.alias();
        Ok(w)
    }

    pub fn tokenizer(&self) -> Result<tokenizers::Tokenizer, String> {
        let p = self.fetch("tokenizer.json", &mut |_, _, _| {})?;
        tokenizers::Tokenizer::from_file(p).map_err(|e| e.to_string())
    }
}

/// Fields transformers derives when loading Gemma 3 and Granite 4.0-H configs (as hfio.config does).
pub fn normalise(raw: &mut Value) {
    let mt = raw["model_type"].as_str().unwrap_or("").to_string();
    let l = raw["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
    if mt == "gemma3_text" {
        let pat = raw["sliding_window_pattern"].as_u64().unwrap_or(6) as usize;
        if raw.get("layer_types").is_none() {
            raw["layer_types"] = json!((0..l).map(|i| if (i + 1) % pat == 0 { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>());
        }
        if raw.get("rope_parameters").is_none() {
            let mut full = json!({"rope_type": "default", "rope_theta": raw.get("rope_theta").cloned().unwrap_or(json!(1e6))});
            if let Some(sc) = raw["rope_scaling"].as_object() { for (k, v) in sc { full[k] = v.clone(); } }
            raw["rope_parameters"] = json!({
                "sliding_attention": {"rope_type": "default", "rope_theta": raw.get("rope_local_base_freq").cloned().unwrap_or(json!(10000.0))},
                "full_attention": full});
        }
    }
    if mt == "granitemoehybrid" {
        let src = raw.get("layer_types").or_else(|| raw.get("layers_block_type")).cloned().unwrap_or(json!([]));
        raw["layer_types"] = json!(src.as_array().map(|a| a.iter().map(|t| match t.as_str().unwrap_or("") {
            "mamba" => "linear_attention".to_string(), "attention" => "full_attention".to_string(), s => s.to_string() }).collect::<Vec<_>>()).unwrap_or_default());
        if raw.get("time_step_limit").is_none() { raw["time_step_limit"] = json!([0.0, f64::INFINITY]); }
    }
}

fn expert_key(k: &str) -> Option<(String, usize, String)> {   // "<pre>.experts.<e>.<gate|up|down>_proj.weight"
    let i = k.find(".experts.")?;
    let rest = &k[i + 9..];
    let (e, tail) = rest.split_once('.')?;
    let part = tail.strip_suffix("_proj.weight")?;
    if !matches!(part, "gate" | "up" | "down") { return None; }
    Some((k[..i + 9].to_string(), e.parse().ok()?, part.to_string()))
}

/// The same renames hfio._alias does: tied lm_head, multimodal prefix, per-expert -> fused [E, 2F, H] / [E, H, F].
fn alias_shapes(mut t: BTreeMap<String, Vec<usize>>) -> BTreeMap<String, Vec<usize>> {
    if !t.contains_key("lm_head.weight") { if let Some(s) = t.get("model.embed_tokens.weight").cloned() { t.insert("lm_head.weight".into(), s); } }
    for k in t.keys().filter(|k| k.starts_with("model.language_model.")).cloned().collect::<Vec<_>>() {
        let v = t.remove(&k).unwrap(); t.insert(format!("model.{}", &k[21..]), v);
    }
    let mut groups: BTreeMap<String, (usize, Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for k in t.keys().cloned().collect::<Vec<_>>() {
        if let Some((pre, e, part)) = expert_key(&k) {
            let s = t.remove(&k).unwrap();
            let g = groups.entry(pre).or_default();
            g.0 = g.0.max(e + 1);
            if part == "gate" { g.1 = s } else if part == "down" { g.2 = s }
        }
    }
    for (pre, (e, gate, down)) in groups {
        t.insert(format!("{pre}gate_up_proj"), vec![e, 2 * gate[0], gate[1]]);
        t.insert(format!("{pre}down_proj"), vec![e, down[0], down[1]]);
    }
    t
}

struct Tensor { map: usize, start: usize, end: usize, dtype: String, shape: Vec<usize> }

/// Memory-mapped checkpoint; `get` returns f32 values (BF16 / F16 / F32 widened exactly), row-major.
#[derive(Default)]
pub struct Weights { maps: Vec<memmap2::Mmap>, tensors: BTreeMap<String, Tensor>, fused: BTreeMap<String, (Vec<String>, Vec<usize>)> }

impl Weights {
    fn alias(&mut self) {
        if !self.tensors.contains_key("lm_head.weight") {
            if let Some(t) = self.tensors.get("model.embed_tokens.weight") {
                let c = Tensor { map: t.map, start: t.start, end: t.end, dtype: t.dtype.clone(), shape: t.shape.clone() };
                self.tensors.insert("lm_head.weight".into(), c);
            }
        }
        for k in self.tensors.keys().filter(|k| k.starts_with("model.language_model.")).cloned().collect::<Vec<_>>() {
            let v = self.tensors.remove(&k).unwrap(); self.tensors.insert(format!("model.{}", &k[21..]), v);
        }
        let mut groups: BTreeMap<String, usize> = BTreeMap::new();
        for k in self.tensors.keys() { if let Some((pre, e, _)) = expert_key(k) { let g = groups.entry(pre).or_default(); *g = (*g).max(e + 1); } }
        for (pre, e) in groups {   // fused views, assembled on access (same layout as transformers >= 5)
            let g = &self.tensors[&format!("{pre}0.gate_proj.weight")].shape;
            let d = &self.tensors[&format!("{pre}0.down_proj.weight")].shape;
            let gu: Vec<String> = (0..e).flat_map(|i| [format!("{pre}{i}.gate_proj.weight"), format!("{pre}{i}.up_proj.weight")]).collect();
            self.fused.insert(format!("{pre}gate_up_proj"), (gu, vec![e, 2 * g[0], g[1]]));
            self.fused.insert(format!("{pre}down_proj"), ((0..e).map(|i| format!("{pre}{i}.down_proj.weight")).collect(), vec![e, d[0], d[1]]));
        }
    }
    pub fn names(&self) -> Vec<String> {
        self.tensors.keys().filter(|k| expert_key(k).is_none()).chain(self.fused.keys()).cloned().collect()
    }
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(|t| t.shape.clone()).or_else(|| self.fused.get(name).map(|f| f.1.clone()))
    }
    pub fn get(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Some((parts, _)) = self.fused.get(name) {
            let mut v = Vec::new();
            for p in parts { v.extend(self.get(p)?); }
            return Ok(v);
        }
        let t = self.tensors.get(name).ok_or_else(|| format!("tensor {name} not in checkpoint"))?;
        let b = &self.maps[t.map][t.start..t.end];
        Ok(match t.dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => return Err(format!("{name}: dtype {d} not supported")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_checkpoint_bf16_tied_and_experts() {
        let d = std::env::temp_dir().join(format!("snape-hf-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let mut data = Vec::new();
        for v in [1.0f32, -2.5, 3.0e-3, 65504.0] { data.extend(bf(v)); }
        for e in 0..2 { for p in 0..3 { for _ in 0..6 { data.extend(bf((e * 3 + p) as f32)); } } }
        let mut hdr = serde_json::Map::new();
        hdr.insert("model.embed_tokens.weight".into(), json!({"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}));
        let mut o = 8;
        for e in 0..2 { for (p, shp) in [("gate", [3, 2]), ("up", [3, 2]), ("down", [2, 3])] {
            hdr.insert(format!("model.layers.0.mlp.experts.{e}.{p}_proj.weight"), json!({"dtype": "BF16", "shape": shp, "data_offsets": [o, o + 12]}));
            o += 12;
        } }
        let h = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec(); f.extend(&h); f.extend(&data);
        std::fs::write(d.join("model.safetensors"), f).unwrap();
        let r = Repo::new(d.to_str().unwrap());
        let w = r.weights(&mut |_, _, _| {}).unwrap();
        assert_eq!(w.get("lm_head.weight").unwrap(), vec![1.0, -2.5, f32::from_bits(3.0e-3f32.to_bits() & 0xFFFF_0000), f32::from_bits(65504f32.to_bits() & 0xFFFF_0000)]);
        assert_eq!(w.shape("model.layers.0.mlp.experts.gate_up_proj").unwrap(), vec![2, 6, 2]);
        assert_eq!(w.get("model.layers.0.mlp.experts.gate_up_proj").unwrap()[12], 3.0);   // expert 1 gate
        assert_eq!(r.shapes().unwrap()["model.layers.0.mlp.experts.down_proj"], vec![2, 2, 3]);
        let mut c = json!({"model_type": "granitemoehybrid", "num_hidden_layers": 2, "layer_types": ["mamba", "attention"]});
        normalise(&mut c);
        assert_eq!(c["layer_types"], json!(["linear_attention", "full_attention"]));
    }
}
