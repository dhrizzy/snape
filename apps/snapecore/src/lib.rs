//! Shared helpers of the SNAPE desktop apps: the per-user data folders (compiled images, model cache) and the
//! snape-spinner:// link encoding. The engines themselves are the Rust crates in crates/ (no Python at runtime).
use std::path::PathBuf;

/// Per-user folders shared by Potionmaster and Spinner (Spinner opens what Potionmaster compiled).
pub fn data_dir() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("SNAPE")
}
pub fn images_dir() -> PathBuf { data_dir().join("images") }
pub fn cache_dir() -> PathBuf { data_dir().join("cache") }

/// Point the engines (potion, spin, snape-hf) at the shared folders.
pub fn init_env() {
    let _ = std::fs::create_dir_all(images_dir());
    std::env::set_var("SNAPE_IMAGES", images_dir());
    std::env::set_var("SNAPE_CACHE", cache_dir());
}

/// Percent-encode for a URL query value.
pub fn urlencode(s: &str) -> String {
    s.bytes().map(|b| match b { b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(), _ => format!("%{b:02X}") }).collect()
}

pub fn urldecode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) { out.push(v); i += 3; continue; }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A compiled image file name the apps may touch: no path parts, the .snp.npz suffix.
pub fn safe_image_name(f: &str) -> bool {
    f.ends_with(".snp.npz") && !f.contains(['/', '\\', ':']) && !f.starts_with('.')
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn url_round_trip() {
        let p = r"D:\data dir\SNAPE\images\Qwen_Qwen3-0.6B_w8_ctx2048.snp.npz";
        assert_eq!(urldecode(&urlencode(p)), p);
        assert_eq!(urldecode("a%2"), "a%2");
    }
    #[test]
    fn image_names() {
        assert!(safe_image_name("Qwen_Qwen3-0.6B_w4_ctx2048.snp.npz"));
        assert!(!safe_image_name("../x.snp.npz") && !safe_image_name("a/b.snp.npz") && !safe_image_name("x.txt"));
    }
}
