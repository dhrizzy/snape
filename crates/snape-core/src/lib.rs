//! SNAPE MPU in Rust: the ISA, number formats, Snape's FP32 math and the bit-exact reference machine.
//! The Python package (compiler/potionmaster) stays the executable specification and the test oracle: this crate
//! must match it bit for bit (crates/snape-core/tests and tools/xcheck.py).
pub mod formats;
pub mod isa;
pub mod machine;
pub mod smath;

use std::io::Read;
use std::path::Path;

/// A compiled model: DDR regions, the program's address, initial registers and compiler metadata.
#[derive(Clone)]
pub struct Image {
    pub regions: Vec<(u64, Vec<u8>)>,
    pub prog_base: u64,
    pub regs: Vec<(usize, u64)>,
    pub meta: serde_json::Value,
}

/// The .npy payload of an uncompressed or deflated npz member (uint8 arrays only).
fn npy_bytes(raw: Vec<u8>) -> Result<Vec<u8>, String> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" { return Err("not a .npy member".into()); }
    let (hlen, off) = if raw[6] == 1 { (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10) } else { (u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize, 12) };
    let hdr = String::from_utf8_lossy(&raw[off..off + hlen]);
    if !hdr.contains("'|u1'") { return Err(format!("expected a uint8 array, got {hdr}")); }
    Ok(raw[off + hlen..].to_vec())
}

impl Image {
    /// Read a .snp.npz written by spinner.save_image.
    pub fn load(path: &Path) -> Result<Image, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut z = zip::ZipArchive::new(f).map_err(|e| format!("{}: not an image ({e})", path.display()))?;
        let mut member = |name: &str| -> Result<Vec<u8>, String> {
            let mut m = z.by_name(name).map_err(|e| format!("{name}: {e}"))?;
            let mut v = Vec::with_capacity(m.size() as usize);
            m.read_to_end(&mut v).map_err(|e| e.to_string())?;
            npy_bytes(v)
        };
        let hdr: serde_json::Value = serde_json::from_slice(&member("hdr.npy")?).map_err(|e| e.to_string())?;
        let bases = hdr["bases"].as_array().ok_or("hdr.bases missing")?;
        let mut regions = Vec::new();
        for (k, b) in bases.iter().enumerate() { regions.push((b.as_u64().ok_or("bad base")?, member(&format!("r{k}.npy"))?)); }
        let regs = hdr["regs"].as_object().ok_or("hdr.regs missing")?.iter()
            .map(|(k, v)| (k.parse::<usize>().unwrap_or(0), v.as_u64().unwrap_or(0))).collect();
        Ok(Image { regions, prog_base: hdr["prog_base"].as_u64().ok_or("prog_base missing")?, regs, meta: hdr["meta"].clone() })
    }
}
