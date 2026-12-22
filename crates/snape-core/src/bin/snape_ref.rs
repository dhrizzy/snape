//! snape-ref: run SNAPE images and single instructions on the Rust reference machine, for cross-checks with
//! the Python oracle (crates/snape-core/xcheck.py).
//!
//!   snape-ref run  IMAGE TOKEN,TOKEN,... OUT.bin   per position: sp[0..sp_top] as f32 LE
//!   snape-ref ops  CASES.bin OUT.bin               each case: sp_in (4096 f32) + one 16-byte instruction -> sp_out
use snape_core::isa::{encode, Instr, Op};
use snape_core::machine::{Exact, Gemv, Machine};
use snape_core::Image;
use std::io::Write;
use std::path::Path;

const SPW: usize = 4096;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(String::as_str) {
        Some("run") if a.len() == 5 => run(&a[2], &a[3], &a[4], Exact),
        Some("ops") if a.len() == 4 => ops(&a[2], &a[3]),
        _ => Err("usage: snape-ref run IMAGE TOKENS OUT | snape-ref ops CASES OUT".into()),
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}

fn run<G: Gemv>(img: &str, toks: &str, out: &str, g: G) -> Result<(), String> {
    let img = Image::load(Path::new(img))?;
    let top = img.meta["sp_top"].as_u64().ok_or("meta.sp_top missing")? as usize;
    let mut m = Machine::with_gemv(&img, g)?;
    let mut f = std::fs::File::create(out).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    for (pos, t) in toks.split(',').filter(|s| !s.is_empty()).enumerate() {
        let next = m.step(t.parse().map_err(|_| format!("bad token {t}"))?, pos)?;
        let words: Vec<u8> = m.sp[..top].iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&words).map_err(|e| e.to_string())?;
        eprintln!("pos {pos}: next {next:?} ({:.3}s)", t0.elapsed().as_secs_f64());
    }
    eprintln!("{} instructions, {:.3}s", m.retired, t0.elapsed().as_secs_f64());
    Ok(())
}

/// One instruction on a scratchpad image: a tiny DDR with [instr, HALT] as the program.
fn ops(cases: &str, out: &str) -> Result<(), String> {
    let raw = std::fs::read(cases).map_err(|e| e.to_string())?;
    let n = SPW * 4 + 16;
    let halt = encode(&Instr::new(Op::HALT))?;
    let mut res = Vec::with_capacity(raw.len() / n * SPW * 4);
    for case in raw.chunks(n) {
        let mut prog = case[SPW * 4..].to_vec();
        prog.extend_from_slice(&halt);
        let img = Image { regions: vec![(0, prog)], prog_base: 0, regs: vec![], meta: serde_json::Value::Null };
        let mut m = Machine::new(&img)?;
        for k in 0..SPW { m.sp[k] = f32::from_le_bytes(case[4 * k..4 * k + 4].try_into().unwrap()); }
        m.step(0, 0)?;
        res.extend(m.sp[..SPW].iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(out, res).map_err(|e| e.to_string())
}
