//! snape-perf (compiler/potionmaster/perf.py): runs the real per-token program (registers and control flow, no
//! arithmetic) and charges each instruction its cycles on a configurable machine. Same model, same numbers.
use crate::asm::KV_BASE;
use crate::formats::*;
use crate::isa::{decode, sext32, Instr, Op};
use crate::Image;
use std::collections::BTreeMap;

const PAGE: usize = 256;
const R_EXP: u8 = 11;

#[derive(Clone, Debug)]
pub struct Hw {
    pub key: &'static str, pub name: String, pub f_hz: f64, pub w_bw: f64, pub kv_bw: f64, pub mac_bpc: f64, pub vpu_lanes: f64,
    pub vpu_lat: f64, pub red_lat: f64, pub mem_lat: f64, pub issue: f64, pub prefetch: bool, pub overlap: bool, pub decoupled: bool,
    pub layer_sync_s: f64, pub chip: bool, pub open: bool,
}

fn fpga(key: &'static str, name: &str, mhz: f64, gbs: f64, mem_lat: f64, kv_frac: f64, eff: f64, open: bool) -> Hw {
    Hw { key, name: name.into(), f_hz: mhz * 1e6, w_bw: gbs * 1e9 * eff, kv_bw: gbs * 1e9 * 0.8 * kv_frac, mac_bpc: 64.0, vpu_lanes: 16.0,
         vpu_lat: 12.0, red_lat: 4.0, mem_lat, issue: 1.0, prefetch: true, overlap: false, decoupled: false, layer_sync_s: 0.0, chip: false, open }
}

/// FPGA targets for planning (perf.FPGAS): clocks and DDR are datasheet-level models, not measurements.
pub fn fpgas() -> Vec<Hw> {
    let mut z = fpga("zynqmp", "Zynq UltraScale+ (AMD Vivado) 250 MHz, DDR4 16 GB/s", 250.0, 16.0, 150.0, 1.0, 0.85, false);
    z.kv_bw = 4.8e9 * 0.8;   // PL DDR
    vec![z,
        fpga("versal", "Versal AI Edge (AMD Vivado) 400 MHz, LPDDR4 34 GB/s", 400.0, 34.0, 180.0, 0.25, 0.8, false),
        fpga("kintex7", "Kintex-7 (AMD Vivado) 200 MHz, DDR3 12.8 GB/s", 200.0, 12.8, 150.0, 0.25, 0.8, false),
        fpga("artix7", "Artix-7 (AMD Vivado, free) 150 MHz, DDR3 3.2 GB/s", 150.0, 3.2, 120.0, 0.25, 0.8, false),
        fpga("agilex7", "Agilex 7 (Intel Quartus) 400 MHz, DDR4 25.6 GB/s", 400.0, 25.6, 180.0, 0.25, 0.8, false),
        fpga("cyclone10", "Cyclone 10 GX (Intel Quartus) 200 MHz, DDR3 6.4 GB/s", 200.0, 6.4, 140.0, 0.25, 0.8, false),
        fpga("ecp5", "Lattice ECP5 (open: Yosys + nextpnr) 80 MHz, DDR3 1.6 GB/s", 80.0, 1.6, 100.0, 0.25, 0.8, true),
        fpga("gowin", "Gowin GW5A (open: Yosys + nextpnr) 100 MHz, DDR3 3.2 GB/s", 100.0, 3.2, 110.0, 0.25, 0.8, true)]
}

pub fn chips() -> Vec<Hw> {
    let c = Hw { key: "chip", name: "Snape chip (1 GHz, 8 dies x 16 TB/s x0.8, conservative)".into(), f_hz: 1e9, w_bw: 128e12 * 0.8,
        kv_bw: 128e12 * 0.8, mac_bpc: 128e12 / 1e9, vpu_lanes: 4096.0, vpu_lat: 12.0, red_lat: 4.0, mem_lat: 60.0, issue: 1.0,
        prefetch: true, overlap: false, decoupled: false, layer_sync_s: 2.0 * 0.25e-6, chip: true, open: false };
    let a = Hw { key: "chip_aggr", name: "Snape chip (1 GHz, 8 dies x 32 TB/s x0.8, aggressive)".into(), w_bw: 256e12 * 0.8,
        kv_bw: 256e12 * 0.8, mac_bpc: 256e12 / 1e9, layer_sync_s: 2.0 * 0.10e-6, ..c.clone() };
    vec![c, a]
}

pub fn program(img: &Image) -> Result<Vec<Instr>, String> {
    let (base, blob) = &img.regions[0];
    let off = (img.prog_base - base) as usize;
    let n = img.meta["n_instr"].as_u64().ok_or("meta.n_instr missing")? as usize;
    (0..n).map(|i| decode(&blob[off + 16 * i..off + 16 * i + 16])).collect()
}

fn unit(op: Op) -> usize { if Op::GEMV <= op && op <= Op::STSCAN { 0 } else if op >= Op::VADD { 1 } else { 2 } }   // S, V, C

/// Cycles for one token at `pos`, with a per-class breakdown of cycles.
pub fn token_cycles(img: &Image, hw: &Hw, pos: u64, prog: &[Instr]) -> (f64, BTreeMap<String, f64>) {
    let mut r = [0u64; 16];
    for (k, v) in &img.regs { r[*k] = *v; }
    r[1] = pos; r[2] = 0;
    let reg = |r: &[u64; 16], i: u8| if i == 0 { 0 } else { r[i as usize] };
    let mut unit_free = [0f64; 3];
    let np = (1 << 18) / PAGE;
    let (mut wr, mut rd) = (vec![0f64; np], vec![0f64; np]);
    let (mut t_issue, mut last_stream_end, mut routing_pending) = (0f64, -1f64, false);
    let mut busy: BTreeMap<String, f64> = BTreeMap::new();
    let f = hw.f_hz;
    let pages = |a: usize, n: usize| (a / PAGE).min(np)..((a + n.max(1) - 1) / PAGE + 1).min(np);
    let mut pc = 0usize;
    while pc < prog.len() {
        let i = prog[pc];
        pc += 1;
        let op = i.op;
        if op == Op::HALT { break; }
        let fmt = (i.flags >> 2) & 3;
        let u = unit(op);
        let (mut reads, mut writes): (Vec<(usize, usize)>, Vec<(usize, usize)>) = (vec![], vec![]);
        let mut cyc = 0f64;
        let mut cls = op.name();
        let (a, b, c) = (i.a as usize, i.b as usize, i.c as usize);
        match op {
            Op::GEMV => {
                let rows = if i.flags & 16 != 0 { c } else { reg(&r, i.ra) as usize + c };
                let cols = i.aux as usize * QK;
                let nbytes = (rows * row_bytes(fmt, cols)) as f64;
                cyc = (nbytes / (hw.w_bw / f)).max(nbytes / hw.mac_bpc) + cols as f64 / hw.vpu_lanes;
                reads.push((b, cols)); writes.push((a, if i.flags & 2 != 0 { 2 } else { rows }));
                cls = format!("GEMV {}", ["W4", "W8", "W16", "FP32"][fmt as usize]);
            }
            Op::KVDOT | Op::KVAXPY => {
                let n = reg(&r, i.ra) as usize + c;
                let (hd, g) = ((i.aux & 0xFF) as usize * QK, ((i.aux >> 8) & 15) as usize + 1);
                let ns = cdiv(n, 16) * 16;
                cyc = (n * kv_stride(hd, fmt)) as f64 / (hw.kv_bw / f);
                reads.push((b, if op == Op::KVDOT { g * hd } else { g * ns }));
                writes.push((a, if op == Op::KVDOT { g * ns } else { g * hd }));
                cls = "KV read".into();
            }
            Op::STSCAN => {
                let (rows, cols, heads) = ((i.aux & 0xFF) as usize * 16, (i.aux >> 8) as usize * 16, i.flags as usize);
                cyc = (heads * rows * cols * 4 * 2) as f64 / (hw.kv_bw / f);
                reads = vec![(b, heads * rows), (c, 2 * cols)]; writes.push((a, heads * rows)); cls = "SSM state".into();
            }
            Op::KVSTORE => {
                cyc = kv_stride((i.aux & 0xFF) as usize * QK, fmt) as f64 / (hw.kv_bw / f);
                reads.push((b, i.aux as usize * QK)); cls = "KV write".into();
            }
            Op::STDOT | Op::STUPD => {
                let (rows, cols) = ((i.aux & 0xFF) as usize * 16, (i.aux >> 8) as usize * 16);
                cyc = (rows * cols * 4 * if op == Op::STUPD { 2 } else { 1 }) as f64 / (hw.kv_bw / f);
                reads.push((b, if op == Op::STUPD { rows } else { cols }));
                if op == Op::STUPD { reads.push((c, cols)); reads.push((a, 1)); } else { writes.push((a, rows)); }
                cls = "SSM state".into();
            }
            Op::LOADROW | Op::STOREROW => {
                let n = reg(&r, i.ra) as usize + c;
                let addr = reg(&r, i.rb).wrapping_add(i.imm as u64);
                let nbytes = row_bytes(if op == Op::LOADROW { fmt } else { FP32 }, n) as f64;
                cyc = nbytes / ((if addr >= KV_BASE { hw.kv_bw } else { hw.w_bw }) / f);
                if op == Op::LOADROW { writes.push((a, n)); } else { reads.push((b, n)); }
                cls = "row load/store".into();
            }
            op if u == 1 && op >= Op::VNORM => {
                let (n, rows) = (reg(&r, i.ra) as usize + (i.imm & 0x3FFFF) as usize, (i.aux as usize).max(1));
                let passes = match op { Op::VNORM => 2, Op::VSOFTMAX => 3, _ => 1 } as f64;
                let st = if op == Op::VSOFTMAX { cdiv(n, 16) * 16 } else { n };
                cyc = rows as f64 * passes * (n.max(1) as f64 / hw.vpu_lanes).ceil() + hw.vpu_lat
                    + if matches!(op, Op::VNORM | Op::VSOFTMAX) { hw.red_lat * passes } else { 0.0 };
                reads.push((b, rows * st));
                if matches!(op, Op::VNORM | Op::VSWIGLU | Op::VGEGLU) { reads.push((c, n)); }
                if op == Op::VROPE { reads = vec![(a, rows * n), (b, 2 * n)]; }
                writes.push((a, rows * st)); cls = "VPU".into();
            }
            _ if u == 1 => {
                let n = reg(&r, i.ra) as usize + (i.imm & 0x3FFFF) as usize;
                cyc = (n.max(1) as f64 / hw.vpu_lanes).ceil() + hw.vpu_lat;
                if matches!(op, Op::VSUM | Op::VMAX | Op::VTOPK) { cyc += hw.red_lat; }
                reads.push((b, n));
                match op { Op::VADD | Op::VMUL | Op::VGATHER => reads.push((c, n)), Op::VCLAMP => reads.push((c, 2)), Op::VSCALE => reads.push((c, 1)), _ => {} }
                let outn = match op { Op::VSUM | Op::VMAX => 1, Op::VTOPK => 2 * i.aux as usize, _ => n };
                writes.push((a, outn)); cls = "VPU".into();
            }
            _ => {
                let sx = sext32(i.imm) as u64;
                let set = |r: &mut [u64; 16], v: u64| if i.ra != 0 { r[i.ra as usize] = v; };
                match op {
                    Op::LI => set(&mut r, sx),
                    Op::ADDI => { let v = reg(&r, i.rb).wrapping_add(sx); set(&mut r, v) }
                    Op::ADD => { let v = reg(&r, i.rb).wrapping_add(reg(&r, (c & 15) as u8)); set(&mut r, v) }
                    Op::MUL => { let v = reg(&r, i.rb).wrapping_mul(reg(&r, (c & 15) as u8)); set(&mut r, v) }
                    Op::SHL => { let v = reg(&r, i.rb).checked_shl(i.imm & 63).unwrap_or(0); set(&mut r, v) }
                    Op::ANDI => { let v = reg(&r, i.rb) & sx; set(&mut r, v) }
                    Op::MINI => { let v = reg(&r, i.rb).min(sx); set(&mut r, v) }
                    Op::LDS => { set(&mut r, 0); reads.push((a, 1)); }   // expert ids: every expert costs the same
                    Op::LOOP => { let v = reg(&r, i.ra).wrapping_sub(1); set(&mut r, v); if reg(&r, i.ra) != 0 { pc = i.imm as usize; } }
                    Op::BNZ => { if reg(&r, i.ra) != 0 { pc = i.imm as usize; } }
                    Op::MARK if hw.layer_sync_s > 0.0 => { cyc = hw.layer_sync_s * f; cls = "layer sync".into(); }
                    _ => {}
                }
                cyc = cyc.max(1.0);
                if cls != "layer sync" { cls = "scalar".into(); }
            }
        }
        // ---- schedule
        let mut ready = t_issue;
        for &(x, n) in &reads { for p in pages(x, n) { ready = ready.max(wr[p]); } }
        for &(x, n) in &writes { for p in pages(x, n) { ready = ready.max(wr[p]).max(rd[p]); } }
        if op == Op::VTOPK { routing_pending = true; }
        if u == 0 {
            if hw.decoupled {
                if i.rb == R_EXP && routing_pending { cyc += hw.mem_lat; routing_pending = false; }
            } else if !(hw.prefetch && (unit_free[0] - ready).abs() < 1.0 && last_stream_end >= 0.0) {
                cyc += hw.mem_lat;
            }
        }
        let barrier = cls == "layer sync";
        let start = if hw.overlap && !barrier { ready.max(unit_free[u]) } else { unit_free.iter().fold(ready, |m, v| m.max(*v)) };
        let end = start + cyc;
        unit_free[u] = end;
        if barrier { unit_free = [end; 3]; for v in wr.iter_mut() { *v = v.max(end); } }
        if u == 0 { last_stream_end = end; }
        for &(x, n) in &reads { for p in pages(x, n) { rd[p] = rd[p].max(end); } }
        for &(x, n) in &writes { for p in pages(x, n) { wr[p] = end; } }
        t_issue = if barrier || !hw.overlap { end } else if hw.decoupled { t_issue + hw.issue } else { start + hw.issue };
        *busy.entry(cls).or_default() += cyc;
    }
    (unit_free.iter().fold(0f64, |m, v| m.max(*v)), busy)
}
