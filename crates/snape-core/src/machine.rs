//! Bit-exact reference machine for the MPU v1 ISA, mirroring compiler/potionmaster/ref.py instruction for
//! instruction (docs/spec.md sections 5-6). The RTL must match it word for word; so must this port.
use crate::formats::*;
use crate::isa::{decode, sext32, Instr, Op, ACC, ARGMAX, SCALE};
use crate::smath;
use crate::Image;

pub const SP_WORDS: usize = 1 << 18;
const MAX_STEPS: u64 = 10_000_000;

/// Sparse 40-bit DDR: (base, bytes) regions.
pub struct Mem { pub regions: Vec<(u64, Vec<u8>)> }

impl Mem {
    fn at(&self, addr: u64, n: usize) -> Result<(usize, usize), String> {
        for (k, (base, buf)) in self.regions.iter().enumerate() {
            if *base <= addr && addr + n as u64 <= base + buf.len() as u64 { return Ok((k, (addr - base) as usize)); }
        }
        Err(format!("DDR access {addr:#x}+{n} outside every region"))
    }
    pub fn read(&self, addr: u64, n: usize) -> Result<&[u8], String> {
        let (k, o) = self.at(addr, n)?;
        Ok(&self.regions[k].1[o..o + n])
    }
    pub fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        let (k, o) = self.at(addr, data.len())?;
        self.regions[k].1[o..o + data.len()].copy_from_slice(data);
        Ok(())
    }
}

/// 16-lane VPU reduction: lane l folds elements i = l mod 16 in order (padding = init), then a pairwise tree.
pub fn lane_reduce(v: &[f32], f: impl Fn(f32, f32) -> f32, init: f32) -> f32 {
    let mut acc = [init; 16];
    for row in 0..pad_to(v.len(), 16) / 16 {
        for l in 0..16 { acc[l] = f(acc[l], *v.get(row * 16 + l).unwrap_or(&init)); }
    }
    let mut n = 16;
    while n > 1 {
        for k in 0..n / 2 { acc[k] = f(acc[2 * k], acc[2 * k + 1]); }
        n /= 2;
    }
    acc[0]
}
fn add(a: f32, b: f32) -> f32 { a + b }

/// Work done per unit, for the X-ray view: instructions and elements (or bytes) per class.
#[derive(Default, Clone, Debug)]
pub struct Activity { pub instr: u64, pub gemv_rows: u64, pub weight_bytes: u64, pub vpu_elems: u64, pub kv_rows: u64, pub state_bytes: u64 }

/// GEMV hook: the bit-exact path by default; fast mode swaps in float32 BLAS-style products.
pub trait Gemv {
    #[allow(clippy::too_many_arguments)]
    fn gemv(&mut self, mem: &Mem, x: &[f32], fmt: u8, rows: usize, cols: usize, base: u64, y: &mut [f32]) -> Result<(), String>;
}

/// Per-thread scratch for row kernels.
#[derive(Default)]
pub struct Scratch { pub q: Vec<i32>, pub d: Vec<f32>, pub w: Vec<f32> }

/// Every row of a GEMV matrix (4-lane layout, spec 4.2) through `f`, split over CPU threads. Each row's arithmetic
/// is unchanged and rows are independent, so the result is identical to a single-threaded run.
pub fn par_rows(mem: &Mem, base: u64, rows: usize, rb: usize, y: &mut [f32],
                f: &(dyn Fn(&mut Scratch, &[u8]) -> f32 + Sync)) -> Result<(), String> {
    let per_lane = cdiv(rows, 4);
    let mut refs: Vec<(usize, &[u8])> = Vec::with_capacity(rows);
    for lane in 0..4 {
        let n = (lane..rows).step_by(4).count();
        if n == 0 { continue; }
        let raw = mem.read(base + (lane * per_lane * rb) as u64, n * rb)?;
        for (j, r) in (lane..rows).step_by(4).enumerate() { refs.push((r, &raw[j * rb..(j + 1) * rb])); }
    }
    use rayon::prelude::*;
    let vals: Vec<(usize, f32)> = refs.par_chunks(64)
        .flat_map_iter(|c| { let mut sc = Scratch::default(); c.iter().map(|(r, row)| (*r, f(&mut sc, row))).collect::<Vec<_>>() })
        .collect();
    for (r, v) in vals { y[r] = v; }
    Ok(())
}

/// The bit-exact GEMV (spec 3): A16 activations, exact integer block dots, 4 interleaved partial sums.
pub struct Exact;
impl Gemv for Exact {
    fn gemv(&mut self, mem: &Mem, xs: &[f32], fmt: u8, rows: usize, cols: usize, base: u64, y: &mut [f32]) -> Result<(), String> {
        let rb = row_bytes(fmt, cols);
        match fmt {
            W4 | W8 => {   // x quantised once at issue (A16); blocks past cols are 0
                let mut xp = vec![0f32; cdiv(cols, 256) * 256];
                xp[..cols].copy_from_slice(&xs[..cols]);
                let (qx, dx) = quant_a16(&xp);
                par_rows(mem, base, rows, rb, y, &|sc, row| {
                    unpack_q_row(fmt, row, cols, &mut sc.q, &mut sc.d);
                    dot_q(&sc.q, &sc.d, &qx, &dx)
                })
            }
            W16 => {
                let mut xp = vec![0f32; rb / 2];
                xp[..cols].copy_from_slice(&xs[..cols]);
                par_rows(mem, base, rows, rb, y, &|sc, row| { unpack_f_row(W16, row, &mut sc.w); dot_w16(&sc.w, &xp) })
            }
            _ => Err("GEMV has no FP32 weight format".into()),
        }
    }
}

pub struct Machine<G: Gemv = Exact> {
    pub mem: Mem,
    pub prog_base: u64,
    pub base_regs: Vec<(usize, u64)>,
    pub sp: Vec<f32>,
    pub r: [u64; 16],
    pub trace: Vec<(u32, u64)>,
    pub retired: u64,
    pub next_token: Option<usize>,
    pub act: Activity,
    pub gemv: G,
    prog: Vec<Option<Instr>>,   // decoded on first fetch (programs never write their own code)
}

impl Machine<Exact> {
    pub fn new(img: &Image) -> Result<Self, String> { Machine::with_gemv(img, Exact) }
}

impl<G: Gemv> Machine<G> {
    pub fn with_gemv(img: &Image, gemv: G) -> Result<Self, String> {
        let mem = Mem { regions: img.regions.clone() };
        let prog = Vec::new();
        Ok(Machine { mem, prog_base: img.prog_base, base_regs: img.regs.clone(), sp: vec![0f32; SP_WORDS], r: [0; 16],
                     trace: vec![], retired: 0, next_token: None, act: Activity::default(), gemv, prog })
    }

    /// Host START: run the per-token program once; returns the on-chip ARGMAX token.
    pub fn step(&mut self, token: usize, pos: usize) -> Result<Option<usize>, String> {
        self.r = [0; 16];
        for (k, v) in &self.base_regs { self.r[*k] = *v; }
        self.r[1] = pos as u64;
        self.r[2] = token as u64;
        self.next_token = None;
        let mut pc = 0usize;
        for _ in 0..MAX_STEPS {
            if pc >= self.prog.len() { self.prog.resize(pc + 1, None); }
            let ins = match self.prog[pc] { Some(i) => i, None => {
                let i = decode(self.mem.read(self.prog_base + 16 * pc as u64, 16)?)?;
                self.prog[pc] = Some(i);
                i
            } };
            pc += 1;
            self.retired += 1;
            self.act.instr += 1;
            if ins.op == Op::HALT { return Ok(self.next_token); }
            if let Some(j) = self.exec(&ins)? { pc = j as usize; }
        }
        Err("program did not HALT".into())
    }

    fn reg(&self, i: u8) -> u64 { if i == 0 { 0 } else { self.r[i as usize] } }
    fn set(&mut self, i: u8, v: u64) { if i != 0 { self.r[i as usize] = v; } }
    fn sp_copy(&self, a: usize, n: usize) -> Vec<f32> { self.sp[a..a + n].to_vec() }
    fn read_f32s(&self, addr: u64, n: usize) -> Result<Vec<f32>, String> {
        let b = self.mem.read(addr, n * 4)?;
        Ok((0..n).map(|k| f32_at(b, 4 * k)).collect())
    }
    fn write_f32s(&mut self, addr: u64, v: &[f32]) -> Result<(), String> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.mem.write(addr, &b)
    }

    fn exec(&mut self, i: &Instr) -> Result<Option<u32>, String> {
        let fmt = (i.flags >> 2) & 3;
        let addr = self.reg(i.rb).wrapping_add(i.imm as u64);
        let sx = sext32(i.imm) as u64;
        let (a, b, c) = (i.a as usize, i.b as usize, i.c as usize);
        match i.op {
            Op::GEMV => {
                let rows = if i.flags & SCALE != 0 { c } else { self.reg(i.ra) as usize + c };
                self.do_gemv(i, fmt, rows, i.aux as usize * QK, addr)?;
            }
            Op::KVDOT | Op::KVAXPY => {
                let n = self.reg(i.ra) as usize + c;
                let (hd, g) = ((i.aux & 0xFF) as usize * QK, ((i.aux >> 8) & 15) as usize + 1);
                let ns = pad_to(n, 16);
                let st = kv_stride(hd, fmt);
                let raw = self.mem.read(addr, n * st)?.to_vec();
                self.act.kv_rows += n as u64;
                // per KV row j: f32 values (BF16) or (q, d) blocks (KV8)
                let row_f = |j: usize| -> Vec<f32> { (0..hd).map(|k| bf16_at(&raw, j * st + 2 * k)).collect() };
                let row_q = |j: usize| -> (Vec<i32>, Vec<f32>) {
                    let r = &raw[j * st..];
                    ((0..hd).map(|k| r[k] as i8 as i32).collect(), (0..hd / QK).map(|k| f16_at(r, hd + 2 * k)).collect())
                };
                if i.op == Op::KVDOT {
                    for h in 0..g {
                        let qh = self.sp_copy(b + h * hd, hd);
                        let out: Vec<f32> = if fmt == W16 {
                            (0..n).map(|j| dot_w16(&row_f(j), &qh)).collect()
                        } else {
                            let (qx, dx) = quant_a8(&qh);
                            (0..n).map(|j| { let (q, d) = row_q(j); dot_q(&q, &d, &qx, &dx) }).collect()
                        };
                        self.sp[a + h * ns..a + h * ns + n].copy_from_slice(&out);
                    }
                } else {
                    let p: Vec<Vec<f32>> = (0..g).map(|h| self.sp_copy(b + h * ns, n)).collect();
                    let mut acc = vec![0f32; g * hd];
                    for j in 0..n {
                        let v: Vec<f32> = if fmt == W16 { row_f(j) } else {
                            let (q, d) = row_q(j);
                            (0..hd).map(|k| q[k] as f32 * d[k / QK]).collect()
                        };
                        for h in 0..g { for k in 0..hd { acc[h * hd + k] += p[h][j] * v[k]; } }
                    }
                    self.sp[a..a + g * hd].copy_from_slice(&acc);
                }
            }
            Op::STSCAN => {
                let (rows, cols, heads) = ((i.aux & 0xFF) as usize * 16, (i.aux >> 8) as usize * 16, i.flags as usize);
                let dtp = self.reg(i.ra) as usize;
                let (bv, cv) = (self.sp_copy(c, cols), self.sp_copy(c + cols, cols));
                for h in 0..heads {
                    let sa = addr + (h * rows * cols * 4) as u64;
                    let mut s = self.read_f32s(sa, rows * cols)?;
                    let (dt, da) = (self.sp[dtp + h], self.sp[dtp + heads + h]);
                    let u: Vec<f32> = (0..rows).map(|r| self.sp[b + h * rows + r] * dt).collect();
                    for r in 0..rows { for k in 0..cols { s[r * cols + k] = da * s[r * cols + k] + u[r] * bv[k]; } }
                    self.write_f32s(sa, &s)?;
                    for r in 0..rows {
                        let prod: Vec<f32> = (0..cols).map(|k| s[r * cols + k] * cv[k]).collect();
                        self.sp[a + h * rows + r] = lane_reduce(&prod, add, 0.0);
                    }
                    self.act.state_bytes += (2 * rows * cols * 4) as u64;
                }
            }
            Op::KVSTORE => {
                let x = self.sp_copy(b, (i.aux & 0xFF) as usize * QK);
                self.mem.write(addr, &kv_pack(&x, fmt))?;
                self.act.kv_rows += 1;
            }
            Op::LOADROW => {
                let n = self.reg(i.ra) as usize + c;
                let raw = self.mem.read(addr, row_bytes(fmt, n))?.to_vec();
                let row: Vec<f32> = if fmt == W4 || fmt == W8 {
                    let (mut q, mut d) = (vec![], vec![]);
                    unpack_q_row(fmt, &raw, n, &mut q, &mut d);
                    (0..n).map(|k| q[k] as f32 * d[k / QK]).collect()
                } else {
                    let mut w = vec![];
                    unpack_f_row(fmt, &raw, &mut w);
                    w
                };
                self.sp[a..a + n].copy_from_slice(&row[..n]);
            }
            Op::STOREROW => {
                let n = self.reg(i.ra) as usize + c;
                let v = self.sp_copy(b, n);
                self.write_f32s(addr, &v)?;
            }
            Op::STDOT | Op::STUPD => {
                let (rows, cols) = ((i.aux & 0xFF) as usize * 16, (i.aux >> 8) as usize * 16);
                let mut s = self.read_f32s(addr, rows * cols)?;
                if i.op == Op::STUPD {
                    let s0 = self.sp[a];
                    for r in 0..rows { for k in 0..cols { s[r * cols + k] = s0 * s[r * cols + k] + self.sp[b + r] * self.sp[c + k]; } }
                    self.write_f32s(addr, &s)?;
                } else if i.flags & 1 != 0 {
                    let x = self.sp_copy(b, rows);
                    let mut acc = vec![0f32; cols];
                    for r in 0..rows { for k in 0..cols { acc[k] += x[r] * s[r * cols + k]; } }
                    self.sp[a..a + cols].copy_from_slice(&acc);
                } else {
                    let x = self.sp_copy(b, cols);
                    for r in 0..rows {
                        let prod: Vec<f32> = (0..cols).map(|k| s[r * cols + k] * x[k]).collect();
                        self.sp[a + r] = lane_reduce(&prod, add, 0.0);
                    }
                }
            }
            op if op >= Op::VADD => {
                let n = self.reg(i.ra) as usize + (i.imm & 0x3FFFF) as usize;
                self.act.vpu_elems += n as u64 * (i.aux.max(1) as u64);
                self.vpu(i, op, n)?;
            }
            Op::LI => self.set(i.ra, sx),
            Op::ADDI => self.set(i.ra, self.reg(i.rb).wrapping_add(sx)),
            Op::ADD => self.set(i.ra, self.reg(i.rb).wrapping_add(self.reg((c & 15) as u8))),
            Op::MUL => self.set(i.ra, self.reg(i.rb).wrapping_mul(self.reg((c & 15) as u8))),
            Op::SHL => self.set(i.ra, self.reg(i.rb).checked_shl(i.imm & 63).unwrap_or(0)),
            Op::ANDI => self.set(i.ra, self.reg(i.rb) & sx),
            Op::MINI => self.set(i.ra, self.reg(i.rb).min(sx)),
            Op::LDS => self.set(i.ra, self.sp[a].trunc() as i64 as u64),   // exact F32 integers; truncate toward zero
            Op::STS => { self.sp[a] = self.reg(i.rb) as f32; }
            Op::LOOP => {
                let v = self.reg(i.ra).wrapping_sub(1);
                self.set(i.ra, v);
                if self.reg(i.ra) != 0 { return Ok(Some(i.imm)); }
            }
            Op::BNZ => { if self.reg(i.ra) != 0 { return Ok(Some(i.imm)); } }
            Op::MARK => self.trace.push((i.imm, self.retired)),
            Op::NOP | Op::WAIT => {}
            op => return Err(format!("{} not implemented", op.name())),
        }
        Ok(None)
    }

    fn do_gemv(&mut self, i: &Instr, fmt: u8, rows: usize, cols: usize, base: u64) -> Result<(), String> {
        let x = self.sp_copy(i.b as usize, cols);
        let mut y = vec![0f32; rows];
        self.gemv.gemv(&self.mem, &x, fmt, rows, cols, base, &mut y)?;
        self.act.gemv_rows += rows as u64;
        self.act.weight_bytes += (rows * row_bytes(fmt, cols)) as u64;
        let a = i.a as usize;
        if i.flags & ARGMAX != 0 {   // first max wins (numpy argmax: a NaN counts as the max)
            let mut k = 0;
            for (j, v) in y.iter().enumerate() { if v.is_nan() { k = j; break; } if *v > y[k] { k = j; } }
            self.sp[a] = y[k];
            self.sp[a + 1] = k as f32;
            self.next_token = Some(k);
        } else if i.flags & SCALE != 0 {
            let p = self.sp[self.reg(i.ra) as usize];
            for r in 0..rows { self.sp[a + r] += y[r] * p; }
        } else if i.flags & ACC != 0 {
            for r in 0..rows { self.sp[a + r] += y[r]; }
        } else {
            self.sp[a..a + rows].copy_from_slice(&y);
        }
        Ok(())
    }

    fn vpu(&mut self, i: &Instr, op: Op, n: usize) -> Result<(), String> {
        let (a, b, c) = (i.a as usize, i.b as usize, i.c as usize);
        let s0 = self.sp_copy(b, n);
        let s1 = |sp: &Vec<f32>, k: usize| sp[c + k];
        let map = |sp: &Vec<f32>, f: &dyn Fn(usize, f32) -> f32| -> Vec<f32> { let _ = sp; (0..n).map(|k| f(k, s0[k])).collect() };
        let sp = &self.sp;
        let res: Option<Vec<f32>> = match op {
            Op::VADD => Some(map(sp, &|k, x| x + s1(sp, k))),
            Op::VMUL => Some(map(sp, &|k, x| x * s1(sp, k))),
            Op::VSCALE => { let s = sp[c]; Some(map(sp, &|_, x| x * s)) }
            Op::VEXP => Some(map(sp, &|_, x| smath::exp(x))),
            Op::VSIGMOID => Some(map(sp, &|_, x| smath::sigmoid(x))),
            Op::VTANH => Some(map(sp, &|_, x| smath::tanh(x))),
            Op::VSOFTPLUS => Some(map(sp, &|_, x| smath::softplus(x))),
            Op::VCLAMP => { let (lo, hi) = (sp[c], sp[c + 1]); Some(map(sp, &|_, x| np_min(np_max(x, lo), hi))) }
            Op::VRSQRT => Some(map(sp, &|_, x| 1.0 / x.sqrt())),
            Op::VRECIP => Some(map(sp, &|_, x| 1.0 / x)),
            Op::VMOV => Some(s0.clone()),
            Op::VBCAST => { let v = sp[b]; Some(vec![v; n]) }
            Op::VGATHER => Some((0..n).map(|k| sp[(b as i64 + sp[c + k] as i64) as usize]).collect()),
            _ => None,
        };
        if let Some(r) = res { self.sp[a..a + n].copy_from_slice(&r); return Ok(()); }
        match op {
            Op::VSUM => self.sp[a] = lane_reduce(&s0, add, 0.0),
            Op::VMAX => self.sp[a] = lane_reduce(&s0, np_max, f32::NEG_INFINITY),
            Op::VTOPK => {   // descending, stable (ties -> lower index), NaN last like numpy argsort(-x)
                let k = i.aux as usize;
                let mut o: Vec<usize> = (0..n).collect();
                let key = |j: usize| -s0[j];
                o.sort_by(|&x, &y| { let (p, q) = (key(x), key(y)); match (p.is_nan(), q.is_nan()) {
                    (true, true) => std::cmp::Ordering::Equal, (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less, _ => p.partial_cmp(&q).unwrap() } });
                for (j, &idx) in o.iter().take(k).enumerate() { self.sp[a + j] = s0[idx]; self.sp[a + k + j] = idx as f32; }
            }
            _ => self.macro_op(i, op, n)?,
        }
        Ok(())
    }

    fn macro_op(&mut self, i: &Instr, op: Op, n: usize) -> Result<(), String> {
        let (a, b, c) = (i.a as usize, i.b as usize, i.c as usize);
        let rows = (i.aux as usize).max(1);
        match op {
            Op::VNORM => {
                let par = (i.imm >> 18) as usize * 16;
                let (inv, eps, w) = (self.sp[par], self.sp[par + 1], self.sp_copy(c, n));
                for r in 0..rows {
                    let x = self.sp_copy(b + r * n, n);
                    let sq: Vec<f32> = x.iter().map(|v| v * v).collect();
                    let s = 1.0 / (lane_reduce(&sq, add, 0.0) * inv + eps).sqrt();
                    for k in 0..n { self.sp[a + r * n + k] = (x[k] * s) * w[k]; }
                }
            }
            Op::VSOFTMAX => {
                let st = pad_to(n, 16);
                for r in 0..rows {
                    let mut x = self.sp_copy(b + r * st, n);
                    if i.flags & 1 != 0 { let s = self.sp[c]; for v in x.iter_mut() { *v *= s; } }
                    let m = lane_reduce(&x, np_max, f32::NEG_INFINITY) * -1.0;
                    let e: Vec<f32> = x.iter().map(|v| smath::exp(v + m)).collect();
                    let inv = 1.0 / lane_reduce(&e, add, 0.0);
                    for k in 0..n { self.sp[a + r * st + k] = e[k] * inv; }
                }
            }
            Op::VROPE => {
                let half = n / 2;
                let (cos, sin) = (self.sp_copy(b, n), self.sp_copy(b + n, n));
                for r in 0..rows {
                    let x = self.sp_copy(a + r * n, n);
                    for k in 0..n { self.sp[a + r * n + k] = x[k] * cos[k] + x[(k + half) % n] * sin[k]; }
                }
            }
            Op::VSWIGLU => {
                let g = self.sp_copy(b, n);
                for k in 0..n { self.sp[a + k] = (smath::sigmoid(g[k]) * g[k]) * self.sp[c + k]; }
            }
            Op::VGEGLU => {
                let x = self.sp_copy(b, n);
                let (gc, gs) = (0.044715f64 as f32, (2.0f64 / std::f64::consts::PI).sqrt() as f32);
                for k in 0..n {
                    let y = smath::tanh((x[k] * x[k] * x[k] * gc + x[k]) * gs);
                    self.sp[a + k] = (((y + 1.0) * x[k]) * 0.5) * self.sp[c + k];
                }
            }
            op => return Err(format!("{} not implemented", op.name())),
        }
        Ok(())
    }
}
