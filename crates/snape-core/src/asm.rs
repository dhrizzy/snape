//! The image builder and small assembler the model compilers share (compiler/potionmaster/build.py).
use crate::formats::*;
use crate::hbprince::{pack_matrix, pack_rows};
use crate::isa::{encode, Instr, Op};
use crate::machine::SP_WORDS;
use crate::Image;

pub const W_BASE: u64 = 0;
pub const KV_BASE: u64 = 0x10_0000_0000;
pub const R_POS: u8 = 1;
pub const R_TOK: u8 = 2;
pub const R_W: u8 = 3;
pub const R_KV: u8 = 4;
pub const R_SEG: u8 = 13;

/// A source of named tensors: real weights, or shapes only for a dry (planning) compile.
pub trait Tensors {
    fn shape(&self, name: &str) -> Option<Vec<usize>>;
    fn get(&self, name: &str) -> Result<Vec<f32>, String>;
    fn has(&self, name: &str) -> bool { self.shape(name).is_some() }
}

pub struct Builder {
    pub dry: bool,
    pub blob: Vec<u8>,
    pub size: usize,
    pub prog: Vec<Instr>,
    pub sp_top: usize,
    cur_seg: Option<usize>,
}

impl Builder {
    pub fn new(dry: bool) -> Self { Builder { dry, blob: vec![], size: 0, prog: vec![], sp_top: 0, cur_seg: None } }

    /// Append bytes (dry: reserve n bytes) at a 64-byte boundary; returns the offset from R3.
    pub fn place(&mut self, data: Option<&[u8]>, n: usize) -> usize {
        let off = pad_to(self.size, 64);
        if !self.dry {
            self.blob.resize(off, 0);
            self.blob.extend_from_slice(data.expect("bytes required unless dry"));
        }
        self.size = off + n;
        off
    }
    pub fn table(&mut self, v: &[f32], rows: usize, cols: usize) -> usize {
        if self.dry { return self.place(None, rows * row_bytes(FP32, cols)); }
        let p = pack_rows(FP32, v, rows, cols);
        let n = p.len();
        self.place(Some(&p), n)
    }
    pub fn table1(&mut self, v: &[f32]) -> usize { self.table(v, 1, v.len()) }
    pub fn matrix(&mut self, fmt: u8, w: &[f32], rows: usize, cols: usize) -> usize {
        if self.dry { return self.place(None, cdiv(rows, 4) * 4 * row_bytes(fmt, cols)); }
        let p = pack_matrix(fmt, w, rows, cols);
        let n = p.len();
        self.place(Some(&p), n)
    }
    pub fn rows(&mut self, fmt: u8, w: &[f32], rows: usize, cols: usize) -> usize {
        if self.dry { return self.place(None, rows * row_bytes(fmt, cols)); }
        let p = pack_rows(fmt, w, rows, cols);
        let n = p.len();
        self.place(Some(&p), n)
    }
    /// Bump-allocate n scratchpad words, 16-word aligned.
    pub fn alloc(&mut self, n: usize) -> usize {
        let a = self.sp_top;
        self.sp_top = pad_to(a + n, 16);
        assert!(self.sp_top <= SP_WORDS, "scratchpad overflow");
        a
    }
    pub fn emit(&mut self, i: Instr) { self.prog.push(i); }
    pub fn op(&mut self, op: Op) -> Ins<'_> { Ins { b: self, i: Instr::new(op) } }
    pub fn li(&mut self, rd: u8, v: i64) { self.op(Op::LI).ra(rd).imm(v as u32).done(); }

    /// (base register, imm) for weight offset `off`: offsets past 2 GB go through R13 = R_W + 1 GB segment.
    pub fn seg(&mut self, off: usize) -> (u8, usize) {
        if off < 1 << 31 { return (R_W, off); }
        let seg = off >> 30 << 30;
        if self.cur_seg != Some(seg) {
            self.li(R_SEG, (seg >> 20) as i64);
            self.op(Op::SHL).ra(R_SEG).rb(R_SEG).imm(20).done();
            self.op(Op::ADD).ra(R_SEG).rb(R_SEG).c(R_W as u32).done();
            self.cur_seg = Some(seg);
        }
        (R_SEG, off - seg)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(&mut self, fmt: u8, y: usize, x: usize, off: usize, rows: usize, cols: usize, flags: u8, rb: Option<u8>) {
        assert!(cols % QK == 0);
        let (rb, off) = match rb { Some(r) => (r, off), None => self.seg(off) };
        assert!(off < 1 << 32);
        let (mut ra, mut c) = (0u8, rows);
        if rows >= 1 << 18 { self.li(15, rows as i64); ra = 15; c = 0; }
        self.op(Op::GEMV).flags(flags | fmt << 2).aux((cols / QK) as u16).imm(off as u32).a(y).b(x).c(c as u32).ra(ra).rb(rb).done();
    }
    pub fn loadrow(&mut self, fmt: u8, dst: usize, off: usize, n: usize, rb: Option<u8>) {
        let (rb, off) = match rb { Some(r) => (r, off), None => self.seg(off) };
        self.op(Op::LOADROW).flags(fmt << 2).imm(off as u32).a(dst).c(n as u32).rb(rb).done();
    }
    /// VPU op: dst, src0, src1, count.
    pub fn v(&mut self, op: Op, dst: usize, s0: usize, s1: usize, n: usize) {
        self.op(op).a(dst).b(s0).c(s1 as u32).imm(n as u32).done();
    }
    pub fn image(mut self, kv_bytes: usize, mut meta: serde_json::Value) -> Result<Image, String> {
        self.op(Op::HALT).done();
        let mut code = Vec::with_capacity(self.prog.len() * 16);
        for i in &self.prog { code.extend_from_slice(&encode(i)?); }
        let n = code.len();
        let prog = self.place(if self.dry { None } else { Some(&code) }, n);
        meta["n_instr"] = self.prog.len().into();
        meta["weight_bytes"] = prog.into();
        meta["kv_bytes"] = kv_bytes.into();
        let regs = vec![(R_W as usize, W_BASE), (R_KV as usize, KV_BASE)];
        if self.dry { return Ok(Image { regions: vec![(W_BASE + prog as u64, code)], prog_base: W_BASE + prog as u64, regs, meta }); }
        Ok(Image { regions: vec![(W_BASE, self.blob), (KV_BASE, vec![0u8; kv_bytes])], prog_base: W_BASE + prog as u64, regs, meta })
    }
}

/// Fluent instruction builder: b.op(Op::GEMV).a(y).b(x).done()
pub struct Ins<'a> { b: &'a mut Builder, i: Instr }
impl Ins<'_> {
    pub fn flags(mut self, v: u8) -> Self { self.i.flags = v; self }
    pub fn aux(mut self, v: u16) -> Self { self.i.aux = v; self }
    pub fn imm(mut self, v: u32) -> Self { self.i.imm = v; self }
    pub fn a(mut self, v: usize) -> Self { self.i.a = v as u32; self }
    pub fn b(mut self, v: usize) -> Self { self.i.b = v as u32; self }
    pub fn c(mut self, v: u32) -> Self { self.i.c = v; self }
    pub fn ra(mut self, v: u8) -> Self { self.i.ra = v; self }
    pub fn rb(mut self, v: u8) -> Self { self.i.rb = v; self }
    pub fn done(self) { self.b.prog.push(self.i); }
}
