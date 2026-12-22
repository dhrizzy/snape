//! Number formats and DDR layouts (docs/spec.md sections 3-4), mirroring compiler/potionmaster/formats.py.
//! Every FP32 step is one IEEE-754 binary32 operation (round to nearest even, no fused multiply-add), in the same
//! order as the Python reference, so results are bit-identical.
use half::f16;

pub const QK: usize = 32;
pub const SB: usize = 256;
pub const BEAT: usize = 16;
pub const W4: u8 = 0;
pub const W8: u8 = 1;
pub const W16: u8 = 2;
pub const FP32: u8 = 3;
pub const A16_MAX: f32 = 32767.0;
pub const PSUMS: usize = 4;

pub fn cdiv(a: usize, b: usize) -> usize { a.div_ceil(b) }
pub fn pad_to(n: usize, m: usize) -> usize { cdiv(n, m) * m }

/// numpy.maximum / numpy.minimum: a NaN in either operand wins; otherwise the first operand on ties.
#[inline] pub fn np_max(a: f32, b: f32) -> f32 { if a >= b || a.is_nan() { a } else { b } }
#[inline] pub fn np_min(a: f32, b: f32) -> f32 { if a <= b || a.is_nan() { a } else { b } }

/// sign(v) * floor(|v| + 0.5) in float64 (f32 inputs: |v| + 0.5 is exact there), clipped to +-lim, NaN -> 0.
#[inline]
fn rha_clip(v: f32, lim: f64) -> i32 {
    let v = v as f64;
    if v.is_nan() { return 0; }
    let r = v.signum() * (v.abs() + 0.5).floor();
    r.clamp(-lim, lim) as i32
}

fn amax(xb: &[f32]) -> f32 { xb.iter().fold(0.0f32, |m, v| np_max(m, v.abs())) }

/// Per 32-block: d = amax / qmax, q = rha(x * (qmax / amax)), amax = 0 -> q = 0.
fn quant(x: &[f32], qmax: f32) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(x.len() % QK, 0);
    let mut q = vec![0i32; x.len()];
    let mut d = vec![0f32; x.len() / QK];
    for (b, xb) in x.chunks(QK).enumerate() {
        let am = amax(xb);
        d[b] = am / qmax;
        let inv = if am > 0.0 { qmax / am } else { 0.0 };
        for (k, v) in xb.iter().enumerate() { q[b * QK + k] = rha_clip(v * inv, qmax as f64); }
    }
    (q, d)
}
pub fn quant_a8(x: &[f32]) -> (Vec<i32>, Vec<f32>) { quant(x, 127.0) }
pub fn quant_a16(x: &[f32]) -> (Vec<i32>, Vec<f32>) { quant(x, A16_MAX) }

pub fn row_bytes(fmt: u8, cols: usize) -> usize {
    match fmt {
        W4 => cdiv(cols, SB) * 144,
        W8 => cdiv(cols, SB) * 272,
        W16 => pad_to(cols * 2, BEAT),
        _ => pad_to(cols * 4, BEAT),
    }
}

#[inline] pub fn f16_at(b: &[u8], i: usize) -> f32 { f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32() }
#[inline] pub fn bf16_at(b: &[u8], i: usize) -> f32 { f32::from_bits((u16::from_le_bytes([b[i], b[i + 1]]) as u32) << 16) }
#[inline] pub fn f32_at(b: &[u8], i: usize) -> f32 { f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }

/// One W4/W8 row -> (q [nb*32] as i32, d [nb]); nb = 8 blocks per super-block.
pub fn unpack_q_row(fmt: u8, row: &[u8], cols: usize, q: &mut Vec<i32>, d: &mut Vec<f32>) {
    let nsb = cdiv(cols, SB);
    q.clear(); d.clear();
    let sbb = if fmt == W4 { 144 } else { 272 };
    for s in 0..nsb {
        let b = &row[s * sbb..(s + 1) * sbb];
        if fmt == W4 {   // per block j: 16 bytes, low nibbles are elements 0..15, high nibbles 16..31
            for j in 0..8 {
                let nib = &b[j * 16..j * 16 + 16];
                q.extend(nib.iter().map(|v| (v & 15) as i32 - 8));
                q.extend(nib.iter().map(|v| (v >> 4) as i32 - 8));
            }
            for j in 0..8 { d.push(f16_at(b, 128 + 2 * j)); }
        } else {
            q.extend(b[..256].iter().map(|v| *v as i8 as i32));
            for j in 0..8 { d.push(f16_at(b, 256 + 2 * j)); }
        }
    }
}

/// W16 / FP32 row -> f32 values (padded length).
pub fn unpack_f_row(fmt: u8, row: &[u8], out: &mut Vec<f32>) {
    out.clear();
    if fmt == W16 { out.extend((0..row.len() / 2).map(|k| bf16_at(row, 2 * k))); } else { out.extend((0..row.len() / 4).map(|k| f32_at(row, 4 * k))); }
}

/// 4 interleaved partial sums from +0 in order, combined (p0 + p1) + (p2 + p3).
#[inline]
pub fn fold_psums(terms: impl Iterator<Item = f32>) -> f32 {
    let mut p = [0f32; PSUMS];
    for (b, t) in terms.enumerate() { p[b % PSUMS] += t; }
    (p[0] + p[1]) + (p[2] + p[3])
}

/// Exact int32 dot per block, term = f32(sum) * (d_w * d_x), folded by fold_psums.
pub fn dot_q(qw: &[i32], dw: &[f32], qx: &[i32], dx: &[f32]) -> f32 {
    fold_psums((0..dw.len()).map(|b| {
        let s: i32 = qw[b * QK..(b + 1) * QK].iter().zip(&qx[b * QK..(b + 1) * QK]).map(|(a, c)| a * c).sum();
        (s as f32) * (dw[b] * dx[b])
    }))
}

/// BF16 GEMV row: per 16-byte beat, 8 products summed as a fixed pairwise tree; beats folded by fold_psums.
pub fn dot_w16(w: &[f32], x: &[f32]) -> f32 {
    fold_psums(w.chunks(8).zip(x.chunks(8)).map(|(wb, xb)| {
        let p: [f32; 8] = std::array::from_fn(|k| wb[k] * xb[k]);
        let l1 = [p[0] + p[1], p[2] + p[3], p[4] + p[5], p[6] + p[7]];
        (l1[0] + l1[1]) + (l1[2] + l1[3])
    }))
}

pub fn to_bf16(v: f32) -> u16 {
    let u = v.to_bits() as u64;
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16   // round to nearest even (the reference's formula, NaN included)
}

pub fn kv_stride(hd: usize, fmt: u8) -> usize { pad_to(if fmt == W16 { hd * 2 } else { hd + hd / 16 }, BEAT) }

pub fn kv_pack(x: &[f32], fmt: u8) -> Vec<u8> {
    let mut out = vec![0u8; kv_stride(x.len(), fmt)];
    if fmt == W16 {
        for (k, v) in x.iter().enumerate() { out[2 * k..2 * k + 2].copy_from_slice(&to_bf16(*v).to_le_bytes()); }
    } else {
        let (q, d) = quant_a8(x);
        for (k, v) in q.iter().enumerate() { out[k] = *v as i8 as u8; }
        for (j, v) in d.iter().enumerate() { out[x.len() + 2 * j..x.len() + 2 * j + 2].copy_from_slice(&f16::from_f32(*v).to_le_bytes()); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nan_aware_max_and_rounding() {
        assert!(np_max(f32::NAN, 1.0).is_nan() && np_max(1.0, f32::NAN).is_nan());
        assert_eq!(rha_clip(2.5, 127.0), 3);
        assert_eq!(rha_clip(-2.5, 127.0), -3);
        assert_eq!(rha_clip(0.49999997, 127.0), 0);   // the f32 trap the float64 rounding avoids
        assert_eq!(rha_clip(1e9, 127.0), 127);
        let (q, d) = quant_a8(&[0.0; 32]);
        assert!(q.iter().all(|v| *v == 0) && d[0] == 0.0);
        assert_eq!(to_bf16(1.0), 0x3F80);
        assert_eq!(fold_psums([1.0f32, 2.0, 3.0, 4.0, 5.0].into_iter()), 15.0);
    }
}
