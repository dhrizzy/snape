//! HBPrince, the offline quantiser (compiler/potionmaster/hbprince.py): GGML Q4_0 / Q8_0, BF16, F32 and the DDR
//! layouts of docs/spec.md section 4. Bit-identical to the Python packer.
use crate::formats::*;
use half::f16;

/// GGML Q4_0 / Q8_0 for one row (cols % 32 == 0): signed q values and the f16 scale per block.
pub fn quant_w_row(fmt: u8, w: &[f32]) -> (Vec<i8>, Vec<f16>) {
    let nb = w.len() / QK;
    let mut q = vec![0i8; w.len()];
    let mut d16 = vec![f16::ZERO; nb];
    for b in 0..nb {
        let wb = &w[b * QK..(b + 1) * QK];
        let d = if fmt == W4 {   // the signed value of largest magnitude (first on ties) / -8
            let mut i = 0;
            for k in 1..QK { if wb[k].abs() > wb[i].abs() { i = k; } }
            wb[i] / -8.0
        } else {
            wb.iter().fold(0.0f32, |m, v| np_max(m, v.abs())) / 127.0
        };
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for k in 0..QK {
            q[b * QK + k] = if fmt == W4 {
                let v = (wb[k] * inv + 8.5).floor().min(15.0);
                (v as i32 as i8).wrapping_sub(8)
            } else {
                let v = (wb[k] * inv) as f64;
                if v.is_nan() { 0 } else { (v.signum() * (v.abs() + 0.5).floor()).clamp(-127.0, 127.0) as i8 }
            };
        }
        d16[b] = f16::from_f32(d);
    }
    (q, d16)
}

/// Row-major DDR image (spec 4.2), each row padded: embeddings and F32 tables. `w` is [rows, cols] row-major.
pub fn pack_rows(fmt: u8, w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let rb = row_bytes(fmt, cols);
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        let src = &w[r * cols..(r + 1) * cols];
        let dst = &mut out[r * rb..(r + 1) * rb];
        match fmt {
            W4 | W8 => {
                let cp = pad_to(cols, SB);
                let mut wp = vec![0f32; cp];
                wp[..cols].copy_from_slice(src);
                let (q, d) = quant_w_row(fmt, &wp);
                let sbb = if fmt == W4 { 144 } else { 272 };
                for s in 0..cp / SB {
                    let o = s * sbb;
                    if fmt == W4 {   // GGML Q4_0: byte j = element j (low nibble) | element j+16 (high nibble)
                        for j in 0..8 { for k in 0..16 {
                            let lo = (q[s * SB + j * QK + k] + 8) as u8;
                            let hi = (q[s * SB + j * QK + k + 16] + 8) as u8;
                            dst[o + j * 16 + k] = lo | (hi << 4);
                        } }
                    } else {
                        for k in 0..SB { dst[o + k] = q[s * SB + k] as u8; }
                    }
                    let so = o + if fmt == W4 { 128 } else { 256 };
                    for j in 0..8 { dst[so + 2 * j..so + 2 * j + 2].copy_from_slice(&d[s * 8 + j].to_le_bytes()); }
                }
            }
            W16 => for (k, v) in src.iter().enumerate() { dst[2 * k..2 * k + 2].copy_from_slice(&to_bf16(*v).to_le_bytes()); },
            _ => for (k, v) in src.iter().enumerate() { dst[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes()); },
        }
    }
    out
}

/// GEMV layout (spec 4.2): row-set j holds rows j, j+4, j+8, ... each padded to ceil(rows/4) rows.
pub fn pack_matrix(fmt: u8, w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let p = pack_rows(fmt, w, rows, cols);
    let rb = row_bytes(fmt, cols);
    let per = cdiv(rows, 4);
    let mut out = vec![0u8; 4 * per * rb];
    for r in 0..rows {
        let (lane, k) = (r % 4, r / 4);
        out[(lane * per + k) * rb..(lane * per + k + 1) * rb].copy_from_slice(&p[r * rb..(r + 1) * rb]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q4_round_trip_and_layout() {
        let w: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.1).collect();
        let (q, d) = quant_w_row(W4, &w);
        assert!(q.iter().all(|v| (-8..=7).contains(v)));
        assert_eq!(d.len(), 2);
        let p = pack_matrix(W4, &[w.clone(), w.clone(), w].concat(), 3, 64);
        assert_eq!(p.len(), 4 * row_bytes(W4, 64));
    }
}
