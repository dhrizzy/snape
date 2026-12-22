//! Snape transcendentals (spec 6.2), mirroring compiler/potionmaster/smath.py: each function is a fixed sequence of
//! binary32 operations, so this, the Python reference and the VPU RTL produce identical bits.
//! Constants are built from f64 literals rounded to f32, exactly as numpy's F32(python_float) does.

const LOG2E: f32 = 1.4426950408889634f64 as f32;
const LN2_HI: f32 = 0.693359375;
const LN2_LO: f32 = -2.12194440e-4f64 as f32;
const MAGIC: f32 = 12582912.0;
const EXP_C: [f32; 7] = [(1.0f64 / 720.0) as f32, (1.0f64 / 120.0) as f32, (1.0f64 / 24.0) as f32, (1.0f64 / 6.0) as f32, 0.5, 1.0, 1.0];
const LOG_C: [f32; 5] = [(1.0f64 / 9.0) as f32, (1.0f64 / 7.0) as f32, (1.0f64 / 5.0) as f32, (1.0f64 / 3.0) as f32, 1.0];
const X_MAX: f32 = 88.72283f64 as f32;
const X_MIN: f32 = -103.97208f64 as f32;
const SQRT2: f32 = 1.4142135f64 as f32;
pub const NAN: f32 = f32::from_bits(0x7FC0_0000);   // numpy's float32(nan)

#[inline] fn pow2(n: i32) -> f32 { f32::from_bits(((n + 127) as u32) << 23) }

pub fn exp(x: f32) -> f32 {
    if x.is_nan() { return x; }
    if x > X_MAX { return f32::INFINITY; }
    if x < X_MIN { return 0.0; }
    let n = (x * LOG2E + MAGIC) - MAGIC;
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let mut p = EXP_C[0];
    for c in &EXP_C[1..] { p = p * r + c; }
    let ni = n.clamp(-252.0, 128.0) as i32;
    let a = ni.clamp(-126, 127);
    (p * pow2(a)) * pow2((ni - a).clamp(-126, 1))
}

pub fn log(x: f32) -> f32 {
    if x.is_infinite() && x > 0.0 { return f32::INFINITY; }
    if x < 0.0 || x.is_nan() { return NAN; }
    if x == 0.0 { return f32::NEG_INFINITY; }
    let sub = x.to_bits() & 0x7F80_0000 == 0;
    let xs = if sub { x * 16777216.0 } else { x };
    let u = xs.to_bits() as i64;
    let mut e = ((u >> 23) & 0xFF) - 127 - if sub { 24 } else { 0 };
    let mut m = f32::from_bits(((u & 0x7F_FFFF) | 0x3F80_0000) as u32);
    if m > SQRT2 { m *= 0.5; e += 1; }
    let e = e as f32;
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = LOG_C[0];
    for c in &LOG_C[1..] { p = p * s2 + c; }
    let lm = (2.0 * s) * p;
    e * LN2_HI + (lm + e * LN2_LO)
}

pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + exp(-x)) }

/// sign(x) * (1 - 2 / (exp(2|x|) + 1)); |x| < 2^-12 returns x.
pub fn tanh(x: f32) -> f32 {
    let ax = x.abs();
    let t = if ax < 2.0f32.powi(-12) { ax } else { 1.0 - 2.0 / (exp(2.0 * ax) + 1.0) };
    t.copysign(x)
}

/// log(1 + exp(x)); x > 20 returns x, x < -15 returns exp(x).
pub fn softplus(x: f32) -> f32 {
    let ex = exp(x);
    if x > 20.0 { x } else if x < -15.0 { ex } else { log(1.0 + ex) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sane() {
        assert_eq!(exp(0.0), 1.0);
        assert!((exp(1.0) - std::f32::consts::E).abs() < 1e-6);
        assert_eq!(log(1.0), 0.0);
        assert!((log(10.0) - 10f32.ln()).abs() < 1e-6);
        assert_eq!(exp(100.0), f32::INFINITY);
        assert_eq!(exp(-200.0), 0.0);
        assert!(log(-1.0).is_nan());
        assert!((tanh(0.5) - 0.5f32.tanh()).abs() < 1e-6 && tanh(-1e-5) == -1e-5);
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-6);
    }
}
