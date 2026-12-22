//! MPU v1 instruction encoding (docs/spec.md section 6), mirroring compiler/potionmaster/isa.py.
//!
//! 128-bit word, little-endian in DDR:
//!   [127:120] op  [119:112] flags  [111:96] aux  [95:64] imm  [63:46] a  [45:28] b  [27:10] c  [9:6] ra  [5:2] rb

pub const ACC: u8 = 1;
pub const ARGMAX: u8 = 2;
pub const SCALE: u8 = 16;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Op {
    NOP = 0x00, HALT = 0x01, WAIT = 0x02, MARK = 0x03, LOOP = 0x04, BNZ = 0x05,
    LI = 0x08, ADDI = 0x09, ADD = 0x0A, MUL = 0x0B, SHL = 0x0C, ANDI = 0x0D, MINI = 0x0E, LDS = 0x0F, STS = 0x10,
    GEMV = 0x20, KVDOT = 0x21, KVAXPY = 0x22, KVSTORE = 0x23, STDOT = 0x24, STUPD = 0x25, LOADROW = 0x26,
    STOREROW = 0x27, STSCAN = 0x28,
    VADD = 0x40, VMUL = 0x41, VSCALE = 0x42, VEXP = 0x43, VSIGMOID = 0x44, VTANH = 0x45, VSOFTPLUS = 0x46,
    VCLAMP = 0x47, VSUM = 0x48, VMAX = 0x49, VRSQRT = 0x4A, VRECIP = 0x4B, VTOPK = 0x4C, VGATHER = 0x4D,
    VMOV = 0x4E, VBCAST = 0x4F,
    VNORM = 0x50, VSOFTMAX = 0x51, VROPE = 0x52, VSWIGLU = 0x53, VGEGLU = 0x54,
}

impl Op {
    pub fn from_u8(v: u8) -> Option<Op> {
        use Op::*;
        const ALL: [Op; 45] = [NOP, HALT, WAIT, MARK, LOOP, BNZ, LI, ADDI, ADD, MUL, SHL, ANDI, MINI, LDS, STS, GEMV, KVDOT,
            KVAXPY, KVSTORE, STDOT, STUPD, LOADROW, STOREROW, STSCAN, VADD, VMUL, VSCALE, VEXP, VSIGMOID, VTANH, VSOFTPLUS,
            VCLAMP, VSUM, VMAX, VRSQRT, VRECIP, VTOPK, VGATHER, VMOV, VBCAST, VNORM, VSOFTMAX, VROPE, VSWIGLU, VGEGLU];
        ALL.iter().copied().find(|o| *o as u8 == v)
    }
    pub fn name(self) -> String { format!("{self:?}") }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instr {
    pub op: Op,
    pub flags: u8,
    pub aux: u16,
    pub imm: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub ra: u8,
    pub rb: u8,
}

impl Instr {
    pub fn new(op: Op) -> Self { Instr { op, flags: 0, aux: 0, imm: 0, a: 0, b: 0, c: 0, ra: 0, rb: 0 } }
}

pub fn encode(i: &Instr) -> Result<[u8; 16], String> {
    let fit = |name: &str, v: u64, w: u32| if v >> w == 0 { Ok(v) } else { Err(format!("{i:?}: field {name}={v} does not fit {w} bits")) };
    let w: u128 = (fit("a", i.a as u64, 18)? as u128) << 46 | (fit("b", i.b as u64, 18)? as u128) << 28
        | (fit("c", i.c as u64, 18)? as u128) << 10 | (fit("ra", i.ra as u64, 4)? as u128) << 6 | (fit("rb", i.rb as u64, 4)? as u128) << 2
        | (i.op as u128) << 120 | (i.flags as u128) << 112 | (i.aux as u128) << 96 | (i.imm as u128) << 64;
    Ok(w.to_le_bytes())
}

pub fn decode(raw: &[u8]) -> Result<Instr, String> {
    let w = u128::from_le_bytes(raw[..16].try_into().unwrap());
    let f = |lsb: u32, width: u32| ((w >> lsb) & ((1u128 << width) - 1)) as u64;
    let op = Op::from_u8(f(120, 8) as u8).ok_or_else(|| format!("unknown opcode {:#04x}", f(120, 8)))?;
    Ok(Instr { op, flags: f(112, 8) as u8, aux: f(96, 16) as u16, imm: f(64, 32) as u32, a: f(46, 18) as u32,
               b: f(28, 18) as u32, c: f(10, 18) as u32, ra: f(6, 4) as u8, rb: f(2, 4) as u8 })
}

/// Sign-extended immediate.
pub fn sext32(v: u32) -> i64 { v as i32 as i64 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip() {
        let mut i = Instr::new(Op::GEMV);
        i.flags = 0x0D; i.aux = 0xBEEF; i.imm = 0xFFFF_FFF0; i.a = (1 << 18) - 1; i.b = 12345; i.c = 7; i.ra = 15; i.rb = 3;
        assert_eq!(decode(&encode(&i).unwrap()).unwrap(), i);
        i.a = 1 << 18;
        assert!(encode(&i).is_err());
        assert_eq!(sext32(0xFFFF_FFFF), -1);
    }
}
