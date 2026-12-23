use iced_x86::{Mnemonic, OpKind};

use super::EmuContext;
use crate::cpu::{rflags, CpuState, EmuError, MemoryBus, YmmReg};

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x3FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - unbiased);
        return sign | (m as u16);
    }
    sign | ((unbiased as u16) << 10) | ((mant >> 13) as u16)
}

fn cmp_f32(a: f32, b: f32, imm: u8) -> bool {
    let unord = a.is_nan() || b.is_nan();
    match imm & 0x1F {
        0x00 | 0x10 => !unord && a == b,
        0x01 | 0x11 | 0x19 => !unord && a < b,
        0x02 | 0x12 | 0x1A => !unord && a <= b,
        0x03 | 0x13 => unord,
        0x04 | 0x14 => unord || a != b,
        0x05 | 0x15 | 0x1D => unord || !(a < b),
        0x06 | 0x16 | 0x1E => unord || !(a <= b),
        0x07 | 0x17 => !unord,
        0x08 | 0x18 => unord || a == b,
        0x09 => unord || a < b,
        0x0A => unord || a <= b,
        0x0B => false,
        0x0C => !unord && a != b,
        0x0D => !unord && a >= b,
        0x0E => !unord && a > b,
        0x0F | 0x1F => true,
        0x1B => !unord,
        0x1C => !unord && a != b,
        _ => false,
    }
}

fn cmp_f64(a: f64, b: f64, imm: u8) -> bool {
    let unord = a.is_nan() || b.is_nan();
    match imm & 0x1F {
        0x00 | 0x10 => !unord && a == b,
        0x01 | 0x11 | 0x19 => !unord && a < b,
        0x02 | 0x12 | 0x1A => !unord && a <= b,
        0x03 | 0x13 => unord,
        0x04 | 0x14 => unord || a != b,
        0x05 | 0x15 | 0x1D => unord || !(a < b),
        0x06 | 0x16 | 0x1E => unord || !(a <= b),
        0x07 | 0x17 => !unord,
        0x08 | 0x18 => unord || a == b,
        0x09 => unord || a < b,
        0x0A => unord || a <= b,
        0x0B => false,
        0x0C => !unord && a != b,
        0x0D => !unord && a >= b,
        0x0E => !unord && a > b,
        0x0F | 0x1F => true,
        0x1B => !unord,
        0x1C => !unord && a != b,
        _ => false,
    }
}

fn round_f32(x: f32, imm: u8) -> f32 {
    match imm & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => unreachable!(),
    }
}

fn round_f64(x: f64, imm: u8) -> f64 {
    match imm & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => unreachable!(),
    }
}

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    let is_256 = ctx.is_256_op0();

    match m {
        // Packed f32
        Mnemonic::Vaddps => bin_f32(ctx, is_256, |a, b| a + b),
        Mnemonic::Vsubps => bin_f32(ctx, is_256, |a, b| a - b),
        Mnemonic::Vmulps => bin_f32(ctx, is_256, |a, b| a * b),
        Mnemonic::Vdivps => bin_f32(ctx, is_256, |a, b| a / b),
        Mnemonic::Vminps => bin_f32(ctx, is_256, |a, b| if a < b { a } else { b }),
        Mnemonic::Vmaxps => bin_f32(ctx, is_256, |a, b| if a > b { a } else { b }),
        Mnemonic::Vsqrtps => unary_f32(ctx, is_256, |a| a.sqrt()),
        Mnemonic::Vrsqrtps => unary_f32(ctx, is_256, |a| 1.0 / a.sqrt()),
        Mnemonic::Vrcpps => unary_f32(ctx, is_256, |a| 1.0 / a),
        Mnemonic::Vandps => bin_u32_bits(ctx, is_256, |a, b| a & b),
        Mnemonic::Vandnps => bin_u32_bits(ctx, is_256, |a, b| !a & b),
        Mnemonic::Vorps => bin_u32_bits(ctx, is_256, |a, b| a | b),
        Mnemonic::Vxorps => bin_u32_bits(ctx, is_256, |a, b| a ^ b),

        // Packed f64
        Mnemonic::Vaddpd => bin_f64(ctx, is_256, |a, b| a + b),
        Mnemonic::Vsubpd => bin_f64(ctx, is_256, |a, b| a - b),
        Mnemonic::Vmulpd => bin_f64(ctx, is_256, |a, b| a * b),
        Mnemonic::Vdivpd => bin_f64(ctx, is_256, |a, b| a / b),
        Mnemonic::Vminpd => bin_f64(ctx, is_256, |a, b| if a < b { a } else { b }),
        Mnemonic::Vmaxpd => bin_f64(ctx, is_256, |a, b| if a > b { a } else { b }),
        Mnemonic::Vsqrtpd => unary_f64(ctx, is_256, |a| a.sqrt()),
        Mnemonic::Vandpd => bin_u64_bits(ctx, is_256, |a, b| a & b),
        Mnemonic::Vandnpd => bin_u64_bits(ctx, is_256, |a, b| !a & b),
        Mnemonic::Vorpd => bin_u64_bits(ctx, is_256, |a, b| a | b),
        Mnemonic::Vxorpd => bin_u64_bits(ctx, is_256, |a, b| a ^ b),

        // Scalar f32
        Mnemonic::Vaddss => scalar_f32(ctx, |a, b| a + b),
        Mnemonic::Vsubss => scalar_f32(ctx, |a, b| a - b),
        Mnemonic::Vmulss => scalar_f32(ctx, |a, b| a * b),
        Mnemonic::Vdivss => scalar_f32(ctx, |a, b| a / b),
        Mnemonic::Vminss => scalar_f32(ctx, |a, b| if a < b { a } else { b }),
        Mnemonic::Vmaxss => scalar_f32(ctx, |a, b| if a > b { a } else { b }),
        Mnemonic::Vsqrtss => scalar_f32(ctx, |_, b| b.sqrt()),
        Mnemonic::Vrsqrtss => scalar_f32(ctx, |_, b| 1.0 / b.sqrt()),
        Mnemonic::Vrcpss => scalar_f32(ctx, |_, b| 1.0 / b),

        // Scalar f64
        Mnemonic::Vaddsd => scalar_f64(ctx, |a, b| a + b),
        Mnemonic::Vsubsd => scalar_f64(ctx, |a, b| a - b),
        Mnemonic::Vmulsd => scalar_f64(ctx, |a, b| a * b),
        Mnemonic::Vdivsd => scalar_f64(ctx, |a, b| a / b),
        Mnemonic::Vminsd => scalar_f64(ctx, |a, b| if a < b { a } else { b }),
        Mnemonic::Vmaxsd => scalar_f64(ctx, |a, b| if a > b { a } else { b }),
        Mnemonic::Vsqrtsd => scalar_f64(ctx, |_, b| b.sqrt()),

        // Compare
        Mnemonic::Vcmpps => {
            let imm = ctx.instr.immediate8();
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_f32x8();
            let b = s2.as_f32x8();
            let mut out = [0u32; 8];
            let lanes = if is_256 { 8 } else { 4 };
            for i in 0..lanes {
                out[i] = if cmp_f32(a[i], b[i], imm) { u32::MAX } else { 0 };
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcmppd => {
            let imm = ctx.instr.immediate8();
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_f64x4();
            let b = s2.as_f64x4();
            let mut out = [0u64; 4];
            let lanes = if is_256 { 4 } else { 2 };
            for i in 0..lanes {
                out[i] = if cmp_f64(a[i], b[i], imm) { u64::MAX } else { 0 };
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcmpss => {
            let imm = ctx.instr.immediate8();
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let b = read_scalar_f32(ctx, 2)?;
            let mut out = s1;
            let mask: u32 = if cmp_f32(s1.as_f32x8()[0], b, imm) { u32::MAX } else { 0 };
            out.bytes[0..4].copy_from_slice(&mask.to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcmpsd => {
            let imm = ctx.instr.immediate8();
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let b = read_scalar_f64(ctx, 2)?;
            let mut out = s1;
            let mask: u64 = if cmp_f64(s1.as_f64x4()[0], b, imm) { u64::MAX } else { 0 };
            out.bytes[0..8].copy_from_slice(&mask.to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcomiss | Mnemonic::Vucomiss => {
            let (s1, _) = ctx.read_vec_op(0, false)?;
            let b = read_scalar_f32(ctx, 1)?;
            let a = s1.as_f32x8()[0];
            set_fcom_flags(ctx.cpu, a.partial_cmp(&b));
            Ok(true)
        }
        Mnemonic::Vcomisd | Mnemonic::Vucomisd => {
            let (s1, _) = ctx.read_vec_op(0, false)?;
            let b = read_scalar_f64(ctx, 1)?;
            let a = s1.as_f64x4()[0];
            set_fcom_flags(ctx.cpu, a.partial_cmp(&b));
            Ok(true)
        }

        // Round
        Mnemonic::Vroundps => {
            let imm = ctx.instr.immediate8();
            unary_f32(ctx, is_256, |a| round_f32(a, imm))
        }
        Mnemonic::Vroundpd => {
            let imm = ctx.instr.immediate8();
            unary_f64(ctx, is_256, |a| round_f64(a, imm))
        }
        Mnemonic::Vroundss => {
            let imm = ctx.instr.immediate8();
            scalar_f32(ctx, |_, b| round_f32(b, imm))
        }
        Mnemonic::Vroundsd => {
            let imm = ctx.instr.immediate8();
            scalar_f64(ctx, |_, b| round_f64(b, imm))
        }

        // Horizontal / Addsub / Dot product
        Mnemonic::Vhaddps => h_f32(ctx, is_256, |a, b| a + b),
        Mnemonic::Vhsubps => h_f32(ctx, is_256, |a, b| a - b),
        Mnemonic::Vhaddpd => h_f64(ctx, is_256, |a, b| a + b),
        Mnemonic::Vhsubpd => h_f64(ctx, is_256, |a, b| a - b),
        Mnemonic::Vaddsubps => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_f32x8();
            let b = s2.as_f32x8();
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = if i % 2 == 0 { a[i] - b[i] } else { a[i] + b[i] };
            }
            let mut res = YmmReg::zero();
            res.set_f32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vaddsubpd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_f64x4();
            let b = s2.as_f64x4();
            let mut out = [0.0f64; 4];
            for i in 0..4 {
                out[i] = if i % 2 == 0 { a[i] - b[i] } else { a[i] + b[i] };
            }
            let mut res = YmmReg::zero();
            res.set_f64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vdpps => {
            let imm = ctx.instr.immediate8();
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_f32x8();
            let b = s2.as_f32x8();
            let mut out = [0.0f32; 8];
            let lanes = if is_256 { 2 } else { 1 };
            for l in 0..lanes {
                let base = l * 4;
                let mut sum = 0.0f32;
                for i in 0..4 {
                    if ((imm >> (4 + i)) & 1) != 0 {
                        sum += a[base + i] * b[base + i];
                    }
                }
                for i in 0..4 {
                    out[base + i] = if ((imm >> i) & 1) != 0 { sum } else { 0.0 };
                }
            }
            let mut res = YmmReg::zero();
            res.set_f32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }

        // Conversions
        Mnemonic::Vcvtdq2ps => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let a = s.as_i32x8();
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = a[i] as f32;
            }
            let mut res = YmmReg::zero();
            res.set_f32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvtps2dq => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let a = s.as_f32x8();
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = a[i].round_ties_even() as i32;
            }
            let mut res = YmmReg::zero();
            res.set_i32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvttps2dq => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let a = s.as_f32x8();
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = a[i] as i32;
            }
            let mut res = YmmReg::zero();
            res.set_i32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvtps2pd => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let a = s.as_f32x8();
            let mut out = [0.0f64; 4];
            let n = if is_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = a[i] as f64;
            }
            let mut res = YmmReg::zero();
            res.set_f64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvtpd2ps => {
            let src_256 = ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false)
                || ctx.instr.memory_size().size() == 32;
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let a = s.as_f64x4();
            let mut out = [0.0f32; 8];
            let n = if src_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = a[i] as f32;
            }
            let mut res = YmmReg::zero();
            res.set_f32x8(out);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtdq2pd => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let a = s.as_i32x8();
            let mut out = [0.0f64; 4];
            let n = if is_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = a[i] as f64;
            }
            let mut res = YmmReg::zero();
            res.set_f64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvtpd2dq | Mnemonic::Vcvttpd2dq => {
            let src_256 = ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false)
                || ctx.instr.memory_size().size() == 32;
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let a = s.as_f64x4();
            let mut out = [0i32; 8];
            let n = if src_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = if m == Mnemonic::Vcvtpd2dq {
                    a[i].round_ties_even() as i32
                } else {
                    a[i] as i32
                };
            }
            let mut res = YmmReg::zero();
            res.set_i32x8(out);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtss2sd => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let b = read_scalar_f32(ctx, 2)? as f64;
            let mut out = s1;
            out.bytes[0..8].copy_from_slice(&b.to_bits().to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtsd2ss => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let b = read_scalar_f64(ctx, 2)? as f32;
            let mut out = s1;
            out.bytes[0..4].copy_from_slice(&b.to_bits().to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtsi2ss => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let f = if ctx.instr.op2_kind() == OpKind::Register
                && matches!(
                    ctx.instr.op_register(2),
                    iced_x86::Register::RAX
                        | iced_x86::Register::RCX
                        | iced_x86::Register::RDX
                        | iced_x86::Register::RBX
                        | iced_x86::Register::RSP
                        | iced_x86::Register::RBP
                        | iced_x86::Register::RSI
                        | iced_x86::Register::RDI
                        | iced_x86::Register::R8
                        | iced_x86::Register::R9
                        | iced_x86::Register::R10
                        | iced_x86::Register::R11
                        | iced_x86::Register::R12
                        | iced_x86::Register::R13
                        | iced_x86::Register::R14
                        | iced_x86::Register::R15
                )
                || ctx.instr.memory_size().size() == 8
            {
                (ctx.read_rm_u64(2)? as i64) as f32
            } else {
                (ctx.read_rm_u32(2)? as i32) as f32
            };
            let mut out = s1;
            out.bytes[0..4].copy_from_slice(&f.to_bits().to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtsi2sd => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let f = if ctx.instr.op2_kind() == OpKind::Register
                && matches!(
                    ctx.instr.op_register(2),
                    iced_x86::Register::RAX
                        | iced_x86::Register::RCX
                        | iced_x86::Register::RDX
                        | iced_x86::Register::RBX
                        | iced_x86::Register::RSP
                        | iced_x86::Register::RBP
                        | iced_x86::Register::RSI
                        | iced_x86::Register::RDI
                        | iced_x86::Register::R8
                        | iced_x86::Register::R9
                        | iced_x86::Register::R10
                        | iced_x86::Register::R11
                        | iced_x86::Register::R12
                        | iced_x86::Register::R13
                        | iced_x86::Register::R14
                        | iced_x86::Register::R15
                )
                || ctx.instr.memory_size().size() == 8
            {
                (ctx.read_rm_u64(2)? as i64) as f64
            } else {
                (ctx.read_rm_u32(2)? as i32) as f64
            };
            let mut out = s1;
            out.bytes[0..8].copy_from_slice(&f.to_bits().to_le_bytes());
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vcvtss2si | Mnemonic::Vcvttss2si => {
            let v = read_scalar_f32(ctx, 1)?;
            let i = if m == Mnemonic::Vcvtss2si { v.round_ties_even() } else { v };
            ctx.cpu.write_gpr(ctx.instr.op_register(0), i as i64 as u64)?;
            Ok(true)
        }
        Mnemonic::Vcvtsd2si | Mnemonic::Vcvttsd2si => {
            let v = read_scalar_f64(ctx, 1)?;
            let i = if m == Mnemonic::Vcvtsd2si { v.round_ties_even() } else { v };
            ctx.cpu.write_gpr(ctx.instr.op_register(0), i as i64 as u64)?;
            Ok(true)
        }

        // F16C
        Mnemonic::Vcvtph2ps => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let h = s.as_u16x16();
            let mut out = [0.0f32; 8];
            let n = if is_256 { 8 } else { 4 };
            for i in 0..n {
                out[i] = f16_to_f32(h[i]);
            }
            let mut res = YmmReg::zero();
            res.set_f32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vcvtps2ph => {
            let src_256 = ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false);
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let a = s.as_f32x8();
            let n = if src_256 { 8 } else { 4 };
            let mut out = [0u16; 16];
            for i in 0..n {
                out[i] = f32_to_f16(a[i]);
            }
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                for i in 0..n {
                    ctx.mem.write_u16(addr + (i * 2) as u64, out[i])?;
                }
            } else {
                let mut res = YmmReg::zero();
                res.set_u16x16(out);
                ctx.write_vec_dst(0, res, false)?;
            }
            Ok(true)
        }

        Mnemonic::Vtestps => {
            let w = ctx.instr.op_kind(0) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(0)).map(|(_, b)| b).unwrap_or(false);
            let (s1, _) = ctx.read_vec_op(0, w)?;
            let (s2, _) = ctx.read_vec_op(1, w)?;
            let a = s1.as_u32x8();
            let b = s2.as_u32x8();
            let n = if w { 8 } else { 4 };
            let mut zf = true;
            let mut cf = true;
            for i in 0..n {
                let sa = a[i] >> 31;
                let sb = b[i] >> 31;
                if (sa & sb) != 0 { zf = false; }
                if (!sa & sb) != 0 { cf = false; }
            }
            ctx.cpu.rflags &= !(rflags::CF | rflags::ZF | rflags::PF | rflags::AF | rflags::SF | rflags::OF);
            if zf { ctx.cpu.rflags |= rflags::ZF; }
            if cf { ctx.cpu.rflags |= rflags::CF; }
            Ok(true)
        }
        Mnemonic::Vtestpd => {
            let w = ctx.instr.op_kind(0) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(0)).map(|(_, b)| b).unwrap_or(false);
            let (s1, _) = ctx.read_vec_op(0, w)?;
            let (s2, _) = ctx.read_vec_op(1, w)?;
            let a = s1.as_u64x4();
            let b = s2.as_u64x4();
            let n = if w { 4 } else { 2 };
            let mut zf = true;
            let mut cf = true;
            for i in 0..n {
                let sa = a[i] >> 63;
                let sb = b[i] >> 63;
                if (sa & sb) != 0 { zf = false; }
                if (!sa & sb) != 0 { cf = false; }
            }
            ctx.cpu.rflags &= !(rflags::CF | rflags::ZF | rflags::PF | rflags::AF | rflags::SF | rflags::OF);
            if zf { ctx.cpu.rflags |= rflags::ZF; }
            if cf { ctx.cpu.rflags |= rflags::CF; }
            Ok(true)
        }

        _ => Ok(false),
    }
}

fn set_fcom_flags(cpu: &mut CpuState, ord: Option<std::cmp::Ordering>) {
    cpu.rflags &= !(rflags::CF | rflags::PF | rflags::ZF | rflags::AF | rflags::SF | rflags::OF);
    match ord {
        None => cpu.rflags |= rflags::CF | rflags::PF | rflags::ZF,
        Some(std::cmp::Ordering::Less) => cpu.rflags |= rflags::CF,
        Some(std::cmp::Ordering::Equal) => cpu.rflags |= rflags::ZF,
        Some(std::cmp::Ordering::Greater) => {}
    }
}

pub fn read_scalar_f32<M: MemoryBus>(ctx: &EmuContext<'_, M>, op_idx: u32) -> Result<f32, EmuError> {
    if ctx.instr.op_kind(op_idx) == OpKind::Memory {
        let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
        Ok(f32::from_bits(ctx.mem.read_u32(addr)?))
    } else {
        let (s, _) = ctx.read_vec_op(op_idx, false)?;
        Ok(s.as_f32x8()[0])
    }
}

pub fn read_scalar_f64<M: MemoryBus>(ctx: &EmuContext<'_, M>, op_idx: u32) -> Result<f64, EmuError> {
    if ctx.instr.op_kind(op_idx) == OpKind::Memory {
        let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
        Ok(f64::from_bits(ctx.mem.read_u64(addr)?))
    } else {
        let (s, _) = ctx.read_vec_op(op_idx, false)?;
        Ok(s.as_f64x4()[0])
    }
}

fn scalar_f32<M: MemoryBus, F: Fn(f32, f32) -> f32>(ctx: &mut EmuContext<'_, M>, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, false)?;
    let b = read_scalar_f32(ctx, 2)?;
    let r = f(s1.as_f32x8()[0], b);
    let mut out = s1;
    out.bytes[0..4].copy_from_slice(&r.to_bits().to_le_bytes());
    ctx.write_vec_dst(0, out, false)?;
    Ok(true)
}

fn scalar_f64<M: MemoryBus, F: Fn(f64, f64) -> f64>(ctx: &mut EmuContext<'_, M>, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, false)?;
    let b = read_scalar_f64(ctx, 2)?;
    let r = f(s1.as_f64x4()[0], b);
    let mut out = s1;
    out.bytes[0..8].copy_from_slice(&r.to_bits().to_le_bytes());
    ctx.write_vec_dst(0, out, false)?;
    Ok(true)
}

fn bin_f32<M: MemoryBus, F: Fn(f32, f32) -> f32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_f32x8();
    let b = s2.as_f32x8();
    let mut out = [0.0f32; 8];
    let n = if is_256 { 8 } else { 4 };
    for i in 0..n {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_f32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unary_f32<M: MemoryBus, F: Fn(f32) -> f32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let a = s1.as_f32x8();
    let mut out = [0.0f32; 8];
    let n = if is_256 { 8 } else { 4 };
    for i in 0..n {
        out[i] = f(a[i]);
    }
    let mut res = YmmReg::zero();
    res.set_f32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn bin_u32_bits<M: MemoryBus, F: Fn(u32, u32) -> u32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u32x8();
    let b = s2.as_u32x8();
    let mut out = [0u32; 8];
    let n = if is_256 { 8 } else { 4 };
    for i in 0..n {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn bin_f64<M: MemoryBus, F: Fn(f64, f64) -> f64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_f64x4();
    let b = s2.as_f64x4();
    let mut out = [0.0f64; 4];
    let n = if is_256 { 4 } else { 2 };
    for i in 0..n {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_f64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unary_f64<M: MemoryBus, F: Fn(f64) -> f64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let a = s1.as_f64x4();
    let mut out = [0.0f64; 4];
    let n = if is_256 { 4 } else { 2 };
    for i in 0..n {
        out[i] = f(a[i]);
    }
    let mut res = YmmReg::zero();
    res.set_f64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn bin_u64_bits<M: MemoryBus, F: Fn(u64, u64) -> u64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u64x4();
    let b = s2.as_u64x4();
    let mut out = [0u64; 4];
    let n = if is_256 { 4 } else { 2 };
    for i in 0..n {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn h_f32<M: MemoryBus, F: Fn(f32, f32) -> f32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_f32x8();
    let b = s2.as_f32x8();
    let mut out = [0.0f32; 8];
    out[0] = f(a[0], a[1]);
    out[1] = f(a[2], a[3]);
    out[2] = f(b[0], b[1]);
    out[3] = f(b[2], b[3]);
    if is_256 {
        out[4] = f(a[4], a[5]);
        out[5] = f(a[6], a[7]);
        out[6] = f(b[4], b[5]);
        out[7] = f(b[6], b[7]);
    }
    let mut res = YmmReg::zero();
    res.set_f32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn h_f64<M: MemoryBus, F: Fn(f64, f64) -> f64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_f64x4();
    let b = s2.as_f64x4();
    let mut out = [0.0f64; 4];
    out[0] = f(a[0], a[1]);
    out[1] = f(b[0], b[1]);
    if is_256 {
        out[2] = f(a[2], a[3]);
        out[3] = f(b[2], b[3]);
    }
    let mut res = YmmReg::zero();
    res.set_f64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}
