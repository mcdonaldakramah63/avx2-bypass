use iced_x86::{Mnemonic, OpKind};

use super::EmuContext;
use crate::cpu::{rflags, EmuError, MemoryBus, YmmReg};

fn sat_i8(v: i16) -> u8 {
    v.clamp(i8::MIN as i16, i8::MAX as i16) as i8 as u8
}
fn sat_u8(v: i16) -> u8 {
    v.clamp(0, u8::MAX as i16) as u8
}
fn sat_i16(v: i32) -> u16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16
}
fn sat_u16(v: i32) -> u16 {
    v.clamp(0, u16::MAX as i32) as u16
}

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    let is_256 = ctx.is_256_op0();

    match m {
        // Bitwise
        Mnemonic::Vpand => bin_u64(ctx, is_256, |a, b| a & b),
        Mnemonic::Vpandn => bin_u64(ctx, is_256, |a, b| !a & b),
        Mnemonic::Vpor => bin_u64(ctx, is_256, |a, b| a | b),
        Mnemonic::Vpxor => bin_u64(ctx, is_256, |a, b| a ^ b),

        // Add / Sub
        Mnemonic::Vpaddb => bin_u8(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vpaddw => bin_u16(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vpaddd => bin_u32(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vpaddq => bin_u64(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vpaddsb => bin_u8(ctx, is_256, |a, b| sat_i8(a as i8 as i16 + b as i8 as i16)),
        Mnemonic::Vpaddsw => bin_u16(ctx, is_256, |a, b| sat_i16(a as i16 as i32 + b as i16 as i32)),
        Mnemonic::Vpaddusb => bin_u8(ctx, is_256, |a, b| sat_u8(a as i16 + b as i16)),
        Mnemonic::Vpaddusw => bin_u16(ctx, is_256, |a, b| sat_u16(a as i32 + b as i32)),

        Mnemonic::Vpsubb => bin_u8(ctx, is_256, |a, b| a.wrapping_sub(b)),
        Mnemonic::Vpsubw => bin_u16(ctx, is_256, |a, b| a.wrapping_sub(b)),
        Mnemonic::Vpsubd => bin_u32(ctx, is_256, |a, b| a.wrapping_sub(b)),
        Mnemonic::Vpsubq => bin_u64(ctx, is_256, |a, b| a.wrapping_sub(b)),
        Mnemonic::Vpsubsb => bin_u8(ctx, is_256, |a, b| sat_i8(a as i8 as i16 - b as i8 as i16)),
        Mnemonic::Vpsubsw => bin_u16(ctx, is_256, |a, b| sat_i16(a as i16 as i32 - b as i16 as i32)),
        Mnemonic::Vpsubusb => bin_u8(ctx, is_256, |a, b| a.saturating_sub(b)),
        Mnemonic::Vpsubusw => bin_u16(ctx, is_256, |a, b| a.saturating_sub(b)),

        // Multiply
        Mnemonic::Vpmullw => bin_u16(ctx, is_256, |a, b| a.wrapping_mul(b)),
        Mnemonic::Vpmulld => bin_u32(ctx, is_256, |a, b| a.wrapping_mul(b)),
        Mnemonic::Vpmulhw => bin_u16(ctx, is_256, |a, b| (((a as i16 as i32) * (b as i16 as i32)) >> 16) as u16),
        Mnemonic::Vpmulhuw => bin_u16(ctx, is_256, |a, b| (((a as u32) * (b as u32)) >> 16) as u16),
        Mnemonic::Vpmulhrsw => bin_u16(ctx, is_256, |a, b| {
            let p = ((a as i16 as i32) * (b as i16 as i32) + 0x4000) >> 15;
            p as i16 as u16
        }),
        Mnemonic::Vpmuludq => bin_u64(ctx, is_256, |a, b| (a & 0xFFFF_FFFF) * (b & 0xFFFF_FFFF)),
        Mnemonic::Vpmuldq => bin_u64(ctx, is_256, |a, b| ((a as i32 as i64) * (b as i32 as i64)) as u64),
        Mnemonic::Vpmaddwd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let a = s1.as_i16x16();
            let b = s2.as_i16x16();
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = (a[i * 2] as i32)
                    .wrapping_mul(b[i * 2] as i32)
                    .wrapping_add((a[i * 2 + 1] as i32).wrapping_mul(b[i * 2 + 1] as i32));
            }
            let mut res = YmmReg::zero();
            res.set_i32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpmaddubsw => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let mut out = [0u16; 16];
            for i in 0..16 {
                let p0 = (s1.bytes[i * 2] as i32) * (s2.bytes[i * 2] as i8 as i32);
                let p1 = (s1.bytes[i * 2 + 1] as i32) * (s2.bytes[i * 2 + 1] as i8 as i32);
                out[i] = sat_i16(p0 + p1);
            }
            let mut res = YmmReg::zero();
            res.set_u16x16(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }

        // Compare
        Mnemonic::Vpcmpeqb => bin_u8(ctx, is_256, |a, b| if a == b { 0xFF } else { 0 }),
        Mnemonic::Vpcmpeqw => bin_u16(ctx, is_256, |a, b| if a == b { 0xFFFF } else { 0 }),
        Mnemonic::Vpcmpeqd => bin_u32(ctx, is_256, |a, b| if a == b { u32::MAX } else { 0 }),
        Mnemonic::Vpcmpeqq => bin_u64(ctx, is_256, |a, b| if a == b { u64::MAX } else { 0 }),
        Mnemonic::Vpcmpgtb => bin_u8(ctx, is_256, |a, b| if (a as i8) > (b as i8) { 0xFF } else { 0 }),
        Mnemonic::Vpcmpgtw => bin_u16(ctx, is_256, |a, b| if (a as i16) > (b as i16) { 0xFFFF } else { 0 }),
        Mnemonic::Vpcmpgtd => bin_u32(ctx, is_256, |a, b| if (a as i32) > (b as i32) { u32::MAX } else { 0 }),
        Mnemonic::Vpcmpgtq => bin_u64(ctx, is_256, |a, b| if (a as i64) > (b as i64) { u64::MAX } else { 0 }),

        // Min / Max
        Mnemonic::Vpminub => bin_u8(ctx, is_256, |a, b| a.min(b)),
        Mnemonic::Vpmaxub => bin_u8(ctx, is_256, |a, b| a.max(b)),
        Mnemonic::Vpminsb => bin_u8(ctx, is_256, |a, b| (a as i8).min(b as i8) as u8),
        Mnemonic::Vpmaxsb => bin_u8(ctx, is_256, |a, b| (a as i8).max(b as i8) as u8),
        Mnemonic::Vpminuw => bin_u16(ctx, is_256, |a, b| a.min(b)),
        Mnemonic::Vpmaxuw => bin_u16(ctx, is_256, |a, b| a.max(b)),
        Mnemonic::Vpminsw => bin_u16(ctx, is_256, |a, b| (a as i16).min(b as i16) as u16),
        Mnemonic::Vpmaxsw => bin_u16(ctx, is_256, |a, b| (a as i16).max(b as i16) as u16),
        Mnemonic::Vpminud => bin_u32(ctx, is_256, |a, b| a.min(b)),
        Mnemonic::Vpmaxud => bin_u32(ctx, is_256, |a, b| a.max(b)),
        Mnemonic::Vpminsd => bin_u32(ctx, is_256, |a, b| (a as i32).min(b as i32) as u32),
        Mnemonic::Vpmaxsd => bin_u32(ctx, is_256, |a, b| (a as i32).max(b as i32) as u32),

        // Abs / Sign / Avg / Sad
        Mnemonic::Vpabsb => unary_u8(ctx, is_256, |a| (a as i8).wrapping_abs() as u8),
        Mnemonic::Vpabsw => unary_u16(ctx, is_256, |a| (a as i16).wrapping_abs() as u16),
        Mnemonic::Vpabsd => unary_u32(ctx, is_256, |a| (a as i32).wrapping_abs() as u32),
        Mnemonic::Vpsignb => bin_u8(ctx, is_256, |a, b| {
            let m = b as i8;
            if m < 0 { (a as i8).wrapping_neg() as u8 } else if m == 0 { 0 } else { a }
        }),
        Mnemonic::Vpsignw => bin_u16(ctx, is_256, |a, b| {
            let m = b as i16;
            if m < 0 { (a as i16).wrapping_neg() as u16 } else if m == 0 { 0 } else { a }
        }),
        Mnemonic::Vpsignd => bin_u32(ctx, is_256, |a, b| {
            let m = b as i32;
            if m < 0 { (a as i32).wrapping_neg() as u32 } else if m == 0 { 0 } else { a }
        }),
        Mnemonic::Vpavgb => bin_u8(ctx, is_256, |a, b| ((a as u16 + b as u16 + 1) >> 1) as u8),
        Mnemonic::Vpavgw => bin_u16(ctx, is_256, |a, b| ((a as u32 + b as u32 + 1) >> 1) as u16),
        Mnemonic::Vpsadbw => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let mut out = [0u64; 4];
            let qwords = if is_256 { 4 } else { 2 };
            for q in 0..qwords {
                let mut sum = 0u64;
                for b in 0..8 {
                    let i = q * 8 + b;
                    sum += (s1.bytes[i] as i16 - s2.bytes[i] as i16).unsigned_abs() as u64;
                }
                out[q] = sum;
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }

        // Shifts (uniform)
        Mnemonic::Vpsllw => shift_u16(ctx, is_256, |v, c| if c >= 16 { 0 } else { v << c }),
        Mnemonic::Vpsrlw => shift_u16(ctx, is_256, |v, c| if c >= 16 { 0 } else { v >> c }),
        Mnemonic::Vpsraw => shift_u16(ctx, is_256, |v, c| {
            let sh = c.min(15);
            ((v as i16) >> sh) as u16
        }),
        Mnemonic::Vpslld => shift_u32(ctx, is_256, |v, c| if c >= 32 { 0 } else { v << c }),
        Mnemonic::Vpsrld => shift_u32(ctx, is_256, |v, c| if c >= 32 { 0 } else { v >> c }),
        Mnemonic::Vpsrad => shift_u32(ctx, is_256, |v, c| {
            let sh = c.min(31);
            ((v as i32) >> sh) as u32
        }),
        Mnemonic::Vpsllq => shift_u64(ctx, is_256, |v, c| if c >= 64 { 0 } else { v << c }),
        Mnemonic::Vpsrlq => shift_u64(ctx, is_256, |v, c| if c >= 64 { 0 } else { v >> c }),

        // Variable shifts (AVX2)
        Mnemonic::Vpsllvd => bin_u32(ctx, is_256, |v, c| if c >= 32 { 0 } else { v << c }),
        Mnemonic::Vpsrlvd => bin_u32(ctx, is_256, |v, c| if c >= 32 { 0 } else { v >> c }),
        Mnemonic::Vpsravd => bin_u32(ctx, is_256, |v, c| ((v as i32) >> c.min(31)) as u32),
        Mnemonic::Vpsllvq => bin_u64(ctx, is_256, |v, c| if c >= 64 { 0 } else { v << c }),
        Mnemonic::Vpsrlvq => bin_u64(ctx, is_256, |v, c| if c >= 64 { 0 } else { v >> c }),

        // Byte shifts within 128-bit lanes
        Mnemonic::Vpslldq => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let count = (ctx.instr.immediate8() as usize).min(16);
            let mut out = YmmReg::zero();
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 16;
                for i in count..16 {
                    out.bytes[base + i] = s.bytes[base + i - count];
                }
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpsrldq => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let count = (ctx.instr.immediate8() as usize).min(16);
            let mut out = YmmReg::zero();
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 16;
                for i in 0..(16 - count) {
                    out.bytes[base + i] = s.bytes[base + i + count];
                }
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }

        // VPTEST
        Mnemonic::Vptest => {
            let w = ctx.instr.op_kind(0) == OpKind::Register
                && crate::cpu::CpuState::vec_reg_index(ctx.instr.op_register(0))
                    .map(|(_, b)| b)
                    .unwrap_or(false);
            let (s1, _) = ctx.read_vec_op(0, w)?;
            let (s2, _) = ctx.read_vec_op(1, w)?;
            let len = if w { 32 } else { 16 };
            let mut and_zero = true;
            let mut andn_zero = true;
            for i in 0..len {
                if (s1.bytes[i] & s2.bytes[i]) != 0 {
                    and_zero = false;
                }
                if (!s1.bytes[i] & s2.bytes[i]) != 0 {
                    andn_zero = false;
                }
            }
            ctx.cpu.rflags &= !(rflags::CF | rflags::ZF | rflags::PF | rflags::AF | rflags::SF | rflags::OF);
            if and_zero {
                ctx.cpu.rflags |= rflags::ZF;
            }
            if andn_zero {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }

        // Sign / Zero extensions
        Mnemonic::Vpmovsxbw => extend_8_to_16(ctx, is_256, true),
        Mnemonic::Vpmovzxbw => extend_8_to_16(ctx, is_256, false),
        Mnemonic::Vpmovsxbd => extend_8_to_32(ctx, is_256, true),
        Mnemonic::Vpmovzxbd => extend_8_to_32(ctx, is_256, false),
        Mnemonic::Vpmovsxbq => extend_8_to_64(ctx, is_256, true),
        Mnemonic::Vpmovzxbq => extend_8_to_64(ctx, is_256, false),
        Mnemonic::Vpmovsxwd => extend_16_to_32(ctx, is_256, true),
        Mnemonic::Vpmovzxwd => extend_16_to_32(ctx, is_256, false),
        Mnemonic::Vpmovsxwq => extend_16_to_64(ctx, is_256, true),
        Mnemonic::Vpmovzxwq => extend_16_to_64(ctx, is_256, false),
        Mnemonic::Vpmovsxdq => extend_32_to_64(ctx, is_256, true),
        Mnemonic::Vpmovzxdq => extend_32_to_64(ctx, is_256, false),

        // Horizontal add/sub (128-bit lane-wise)
        Mnemonic::Vphaddw => h_u16(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vphsubw => h_u16(ctx, is_256, |a, b| a.wrapping_sub(b)),
        Mnemonic::Vphaddsw => h_u16(ctx, is_256, |a, b| sat_i16(a as i16 as i32 + b as i16 as i32)),
        Mnemonic::Vphsubsw => h_u16(ctx, is_256, |a, b| sat_i16(a as i16 as i32 - b as i16 as i32)),
        Mnemonic::Vphaddd => h_u32(ctx, is_256, |a, b| a.wrapping_add(b)),
        Mnemonic::Vphsubd => h_u32(ctx, is_256, |a, b| a.wrapping_sub(b)),

        _ => Ok(false),
    }
}

fn bin_u8<M: MemoryBus, F: Fn(u8, u8) -> u8>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let mut out = YmmReg::zero();
    let n = if is_256 { 32 } else { 16 };
    for i in 0..n {
        out.bytes[i] = f(s1.bytes[i], s2.bytes[i]);
    }
    ctx.write_vec_dst(0, out, is_256)?;
    Ok(true)
}

fn unary_u8<M: MemoryBus, F: Fn(u8) -> u8>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let mut out = YmmReg::zero();
    let n = if is_256 { 32 } else { 16 };
    for i in 0..n {
        out.bytes[i] = f(s1.bytes[i]);
    }
    ctx.write_vec_dst(0, out, is_256)?;
    Ok(true)
}

fn bin_u16<M: MemoryBus, F: Fn(u16, u16) -> u16>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u16x16();
    let b = s2.as_u16x16();
    let mut out = [0u16; 16];
    for i in 0..16 {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unary_u16<M: MemoryBus, F: Fn(u16) -> u16>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let a = s1.as_u16x16();
    let mut out = [0u16; 16];
    for i in 0..16 {
        out[i] = f(a[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn bin_u32<M: MemoryBus, F: Fn(u32, u32) -> u32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u32x8();
    let b = s2.as_u32x8();
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unary_u32<M: MemoryBus, F: Fn(u32) -> u32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let a = s1.as_u32x8();
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = f(a[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn bin_u64<M: MemoryBus, F: Fn(u64, u64) -> u64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u64x4();
    let b = s2.as_u64x4();
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = f(a[i], b[i]);
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn read_shift_count<M: MemoryBus>(ctx: &EmuContext<'_, M>) -> Result<u64, EmuError> {
    match ctx.instr.op_kind(2) {
        OpKind::Immediate8 => Ok(ctx.instr.immediate8() as u64),
        OpKind::Register | OpKind::Memory => {
            let (s, _) = ctx.read_vec_op(2, false)?;
            Ok(u64::from_le_bytes(s.bytes[0..8].try_into().unwrap()))
        }
        _ => Err(EmuError::InvalidOperand { rip: ctx.cpu.rip, detail: "shift count" }),
    }
}

fn shift_u16<M: MemoryBus, F: Fn(u16, u64) -> u16>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let c = read_shift_count(ctx)?;
    let a = s1.as_u16x16();
    let mut out = [0u16; 16];
    for i in 0..16 {
        out[i] = f(a[i], c);
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn shift_u32<M: MemoryBus, F: Fn(u32, u64) -> u32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let c = read_shift_count(ctx)?;
    let a = s1.as_u32x8();
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = f(a[i], c);
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn shift_u64<M: MemoryBus, F: Fn(u64, u64) -> u64>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let c = read_shift_count(ctx)?;
    let a = s1.as_u64x4();
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = f(a[i], c);
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_8_to_16<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let n = if is_256 { 16 } else { 8 };
    let mut out = [0u16; 16];
    for i in 0..n {
        out[i] = if signed { s.bytes[i] as i8 as i16 as u16 } else { s.bytes[i] as u16 };
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_8_to_32<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let n = if is_256 { 8 } else { 4 };
    let mut out = [0u32; 8];
    for i in 0..n {
        out[i] = if signed { s.bytes[i] as i8 as i32 as u32 } else { s.bytes[i] as u32 };
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_8_to_64<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let n = if is_256 { 4 } else { 2 };
    let mut out = [0u64; 4];
    for i in 0..n {
        out[i] = if signed { s.bytes[i] as i8 as i64 as u64 } else { s.bytes[i] as u64 };
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_16_to_32<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let a = s.as_u16x16();
    let n = if is_256 { 8 } else { 4 };
    let mut out = [0u32; 8];
    for i in 0..n {
        out[i] = if signed { a[i] as i16 as i32 as u32 } else { a[i] as u32 };
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_16_to_64<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let a = s.as_u16x16();
    let n = if is_256 { 4 } else { 2 };
    let mut out = [0u64; 4];
    for i in 0..n {
        out[i] = if signed { a[i] as i16 as i64 as u64 } else { a[i] as u64 };
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn extend_32_to_64<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s, _) = ctx.read_vec_op(1, false)?;
    let a = s.as_u32x8();
    let n = if is_256 { 4 } else { 2 };
    let mut out = [0u64; 4];
    for i in 0..n {
        out[i] = if signed { a[i] as i32 as i64 as u64 } else { a[i] as u64 };
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn h_u16<M: MemoryBus, F: Fn(u16, u16) -> u16>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u16x16();
    let b = s2.as_u16x16();
    let mut out = [0u16; 16];
    for i in 0..4 {
        out[i] = f(a[i * 2], a[i * 2 + 1]);
        out[i + 4] = f(b[i * 2], b[i * 2 + 1]);
    }
    if is_256 {
        for i in 0..4 {
            out[8 + i] = f(a[8 + i * 2], a[8 + i * 2 + 1]);
            out[8 + i + 4] = f(b[8 + i * 2], b[8 + i * 2 + 1]);
        }
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn h_u32<M: MemoryBus, F: Fn(u32, u32) -> u32>(ctx: &mut EmuContext<'_, M>, is_256: bool, f: F) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u32x8();
    let b = s2.as_u32x8();
    let mut out = [0u32; 8];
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
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}
