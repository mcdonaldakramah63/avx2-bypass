use iced_x86::{Mnemonic, OpKind};

use super::EmuContext;
use crate::cpu::{CpuState, EmuError, MemoryBus, YmmReg};

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    let is_256 = ctx.is_256_op0();

    match m {
        Mnemonic::Vpshufb => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let mut out = YmmReg::zero();
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 16;
                for i in 0..16 {
                    let ctrl = s2.bytes[base + i];
                    if (ctrl & 0x80) != 0 {
                        out.bytes[base + i] = 0;
                    } else {
                        out.bytes[base + i] = s1.bytes[base + (ctrl & 0x0F) as usize];
                    }
                }
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpshufd => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s.as_u32x8();
            let mut out = [0u32; 8];
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 4;
                for i in 0..4 {
                    let idx = ((imm >> (i * 2)) & 3) as usize;
                    out[base + i] = a[base + idx];
                }
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpshufhw => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s.as_u16x16();
            let mut out = a;
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 8;
                for i in 0..4 {
                    let idx = ((imm >> (i * 2)) & 3) as usize;
                    out[base + 4 + i] = a[base + 4 + idx];
                }
            }
            let mut res = YmmReg::zero();
            res.set_u16x16(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpshuflw => {
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s.as_u16x16();
            let mut out = a;
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 8;
                for i in 0..4 {
                    let idx = ((imm >> (i * 2)) & 3) as usize;
                    out[base + i] = a[base + idx];
                }
            }
            let mut res = YmmReg::zero();
            res.set_u16x16(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vshufps => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u32x8();
            let b = s2.as_u32x8();
            let mut out = [0u32; 8];
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 4;
                out[base] = a[base + ((imm) & 3) as usize];
                out[base + 1] = a[base + ((imm >> 2) & 3) as usize];
                out[base + 2] = b[base + ((imm >> 4) & 3) as usize];
                out[base + 3] = b[base + ((imm >> 6) & 3) as usize];
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vshufpd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u64x4();
            let b = s2.as_u64x4();
            let mut out = [0u64; 4];
            out[0] = a[(imm & 1) as usize];
            out[1] = b[((imm >> 1) & 1) as usize];
            if is_256 {
                out[2] = a[2 + ((imm >> 2) & 1) as usize];
                out[3] = b[2 + ((imm >> 3) & 1) as usize];
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpermd | Mnemonic::Vpermps => {
            let (idx_reg, _) = ctx.read_vec_op(1, true)?;
            let (src, _) = ctx.read_vec_op(2, true)?;
            let idx = idx_reg.as_u32x8();
            let s = src.as_u32x8();
            let mut out = [0u32; 8];
            for i in 0..8 {
                out[i] = s[(idx[i] & 7) as usize];
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, true)?;
            Ok(true)
        }
        Mnemonic::Vpermq | Mnemonic::Vpermpd => {
            let (src, _) = ctx.read_vec_op(1, true)?;
            let imm = ctx.instr.immediate8();
            let s = src.as_u64x4();
            let mut out = [0u64; 4];
            for i in 0..4 {
                out[i] = s[((imm >> (i * 2)) & 3) as usize];
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, true)?;
            Ok(true)
        }
        Mnemonic::Vperm2i128 | Mnemonic::Vperm2f128 => {
            let (s1, _) = ctx.read_vec_op(1, true)?;
            let (s2, _) = ctx.read_vec_op(2, true)?;
            let imm = ctx.instr.immediate8();
            let select = |ctrl: u8| -> [u8; 16] {
                if (ctrl & 0x08) != 0 {
                    [0u8; 16]
                } else {
                    match ctrl & 3 {
                        0 => s1.xmm(),
                        1 => s1.ymm_hi(),
                        2 => s2.xmm(),
                        3 => s2.ymm_hi(),
                        _ => unreachable!(),
                    }
                }
            };
            let mut out = YmmReg::zero();
            out.bytes[0..16].copy_from_slice(&select(imm & 0x0F));
            out.bytes[16..32].copy_from_slice(&select((imm >> 4) & 0x0F));
            ctx.write_vec_dst(0, out, true)?;
            Ok(true)
        }
        Mnemonic::Vpermilps => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let a = s1.as_u32x8();
            let mut out = [0u32; 8];
            let lanes = if is_256 { 2 } else { 1 };
            if ctx.instr.op_count() == 3 && ctx.instr.op_kind(2) != OpKind::Immediate8 {
                let (s2, _) = ctx.read_vec_op(2, is_256)?;
                let ctrl = s2.as_u32x8();
                for lane in 0..lanes {
                    let base = lane * 4;
                    for i in 0..4 {
                        out[base + i] = a[base + (ctrl[base + i] & 3) as usize];
                    }
                }
            } else {
                let imm = ctx.instr.immediate8();
                for lane in 0..lanes {
                    let base = lane * 4;
                    for i in 0..4 {
                        out[base + i] = a[base + ((imm >> (i * 2)) & 3) as usize];
                    }
                }
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpermilpd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let a = s1.as_u64x4();
            let mut out = [0u64; 4];
            let lanes = if is_256 { 2 } else { 1 };
            if ctx.instr.op_count() == 3 && ctx.instr.op_kind(2) != OpKind::Immediate8 {
                let (s2, _) = ctx.read_vec_op(2, is_256)?;
                let ctrl = s2.as_u64x4();
                for lane in 0..lanes {
                    let base = lane * 2;
                    for i in 0..2 {
                        out[base + i] = a[base + ((ctrl[base + i] >> 1) & 1) as usize];
                    }
                }
            } else {
                let imm = ctx.instr.immediate8();
                for lane in 0..lanes {
                    let base = lane * 2;
                    for i in 0..2 {
                        out[base + i] = a[base + ((imm >> (base + i)) & 1) as usize];
                    }
                }
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vextracti128 | Mnemonic::Vextractf128 => {
            let (s, _) = ctx.read_vec_op(1, true)?;
            let imm = ctx.instr.immediate8() & 1;
            let lane = if imm == 0 { s.xmm() } else { s.ymm_hi() };
            ctx.write_vec_dst(0, YmmReg::from_xmm(lane), false)?;
            Ok(true)
        }
        Mnemonic::Vinserti128 | Mnemonic::Vinsertf128 => {
            let (s1, _) = ctx.read_vec_op(1, true)?;
            let (s2, _) = ctx.read_vec_op(2, false)?;
            let imm = ctx.instr.immediate8() & 1;
            let mut out = s1;
            if imm == 0 {
                out.bytes[0..16].copy_from_slice(&s2.xmm());
            } else {
                out.bytes[16..32].copy_from_slice(&s2.xmm());
            }
            ctx.write_vec_dst(0, out, true)?;
            Ok(true)
        }
        Mnemonic::Vpblendd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u32x8();
            let b = s2.as_u32x8();
            let mut out = [0u32; 8];
            let n = if is_256 { 8 } else { 4 };
            for i in 0..n {
                out[i] = if ((imm >> i) & 1) != 0 { b[i] } else { a[i] };
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpblendw => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u16x16();
            let b = s2.as_u16x16();
            let mut out = [0u16; 16];
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 8;
                for i in 0..8 {
                    out[base + i] = if ((imm >> i) & 1) != 0 { b[base + i] } else { a[base + i] };
                }
            }
            let mut res = YmmReg::zero();
            res.set_u16x16(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpblendvb => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let (mask, _) = ctx.read_vec_op(3, is_256)?;
            let mut out = YmmReg::zero();
            let n = if is_256 { 32 } else { 16 };
            for i in 0..n {
                out.bytes[i] = if (mask.bytes[i] & 0x80) != 0 { s2.bytes[i] } else { s1.bytes[i] };
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vblendps => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u32x8();
            let b = s2.as_u32x8();
            let mut out = [0u32; 8];
            let n = if is_256 { 8 } else { 4 };
            for i in 0..n {
                out[i] = if ((imm >> i) & 1) != 0 { b[i] } else { a[i] };
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vblendpd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8();
            let a = s1.as_u64x4();
            let b = s2.as_u64x4();
            let mut out = [0u64; 4];
            let n = if is_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = if ((imm >> i) & 1) != 0 { b[i] } else { a[i] };
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vblendvps => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let (mask, _) = ctx.read_vec_op(3, is_256)?;
            let a = s1.as_u32x8();
            let b = s2.as_u32x8();
            let m32 = mask.as_u32x8();
            let mut out = [0u32; 8];
            let n = if is_256 { 8 } else { 4 };
            for i in 0..n {
                out[i] = if (m32[i] >> 31) != 0 { b[i] } else { a[i] };
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vblendvpd => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let (mask, _) = ctx.read_vec_op(3, is_256)?;
            let a = s1.as_u64x4();
            let b = s2.as_u64x4();
            let m64 = mask.as_u64x4();
            let mut out = [0u64; 4];
            let n = if is_256 { 4 } else { 2 };
            for i in 0..n {
                out[i] = if (m64[i] >> 63) != 0 { b[i] } else { a[i] };
            }
            let mut res = YmmReg::zero();
            res.set_u64x4(out);
            ctx.write_vec_dst(0, res, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpalignr => {
            let (s1, _) = ctx.read_vec_op(1, is_256)?;
            let (s2, _) = ctx.read_vec_op(2, is_256)?;
            let imm = ctx.instr.immediate8() as usize;
            let mut out = YmmReg::zero();
            let lanes = if is_256 { 2 } else { 1 };
            for lane in 0..lanes {
                let base = lane * 16;
                let mut tmp = [0u8; 32];
                tmp[0..16].copy_from_slice(&s2.bytes[base..base + 16]);
                tmp[16..32].copy_from_slice(&s1.bytes[base..base + 16]);
                for i in 0..16 {
                    out.bytes[base + i] = if imm + i < 32 { tmp[imm + i] } else { 0 };
                }
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }

        // Unpack
        Mnemonic::Vpunpcklbw => unpack_bytes(ctx, is_256, false),
        Mnemonic::Vpunpckhbw => unpack_bytes(ctx, is_256, true),
        Mnemonic::Vpunpcklwd => unpack_words(ctx, is_256, false),
        Mnemonic::Vpunpckhwd => unpack_words(ctx, is_256, true),
        Mnemonic::Vpunpckldq | Mnemonic::Vunpcklps => unpack_dwords(ctx, is_256, false),
        Mnemonic::Vpunpckhdq | Mnemonic::Vunpckhps => unpack_dwords(ctx, is_256, true),
        Mnemonic::Vpunpcklqdq | Mnemonic::Vunpcklpd => unpack_qwords(ctx, is_256, false),
        Mnemonic::Vpunpckhqdq | Mnemonic::Vunpckhpd => unpack_qwords(ctx, is_256, true),

        // Pack
        Mnemonic::Vpacksswb => pack_16_to_8(ctx, is_256, true),
        Mnemonic::Vpackuswb => pack_16_to_8(ctx, is_256, false),
        Mnemonic::Vpackssdw => pack_32_to_16(ctx, is_256, true),
        Mnemonic::Vpackusdw => pack_32_to_16(ctx, is_256, false),

        // Movmsk
        Mnemonic::Vpmovmskb => {
            let src_256 = CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false);
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let n = if src_256 { 32 } else { 16 };
            let mut mask = 0u64;
            for i in 0..n {
                if (s.bytes[i] & 0x80) != 0 {
                    mask |= 1u64 << i;
                }
            }
            ctx.cpu.write_gpr(ctx.instr.op_register(0), mask)?;
            Ok(true)
        }
        Mnemonic::Vmovmskps => {
            let src_256 = CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false);
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let a = s.as_u32x8();
            let n = if src_256 { 8 } else { 4 };
            let mut mask = 0u64;
            for i in 0..n {
                if (a[i] >> 31) != 0 {
                    mask |= 1u64 << i;
                }
            }
            ctx.cpu.write_gpr(ctx.instr.op_register(0), mask)?;
            Ok(true)
        }
        Mnemonic::Vmovmskpd => {
            let src_256 = CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false);
            let (s, _) = ctx.read_vec_op(1, src_256)?;
            let a = s.as_u64x4();
            let n = if src_256 { 4 } else { 2 };
            let mut mask = 0u64;
            for i in 0..n {
                if (a[i] >> 63) != 0 {
                    mask |= 1u64 << i;
                }
            }
            ctx.cpu.write_gpr(ctx.instr.op_register(0), mask)?;
            Ok(true)
        }

        // Scalar extract/insert
        Mnemonic::Vpextrb => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let idx = (ctx.instr.immediate8() & 0x0F) as usize;
            let val = s.bytes[idx] as u64;
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u8(addr, val as u8)?;
            } else {
                ctx.cpu.write_gpr(ctx.instr.op_register(0), val)?;
            }
            Ok(true)
        }
        Mnemonic::Vpextrw => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let idx = (ctx.instr.immediate8() & 0x07) as usize;
            let val = s.as_u16x16()[idx] as u64;
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u16(addr, val as u16)?;
            } else {
                ctx.cpu.write_gpr(ctx.instr.op_register(0), val)?;
            }
            Ok(true)
        }
        Mnemonic::Vpextrd | Mnemonic::Vextractps => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let idx = (ctx.instr.immediate8() & 0x03) as usize;
            let val = s.as_u32x8()[idx] as u64;
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u32(addr, val as u32)?;
            } else {
                ctx.cpu.write_gpr(ctx.instr.op_register(0), val)?;
            }
            Ok(true)
        }
        Mnemonic::Vpextrq => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let idx = (ctx.instr.immediate8() & 0x01) as usize;
            let val = s.as_u64x4()[idx];
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u64(addr, val)?;
            } else {
                ctx.cpu.write_gpr(ctx.instr.op_register(0), val)?;
            }
            Ok(true)
        }
        Mnemonic::Vpinsrb => {
            let (mut s, _) = ctx.read_vec_op(1, false)?;
            let v = ctx.read_rm_u8(2)?;
            let idx = (ctx.instr.immediate8() & 0x0F) as usize;
            s.bytes[idx] = v;
            ctx.write_vec_dst(0, s, false)?;
            Ok(true)
        }
        Mnemonic::Vpinsrw => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let v = ctx.read_rm_u16(2)?;
            let idx = (ctx.instr.immediate8() & 0x07) as usize;
            let mut arr = s.as_u16x16();
            arr[idx] = v;
            let mut res = YmmReg::zero();
            res.set_u16x16(arr);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }
        Mnemonic::Vpinsrd => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let v = ctx.read_rm_u32(2)?;
            let idx = (ctx.instr.immediate8() & 0x03) as usize;
            let mut arr = s.as_u32x8();
            arr[idx] = v;
            let mut res = YmmReg::zero();
            res.set_u32x8(arr);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }
        Mnemonic::Vpinsrq => {
            let (s, _) = ctx.read_vec_op(1, false)?;
            let v = ctx.read_rm_u64(2)?;
            let idx = (ctx.instr.immediate8() & 0x01) as usize;
            let mut arr = s.as_u64x4();
            arr[idx] = v;
            let mut res = YmmReg::zero();
            res.set_u64x4(arr);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }
        Mnemonic::Vinsertps => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let imm = ctx.instr.immediate8();
            let src_val = if ctx.instr.op_kind(2) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.read_u32(addr)?
            } else {
                let (s2, _) = ctx.read_vec_op(2, false)?;
                let count_s = ((imm >> 6) & 3) as usize;
                s2.as_u32x8()[count_s]
            };
            let count_d = ((imm >> 4) & 3) as usize;
            let mut arr = s1.as_u32x8();
            arr[count_d] = src_val;
            for i in 0..4 {
                if ((imm >> i) & 1) != 0 {
                    arr[i] = 0;
                }
            }
            let mut res = YmmReg::zero();
            res.set_u32x8(arr);
            ctx.write_vec_dst(0, res, false)?;
            Ok(true)
        }

        _ => Ok(false),
    }
}

fn unpack_bytes<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, high: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let mut out = YmmReg::zero();
    let lanes = if is_256 { 2 } else { 1 };
    let off = if high { 8 } else { 0 };
    for lane in 0..lanes {
        let base = lane * 16;
        for i in 0..8 {
            out.bytes[base + i * 2] = s1.bytes[base + off + i];
            out.bytes[base + i * 2 + 1] = s2.bytes[base + off + i];
        }
    }
    ctx.write_vec_dst(0, out, is_256)?;
    Ok(true)
}

fn unpack_words<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, high: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u16x16();
    let b = s2.as_u16x16();
    let mut out = [0u16; 16];
    let lanes = if is_256 { 2 } else { 1 };
    let off = if high { 4 } else { 0 };
    for lane in 0..lanes {
        let base = lane * 8;
        for i in 0..4 {
            out[base + i * 2] = a[base + off + i];
            out[base + i * 2 + 1] = b[base + off + i];
        }
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unpack_dwords<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, high: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u32x8();
    let b = s2.as_u32x8();
    let mut out = [0u32; 8];
    let lanes = if is_256 { 2 } else { 1 };
    let off = if high { 2 } else { 0 };
    for lane in 0..lanes {
        let base = lane * 4;
        for i in 0..2 {
            out[base + i * 2] = a[base + off + i];
            out[base + i * 2 + 1] = b[base + off + i];
        }
    }
    let mut res = YmmReg::zero();
    res.set_u32x8(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn unpack_qwords<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, high: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_u64x4();
    let b = s2.as_u64x4();
    let mut out = [0u64; 4];
    let off = if high { 1 } else { 0 };
    out[0] = a[off];
    out[1] = b[off];
    if is_256 {
        out[2] = a[2 + off];
        out[3] = b[2 + off];
    }
    let mut res = YmmReg::zero();
    res.set_u64x4(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}

fn pack_16_to_8<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_i16x16();
    let b = s2.as_i16x16();
    let mut out = YmmReg::zero();
    let lanes = if is_256 { 2 } else { 1 };
    let clamp = |v: i16| -> u8 {
        if signed {
            v.clamp(i8::MIN as i16, i8::MAX as i16) as i8 as u8
        } else {
            v.clamp(0, u8::MAX as i16) as u8
        }
    };
    for lane in 0..lanes {
        let boff = lane * 16;
        let woff = lane * 8;
        for i in 0..8 {
            out.bytes[boff + i] = clamp(a[woff + i]);
            out.bytes[boff + 8 + i] = clamp(b[woff + i]);
        }
    }
    ctx.write_vec_dst(0, out, is_256)?;
    Ok(true)
}

fn pack_32_to_16<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, is_256: bool, signed: bool) -> Result<bool, EmuError> {
    let (s1, _) = ctx.read_vec_op(1, is_256)?;
    let (s2, _) = ctx.read_vec_op(2, is_256)?;
    let a = s1.as_i32x8();
    let b = s2.as_i32x8();
    let mut out = [0u16; 16];
    let lanes = if is_256 { 2 } else { 1 };
    let clamp = |v: i32| -> u16 {
        if signed {
            v.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16
        } else {
            v.clamp(0, u16::MAX as i32) as u16
        }
    };
    for lane in 0..lanes {
        let woff = lane * 8;
        let doff = lane * 4;
        for i in 0..4 {
            out[woff + i] = clamp(a[doff + i]);
            out[woff + 4 + i] = clamp(b[doff + i]);
        }
    }
    let mut res = YmmReg::zero();
    res.set_u16x16(out);
    ctx.write_vec_dst(0, res, is_256)?;
    Ok(true)
}
