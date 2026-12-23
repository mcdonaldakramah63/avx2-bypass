use iced_x86::{Mnemonic, OpKind, Register};

use super::EmuContext;
use crate::cpu::{CpuState, EmuError, MemoryBus, YmmReg};

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    match m {
        Mnemonic::Vzeroupper => {
            for r in &mut ctx.cpu.ymm {
                r.set_ymm_hi([0u8; 16]);
            }
            Ok(true)
        }
        Mnemonic::Vzeroall => {
            for r in &mut ctx.cpu.ymm {
                *r = YmmReg::zero();
            }
            Ok(true)
        }
        Mnemonic::Vmovdqu
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovups
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovapd
        | Mnemonic::Vlddqu => {
            let is_256 = ctx.is_256_op0() || (ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false));
            let (src, _) = ctx.read_vec_op(1, is_256)?;
            ctx.write_vec_dst(0, src, is_256)?;
            Ok(true)
        }
        Mnemonic::Vmovd => {
            if ctx.instr.op_kind(0) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(0)).is_some()
            {
                let v = ctx.read_rm_u32(1)?;
                let mut res = YmmReg::zero();
                res.bytes[0..4].copy_from_slice(&v.to_le_bytes());
                ctx.write_vec_dst(0, res, false)?;
            } else {
                let (src, _) = ctx.read_vec_op(1, false)?;
                let v = u32::from_le_bytes(src.bytes[0..4].try_into().unwrap());
                match ctx.instr.op_kind(0) {
                    OpKind::Register => ctx.cpu.write_gpr(ctx.instr.op_register(0), v as u64)?,
                    OpKind::Memory => {
                        let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                        ctx.mem.write_u32(addr, v)?;
                    }
                    _ => return Err(EmuError::InvalidOperand { rip: ctx.cpu.rip, detail: "vmovd dst" }),
                }
            }
            Ok(true)
        }
        Mnemonic::Vmovq => {
            if ctx.instr.op_kind(0) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(0)).is_some()
            {
                let v = if ctx.instr.op_kind(1) == OpKind::Register
                    && CpuState::vec_reg_index(ctx.instr.op_register(1)).is_some()
                {
                    let (src, _) = ctx.read_vec_op(1, false)?;
                    u64::from_le_bytes(src.bytes[0..8].try_into().unwrap())
                } else {
                    ctx.read_rm_u64(1)?
                };
                let mut res = YmmReg::zero();
                res.bytes[0..8].copy_from_slice(&v.to_le_bytes());
                ctx.write_vec_dst(0, res, false)?;
            } else {
                let (src, _) = ctx.read_vec_op(1, false)?;
                let v = u64::from_le_bytes(src.bytes[0..8].try_into().unwrap());
                match ctx.instr.op_kind(0) {
                    OpKind::Register => ctx.cpu.write_gpr(ctx.instr.op_register(0), v)?,
                    OpKind::Memory => {
                        let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                        ctx.mem.write_u64(addr, v)?;
                    }
                    _ => return Err(EmuError::InvalidOperand { rip: ctx.cpu.rip, detail: "vmovq dst" }),
                }
            }
            Ok(true)
        }
        Mnemonic::Vmovss => {
            if ctx.instr.op_count() == 3 {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let (s2, _) = ctx.read_vec_op(2, false)?;
                let mut out = s1;
                out.bytes[0..4].copy_from_slice(&s2.bytes[0..4]);
                ctx.write_vec_dst(0, out, false)?;
            } else if ctx.instr.op_kind(0) == OpKind::Memory {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let v = u32::from_le_bytes(s1.bytes[0..4].try_into().unwrap());
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u32(addr, v)?;
            } else {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let v = ctx.mem.read_u32(addr)?;
                let mut out = YmmReg::zero();
                out.bytes[0..4].copy_from_slice(&v.to_le_bytes());
                ctx.write_vec_dst(0, out, false)?;
            }
            Ok(true)
        }
        Mnemonic::Vmovsd => {
            if ctx.instr.op_count() == 3 {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let (s2, _) = ctx.read_vec_op(2, false)?;
                let mut out = s1;
                out.bytes[0..8].copy_from_slice(&s2.bytes[0..8]);
                ctx.write_vec_dst(0, out, false)?;
            } else if ctx.instr.op_kind(0) == OpKind::Memory {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let v = u64::from_le_bytes(s1.bytes[0..8].try_into().unwrap());
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_u64(addr, v)?;
            } else {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let v = ctx.mem.read_u64(addr)?;
                let mut out = YmmReg::zero();
                out.bytes[0..8].copy_from_slice(&v.to_le_bytes());
                ctx.write_vec_dst(0, out, false)?;
            }
            Ok(true)
        }
        Mnemonic::Vmovhlps => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let (s2, _) = ctx.read_vec_op(2, false)?;
            let mut out = s1;
            out.bytes[0..8].copy_from_slice(&s2.bytes[8..16]);
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vmovlhps => {
            let (s1, _) = ctx.read_vec_op(1, false)?;
            let (s2, _) = ctx.read_vec_op(2, false)?;
            let mut out = s1;
            out.bytes[8..16].copy_from_slice(&s2.bytes[0..8]);
            ctx.write_vec_dst(0, out, false)?;
            Ok(true)
        }
        Mnemonic::Vmovlps | Mnemonic::Vmovlpd => {
            if ctx.instr.op_count() == 3 {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let lo = ctx.mem.read_u64(addr)?;
                let mut out = s1;
                out.bytes[0..8].copy_from_slice(&lo.to_le_bytes());
                ctx.write_vec_dst(0, out, false)?;
            } else {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_bytes(addr, &s1.bytes[0..8])?;
            }
            Ok(true)
        }
        Mnemonic::Vmovhps | Mnemonic::Vmovhpd => {
            if ctx.instr.op_count() == 3 {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let hi = ctx.mem.read_u64(addr)?;
                let mut out = s1;
                out.bytes[8..16].copy_from_slice(&hi.to_le_bytes());
                ctx.write_vec_dst(0, out, false)?;
            } else {
                let (s1, _) = ctx.read_vec_op(1, false)?;
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.write_bytes(addr, &s1.bytes[8..16])?;
            }
            Ok(true)
        }
        Mnemonic::Vmovddup => {
            let is_256 = ctx.is_256_op0();
            let (s, _) = if ctx.instr.op_kind(1) == OpKind::Memory && !is_256 {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let v = ctx.mem.read_u64(addr)?;
                let mut r = YmmReg::zero();
                r.bytes[0..8].copy_from_slice(&v.to_le_bytes());
                (r, false)
            } else {
                ctx.read_vec_op(1, is_256)?
            };
            let mut out = YmmReg::zero();
            out.bytes[0..8].copy_from_slice(&s.bytes[0..8]);
            out.bytes[8..16].copy_from_slice(&s.bytes[0..8]);
            if is_256 {
                out.bytes[16..24].copy_from_slice(&s.bytes[16..24]);
                out.bytes[24..32].copy_from_slice(&s.bytes[16..24]);
            }
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vmovsldup => {
            let is_256 = ctx.is_256_op0();
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let a = s.as_u32x8();
            let mut out = YmmReg::zero();
            out.set_u32x8([a[0], a[0], a[2], a[2], a[4], a[4], a[6], a[6]]);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vmovshdup => {
            let is_256 = ctx.is_256_op0();
            let (s, _) = ctx.read_vec_op(1, is_256)?;
            let a = s.as_u32x8();
            let mut out = YmmReg::zero();
            out.set_u32x8([a[1], a[1], a[3], a[3], a[5], a[5], a[7], a[7]]);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpbroadcastb => {
            let is_256 = ctx.is_256_op0();
            let b = if ctx.instr.op_kind(1) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.read_u8(addr)?
            } else {
                let (s, _) = ctx.read_vec_op(1, false)?;
                s.bytes[0]
            };
            let mut out = YmmReg::zero();
            let len = if is_256 { 32 } else { 16 };
            out.bytes[..len].fill(b);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpbroadcastw => {
            let is_256 = ctx.is_256_op0();
            let w = if ctx.instr.op_kind(1) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.read_u16(addr)?
            } else {
                let (s, _) = ctx.read_vec_op(1, false)?;
                u16::from_le_bytes(s.bytes[0..2].try_into().unwrap())
            };
            let mut out = YmmReg::zero();
            out.set_u16x16([w; 16]);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpbroadcastd | Mnemonic::Vbroadcastss => {
            let is_256 = ctx.is_256_op0();
            let d = if ctx.instr.op_kind(1) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.read_u32(addr)?
            } else {
                let (s, _) = ctx.read_vec_op(1, false)?;
                u32::from_le_bytes(s.bytes[0..4].try_into().unwrap())
            };
            let mut out = YmmReg::zero();
            out.set_u32x8([d; 8]);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vpbroadcastq | Mnemonic::Vbroadcastsd => {
            let is_256 = ctx.is_256_op0();
            let q = if ctx.instr.op_kind(1) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                ctx.mem.read_u64(addr)?
            } else {
                let (s, _) = ctx.read_vec_op(1, false)?;
                u64::from_le_bytes(s.bytes[0..8].try_into().unwrap())
            };
            let mut out = YmmReg::zero();
            out.set_u64x4([q; 4]);
            ctx.write_vec_dst(0, out, is_256)?;
            Ok(true)
        }
        Mnemonic::Vbroadcasti128 | Mnemonic::Vbroadcastf128 => {
            let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
            let lane = ctx.mem.read_u128(addr)?;
            let mut out = YmmReg::zero();
            out.bytes[0..16].copy_from_slice(&lane);
            out.bytes[16..32].copy_from_slice(&lane);
            ctx.write_vec_dst(0, out, true)?;
            Ok(true)
        }
        Mnemonic::Vpmaskmovd | Mnemonic::Vmaskmovps => {
            let is_256 = ctx.is_256_op0() || (ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false));
            let lanes = if is_256 { 8 } else { 4 };
            let (mask, _) = ctx.read_vec_op(1, is_256)?;
            let m32 = mask.as_u32x8();
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let (src, _) = ctx.read_vec_op(2, is_256)?;
                let s32 = src.as_u32x8();
                for i in 0..lanes {
                    if (m32[i] >> 31) != 0 {
                        ctx.mem.write_u32(addr + (i * 4) as u64, s32[i])?;
                    }
                }
            } else {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let mut out = [0u32; 8];
                for i in 0..lanes {
                    if (m32[i] >> 31) != 0 {
                        out[i] = ctx.mem.read_u32(addr + (i * 4) as u64)?;
                    }
                }
                let mut res = YmmReg::zero();
                res.set_u32x8(out);
                ctx.write_vec_dst(0, res, is_256)?;
            }
            Ok(true)
        }
        Mnemonic::Vpmaskmovq | Mnemonic::Vmaskmovpd => {
            let is_256 = ctx.is_256_op0() || (ctx.instr.op_kind(1) == OpKind::Register
                && CpuState::vec_reg_index(ctx.instr.op_register(1)).map(|(_, w)| w).unwrap_or(false));
            let lanes = if is_256 { 4 } else { 2 };
            let (mask, _) = ctx.read_vec_op(1, is_256)?;
            let m64 = mask.as_u64x4();
            if ctx.instr.op_kind(0) == OpKind::Memory {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let (src, _) = ctx.read_vec_op(2, is_256)?;
                let s64 = src.as_u64x4();
                for i in 0..lanes {
                    if (m64[i] >> 63) != 0 {
                        ctx.mem.write_u64(addr + (i * 8) as u64, s64[i])?;
                    }
                }
            } else {
                let addr = ctx.cpu.compute_mem_addr(ctx.instr)?;
                let mut out = [0u64; 4];
                for i in 0..lanes {
                    if (m64[i] >> 63) != 0 {
                        out[i] = ctx.mem.read_u64(addr + (i * 8) as u64)?;
                    }
                }
                let mut res = YmmReg::zero();
                res.set_u64x4(out);
                ctx.write_vec_dst(0, res, is_256)?;
            }
            Ok(true)
        }
        Mnemonic::Vmaskmovdqu => {
            let (src, _) = ctx.read_vec_op(0, false)?;
            let (mask, _) = ctx.read_vec_op(1, false)?;
            let rdi = ctx.cpu.read_gpr(Register::RDI)?;
            for i in 0..16 {
                if (mask.bytes[i] & 0x80) != 0 {
                    ctx.mem.write_u8(rdi + i as u64, src.bytes[i])?;
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}
