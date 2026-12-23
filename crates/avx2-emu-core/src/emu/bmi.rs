use iced_x86::{Mnemonic, Register};

use super::EmuContext;
use crate::cpu::{rflags, EmuError, MemoryBus};

fn is_64bit_reg(reg: Register) -> bool {
    matches!(
        reg,
        Register::RAX
            | Register::RCX
            | Register::RDX
            | Register::RBX
            | Register::RSP
            | Register::RBP
            | Register::RSI
            | Register::RDI
            | Register::R8
            | Register::R9
            | Register::R10
            | Register::R11
            | Register::R12
            | Register::R13
            | Register::R14
            | Register::R15
    )
}

fn set_sz_flags(cpu: &mut crate::cpu::CpuState, val: u64, is_64: bool) {
    cpu.rflags &= !(rflags::CF | rflags::ZF | rflags::SF | rflags::OF);
    let masked = if is_64 { val } else { val & 0xFFFF_FFFF };
    if masked == 0 {
        cpu.rflags |= rflags::ZF;
    }
    let sign = if is_64 { (masked >> 63) != 0 } else { (masked >> 31) != 0 };
    if sign {
        cpu.rflags |= rflags::SF;
    }
}

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    let dst = ctx.instr.op_register(0);
    let is_64 = is_64bit_reg(dst);

    match m {
        Mnemonic::Andn => {
            let s1 = ctx.cpu.read_gpr(ctx.instr.op_register(1))?;
            let s2 = if is_64 { ctx.read_rm_u64(2)? } else { ctx.read_rm_u32(2)? as u64 };
            let res = !s1 & s2;
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            Ok(true)
        }
        Mnemonic::Bextr => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let ctrl = ctx.cpu.read_gpr(ctx.instr.op_register(2))?;
            let start = (ctrl & 0xFF) as u32;
            let len = ((ctrl >> 8) & 0xFF) as u32;
            let width = if is_64 { 64 } else { 32 };
            let res = if start >= width || len == 0 {
                0
            } else {
                let shifted = src >> start;
                if len >= width {
                    shifted
                } else {
                    shifted & ((1u64 << len) - 1)
                }
            };
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            Ok(true)
        }
        Mnemonic::Blsi => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let res = src & src.wrapping_neg();
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            if src != 0 {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Blsmsk => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let res = src ^ src.wrapping_sub(1);
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            if src == 0 {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Blsr => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let res = src & src.wrapping_sub(1);
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            if src == 0 {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Tzcnt => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let width = if is_64 { 64 } else { 32 };
            let tz = if src == 0 { width } else { src.trailing_zeros() as u64 };
            ctx.cpu.write_gpr(dst, tz)?;
            ctx.cpu.rflags &= !(rflags::CF | rflags::ZF);
            if tz == 0 {
                ctx.cpu.rflags |= rflags::ZF;
            }
            if src == 0 {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Lzcnt => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let lz = if is_64 {
                src.leading_zeros() as u64
            } else {
                (src as u32).leading_zeros() as u64
            };
            ctx.cpu.write_gpr(dst, lz)?;
            ctx.cpu.rflags &= !(rflags::CF | rflags::ZF);
            if lz == 0 {
                ctx.cpu.rflags |= rflags::ZF;
            }
            if src == 0 {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Bzhi => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let idx = (ctx.cpu.read_gpr(ctx.instr.op_register(2))? & 0xFF) as u32;
            let width = if is_64 { 64 } else { 32 };
            let res = if idx >= width {
                src
            } else {
                src & ((1u64 << idx) - 1)
            };
            let res = if is_64 { res } else { res & 0xFFFF_FFFF };
            ctx.cpu.write_gpr(dst, res)?;
            set_sz_flags(ctx.cpu, res, is_64);
            if idx >= width {
                ctx.cpu.rflags |= rflags::CF;
            }
            Ok(true)
        }
        Mnemonic::Mulx => {
            let dst_hi = ctx.instr.op_register(0);
            let dst_lo = ctx.instr.op_register(1);
            if is_64bit_reg(dst_hi) {
                let a = ctx.cpu.read_gpr(Register::RDX)? as u128;
                let b = ctx.read_rm_u64(2)? as u128;
                let prod = a * b;
                ctx.cpu.write_gpr(dst_lo, prod as u64)?;
                ctx.cpu.write_gpr(dst_hi, (prod >> 64) as u64)?;
            } else {
                let a = (ctx.cpu.read_gpr(Register::EDX)? & 0xFFFF_FFFF) as u64;
                let b = ctx.read_rm_u32(2)? as u64;
                let prod = a * b;
                ctx.cpu.write_gpr(dst_lo, prod & 0xFFFF_FFFF)?;
                ctx.cpu.write_gpr(dst_hi, (prod >> 32) & 0xFFFF_FFFF)?;
            }
            Ok(true)
        }
        Mnemonic::Pdep => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let mask = if is_64 { ctx.read_rm_u64(2)? } else { ctx.read_rm_u32(2)? as u64 };
            let mut res = 0u64;
            let mut k = 0u32;
            let width = if is_64 { 64 } else { 32 };
            for i in 0..width {
                if ((mask >> i) & 1) != 0 {
                    if ((src >> k) & 1) != 0 {
                        res |= 1u64 << i;
                    }
                    k += 1;
                }
            }
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        Mnemonic::Pext => {
            let src = if is_64 { ctx.read_rm_u64(1)? } else { ctx.read_rm_u32(1)? as u64 };
            let mask = if is_64 { ctx.read_rm_u64(2)? } else { ctx.read_rm_u32(2)? as u64 };
            let mut res = 0u64;
            let mut k = 0u32;
            let width = if is_64 { 64 } else { 32 };
            for i in 0..width {
                if ((mask >> i) & 1) != 0 {
                    if ((src >> i) & 1) != 0 {
                        res |= 1u64 << k;
                    }
                    k += 1;
                }
            }
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        Mnemonic::Rorx => {
            let imm = ctx.instr.immediate8() as u32;
            let res = if is_64 {
                ctx.read_rm_u64(1)?.rotate_right(imm & 63)
            } else {
                ctx.read_rm_u32(1)?.rotate_right(imm & 31) as u64
            };
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        Mnemonic::Shlx => {
            let cnt = ctx.cpu.read_gpr(ctx.instr.op_register(2))? as u32;
            let res = if is_64 {
                ctx.read_rm_u64(1)?.wrapping_shl(cnt & 63)
            } else {
                ctx.read_rm_u32(1)?.wrapping_shl(cnt & 31) as u64
            };
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        Mnemonic::Shrx => {
            let cnt = ctx.cpu.read_gpr(ctx.instr.op_register(2))? as u32;
            let res = if is_64 {
                ctx.read_rm_u64(1)?.wrapping_shr(cnt & 63)
            } else {
                ctx.read_rm_u32(1)?.wrapping_shr(cnt & 31) as u64
            };
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        Mnemonic::Sarx => {
            let cnt = ctx.cpu.read_gpr(ctx.instr.op_register(2))? as u32;
            let res = if is_64 {
                ((ctx.read_rm_u64(1)? as i64).wrapping_shr(cnt & 63)) as u64
            } else {
                ((ctx.read_rm_u32(1)? as i32).wrapping_shr(cnt & 31)) as u32 as u64
            };
            ctx.cpu.write_gpr(dst, res)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
