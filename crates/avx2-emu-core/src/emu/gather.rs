use iced_x86::{Mnemonic, Register};

use super::EmuContext;
use crate::cpu::{CpuState, EmuError, MemoryBus, YmmReg};

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    match m {
        Mnemonic::Vpgatherdd | Mnemonic::Vgatherdps => gather_32_idx(ctx, false),
        Mnemonic::Vpgatherqd | Mnemonic::Vgatherqps => gather_64_idx_32_val(ctx),
        Mnemonic::Vpgatherdq | Mnemonic::Vgatherdpd => gather_32_idx(ctx, true),
        Mnemonic::Vpgatherqq | Mnemonic::Vgatherqpd => gather_64_idx_64_val(ctx),
        _ => Ok(false),
    }
}

fn vsib_base_disp<M: MemoryBus>(ctx: &EmuContext<'_, M>) -> Result<(u64, usize, u64), EmuError> {
    let seg_base = match ctx.instr.segment_prefix() {
        Register::FS => ctx.cpu.fs_base,
        Register::GS => ctx.cpu.gs_base,
        _ => 0,
    };
    let base = match ctx.instr.memory_base() {
        Register::None => 0,
        r => ctx.cpu.read_gpr(r)?,
    };
    let (idx_reg, _) = CpuState::vec_reg_index(ctx.instr.memory_index()).ok_or(EmuError::InvalidOperand {
        rip: ctx.cpu.rip,
        detail: "expected VSIB index register",
    })?;
    let scale = ctx.instr.memory_index_scale() as u64;
    let disp = ctx.instr.memory_displacement64();
    Ok((seg_base.wrapping_add(base).wrapping_add(disp), idx_reg, scale))
}

fn gather_32_idx<M: MemoryBus>(ctx: &mut EmuContext<'_, M>, val_64: bool) -> Result<bool, EmuError> {
    let is_256 = ctx.is_256_op0();
    let (mut dst, _) = ctx.read_vec_op(0, is_256)?;
    let (mut mask, _) = ctx.read_vec_op(2, is_256)?;
    let (base, idx_reg, scale) = vsib_base_disp(ctx)?;
    let indices = ctx.cpu.ymm[idx_reg].as_i32x8();

    if val_64 {
        let lanes = if is_256 { 4 } else { 2 };
        let mut d = dst.as_u64x4();
        let mut m = mask.as_u64x4();
        for i in 0..lanes {
            if (m[i] >> 63) != 0 {
                let addr = base.wrapping_add((indices[i] as i64 as u64).wrapping_mul(scale));
                d[i] = ctx.mem.read_u64(addr)?;
                m[i] = 0;
            }
        }
        dst.set_u64x4(d);
        mask.set_u64x4(m);
    } else {
        let lanes = if is_256 { 8 } else { 4 };
        let mut d = dst.as_u32x8();
        let mut m = mask.as_u32x8();
        for i in 0..lanes {
            if (m[i] >> 31) != 0 {
                let addr = base.wrapping_add((indices[i] as i64 as u64).wrapping_mul(scale));
                d[i] = ctx.mem.read_u32(addr)?;
                m[i] = 0;
            }
        }
        dst.set_u32x8(d);
        mask.set_u32x8(m);
    }

    ctx.write_vec_dst(0, dst, is_256)?;
    ctx.write_vec_dst(2, mask, is_256)?;
    Ok(true)
}

fn gather_64_idx_32_val<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let idx_256 = CpuState::vec_reg_index(ctx.instr.memory_index()).map(|(_, w)| w).unwrap_or(false);
    let lanes = if idx_256 { 4 } else { 2 };
    let (dst, _) = ctx.read_vec_op(0, false)?;
    let (mask, _) = ctx.read_vec_op(2, false)?;
    let (base, idx_reg, scale) = vsib_base_disp(ctx)?;
    let indices = ctx.cpu.ymm[idx_reg].as_i64x4();

    let mut d = [0u32; 8];
    let orig_d = dst.as_u32x8();
    d[..lanes].copy_from_slice(&orig_d[..lanes]);
    let mut m = mask.as_u32x8();
    for i in 0..lanes {
        if (m[i] >> 31) != 0 {
            let addr = base.wrapping_add((indices[i] as u64).wrapping_mul(scale));
            d[i] = ctx.mem.read_u32(addr)?;
            m[i] = 0;
        }
    }
    let mut res_d = YmmReg::zero();
    res_d.set_u32x8(d);
    let mut res_m = YmmReg::zero();
    res_m.set_u32x8([m[0], m[1], m[2], m[3], 0, 0, 0, 0]);
    ctx.write_vec_dst(0, res_d, false)?;
    ctx.write_vec_dst(2, res_m, false)?;
    Ok(true)
}

fn gather_64_idx_64_val<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let is_256 = ctx.is_256_op0();
    let lanes = if is_256 { 4 } else { 2 };
    let (mut dst, _) = ctx.read_vec_op(0, is_256)?;
    let (mut mask, _) = ctx.read_vec_op(2, is_256)?;
    let (base, idx_reg, scale) = vsib_base_disp(ctx)?;
    let indices = ctx.cpu.ymm[idx_reg].as_i64x4();

    let mut d = dst.as_u64x4();
    let mut m = mask.as_u64x4();
    for i in 0..lanes {
        if (m[i] >> 63) != 0 {
            let addr = base.wrapping_add((indices[i] as u64).wrapping_mul(scale));
            d[i] = ctx.mem.read_u64(addr)?;
            m[i] = 0;
        }
    }
    dst.set_u64x4(d);
    mask.set_u64x4(m);
    ctx.write_vec_dst(0, dst, is_256)?;
    ctx.write_vec_dst(2, mask, is_256)?;
    Ok(true)
}
