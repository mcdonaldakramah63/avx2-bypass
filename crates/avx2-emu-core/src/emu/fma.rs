use iced_x86::Mnemonic;

use super::fp::{read_scalar_f32, read_scalar_f64};
use super::EmuContext;
use crate::cpu::{EmuError, MemoryBus, YmmReg};

#[derive(Clone, Copy)]
enum FmaOrder {
    O132,
    O213,
    O231,
}

#[derive(Clone, Copy)]
enum FmaKind {
    Add,
    Sub,
    NAdd,
    NSub,
    AddSub,
    SubAdd,
}

pub fn try_exec<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<bool, EmuError> {
    let m = ctx.instr.mnemonic();
    let is_256 = ctx.is_256_op0();

    let (order, kind, is_f64, is_scalar) = match m {
        Mnemonic::Vfmadd132ps => (FmaOrder::O132, FmaKind::Add, false, false),
        Mnemonic::Vfmadd213ps => (FmaOrder::O213, FmaKind::Add, false, false),
        Mnemonic::Vfmadd231ps => (FmaOrder::O231, FmaKind::Add, false, false),
        Mnemonic::Vfmsub132ps => (FmaOrder::O132, FmaKind::Sub, false, false),
        Mnemonic::Vfmsub213ps => (FmaOrder::O213, FmaKind::Sub, false, false),
        Mnemonic::Vfmsub231ps => (FmaOrder::O231, FmaKind::Sub, false, false),
        Mnemonic::Vfnmadd132ps => (FmaOrder::O132, FmaKind::NAdd, false, false),
        Mnemonic::Vfnmadd213ps => (FmaOrder::O213, FmaKind::NAdd, false, false),
        Mnemonic::Vfnmadd231ps => (FmaOrder::O231, FmaKind::NAdd, false, false),
        Mnemonic::Vfnmsub132ps => (FmaOrder::O132, FmaKind::NSub, false, false),
        Mnemonic::Vfnmsub213ps => (FmaOrder::O213, FmaKind::NSub, false, false),
        Mnemonic::Vfnmsub231ps => (FmaOrder::O231, FmaKind::NSub, false, false),
        Mnemonic::Vfmaddsub132ps => (FmaOrder::O132, FmaKind::AddSub, false, false),
        Mnemonic::Vfmaddsub213ps => (FmaOrder::O213, FmaKind::AddSub, false, false),
        Mnemonic::Vfmaddsub231ps => (FmaOrder::O231, FmaKind::AddSub, false, false),
        Mnemonic::Vfmsubadd132ps => (FmaOrder::O132, FmaKind::SubAdd, false, false),
        Mnemonic::Vfmsubadd213ps => (FmaOrder::O213, FmaKind::SubAdd, false, false),
        Mnemonic::Vfmsubadd231ps => (FmaOrder::O231, FmaKind::SubAdd, false, false),

        Mnemonic::Vfmadd132pd => (FmaOrder::O132, FmaKind::Add, true, false),
        Mnemonic::Vfmadd213pd => (FmaOrder::O213, FmaKind::Add, true, false),
        Mnemonic::Vfmadd231pd => (FmaOrder::O231, FmaKind::Add, true, false),
        Mnemonic::Vfmsub132pd => (FmaOrder::O132, FmaKind::Sub, true, false),
        Mnemonic::Vfmsub213pd => (FmaOrder::O213, FmaKind::Sub, true, false),
        Mnemonic::Vfmsub231pd => (FmaOrder::O231, FmaKind::Sub, true, false),
        Mnemonic::Vfnmadd132pd => (FmaOrder::O132, FmaKind::NAdd, true, false),
        Mnemonic::Vfnmadd213pd => (FmaOrder::O213, FmaKind::NAdd, true, false),
        Mnemonic::Vfnmadd231pd => (FmaOrder::O231, FmaKind::NAdd, true, false),
        Mnemonic::Vfnmsub132pd => (FmaOrder::O132, FmaKind::NSub, true, false),
        Mnemonic::Vfnmsub213pd => (FmaOrder::O213, FmaKind::NSub, true, false),
        Mnemonic::Vfnmsub231pd => (FmaOrder::O231, FmaKind::NSub, true, false),
        Mnemonic::Vfmaddsub132pd => (FmaOrder::O132, FmaKind::AddSub, true, false),
        Mnemonic::Vfmaddsub213pd => (FmaOrder::O213, FmaKind::AddSub, true, false),
        Mnemonic::Vfmaddsub231pd => (FmaOrder::O231, FmaKind::AddSub, true, false),
        Mnemonic::Vfmsubadd132pd => (FmaOrder::O132, FmaKind::SubAdd, true, false),
        Mnemonic::Vfmsubadd213pd => (FmaOrder::O213, FmaKind::SubAdd, true, false),
        Mnemonic::Vfmsubadd231pd => (FmaOrder::O231, FmaKind::SubAdd, true, false),

        Mnemonic::Vfmadd132ss => (FmaOrder::O132, FmaKind::Add, false, true),
        Mnemonic::Vfmadd213ss => (FmaOrder::O213, FmaKind::Add, false, true),
        Mnemonic::Vfmadd231ss => (FmaOrder::O231, FmaKind::Add, false, true),
        Mnemonic::Vfmsub132ss => (FmaOrder::O132, FmaKind::Sub, false, true),
        Mnemonic::Vfmsub213ss => (FmaOrder::O213, FmaKind::Sub, false, true),
        Mnemonic::Vfmsub231ss => (FmaOrder::O231, FmaKind::Sub, false, true),
        Mnemonic::Vfnmadd132ss => (FmaOrder::O132, FmaKind::NAdd, false, true),
        Mnemonic::Vfnmadd213ss => (FmaOrder::O213, FmaKind::NAdd, false, true),
        Mnemonic::Vfnmadd231ss => (FmaOrder::O231, FmaKind::NAdd, false, true),
        Mnemonic::Vfnmsub132ss => (FmaOrder::O132, FmaKind::NSub, false, true),
        Mnemonic::Vfnmsub213ss => (FmaOrder::O213, FmaKind::NSub, false, true),
        Mnemonic::Vfnmsub231ss => (FmaOrder::O231, FmaKind::NSub, false, true),

        Mnemonic::Vfmadd132sd => (FmaOrder::O132, FmaKind::Add, true, true),
        Mnemonic::Vfmadd213sd => (FmaOrder::O213, FmaKind::Add, true, true),
        Mnemonic::Vfmadd231sd => (FmaOrder::O231, FmaKind::Add, true, true),
        Mnemonic::Vfmsub132sd => (FmaOrder::O132, FmaKind::Sub, true, true),
        Mnemonic::Vfmsub213sd => (FmaOrder::O213, FmaKind::Sub, true, true),
        Mnemonic::Vfmsub231sd => (FmaOrder::O231, FmaKind::Sub, true, true),
        Mnemonic::Vfnmadd132sd => (FmaOrder::O132, FmaKind::NAdd, true, true),
        Mnemonic::Vfnmadd213sd => (FmaOrder::O213, FmaKind::NAdd, true, true),
        Mnemonic::Vfnmadd231sd => (FmaOrder::O231, FmaKind::NAdd, true, true),
        Mnemonic::Vfnmsub132sd => (FmaOrder::O132, FmaKind::NSub, true, true),
        Mnemonic::Vfnmsub213sd => (FmaOrder::O213, FmaKind::NSub, true, true),
        Mnemonic::Vfnmsub231sd => (FmaOrder::O231, FmaKind::NSub, true, true),

        _ => return Ok(false),
    };

    if is_scalar {
        let (r0, _) = ctx.read_vec_op(0, false)?;
        let (r1, _) = ctx.read_vec_op(1, false)?;
        let mut out = r0;
        if is_f64 {
            let v0 = r0.as_f64x4()[0];
            let v1 = r1.as_f64x4()[0];
            let v2 = read_scalar_f64(ctx, 2)?;
            let (a, b, c) = match order {
                FmaOrder::O132 => (v0, v2, v1),
                FmaOrder::O213 => (v1, v0, v2),
                FmaOrder::O231 => (v1, v2, v0),
            };
            let res = eval_f64(a, b, c, kind, 0);
            out.bytes[0..8].copy_from_slice(&res.to_bits().to_le_bytes());
        } else {
            let v0 = r0.as_f32x8()[0];
            let v1 = r1.as_f32x8()[0];
            let v2 = read_scalar_f32(ctx, 2)?;
            let (a, b, c) = match order {
                FmaOrder::O132 => (v0, v2, v1),
                FmaOrder::O213 => (v1, v0, v2),
                FmaOrder::O231 => (v1, v2, v0),
            };
            let res = eval_f32(a, b, c, kind, 0);
            out.bytes[0..4].copy_from_slice(&res.to_bits().to_le_bytes());
        }
        ctx.write_vec_dst(0, out, false)?;
        return Ok(true);
    }

    let (r0, _) = ctx.read_vec_op(0, is_256)?;
    let (r1, _) = ctx.read_vec_op(1, is_256)?;
    let (r2, _) = ctx.read_vec_op(2, is_256)?;

    if is_f64 {
        let v0 = r0.as_f64x4();
        let v1 = r1.as_f64x4();
        let v2 = r2.as_f64x4();
        let mut out = [0.0f64; 4];
        let n = if is_256 { 4 } else { 2 };
        for i in 0..n {
            let (a, b, c) = match order {
                FmaOrder::O132 => (v0[i], v2[i], v1[i]),
                FmaOrder::O213 => (v1[i], v0[i], v2[i]),
                FmaOrder::O231 => (v1[i], v2[i], v0[i]),
            };
            out[i] = eval_f64(a, b, c, kind, i);
        }
        let mut res = YmmReg::zero();
        res.set_f64x4(out);
        ctx.write_vec_dst(0, res, is_256)?;
    } else {
        let v0 = r0.as_f32x8();
        let v1 = r1.as_f32x8();
        let v2 = r2.as_f32x8();
        let mut out = [0.0f32; 8];
        let n = if is_256 { 8 } else { 4 };
        for i in 0..n {
            let (a, b, c) = match order {
                FmaOrder::O132 => (v0[i], v2[i], v1[i]),
                FmaOrder::O213 => (v1[i], v0[i], v2[i]),
                FmaOrder::O231 => (v1[i], v2[i], v0[i]),
            };
            out[i] = eval_f32(a, b, c, kind, i);
        }
        let mut res = YmmReg::zero();
        res.set_f32x8(out);
        ctx.write_vec_dst(0, res, is_256)?;
    }
    Ok(true)
}

fn eval_f32(a: f32, b: f32, c: f32, kind: FmaKind, lane: usize) -> f32 {
    match kind {
        FmaKind::Add => a.mul_add(b, c),
        FmaKind::Sub => a.mul_add(b, -c),
        FmaKind::NAdd => (-a).mul_add(b, c),
        FmaKind::NSub => (-a).mul_add(b, -c),
        FmaKind::AddSub => {
            if lane % 2 == 0 {
                a.mul_add(b, -c)
            } else {
                a.mul_add(b, c)
            }
        }
        FmaKind::SubAdd => {
            if lane % 2 == 0 {
                a.mul_add(b, c)
            } else {
                a.mul_add(b, -c)
            }
        }
    }
}

fn eval_f64(a: f64, b: f64, c: f64, kind: FmaKind, lane: usize) -> f64 {
    match kind {
        FmaKind::Add => a.mul_add(b, c),
        FmaKind::Sub => a.mul_add(b, -c),
        FmaKind::NAdd => (-a).mul_add(b, c),
        FmaKind::NSub => (-a).mul_add(b, -c),
        FmaKind::AddSub => {
            if lane % 2 == 0 {
                a.mul_add(b, -c)
            } else {
                a.mul_add(b, c)
            }
        }
        FmaKind::SubAdd => {
            if lane % 2 == 0 {
                a.mul_add(b, c)
            } else {
                a.mul_add(b, -c)
            }
        }
    }
}
