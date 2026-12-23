pub mod bmi;
pub mod fma;
pub mod fp;
pub mod gather;
pub mod int;
pub mod mov;
pub mod shuffle;

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind};

use crate::cpu::{CpuState, EmuError, MemoryBus, YmmReg};

pub struct EmuContext<'a, M: MemoryBus> {
    pub cpu: &'a mut CpuState,
    pub mem: &'a mut M,
    pub instr: &'a Instruction,
}

impl<'a, M: MemoryBus> EmuContext<'a, M> {
    pub fn read_vec_op(&self, op_idx: u32, default_256: bool) -> Result<(YmmReg, bool), EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => {
                let reg = self.instr.op_register(op_idx);
                let (idx, is_256) = CpuState::vec_reg_index(reg).ok_or(EmuError::InvalidOperand {
                    rip: self.cpu.rip,
                    detail: "expected vector register",
                })?;
                if is_256 {
                    Ok((self.cpu.ymm[idx], true))
                } else {
                    Ok((YmmReg::from_xmm(self.cpu.ymm[idx].xmm()), false))
                }
            }
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                let size = self.instr.memory_size().size();
                let is_256 = if size == 32 {
                    true
                } else if size == 16 {
                    false
                } else {
                    default_256
                };
                if is_256 {
                    let bytes = self.mem.read_u256(addr)?;
                    Ok((YmmReg { bytes }, true))
                } else {
                    let xmm = self.mem.read_u128(addr)?;
                    Ok((YmmReg::from_xmm(xmm), false))
                }
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected vector register or memory",
            }),
        }
    }

    pub fn write_vec_dst(&mut self, op_idx: u32, val: YmmReg, is_256: bool) -> Result<(), EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => {
                let reg = self.instr.op_register(op_idx);
                let (idx, reg_256) = CpuState::vec_reg_index(reg).ok_or(EmuError::InvalidOperand {
                    rip: self.cpu.rip,
                    detail: "expected vector destination register",
                })?;
                if is_256 || reg_256 {
                    self.cpu.ymm[idx] = val;
                } else {
                    self.cpu.ymm[idx].set_xmm_zero_upper(val.xmm());
                }
                Ok(())
            }
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                if is_256 {
                    self.mem.write_u256(addr, val.bytes)
                } else {
                    self.mem.write_u128(addr, val.xmm())
                }
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected vector destination",
            }),
        }
    }

    pub fn read_rm_u32(&self, op_idx: u32) -> Result<u32, EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => Ok(self.cpu.read_gpr(self.instr.op_register(op_idx))? as u32),
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                self.mem.read_u32(addr)
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected r/m32",
            }),
        }
    }

    pub fn read_rm_u64(&self, op_idx: u32) -> Result<u64, EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => self.cpu.read_gpr(self.instr.op_register(op_idx)),
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                self.mem.read_u64(addr)
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected r/m64",
            }),
        }
    }

    pub fn read_rm_u16(&self, op_idx: u32) -> Result<u16, EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => Ok(self.cpu.read_gpr(self.instr.op_register(op_idx))? as u16),
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                self.mem.read_u16(addr)
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected r/m16",
            }),
        }
    }

    pub fn read_rm_u8(&self, op_idx: u32) -> Result<u8, EmuError> {
        match self.instr.op_kind(op_idx) {
            OpKind::Register => Ok(self.cpu.read_gpr(self.instr.op_register(op_idx))? as u8),
            OpKind::Memory => {
                let addr = self.cpu.compute_mem_addr(self.instr)?;
                self.mem.read_u8(addr)
            }
            _ => Err(EmuError::InvalidOperand {
                rip: self.cpu.rip,
                detail: "expected r/m8",
            }),
        }
    }

    pub fn is_256_op0(&self) -> bool {
        if self.instr.op_kind(0) == OpKind::Register {
            CpuState::vec_reg_index(self.instr.op_register(0))
                .map(|(_, is_256)| is_256)
                .unwrap_or(false)
        } else {
            self.instr.memory_size().size() == 32
        }
    }
}

pub fn emulate_one<M: MemoryBus>(cpu: &mut CpuState, mem: &mut M) -> Result<Mnemonic, EmuError> {
    let mut code = [0u8; 15];
    mem.read_bytes(cpu.rip, &mut code)?;
    let mut decoder = Decoder::with_ip(64, &code, cpu.rip, DecoderOptions::NONE);
    let instr = decoder.decode();
    if instr.is_invalid() {
        return Err(EmuError::DecodeError { rip: cpu.rip });
    }

    let mnemonic = instr.mnemonic();
    {
        let mut ctx = EmuContext {
            cpu,
            mem,
            instr: &instr,
        };
        dispatch(&mut ctx)?;
    }
    cpu.rip = instr.next_ip();
    Ok(mnemonic)
}

fn dispatch<M: MemoryBus>(ctx: &mut EmuContext<'_, M>) -> Result<(), EmuError> {
    if mov::try_exec(ctx)? {
        return Ok(());
    }
    if int::try_exec(ctx)? {
        return Ok(());
    }
    if fp::try_exec(ctx)? {
        return Ok(());
    }
    if fma::try_exec(ctx)? {
        return Ok(());
    }
    if shuffle::try_exec(ctx)? {
        return Ok(());
    }
    if bmi::try_exec(ctx)? {
        return Ok(());
    }
    if gather::try_exec(ctx)? {
        return Ok(());
    }
    Err(EmuError::UnsupportedInstruction {
        rip: ctx.cpu.rip,
        mnemonic: ctx.instr.mnemonic(),
        detail: "instruction not yet implemented",
    })
}
