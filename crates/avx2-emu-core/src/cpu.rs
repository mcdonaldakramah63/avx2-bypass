use iced_x86::{Instruction, Register};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmuError {
    DecodeError { rip: u64 },
    UnsupportedInstruction { rip: u64, mnemonic: iced_x86::Mnemonic, detail: &'static str },
    MemoryFault { addr: u64, size: usize, write: bool },
    InvalidOperand { rip: u64, detail: &'static str },
}

pub trait MemoryBus {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> Result<(), EmuError>;
    fn write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), EmuError>;

    fn read_u8(&self, addr: u64) -> Result<u8, EmuError> {
        let mut buf = [0u8; 1];
        self.read_bytes(addr, &mut buf)?;
        Ok(buf[0])
    }

    fn read_u16(&self, addr: u64) -> Result<u16, EmuError> {
        let mut buf = [0u8; 2];
        self.read_bytes(addr, &mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_u32(&self, addr: u64) -> Result<u32, EmuError> {
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&self, addr: u64) -> Result<u64, EmuError> {
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_u128(&self, addr: u64) -> Result<[u8; 16], EmuError> {
        let mut buf = [0u8; 16];
        self.read_bytes(addr, &mut buf)?;
        Ok(buf)
    }

    fn read_u256(&self, addr: u64) -> Result<[u8; 32], EmuError> {
        let mut buf = [0u8; 32];
        self.read_bytes(addr, &mut buf)?;
        Ok(buf)
    }

    fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), EmuError> {
        self.write_bytes(addr, &[val])
    }

    fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), EmuError> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), EmuError> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), EmuError> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    fn write_u128(&mut self, addr: u64, val: [u8; 16]) -> Result<(), EmuError> {
        self.write_bytes(addr, &val)
    }

    fn write_u256(&mut self, addr: u64, val: [u8; 32]) -> Result<(), EmuError> {
        self.write_bytes(addr, &val)
    }
}

/// Direct in-process memory access for the injected VEH DLL.
pub struct ProcessMemory;

impl MemoryBus for ProcessMemory {
    #[inline]
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> Result<(), EmuError> {
        if addr == 0 {
            return Err(EmuError::MemoryFault { addr, size: dst.len(), write: false });
        }
        unsafe {
            std::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    #[inline]
    fn write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), EmuError> {
        if addr == 0 {
            return Err(EmuError::MemoryFault { addr, size: src.len(), write: true });
        }
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), addr as *mut u8, src.len());
        }
        Ok(())
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YmmReg {
    pub bytes: [u8; 32],
}

impl YmmReg {
    pub fn zero() -> Self {
        Self { bytes: [0u8; 32] }
    }

    pub fn from_xmm(xmm: [u8; 16]) -> Self {
        let mut bytes = [0u8; 32];
        bytes[..16].copy_from_slice(&xmm);
        Self { bytes }
    }

    pub fn xmm(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out.copy_from_slice(&self.bytes[..16]);
        out
    }

    pub fn ymm_hi(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out.copy_from_slice(&self.bytes[16..32]);
        out
    }

    /// VEX 128-bit write: sets lower 128 bits and zeroes bits 128..255.
    pub fn set_xmm_zero_upper(&mut self, xmm: [u8; 16]) {
        self.bytes[..16].copy_from_slice(&xmm);
        self.bytes[16..32].fill(0);
    }

    pub fn set_xmm_preserve_upper(&mut self, xmm: [u8; 16]) {
        self.bytes[..16].copy_from_slice(&xmm);
    }

    pub fn set_ymm_hi(&mut self, hi: [u8; 16]) {
        self.bytes[16..32].copy_from_slice(&hi);
    }

    pub fn as_u32x8(&self) -> [u32; 8] {
        let mut out = [0u32; 8];
        for i in 0..8 {
            out[i] = u32::from_le_bytes(self.bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        out
    }

    pub fn set_u32x8(&mut self, v: [u32; 8]) {
        for i in 0..8 {
            self.bytes[i * 4..(i + 1) * 4].copy_from_slice(&v[i].to_le_bytes());
        }
    }

    pub fn as_i32x8(&self) -> [i32; 8] {
        let u = self.as_u32x8();
        u.map(|x| x as i32)
    }

    pub fn set_i32x8(&mut self, v: [i32; 8]) {
        self.set_u32x8(v.map(|x| x as u32));
    }

    pub fn as_u64x4(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        for i in 0..4 {
            out[i] = u64::from_le_bytes(self.bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        out
    }

    pub fn set_u64x4(&mut self, v: [u64; 4]) {
        for i in 0..4 {
            self.bytes[i * 8..(i + 1) * 8].copy_from_slice(&v[i].to_le_bytes());
        }
    }

    pub fn as_i64x4(&self) -> [i64; 4] {
        self.as_u64x4().map(|x| x as i64)
    }

    pub fn set_i64x4(&mut self, v: [i64; 4]) {
        self.set_u64x4(v.map(|x| x as u64));
    }

    pub fn as_u16x16(&self) -> [u16; 16] {
        let mut out = [0u16; 16];
        for i in 0..16 {
            out[i] = u16::from_le_bytes(self.bytes[i * 2..(i + 1) * 2].try_into().unwrap());
        }
        out
    }

    pub fn set_u16x16(&mut self, v: [u16; 16]) {
        for i in 0..16 {
            self.bytes[i * 2..(i + 1) * 2].copy_from_slice(&v[i].to_le_bytes());
        }
    }

    pub fn as_i16x16(&self) -> [i16; 16] {
        self.as_u16x16().map(|x| x as i16)
    }

    pub fn set_i16x16(&mut self, v: [i16; 16]) {
        self.set_u16x16(v.map(|x| x as u16));
    }

    pub fn as_f32x8(&self) -> [f32; 8] {
        self.as_u32x8().map(f32::from_bits)
    }

    pub fn set_f32x8(&mut self, v: [f32; 8]) {
        self.set_u32x8(v.map(f32::to_bits));
    }

    pub fn as_f64x4(&self) -> [f64; 4] {
        self.as_u64x4().map(f64::from_bits)
    }

    pub fn set_f64x4(&mut self, v: [f64; 4]) {
        self.set_u64x4(v.map(f64::to_bits));
    }
}

pub mod rflags {
    pub const CF: u64 = 1 << 0;
    pub const PF: u64 = 1 << 2;
    pub const AF: u64 = 1 << 4;
    pub const ZF: u64 = 1 << 6;
    pub const SF: u64 = 1 << 7;
    pub const OF: u64 = 1 << 11;
}

#[derive(Clone, Debug)]
pub struct CpuState {
    /// RAX=0, RCX=1, RDX=2, RBX=3, RSP=4, RBP=5, RSI=6, RDI=7, R8..R15=8..15
    pub gprs: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub ymm: [YmmReg; 16],
    pub mxcsr: u32,
    pub fs_base: u64,
    pub gs_base: u64,
}

impl Default for CpuState {
    fn default() -> Self {
        Self {
            gprs: [0u64; 16],
            rip: 0,
            rflags: 0x202,
            ymm: [YmmReg::zero(); 16],
            mxcsr: 0x1F80,
            fs_base: 0,
            gs_base: 0,
        }
    }
}

impl CpuState {
    pub fn read_gpr(&self, reg: Register) -> Result<u64, EmuError> {
        match reg {
            Register::RAX => Ok(self.gprs[0]),
            Register::RCX => Ok(self.gprs[1]),
            Register::RDX => Ok(self.gprs[2]),
            Register::RBX => Ok(self.gprs[3]),
            Register::RSP => Ok(self.gprs[4]),
            Register::RBP => Ok(self.gprs[5]),
            Register::RSI => Ok(self.gprs[6]),
            Register::RDI => Ok(self.gprs[7]),
            Register::R8 => Ok(self.gprs[8]),
            Register::R9 => Ok(self.gprs[9]),
            Register::R10 => Ok(self.gprs[10]),
            Register::R11 => Ok(self.gprs[11]),
            Register::R12 => Ok(self.gprs[12]),
            Register::R13 => Ok(self.gprs[13]),
            Register::R14 => Ok(self.gprs[14]),
            Register::R15 => Ok(self.gprs[15]),
            Register::EAX => Ok(self.gprs[0] & 0xFFFF_FFFF),
            Register::ECX => Ok(self.gprs[1] & 0xFFFF_FFFF),
            Register::EDX => Ok(self.gprs[2] & 0xFFFF_FFFF),
            Register::EBX => Ok(self.gprs[3] & 0xFFFF_FFFF),
            Register::ESP => Ok(self.gprs[4] & 0xFFFF_FFFF),
            Register::EBP => Ok(self.gprs[5] & 0xFFFF_FFFF),
            Register::ESI => Ok(self.gprs[6] & 0xFFFF_FFFF),
            Register::EDI => Ok(self.gprs[7] & 0xFFFF_FFFF),
            Register::R8D => Ok(self.gprs[8] & 0xFFFF_FFFF),
            Register::R9D => Ok(self.gprs[9] & 0xFFFF_FFFF),
            Register::R10D => Ok(self.gprs[10] & 0xFFFF_FFFF),
            Register::R11D => Ok(self.gprs[11] & 0xFFFF_FFFF),
            Register::R12D => Ok(self.gprs[12] & 0xFFFF_FFFF),
            Register::R13D => Ok(self.gprs[13] & 0xFFFF_FFFF),
            Register::R14D => Ok(self.gprs[14] & 0xFFFF_FFFF),
            Register::R15D => Ok(self.gprs[15] & 0xFFFF_FFFF),
            Register::AX => Ok(self.gprs[0] & 0xFFFF),
            Register::CX => Ok(self.gprs[1] & 0xFFFF),
            Register::DX => Ok(self.gprs[2] & 0xFFFF),
            Register::BX => Ok(self.gprs[3] & 0xFFFF),
            Register::SP => Ok(self.gprs[4] & 0xFFFF),
            Register::BP => Ok(self.gprs[5] & 0xFFFF),
            Register::SI => Ok(self.gprs[6] & 0xFFFF),
            Register::DI => Ok(self.gprs[7] & 0xFFFF),
            Register::R8W => Ok(self.gprs[8] & 0xFFFF),
            Register::R9W => Ok(self.gprs[9] & 0xFFFF),
            Register::R10W => Ok(self.gprs[10] & 0xFFFF),
            Register::R11W => Ok(self.gprs[11] & 0xFFFF),
            Register::R12W => Ok(self.gprs[12] & 0xFFFF),
            Register::R13W => Ok(self.gprs[13] & 0xFFFF),
            Register::R14W => Ok(self.gprs[14] & 0xFFFF),
            Register::R15W => Ok(self.gprs[15] & 0xFFFF),
            Register::AL => Ok(self.gprs[0] & 0xFF),
            Register::CL => Ok(self.gprs[1] & 0xFF),
            Register::DL => Ok(self.gprs[2] & 0xFF),
            Register::BL => Ok(self.gprs[3] & 0xFF),
            Register::SPL => Ok(self.gprs[4] & 0xFF),
            Register::BPL => Ok(self.gprs[5] & 0xFF),
            Register::SIL => Ok(self.gprs[6] & 0xFF),
            Register::DIL => Ok(self.gprs[7] & 0xFF),
            Register::R8L => Ok(self.gprs[8] & 0xFF),
            Register::R9L => Ok(self.gprs[9] & 0xFF),
            Register::R10L => Ok(self.gprs[10] & 0xFF),
            Register::R11L => Ok(self.gprs[11] & 0xFF),
            Register::R12L => Ok(self.gprs[12] & 0xFF),
            Register::R13L => Ok(self.gprs[13] & 0xFF),
            Register::R14L => Ok(self.gprs[14] & 0xFF),
            Register::R15L => Ok(self.gprs[15] & 0xFF),
            Register::AH => Ok((self.gprs[0] >> 8) & 0xFF),
            Register::CH => Ok((self.gprs[1] >> 8) & 0xFF),
            Register::DH => Ok((self.gprs[2] >> 8) & 0xFF),
            Register::BH => Ok((self.gprs[3] >> 8) & 0xFF),
            Register::RIP => Ok(self.rip),
            Register::EIP => Ok(self.rip & 0xFFFF_FFFF),
            _ => Err(EmuError::InvalidOperand { rip: self.rip, detail: "unsupported GPR read" }),
        }
    }

    pub fn write_gpr(&mut self, reg: Register, val: u64) -> Result<(), EmuError> {
        match reg {
            Register::RAX => self.gprs[0] = val,
            Register::RCX => self.gprs[1] = val,
            Register::RDX => self.gprs[2] = val,
            Register::RBX => self.gprs[3] = val,
            Register::RSP => self.gprs[4] = val,
            Register::RBP => self.gprs[5] = val,
            Register::RSI => self.gprs[6] = val,
            Register::RDI => self.gprs[7] = val,
            Register::R8 => self.gprs[8] = val,
            Register::R9 => self.gprs[9] = val,
            Register::R10 => self.gprs[10] = val,
            Register::R11 => self.gprs[11] = val,
            Register::R12 => self.gprs[12] = val,
            Register::R13 => self.gprs[13] = val,
            Register::R14 => self.gprs[14] = val,
            Register::R15 => self.gprs[15] = val,
            // 32-bit writes zero-extend to 64-bit
            Register::EAX => self.gprs[0] = val & 0xFFFF_FFFF,
            Register::ECX => self.gprs[1] = val & 0xFFFF_FFFF,
            Register::EDX => self.gprs[2] = val & 0xFFFF_FFFF,
            Register::EBX => self.gprs[3] = val & 0xFFFF_FFFF,
            Register::ESP => self.gprs[4] = val & 0xFFFF_FFFF,
            Register::EBP => self.gprs[5] = val & 0xFFFF_FFFF,
            Register::ESI => self.gprs[6] = val & 0xFFFF_FFFF,
            Register::EDI => self.gprs[7] = val & 0xFFFF_FFFF,
            Register::R8D => self.gprs[8] = val & 0xFFFF_FFFF,
            Register::R9D => self.gprs[9] = val & 0xFFFF_FFFF,
            Register::R10D => self.gprs[10] = val & 0xFFFF_FFFF,
            Register::R11D => self.gprs[11] = val & 0xFFFF_FFFF,
            Register::R12D => self.gprs[12] = val & 0xFFFF_FFFF,
            Register::R13D => self.gprs[13] = val & 0xFFFF_FFFF,
            Register::R14D => self.gprs[14] = val & 0xFFFF_FFFF,
            Register::R15D => self.gprs[15] = val & 0xFFFF_FFFF,
            // 16-bit writes preserve upper 48 bits
            Register::AX => self.gprs[0] = (self.gprs[0] & !0xFFFF) | (val & 0xFFFF),
            Register::CX => self.gprs[1] = (self.gprs[1] & !0xFFFF) | (val & 0xFFFF),
            Register::DX => self.gprs[2] = (self.gprs[2] & !0xFFFF) | (val & 0xFFFF),
            Register::BX => self.gprs[3] = (self.gprs[3] & !0xFFFF) | (val & 0xFFFF),
            Register::SP => self.gprs[4] = (self.gprs[4] & !0xFFFF) | (val & 0xFFFF),
            Register::BP => self.gprs[5] = (self.gprs[5] & !0xFFFF) | (val & 0xFFFF),
            Register::SI => self.gprs[6] = (self.gprs[6] & !0xFFFF) | (val & 0xFFFF),
            Register::DI => self.gprs[7] = (self.gprs[7] & !0xFFFF) | (val & 0xFFFF),
            Register::R8W => self.gprs[8] = (self.gprs[8] & !0xFFFF) | (val & 0xFFFF),
            Register::R9W => self.gprs[9] = (self.gprs[9] & !0xFFFF) | (val & 0xFFFF),
            Register::R10W => self.gprs[10] = (self.gprs[10] & !0xFFFF) | (val & 0xFFFF),
            Register::R11W => self.gprs[11] = (self.gprs[11] & !0xFFFF) | (val & 0xFFFF),
            Register::R12W => self.gprs[12] = (self.gprs[12] & !0xFFFF) | (val & 0xFFFF),
            Register::R13W => self.gprs[13] = (self.gprs[13] & !0xFFFF) | (val & 0xFFFF),
            Register::R14W => self.gprs[14] = (self.gprs[14] & !0xFFFF) | (val & 0xFFFF),
            Register::R15W => self.gprs[15] = (self.gprs[15] & !0xFFFF) | (val & 0xFFFF),
            // 8-bit writes
            Register::AL => self.gprs[0] = (self.gprs[0] & !0xFF) | (val & 0xFF),
            Register::CL => self.gprs[1] = (self.gprs[1] & !0xFF) | (val & 0xFF),
            Register::DL => self.gprs[2] = (self.gprs[2] & !0xFF) | (val & 0xFF),
            Register::BL => self.gprs[3] = (self.gprs[3] & !0xFF) | (val & 0xFF),
            Register::SPL => self.gprs[4] = (self.gprs[4] & !0xFF) | (val & 0xFF),
            Register::BPL => self.gprs[5] = (self.gprs[5] & !0xFF) | (val & 0xFF),
            Register::SIL => self.gprs[6] = (self.gprs[6] & !0xFF) | (val & 0xFF),
            Register::DIL => self.gprs[7] = (self.gprs[7] & !0xFF) | (val & 0xFF),
            Register::R8L => self.gprs[8] = (self.gprs[8] & !0xFF) | (val & 0xFF),
            Register::R9L => self.gprs[9] = (self.gprs[9] & !0xFF) | (val & 0xFF),
            Register::R10L => self.gprs[10] = (self.gprs[10] & !0xFF) | (val & 0xFF),
            Register::R11L => self.gprs[11] = (self.gprs[11] & !0xFF) | (val & 0xFF),
            Register::R12L => self.gprs[12] = (self.gprs[12] & !0xFF) | (val & 0xFF),
            Register::R13L => self.gprs[13] = (self.gprs[13] & !0xFF) | (val & 0xFF),
            Register::R14L => self.gprs[14] = (self.gprs[14] & !0xFF) | (val & 0xFF),
            Register::R15L => self.gprs[15] = (self.gprs[15] & !0xFF) | (val & 0xFF),
            Register::AH => self.gprs[0] = (self.gprs[0] & !0xFF00) | ((val & 0xFF) << 8),
            Register::CH => self.gprs[1] = (self.gprs[1] & !0xFF00) | ((val & 0xFF) << 8),
            Register::DH => self.gprs[2] = (self.gprs[2] & !0xFF00) | ((val & 0xFF) << 8),
            Register::BH => self.gprs[3] = (self.gprs[3] & !0xFF00) | ((val & 0xFF) << 8),
            _ => return Err(EmuError::InvalidOperand { rip: self.rip, detail: "unsupported GPR write" }),
        }
        Ok(())
    }

    pub fn vec_reg_index(reg: Register) -> Option<(usize, bool)> {
        let idx = match reg {
            Register::XMM0 | Register::YMM0 => (0, reg >= Register::YMM0),
            Register::XMM1 | Register::YMM1 => (1, reg >= Register::YMM0),
            Register::XMM2 | Register::YMM2 => (2, reg >= Register::YMM0),
            Register::XMM3 | Register::YMM3 => (3, reg >= Register::YMM0),
            Register::XMM4 | Register::YMM4 => (4, reg >= Register::YMM0),
            Register::XMM5 | Register::YMM5 => (5, reg >= Register::YMM0),
            Register::XMM6 | Register::YMM6 => (6, reg >= Register::YMM0),
            Register::XMM7 | Register::YMM7 => (7, reg >= Register::YMM0),
            Register::XMM8 | Register::YMM8 => (8, reg >= Register::YMM0),
            Register::XMM9 | Register::YMM9 => (9, reg >= Register::YMM0),
            Register::XMM10 | Register::YMM10 => (10, reg >= Register::YMM0),
            Register::XMM11 | Register::YMM11 => (11, reg >= Register::YMM0),
            Register::XMM12 | Register::YMM12 => (12, reg >= Register::YMM0),
            Register::XMM13 | Register::YMM13 => (13, reg >= Register::YMM0),
            Register::XMM14 | Register::YMM14 => (14, reg >= Register::YMM0),
            Register::XMM15 | Register::YMM15 => (15, reg >= Register::YMM0),
            _ => return None,
        };
        Some(idx)
    }

    pub fn compute_mem_addr(&self, instr: &Instruction) -> Result<u64, EmuError> {
        let seg_base = match instr.segment_prefix() {
            Register::FS => self.fs_base,
            Register::GS => self.gs_base,
            _ => 0,
        };
        // iced-x86 already resolves RIP/EIP-relative operands into memory_displacement64().
        if matches!(instr.memory_base(), Register::RIP | Register::EIP) {
            return Ok(seg_base.wrapping_add(instr.memory_displacement64()));
        }
        let base = match instr.memory_base() {
            Register::None => 0u64,
            r => self.read_gpr(r)?,
        };
        let index = match instr.memory_index() {
            Register::None => 0u64,
            r => self.read_gpr(r)?,
        };
        let scale = instr.memory_index_scale() as u64;
        let disp = instr.memory_displacement64();
        Ok(seg_base
            .wrapping_add(base)
            .wrapping_add(index.wrapping_mul(scale))
            .wrapping_add(disp))
    }
}
