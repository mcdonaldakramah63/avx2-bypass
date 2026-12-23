use std::collections::BTreeMap;

use avx2_emu_core::cpu::{rflags, CpuState, EmuError, MemoryBus};
use avx2_emu_core::emu::emulate_one;
use iced_x86::Mnemonic;

struct MockMem {
    bytes: BTreeMap<u64, u8>,
}

impl MockMem {
    fn new() -> Self {
        Self { bytes: BTreeMap::new() }
    }

    fn load(&mut self, addr: u64, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.bytes.insert(addr + i as u64, b);
        }
    }
}

impl MemoryBus for MockMem {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> Result<(), EmuError> {
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = *self.bytes.get(&(addr + i as u64)).unwrap_or(&0);
        }
        Ok(())
    }

    fn write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), EmuError> {
        for (i, &b) in src.iter().enumerate() {
            self.bytes.insert(addr + i as u64, b);
        }
        Ok(())
    }
}

#[test]
fn test_vpaddd_ymm_256() {
    // vpaddd ymm0, ymm1, ymm2 -> C5 F5 FE C2
    let mut mem = MockMem::new();
    mem.load(0x1000, &[0xC5, 0xF5, 0xFE, 0xC2]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x1000;
    cpu.ymm[1].set_i32x8([1, 2, 3, 4, 5, 6, 7, 8]);
    cpu.ymm[2].set_i32x8([10, 20, 30, 40, 50, 60, 70, 80]);

    let m = emulate_one(&mut cpu, &mut mem).unwrap();
    assert_eq!(m, Mnemonic::Vpaddd);
    assert_eq!(cpu.rip, 0x1004);
    assert_eq!(cpu.ymm[0].as_i32x8(), [11, 22, 33, 44, 55, 66, 77, 88]);
}

#[test]
fn test_vex_128_zeroes_upper_ymm() {
    // vpaddd xmm0, xmm1, xmm2 -> C5 F1 FE C2
    let mut mem = MockMem::new();
    mem.load(0x1000, &[0xC5, 0xF1, 0xFE, 0xC2]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x1000;
    cpu.ymm[0].set_u32x8([0xDEAD; 8]);
    cpu.ymm[1].set_i32x8([1, 2, 3, 4, 99, 99, 99, 99]);
    cpu.ymm[2].set_i32x8([10, 20, 30, 40, 99, 99, 99, 99]);

    emulate_one(&mut cpu, &mut mem).unwrap();
    assert_eq!(cpu.ymm[0].as_i32x8(), [11, 22, 33, 44, 0, 0, 0, 0]);
}

#[test]
fn test_vpbroadcastd_and_vpermd() {
    // vpbroadcastd ymm0, xmm1 -> C4 E2 7D 58 C1
    // vpermd ymm3, ymm1, ymm2 -> C4 E2 75 36 DA
    let mut mem = MockMem::new();
    mem.load(0x2000, &[0xC4, 0xE2, 0x7D, 0x58, 0xC1, 0xC4, 0xE2, 0x75, 0x36, 0xDA]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x2000;
    cpu.ymm[1].set_u32x8([7, 6, 5, 4, 3, 2, 1, 0]);
    cpu.ymm[2].set_u32x8([10, 20, 30, 40, 50, 60, 70, 80]);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vpbroadcastd);
    assert_eq!(cpu.ymm[0].as_u32x8(), [7; 8]);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vpermd);
    assert_eq!(cpu.ymm[3].as_u32x8(), [80, 70, 60, 50, 40, 30, 20, 10]);
}

#[test]
fn test_vpsllvd_variable_shift() {
    // vpsllvd ymm0, ymm1, ymm2 -> C4 E2 75 47 C2
    let mut mem = MockMem::new();
    mem.load(0x3000, &[0xC4, 0xE2, 0x75, 0x47, 0xC2]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x3000;
    cpu.ymm[1].set_u32x8([1, 1, 1, 1, 1, 1, 1, 1]);
    cpu.ymm[2].set_u32x8([0, 1, 2, 3, 4, 5, 31, 32]);

    emulate_one(&mut cpu, &mut mem).unwrap();
    assert_eq!(cpu.ymm[0].as_u32x8(), [1, 2, 4, 8, 16, 32, 0x8000_0000, 0]);
}

#[test]
fn test_fma_vfmadd213ps() {
    // vfmadd213ps ymm0, ymm1, ymm2 -> C4 E2 75 A8 C2
    // ymm0 = ymm1 * ymm0 + ymm2
    let mut mem = MockMem::new();
    mem.load(0x4000, &[0xC4, 0xE2, 0x75, 0xA8, 0xC2]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x4000;
    cpu.ymm[0].set_f32x8([2.0; 8]);
    cpu.ymm[1].set_f32x8([3.0; 8]);
    cpu.ymm[2].set_f32x8([4.0; 8]);

    let m = emulate_one(&mut cpu, &mut mem).unwrap();
    assert_eq!(m, Mnemonic::Vfmadd213ps);
    assert_eq!(cpu.ymm[0].as_f32x8(), [10.0; 8]);
}

#[test]
fn test_bmi1_and_bmi2() {
    // andn rax, rbx, rcx -> C4 E2 E0 F2 C1
    // pext rdx, rsi, rdi -> C4 E2 CA F5 D7 (wait: VEX.LZ.F3.0F38.W1 F5 /r -> pext rdx, rsi, rdi = C4 E2 CA F5 D7)
    let mut mem = MockMem::new();
    mem.load(0x5000, &[0xC4, 0xE2, 0xE0, 0xF2, 0xC1, 0xC4, 0xE2, 0xCA, 0xF5, 0xD7]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x5000;
    cpu.gprs[3] = 0x00FF; // RBX
    cpu.gprs[1] = 0xFF0F; // RCX
    cpu.gprs[6] = 0b1011_0100; // RSI
    cpu.gprs[7] = 0b1100_1010; // RDI (bits 7,6,3,1 -> 1,0,0,0 -> 0b1000 = 8)

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Andn);
    assert_eq!(cpu.gprs[0], 0xFF00);
    assert_eq!(cpu.rflags & rflags::ZF, 0);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Pext);
    assert_eq!(cpu.gprs[2], 0b1000);
}

#[test]
fn test_f16c_vcvtph2ps_and_vcvtps2ph() {
    // vcvtph2ps ymm0, xmm1 -> C4 E2 7D 13 C1
    // vcvtps2ph xmm2, ymm0, 0 -> C4 E3 7D 1D C2 00
    let mut mem = MockMem::new();
    mem.load(0x6000, &[0xC4, 0xE2, 0x7D, 0x13, 0xC1, 0xC4, 0xE3, 0x7D, 0x1D, 0xC2, 0x00]);

    let mut cpu = CpuState::default();
    cpu.rip = 0x6000;
    // 1.0 in f16 = 0x3C00, -2.0 in f16 = 0xC000, 0.5 in f16 = 0x3800
    cpu.ymm[1].set_u16x16([0x3C00, 0xC000, 0x3800, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vcvtph2ps);
    let f = cpu.ymm[0].as_f32x8();
    assert_eq!(f[0], 1.0);
    assert_eq!(f[1], -2.0);
    assert_eq!(f[2], 0.5);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vcvtps2ph);
    let h = cpu.ymm[2].as_u16x16();
    assert_eq!(h[0], 0x3C00);
    assert_eq!(h[1], 0xC000);
    assert_eq!(h[2], 0x3800);
}

#[test]
fn test_rip_relative_vpshufb() {
    // vpshufb ymm0, ymm0, ymmword ptr [rip + 0x10] at 0x8000 (len=9, target=0x8019)
    // C4 E2 7D 00 05 10 00 00 00
    let mut mem = MockMem::new();
    mem.load(0x8000, &[0xC4, 0xE2, 0x7D, 0x00, 0x05, 0x10, 0x00, 0x00, 0x00]);
    let mask: [u8; 32] = [
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        0x80, 0x80, 0x80, 0x80, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    ];
    mem.load(0x8019, &mask);

    let mut cpu = CpuState::default();
    cpu.rip = 0x8000;
    let src: [u8; 32] = core::array::from_fn(|i| i as u8);
    cpu.ymm[0].bytes = src;

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vpshufb);
    assert_eq!(&cpu.ymm[0].bytes[0..4], &[3, 2, 1, 0]);
    assert_eq!(&cpu.ymm[0].bytes[16..20], &[0, 0, 0, 0]);
    assert_eq!(&cpu.ymm[0].bytes[20..24], &[16, 17, 18, 19]);
}

#[test]
fn test_vpgatherdd() {
    // vpgatherdd ymm0, [rbx + ymm1*4], ymm2 -> C4 E2 6D 90 04 8B
    let mut mem = MockMem::new();
    mem.load(0x7000, &[0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8B]);
    for i in 0u32..8 {
        mem.load(0x10000 + (i as u64) * 4, &(100 + i * 11).to_le_bytes());
    }

    let mut cpu = CpuState::default();
    cpu.rip = 0x7000;
    cpu.gprs[3] = 0x10000; // RBX
    cpu.ymm[1].set_i32x8([7, 6, 5, 4, 3, 2, 1, 0]);
    cpu.ymm[2].set_u32x8([0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0]);
    cpu.ymm[0].set_u32x8([999; 8]);

    assert_eq!(emulate_one(&mut cpu, &mut mem).unwrap(), Mnemonic::Vpgatherdd);
    assert_eq!(cpu.ymm[0].as_u32x8(), [177, 999, 155, 999, 133, 999, 111, 999]);
    assert_eq!(cpu.ymm[2].as_u32x8(), [0; 8]);
}
