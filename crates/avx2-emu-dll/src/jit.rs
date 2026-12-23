use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE,
    MEM_RESERVE, PAGE_EXECUTE_READWRITE,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::telemetry;

const TRAMP_POOL_SIZE: usize = 1024 * 1024; // 1 MiB per near-target slab
const MAX_PATCH_DIST: u64 = 0x7000_0000; // ~1.75 GiB (safely inside ±2 GiB rel32)

static JIT_ENABLED: AtomicBool = AtomicBool::new(true);
static JIT_LOCK: AtomicBool = AtomicBool::new(false);
static ACTIVE_PATCH_RIP: AtomicU64 = AtomicU64::new(0);

pub fn set_enabled(enabled: bool) {
    JIT_ENABLED.store(enabled, Ordering::Relaxed);
}

#[inline]
pub fn is_enabled() -> bool {
    JIT_ENABLED.load(Ordering::Relaxed)
}

struct Slab {
    base: usize,
    offset: usize,
    size: usize,
}

static mut SLABS: *mut Vec<Slab> = std::ptr::null_mut();

struct LockGuard;
impl LockGuard {
    fn acquire() -> Self {
        while JIT_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        Self
    }
}
impl Drop for LockGuard {
    fn drop(&mut self) {
        JIT_LOCK.store(false, Ordering::Release);
    }
}

/// Returns `true` if `rip` was patched to a `jmp rel32` into one of our JIT trampoline slabs.
/// Acquires `JIT_LOCK` so any in-progress patch completes before the caller resumes at `rip`.
pub unsafe fn is_patched_rip(rip: u64) -> bool {
    if !is_enabled() || rip < 0x10000 {
        return false;
    }
    let _guard = LockGuard::acquire();
    let code = std::slice::from_raw_parts(rip as *const u8, 5);
    if code[0] != 0xE9 {
        return false;
    }
    let rel = i32::from_le_bytes([code[1], code[2], code[3], code[4]]) as i64;
    let target = (rip + 5).wrapping_add(rel as u64) as usize;
    if SLABS.is_null() {
        return false;
    }
    let slabs = &*SLABS;
    slabs.iter().any(|s| target >= s.base && target < s.base + s.offset)
}

/// Returns `true` if `rip` is currently being patched (byte 0 temporarily set to `0xCC`).
/// Blocks briefly until the patch finishes so the caller can safely resume at `rip`.
pub unsafe fn wait_if_patching(rip: u64) -> bool {
    if rip < 0x10000 {
        return false;
    }
    if ACTIVE_PATCH_RIP.load(Ordering::Acquire) == rip {
        let _guard = LockGuard::acquire();
        return true;
    }
    is_patched_rip(rip)
}

/// Attempts to JIT-patch the faulting instruction at `rip` into a native x86-64 / AVX1
/// trampoline so future executions skip the VEH entirely.
pub unsafe fn try_patch_instruction(rip: u64) -> bool {
    if !is_enabled() || rip < 0x10000 {
        return false;
    }

    let code = std::slice::from_raw_parts(rip as *const u8, 15);
    // Already patched by another thread?
    if code[0] == 0xE9 {
        return false;
    }

    let mut decoder = Decoder::with_ip(64, code, rip, DecoderOptions::NONE);
    let instr = decoder.decode();
    if instr.is_invalid() || instr.len() < 5 {
        return false;
    }

    let _guard = LockGuard::acquire();

    // Re-check under lock
    if *(rip as *const u8) == 0xE9 {
        return false;
    }

    let mut body = Vec::with_capacity(32);
    if !emit_replacement(&instr, &mut body) {
        return false;
    }

    // Reserve body + 5-byte jmp rel32 back to next_ip
    let total_len = body.len() + 5;
    let Some(tramp_addr) = alloc_near(rip, total_len) else {
        return false;
    };

    let next_ip = instr.next_ip();
    let back_src_next = (tramp_addr as u64) + (body.len() as u64) + 5;
    let back_rel = next_ip.wrapping_sub(back_src_next) as i64;
    if back_rel < i32::MIN as i64 || back_rel > i32::MAX as i64 {
        return false;
    }

    body.push(0xE9);
    body.extend_from_slice(&(back_rel as i32).to_le_bytes());

    let entry_rel = (tramp_addr as u64).wrapping_sub(rip + 5) as i64;
    if entry_rel < i32::MIN as i64 || entry_rel > i32::MAX as i64 {
        return false;
    }

    // 1. Write trampoline and flush its icache first.
    std::ptr::copy_nonoverlapping(body.as_ptr(), tramp_addr as *mut u8, body.len());
    FlushInstructionCache(GetCurrentProcess(), tramp_addr as *const c_void, body.len());

    // 2. Patch the faulting instruction with `jmp rel32` + NOP padding.
    let mut old_prot = 0u32;
    if VirtualProtect(
        rip as *const c_void,
        instr.len(),
        PAGE_EXECUTE_READWRITE,
        &mut old_prot,
    ) == 0
    {
        return false;
    }

    let mut patch = [0x90u8; 15];
    patch[0] = 0xE9;
    patch[1..5].copy_from_slice(&(entry_rel as i32).to_le_bytes());

    let instr_len = instr.len();
    let aligned = rip & !7u64;
    let offset_in_qword = (rip - aligned) as usize;

    if offset_in_qword + 5 <= 8 {
        // Fast, tear-free path: the entire 5-byte `jmp rel32` fits inside one aligned 8-byte word.
        let qptr = &*(aligned as *const AtomicU64);
        let mut word = qptr.load(Ordering::Relaxed).to_le_bytes();
        let copy_len = instr_len.min(8 - offset_in_qword);
        word[offset_in_qword..offset_in_qword + copy_len].copy_from_slice(&patch[..copy_len]);
        qptr.store(u64::from_le_bytes(word), Ordering::Release);
        // Any remaining NOP bytes past the 8-byte boundary are unreachable after the jmp.
        if instr_len > copy_len {
            std::ptr::copy_nonoverlapping(
                patch.as_ptr().add(copy_len),
                (rip + copy_len as u64) as *mut u8,
                instr_len - copy_len,
            );
        }
    } else {
        // Cross-boundary path: park byte 0 with INT3 (`0xCC`), write bytes 1..len,
        // then publish `0xE9` atomically. Threads hitting `0xCC` retry via VEH.
        ACTIVE_PATCH_RIP.store(rip, Ordering::Release);
        let b0 = &*(rip as *const AtomicU8);
        b0.store(0xCC, Ordering::SeqCst);
        std::ptr::copy_nonoverlapping(
            patch.as_ptr().add(1),
            (rip + 1) as *mut u8,
            instr_len - 1,
        );
        b0.store(0xE9, Ordering::SeqCst);
        ACTIVE_PATCH_RIP.store(0, Ordering::Release);
    }

    let mut dummy = 0u32;
    VirtualProtect(rip as *const c_void, instr_len, old_prot, &mut dummy);
    FlushInstructionCache(GetCurrentProcess(), rip as *const c_void, instr_len);

    telemetry::record_jit_patch();
    true
}

unsafe fn alloc_near(target: u64, size: usize) -> Option<usize> {
    if SLABS.is_null() {
        SLABS = Box::into_raw(Box::new(Vec::new()));
    }
    let slabs = &mut *SLABS;
    let aligned = (size + 15) & !15;

    for s in slabs.iter_mut() {
        if s.offset + aligned <= s.size {
            let addr = s.base + s.offset;
            let dist = (addr as u64).abs_diff(target);
            if dist < MAX_PATCH_DIST {
                s.offset += aligned;
                return Some(addr);
            }
        }
    }

    // Allocate a new slab near `target` using VirtualQuery.
    let alloc_size = TRAMP_POOL_SIZE.max((aligned + 0xFFFF) & !0xFFFF);
    let min_addr = target.saturating_sub(MAX_PATCH_DIST) & !0xFFFF;
    let max_addr = target.saturating_add(MAX_PATCH_DIST);

    let mut cursor = min_addr;
    while cursor < max_addr {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let ret = VirtualQuery(
            cursor as *const c_void,
            &mut mbi,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        );
        if ret == 0 {
            break;
        }
        let region_base = mbi.BaseAddress as u64;
        let region_end = region_base.saturating_add(mbi.RegionSize as u64);
        if mbi.State == MEM_FREE {
            let cand = (region_base.max(min_addr) + 0xFFFF) & !0xFFFF;
            if cand + alloc_size as u64 <= region_end && cand.abs_diff(target) < MAX_PATCH_DIST {
                let p = VirtualAlloc(
                    cand as *const c_void,
                    alloc_size,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                );
                if !p.is_null() {
                    let base = p as usize;
                    slabs.push(Slab {
                        base,
                        offset: aligned,
                        size: alloc_size,
                    });
                    return Some(base);
                }
            }
        }
        if region_end <= cursor {
            break;
        }
        cursor = region_end;
    }

    None
}

fn emit_replacement(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    match instr.mnemonic() {
        Mnemonic::Andn => emit_andn(instr, buf),
        Mnemonic::Shlx => emit_shiftx(instr, buf, 4), // /4 = SHL
        Mnemonic::Shrx => emit_shiftx(instr, buf, 5), // /5 = SHR
        Mnemonic::Sarx => emit_shiftx(instr, buf, 7), // /7 = SAR
        Mnemonic::Vbroadcastss | Mnemonic::Vpbroadcastd => emit_broadcast32(instr, buf),
        Mnemonic::Vbroadcastsd | Mnemonic::Vpbroadcastq => emit_broadcast64(instr, buf),
        _ => false,
    }
}

fn gpr_info(reg: Register) -> Option<(u8, bool)> {
    match reg {
        Register::RAX => Some((0, true)),
        Register::RCX => Some((1, true)),
        Register::RDX => Some((2, true)),
        Register::RBX => Some((3, true)),
        Register::RSP => Some((4, true)),
        Register::RBP => Some((5, true)),
        Register::RSI => Some((6, true)),
        Register::RDI => Some((7, true)),
        Register::R8 => Some((8, true)),
        Register::R9 => Some((9, true)),
        Register::R10 => Some((10, true)),
        Register::R11 => Some((11, true)),
        Register::R12 => Some((12, true)),
        Register::R13 => Some((13, true)),
        Register::R14 => Some((14, true)),
        Register::R15 => Some((15, true)),
        Register::EAX => Some((0, false)),
        Register::ECX => Some((1, false)),
        Register::EDX => Some((2, false)),
        Register::EBX => Some((3, false)),
        Register::ESP => Some((4, false)),
        Register::EBP => Some((5, false)),
        Register::ESI => Some((6, false)),
        Register::EDI => Some((7, false)),
        Register::R8D => Some((8, false)),
        Register::R9D => Some((9, false)),
        Register::R10D => Some((10, false)),
        Register::R11D => Some((11, false)),
        Register::R12D => Some((12, false)),
        Register::R13D => Some((13, false)),
        Register::R14D => Some((14, false)),
        Register::R15D => Some((15, false)),
        _ => None,
    }
}

fn vec_info(reg: Register) -> Option<(u8, bool)> {
    let v = match reg {
        Register::XMM0 => (0, false),
        Register::XMM1 => (1, false),
        Register::XMM2 => (2, false),
        Register::XMM3 => (3, false),
        Register::XMM4 => (4, false),
        Register::XMM5 => (5, false),
        Register::XMM6 => (6, false),
        Register::XMM7 => (7, false),
        Register::XMM8 => (8, false),
        Register::XMM9 => (9, false),
        Register::XMM10 => (10, false),
        Register::XMM11 => (11, false),
        Register::XMM12 => (12, false),
        Register::XMM13 => (13, false),
        Register::XMM14 => (14, false),
        Register::XMM15 => (15, false),
        Register::YMM0 => (0, true),
        Register::YMM1 => (1, true),
        Register::YMM2 => (2, true),
        Register::YMM3 => (3, true),
        Register::YMM4 => (4, true),
        Register::YMM5 => (5, true),
        Register::YMM6 => (6, true),
        Register::YMM7 => (7, true),
        Register::YMM8 => (8, true),
        Register::YMM9 => (9, true),
        Register::YMM10 => (10, true),
        Register::YMM11 => (11, true),
        Register::YMM12 => (12, true),
        Register::YMM13 => (13, true),
        Register::YMM14 => (14, true),
        Register::YMM15 => (15, true),
        _ => return None,
    };
    Some(v)
}

fn pick_scratch(exclude: &[u8]) -> Option<u8> {
    for &cand in &[0u8, 1, 2, 3, 6, 7, 8, 9, 10, 11] {
        if !exclude.contains(&cand) {
            return Some(cand);
        }
    }
    None
}

fn emit_push(buf: &mut Vec<u8>, r: u8) {
    if r >= 8 {
        buf.push(0x41);
    }
    buf.push(0x50 + (r & 7));
}

fn emit_pop(buf: &mut Vec<u8>, r: u8) {
    if r >= 8 {
        buf.push(0x41);
    }
    buf.push(0x58 + (r & 7));
}

fn emit_mov_rr(buf: &mut Vec<u8>, dst: u8, src: u8, is_64: bool) {
    if dst == src && is_64 {
        return;
    }
    let rex = (if is_64 { 0x48 } else { 0x40 }) | ((src >> 3) << 2) | (dst >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

fn emit_not_r(buf: &mut Vec<u8>, r: u8, is_64: bool) {
    let rex = (if is_64 { 0x48 } else { 0x40 }) | (r >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0xF7, 0xD0 | (r & 7)]);
}

#[allow(dead_code)]
fn emit_neg_r(buf: &mut Vec<u8>, r: u8, is_64: bool) {
    let rex = (if is_64 { 0x48 } else { 0x40 }) | (r >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0xF7, 0xD8 | (r & 7)]);
}

#[allow(dead_code)]
fn emit_dec_r(buf: &mut Vec<u8>, r: u8, is_64: bool) {
    let rex = (if is_64 { 0x48 } else { 0x40 }) | (r >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0xFF, 0xC8 | (r & 7)]);
}

fn emit_and_rr(buf: &mut Vec<u8>, dst: u8, src: u8, is_64: bool) {
    let rex = (if is_64 { 0x48 } else { 0x40 }) | ((src >> 3) << 2) | (dst >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0x21, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

#[allow(dead_code)]
fn emit_xor_rr(buf: &mut Vec<u8>, dst: u8, src: u8, is_64: bool) {
    let rex = (if is_64 { 0x48 } else { 0x40 }) | ((src >> 3) << 2) | (dst >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0x31, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

fn emit_mov_rsp_disp8_store(buf: &mut Vec<u8>, disp: u8, src: u8) {
    // mov [rsp + disp], src (64-bit)
    let rex = 0x48 | ((src >> 3) << 2);
    buf.extend_from_slice(&[rex, 0x89, 0x44 | ((src & 7) << 3), 0x24, disp]);
}

/// Emits 3-byte VEX register-register encoding:
///   map: 1=0F, 2=0F38, 3=0F3A
///   pp:  0=none, 1=66, 2=F3, 3=F2
fn emit_vex3_rr(
    buf: &mut Vec<u8>,
    map: u8,
    w: u8,
    vvvv: u8,
    l: u8,
    pp: u8,
    opcode: u8,
    reg: u8,
    rm: u8,
) {
    let r_inv = if reg >= 8 { 0 } else { 1 };
    let x_inv = 1u8;
    let b_inv = if rm >= 8 { 0 } else { 1 };
    let b1 = (r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (map & 0x1F);
    let b2 = ((w & 1) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
    let modrm = 0xC0 | ((reg & 7) << 3) | (rm & 7);
    buf.extend_from_slice(&[0xC4, b1, b2, opcode, modrm]);
}

/// andn dst, src1, src2 / [mem]  ==>  dst = (!src1) & src2  (sets SF, ZF; clears OF, CF)
fn emit_andn(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_64)), Some((src1, _))) = (
        gpr_info(instr.op_register(0)),
        gpr_info(instr.op_register(1)),
    ) else {
        return false;
    };
    if dst == 4 || src1 == 4 {
        return false;
    }

    match instr.op_kind(2) {
        OpKind::Register => {
            let Some((src2, _)) = gpr_info(instr.op_register(2)) else {
                return false;
            };
            if src2 == 4 {
                return false;
            }
            let Some(tmp) = pick_scratch(&[dst, src1, src2]) else {
                return false;
            };
            emit_push(buf, tmp);
            emit_mov_rr(buf, tmp, src1, is_64);
            emit_not_r(buf, tmp, is_64);
            emit_and_rr(buf, tmp, src2, is_64); // sets SF, ZF, clears OF, CF
            emit_mov_rr(buf, dst, tmp, is_64); // preserves flags
            emit_pop(buf, tmp); // preserves flags
            true
        }
        OpKind::Memory => emit_andn_mem(instr, buf, dst, src1, is_64),
        _ => false,
    }
}

fn emit_andn_mem(instr: &Instruction, buf: &mut Vec<u8>, dst: u8, src1: u8, is_64: bool) -> bool {
    let base_reg = instr.memory_base();
    let idx_reg = instr.memory_index();
    // Skip RIP/EIP-relative and RSP-based memory operands for simplicity & safety.
    if matches!(base_reg, Register::RIP | Register::EIP | Register::RSP | Register::ESP)
        || matches!(idx_reg, Register::RSP | Register::ESP)
        || instr.segment_prefix() != Register::None
    {
        return false;
    }
    let base = if base_reg == Register::None {
        None
    } else if let Some((b, true)) = gpr_info(base_reg) {
        Some(b)
    } else {
        return false;
    };
    let idx = if idx_reg == Register::None {
        None
    } else if let Some((i, true)) = gpr_info(idx_reg) {
        Some(i)
    } else {
        return false;
    };
    let scale = instr.memory_index_scale();
    let ss = match scale {
        1 => 0u8,
        2 => 1u8,
        4 => 2u8,
        8 => 3u8,
        _ => return false,
    };
    let disp = instr.memory_displacement64() as i64;
    if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
        return false;
    }
    let disp32 = disp as i32;

    let mut excl = vec![dst, src1];
    if let Some(b) = base {
        excl.push(b);
    }
    if let Some(i) = idx {
        excl.push(i);
    }
    let Some(tmp) = pick_scratch(&excl) else {
        return false;
    };

    emit_push(buf, tmp);
    emit_mov_rr(buf, tmp, src1, is_64);
    emit_not_r(buf, tmp, is_64);

    // and tmp, [base + idx*scale + disp]  (opcode 0x23 /r)
    let rex_w = if is_64 { 0x08 } else { 0x00 };
    let rex_r = (tmp >> 3) << 2;
    let rex_x = idx.map_or(0, |i| (i >> 3) << 1);
    let rex_b = base.map_or(0, |b| b >> 3);
    let rex = 0x40 | rex_w | rex_r | rex_x | rex_b;
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.push(0x23);

    match (base, idx) {
        (None, None) => {
            // [disp32]
            buf.push(((tmp & 7) << 3) | 4);
            buf.push(0x25);
            buf.extend_from_slice(&disp32.to_le_bytes());
        }
        (Some(b), None) => {
            let need_sib = (b & 7) == 4; // R12
            let use_disp8 = disp32 >= -128 && disp32 <= 127;
            let force_disp = disp32 != 0 || (b & 7) == 5; // RBP/R13
            let mod_bits = if !force_disp {
                0x00
            } else if use_disp8 {
                0x40
            } else {
                0x80
            };
            let rm = if need_sib { 4 } else { b & 7 };
            buf.push(mod_bits | ((tmp & 7) << 3) | rm);
            if need_sib {
                buf.push(0x20 | (b & 7));
            }
            if mod_bits == 0x40 {
                buf.push(disp32 as i8 as u8);
            } else if mod_bits == 0x80 {
                buf.extend_from_slice(&disp32.to_le_bytes());
            }
        }
        (None, Some(i)) => {
            // [idx*scale + disp32]
            buf.push(((tmp & 7) << 3) | 4);
            buf.push((ss << 6) | ((i & 7) << 3) | 5);
            buf.extend_from_slice(&disp32.to_le_bytes());
        }
        (Some(b), Some(i)) => {
            let use_disp8 = disp32 >= -128 && disp32 <= 127;
            let force_disp = disp32 != 0 || (b & 7) == 5;
            let mod_bits = if !force_disp {
                0x00
            } else if use_disp8 {
                0x40
            } else {
                0x80
            };
            buf.push(mod_bits | ((tmp & 7) << 3) | 4);
            buf.push((ss << 6) | ((i & 7) << 3) | (b & 7));
            if mod_bits == 0x40 {
                buf.push(disp32 as i8 as u8);
            } else if mod_bits == 0x80 {
                buf.extend_from_slice(&disp32.to_le_bytes());
            }
        }
    }

    emit_mov_rr(buf, dst, tmp, is_64); // preserves flags
    emit_pop(buf, tmp); // preserves flags
    true
}

/// shlx/shrx/sarx dst, src, cnt  ==>  flags completely preserved!
/// `ext`: 4 = SHL, 5 = SHR, 7 = SAR
fn emit_shiftx(instr: &Instruction, buf: &mut Vec<u8>, ext: u8) -> bool {
    if instr.op_kind(0) != OpKind::Register
        || instr.op_kind(1) != OpKind::Register
        || instr.op_kind(2) != OpKind::Register
    {
        return false;
    }
    let (Some((dst, is_64)), Some((src, _)), Some((cnt, _))) = (
        gpr_info(instr.op_register(0)),
        gpr_info(instr.op_register(1)),
        gpr_info(instr.op_register(2)),
    ) else {
        return false;
    };
    if dst == 4 || src == 4 || cnt == 4 {
        return false;
    }
    // Never pick RCX (1) as tmp since shift-by-CL uses RCX.
    let Some(tmp) = pick_scratch(&[dst, src, cnt, 1]) else {
        return false;
    };

    buf.push(0x9C); // pushfq
    emit_push(buf, 1); // push rcx
    emit_push(buf, tmp); // push tmp

    emit_mov_rr(buf, tmp, src, is_64);
    if cnt != 1 {
        emit_mov_rr(buf, 1, cnt, true);
    }

    // shl/shr/sar tmp, cl  (D3 /ext)
    let rex = (if is_64 { 0x48 } else { 0x40 }) | (tmp >> 3);
    if rex != 0x40 {
        buf.push(rex);
    }
    buf.extend_from_slice(&[0xD3, 0xC0 | ((ext & 7) << 3) | (tmp & 7)]);

    if dst == 1 {
        // Write into saved RCX slot at [rsp+8] so pop rcx commits the new value.
        emit_mov_rsp_disp8_store(buf, 8, tmp);
    } else {
        emit_mov_rr(buf, dst, tmp, is_64);
    }

    emit_pop(buf, tmp);
    emit_pop(buf, 1);
    buf.push(0x9D); // popfq
    true
}

/// blsr dst, src  ==>  dst = src & (src - 1), ZF/SF from dst, CF=(src==0), OF=0
#[allow(dead_code)]
fn emit_blsr(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_64)), Some((src, _))) = (
        gpr_info(instr.op_register(0)),
        gpr_info(instr.op_register(1)),
    ) else {
        return false;
    };
    if dst == 4 || src == 4 {
        return false;
    }
    let Some(t1) = pick_scratch(&[dst, src]) else {
        return false;
    };
    let Some(t2) = pick_scratch(&[dst, src, t1]) else {
        return false;
    };
    emit_push(buf, t1);
    emit_push(buf, t2);
    emit_mov_rr(buf, t1, src, is_64);
    emit_mov_rr(buf, t2, src, is_64);
    emit_dec_r(buf, t2, is_64);
    emit_and_rr(buf, t1, t2, is_64); // sets ZF/SF, clears CF/OF
    emit_mov_rr(buf, dst, t1, is_64);
    emit_pop(buf, t2);
    emit_pop(buf, t1);
    true
}

/// blsi dst, src  ==>  dst = src & (-src), ZF/SF from dst, CF=(src!=0), OF=0
#[allow(dead_code)]
fn emit_blsi(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_64)), Some((src, _))) = (
        gpr_info(instr.op_register(0)),
        gpr_info(instr.op_register(1)),
    ) else {
        return false;
    };
    if dst == 4 || src == 4 {
        return false;
    }
    let Some(t1) = pick_scratch(&[dst, src]) else {
        return false;
    };
    let Some(t2) = pick_scratch(&[dst, src, t1]) else {
        return false;
    };
    emit_push(buf, t1);
    emit_push(buf, t2);
    emit_mov_rr(buf, t1, src, is_64);
    emit_mov_rr(buf, t2, src, is_64);
    emit_neg_r(buf, t2, is_64);
    emit_and_rr(buf, t1, t2, is_64);
    emit_mov_rr(buf, dst, t1, is_64);
    emit_pop(buf, t2);
    emit_pop(buf, t1);
    true
}

/// blsmsk dst, src  ==>  dst = src ^ (src - 1)
#[allow(dead_code)]
fn emit_blsmsk(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_64)), Some((src, _))) = (
        gpr_info(instr.op_register(0)),
        gpr_info(instr.op_register(1)),
    ) else {
        return false;
    };
    if dst == 4 || src == 4 {
        return false;
    }
    let Some(t1) = pick_scratch(&[dst, src]) else {
        return false;
    };
    let Some(t2) = pick_scratch(&[dst, src, t1]) else {
        return false;
    };
    emit_push(buf, t1);
    emit_push(buf, t2);
    emit_mov_rr(buf, t1, src, is_64);
    emit_mov_rr(buf, t2, src, is_64);
    emit_dec_r(buf, t2, is_64);
    emit_xor_rr(buf, t1, t2, is_64);
    emit_mov_rr(buf, dst, t1, is_64);
    emit_pop(buf, t2);
    emit_pop(buf, t1);
    true
}

/// vbroadcastss / vpbroadcastd reg, xmm  ==>  pure AVX1 (vshufps + optional vinsertf128)
fn emit_broadcast32(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_256)), Some((src, _))) = (
        vec_info(instr.op_register(0)),
        vec_info(instr.op_register(1)),
    ) else {
        return false;
    };
    // vshufps xmmD, xmmS, xmmS, 0x00  (AVX1)
    emit_vex3_rr(buf, 1, 0, src, 0, 0, 0xC6, dst, src);
    buf.push(0x00);
    if is_256 {
        // vinsertf128 ymmD, ymmD, xmmD, 0x01  (AVX1)
        emit_vex3_rr(buf, 3, 0, dst, 1, 1, 0x18, dst, dst);
        buf.push(0x01);
    }
    true
}

/// vbroadcastsd / vpbroadcastq reg, xmm  ==>  pure AVX1 (vmovddup + optional vinsertf128)
fn emit_broadcast64(instr: &Instruction, buf: &mut Vec<u8>) -> bool {
    if instr.op_kind(0) != OpKind::Register || instr.op_kind(1) != OpKind::Register {
        return false;
    }
    let (Some((dst, is_256)), Some((src, _))) = (
        vec_info(instr.op_register(0)),
        vec_info(instr.op_register(1)),
    ) else {
        return false;
    };
    // vmovddup xmmD, xmmS  (AVX1)
    emit_vex3_rr(buf, 1, 0, 0, 0, 3, 0x12, dst, src);
    if is_256 {
        // vinsertf128 ymmD, ymmD, xmmD, 0x01  (AVX1)
        emit_vex3_rr(buf, 3, 0, dst, 1, 1, 0x18, dst, dst);
        buf.push(0x01);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

    fn decode_all(bytes: &[u8]) -> Vec<String> {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE);
        let mut formatter = IntelFormatter::new();
        let mut out = Vec::new();
        let mut instr = Instruction::default();
        while decoder.can_decode() {
            decoder.decode_out(&mut instr);
            assert!(!instr.is_invalid(), "invalid emitted instruction in {bytes:02X?}");
            let mut s = String::new();
            formatter.format(&instr, &mut s);
            out.push(s);
        }
        out
    }

    fn emit_from_bytes(src: &[u8]) -> Vec<String> {
        let mut dec = Decoder::with_ip(64, src, 0x14000_0000, DecoderOptions::NONE);
        let instr = dec.decode();
        let mut body = Vec::new();
        assert!(emit_replacement(&instr, &mut body), "failed to emit for {instr}");
        decode_all(&body)
    }

    #[test]
    fn test_emit_andn_rr() {
        // andn r15, rax, rdx -> C4 62 F8 F2 FA
        let out = emit_from_bytes(&[0xC4, 0x62, 0xF8, 0xF2, 0xFA]);
        assert!(out.iter().any(|s| s.starts_with("not ")));
        assert!(out.iter().any(|s| s.starts_with("and ")));
    }

    #[test]
    fn test_emit_andn_mem_disp32() {
        // andn rdi, r13, qword ptr [r14+0x26D8] -> C4 C2 90 F2 BE D8 26 00 00
        let out = emit_from_bytes(&[0xC4, 0xC2, 0x90, 0xF2, 0xBE, 0xD8, 0x26, 0x00, 0x00]);
        assert!(out.iter().any(|s| s.contains("r14+26D8h")), "got {out:?}");
    }

    #[test]
    fn test_emit_shlx_rcx_dst() {
        // shlx rcx, rax, rdx -> C4 E2 E9 F7 C8
        let out = emit_from_bytes(&[0xC4, 0xE2, 0xE9, 0xF7, 0xC8]);
        assert!(out.iter().any(|s| s.starts_with("shl ") && s.ends_with(",cl")), "got {out:?}");
        assert!(out.iter().any(|s| s.contains("[rsp+8]")), "got {out:?}");
    }

    #[test]
    fn test_emit_vbroadcastss_and_vpbroadcastq() {
        // vbroadcastss xmm11, xmm11 -> C4 42 79 18 DB
        let out1 = emit_from_bytes(&[0xC4, 0x42, 0x79, 0x18, 0xDB]);
        assert_eq!(out1, vec!["vshufps xmm11,xmm11,xmm11,0"]);

        // vpbroadcastq ymm0, xmm0 -> C4 E2 7D 59 C0
        let out2 = emit_from_bytes(&[0xC4, 0xE2, 0x7D, 0x59, 0xC0]);
        assert_eq!(out2, vec!["vmovddup xmm0,xmm0", "vinsertf128 ymm0,ymm0,xmm0,1"]);
    }
}
