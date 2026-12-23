use std::ffi::c_void;

use avx2_emu_core::cpu::{CpuState, ProcessMemory};
use avx2_emu_core::emu::emulate_one;
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree, TlsGetValue, TlsSetValue, TLS_OUT_OF_INDEXES};

use crate::telemetry;

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
const CONTEXT_XSTATE_FLAG: u32 = 0x0000_0040;
const XSTATE_AVX: u32 = 2;
const XSTATE_MASK_AVX: u64 = 1u64 << XSTATE_AVX;

type LocateXStateFeatureFn = unsafe extern "system" fn(*mut CONTEXT, u32, *mut u32) -> *mut c_void;
type GetXStateFeaturesMaskFn = unsafe extern "system" fn(*const CONTEXT, *mut u64) -> i32;
type SetXStateFeaturesMaskFn = unsafe extern "system" fn(*mut CONTEXT, u64) -> i32;
static mut LOCATE_XSTATE_FN: Option<LocateXStateFeatureFn> = None;
static mut GET_XSTATE_MASK_FN: Option<GetXStateFeaturesMaskFn> = None;
static mut SET_XSTATE_MASK_FN: Option<SetXStateFeaturesMaskFn> = None;

#[repr(C, align(16))]
struct ThreadState {
    in_handler: bool,
    ymm_hi: [[u8; 16]; 16],
    trace: [(u64, iced_x86::Mnemonic); 64],
    trace_idx: usize,
}

static mut TLS_SLOT: u32 = TLS_OUT_OF_INDEXES;
static mut VEH_HANDLE: *mut c_void = std::ptr::null_mut();

pub unsafe fn install() {
    let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
    if !k32.is_null() {
        if let Some(p) = GetProcAddress(k32, b"LocateXStateFeature\0".as_ptr()) {
            LOCATE_XSTATE_FN = Some(std::mem::transmute(p));
        }
        if let Some(p) = GetProcAddress(k32, b"GetXStateFeaturesMask\0".as_ptr()) {
            GET_XSTATE_MASK_FN = Some(std::mem::transmute(p));
        }
        if let Some(p) = GetProcAddress(k32, b"SetXStateFeaturesMask\0".as_ptr()) {
            SET_XSTATE_MASK_FN = Some(std::mem::transmute(p));
        }
    }
    TLS_SLOT = TlsAlloc();
    VEH_HANDLE = AddVectoredExceptionHandler(1, Some(veh_handler));
}

pub unsafe fn uninstall() {
    if !VEH_HANDLE.is_null() {
        RemoveVectoredExceptionHandler(VEH_HANDLE);
        VEH_HANDLE = std::ptr::null_mut();
    }
    if TLS_SLOT != TLS_OUT_OF_INDEXES {
        TlsFree(TLS_SLOT);
        TLS_SLOT = TLS_OUT_OF_INDEXES;
    }
}

pub unsafe fn cleanup_current_thread() {
    if TLS_SLOT == TLS_OUT_OF_INDEXES {
        return;
    }
    let ptr = TlsGetValue(TLS_SLOT) as *mut ThreadState;
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
        TlsSetValue(TLS_SLOT, std::ptr::null());
    }
}

unsafe fn get_or_alloc_thread_state() -> Option<*mut ThreadState> {
    if TLS_SLOT == TLS_OUT_OF_INDEXES {
        return None;
    }
    let ptr = TlsGetValue(TLS_SLOT) as *mut ThreadState;
    if !ptr.is_null() {
        return Some(ptr);
    }
    let boxed = Box::new(ThreadState {
        in_handler: false,
        ymm_hi: [[0u8; 16]; 16],
        trace: [(0, iced_x86::Mnemonic::INVALID); 64],
        trace_idx: 0,
    });
    let raw = Box::into_raw(boxed);
    TlsSetValue(TLS_SLOT, raw as *const c_void);
    Some(raw)
}

unsafe extern "system" fn veh_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let record = &*(*info).ExceptionRecord;
    if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION {
        let ctx = &*(*info).ContextRecord;
        let kind = if record.NumberParameters >= 1 {
            match record.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "exec",
                _ => "access",
            }
        } else {
            "access"
        };
        let target_addr = if record.NumberParameters >= 2 {
            record.ExceptionInformation[1]
        } else {
            0
        };
        let hex = if kind != "exec" && ctx.Rip > 0x10000 {
            let bytes = std::slice::from_raw_parts(ctx.Rip as *const u8, 12);
            bytes.iter().map(|b| format!("{b:02X} ")).collect::<String>()
        } else {
            String::new()
        };
        telemetry::record_unsupported(
            ctx.Rip,
            &format!("AccessViolation ({kind}) addr=0x{target_addr:X} bytes=[{}]", hex.trim_end()),
        );
        if let Some(tstate_ptr) = get_or_alloc_thread_state() {
            let tstate = &*tstate_ptr;
            dump_trace(ctx, tstate, "AccessViolation", target_addr as u64);
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if record.ExceptionCode == EXCEPTION_BREAKPOINT {
        let ctx = &*(*info).ContextRecord;
        if crate::jit::wait_if_patching(ctx.Rip) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    let Some(tstate_ptr) = get_or_alloc_thread_state() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let tstate = &mut *tstate_ptr;
    if tstate.in_handler {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    tstate.in_handler = true;

    let ctx = &mut *(*info).ContextRecord;
    let fault_rip = ctx.Rip;

    // Race guard: another thread may have JIT-patched `fault_rip` into a trampoline
    // between this thread raising #UD and entering the VEH handler.
    if crate::jit::is_enabled() && crate::jit::is_patched_rip(fault_rip) {
        tstate.in_handler = false;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    let res = emulate_from_context(ctx, &mut tstate.ymm_hi);

    tstate.in_handler = false;

    match res {
        Ok(mnemonic) => {
            tstate.trace[tstate.trace_idx % 64] = (fault_rip, mnemonic);
            tstate.trace_idx = tstate.trace_idx.wrapping_add(1);
            telemetry::record_emulated(ctx.Rip, mnemonic);
            if crate::jit::is_enabled() {
                crate::jit::try_patch_instruction(fault_rip);
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
        Err(e) => {
            // Re-check once in case another thread patched this exact RIP mid-decode.
            if crate::jit::is_enabled() && crate::jit::is_patched_rip(fault_rip) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            telemetry::record_unsupported(ctx.Rip, &format!("{e:?}"));
            dump_trace(ctx, tstate, &format!("{e:?}"), 0);
            EXCEPTION_CONTINUE_SEARCH
        }
    }
}

unsafe fn dump_trace(ctx: &CONTEXT, tstate: &ThreadState, reason: &str, addr: u64) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(r"E:\avx2\last_trace.log")
    {
        let _ = writeln!(f, "CRASH: {reason} RIP=0x{:X} addr=0x{:X}", ctx.Rip, addr);
        let _ = writeln!(
            f,
            "RAX=0x{:X} RCX=0x{:X} RDX=0x{:X} RBX=0x{:X} RSP=0x{:X} RBP=0x{:X} RSI=0x{:X} RDI=0x{:X}",
            ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi
        );
        let _ = writeln!(
            f,
            "R8=0x{:X} R9=0x{:X} R10=0x{:X} R11=0x{:X} R12=0x{:X} R13=0x{:X} R14=0x{:X} R15=0x{:X}",
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15
        );
        let _ = writeln!(f, "Stack [RSP..RSP+0x80]:");
        if ctx.Rsp > 0x10000 {
            let stack = std::slice::from_raw_parts(ctx.Rsp as *const u64, 16);
            for (i, &val) in stack.iter().enumerate() {
                let _ = writeln!(f, "  [RSP+0x{:02X}] = 0x{val:X}", i * 8);
            }
        }
        let _ = writeln!(f, "Last emulated instructions (oldest -> newest):");
        let start = tstate.trace_idx.saturating_sub(64);
        for i in start..tstate.trace_idx {
            let (rip, m) = tstate.trace[i % 64];
            let _ = writeln!(f, "  0x{rip:X}: {m:?}");
        }
        let _ = writeln!(f, "XState diag: ctx_flags=0x{:X}", ctx.ContextFlags);
        if let Some(locate) = LOCATE_XSTATE_FN {
            let mut len = 0u32;
            let ptr = locate(ctx as *const _ as *mut CONTEXT, XSTATE_AVX, &mut len);
            let _ = writeln!(f, "  locate(XSTATE_AVX) = 0x{:X} len={len}", ptr as usize);
        } else {
            let _ = writeln!(f, "  locate fn is None");
        }
    }
}

unsafe fn emulate_from_context(
    ctx: &mut CONTEXT,
    ymm_hi: &mut [[u8; 16]; 16],
) -> Result<iced_x86::Mnemonic, avx2_emu_core::cpu::EmuError> {
    let mut mem = ProcessMemory;
    let mut cpu = CpuState {
        gprs: [
            ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
        ],
        rip: ctx.Rip,
        rflags: ctx.EFlags as u64,
        ymm: [avx2_emu_core::cpu::YmmReg::zero(); 16],
        mxcsr: ctx.MxCsr,
        fs_base: 0,
        gs_base: 0,
    };

    // Fast path: scalar BMI1/BMI2 instructions (VEX map 0F38: F2/F3/F5/F7) never touch XMM/YMM.
    // Skip XState Win32 calls and 1 KiB vector register copying on the hot path.
    let code_bytes = std::slice::from_raw_parts(ctx.Rip as *const u8, 4);
    let is_scalar_bmi = code_bytes[0] == 0xC4
        && (code_bytes[1] & 0x1F) == 2
        && matches!(code_bytes[3], 0xF2 | 0xF3 | 0xF5 | 0xF7);

    if is_scalar_bmi {
        let mnemonic = emulate_one(&mut cpu, &mut mem)?;
        ctx.Rax = cpu.gprs[0];
        ctx.Rcx = cpu.gprs[1];
        ctx.Rdx = cpu.gprs[2];
        ctx.Rbx = cpu.gprs[3];
        ctx.Rsp = cpu.gprs[4];
        ctx.Rbp = cpu.gprs[5];
        ctx.Rsi = cpu.gprs[6];
        ctx.Rdi = cpu.gprs[7];
        ctx.R8 = cpu.gprs[8];
        ctx.R9 = cpu.gprs[9];
        ctx.R10 = cpu.gprs[10];
        ctx.R11 = cpu.gprs[11];
        ctx.R12 = cpu.gprs[12];
        ctx.R13 = cpu.gprs[13];
        ctx.R14 = cpu.gprs[14];
        ctx.R15 = cpu.gprs[15];
        ctx.Rip = cpu.rip;
        ctx.EFlags = cpu.rflags as u32;
        return Ok(mnemonic);
    }

    let xstate_ymm_hi: *mut [u8; 16] = if (ctx.ContextFlags & CONTEXT_XSTATE_FLAG) != 0 {
        if let Some(locate) = LOCATE_XSTATE_FN {
            let mut len = 0u32;
            let ptr = locate(ctx, XSTATE_AVX, &mut len);
            if !ptr.is_null() && len >= 256 {
                ptr as *mut [u8; 16]
            } else {
                std::ptr::null_mut()
            }
        } else {
            std::ptr::null_mut()
        }
    } else {
        std::ptr::null_mut()
    };

    let xmm_regs = &ctx.Anonymous.Anonymous.Xmm0;
    let xmm_slice = std::slice::from_raw_parts(xmm_regs as *const _ as *const [u8; 16], 16);
    let mut xstate_mask = 0u64;
    let avx_active = if !xstate_ymm_hi.is_null() {
        if let Some(get_mask) = GET_XSTATE_MASK_FN {
            get_mask(ctx, &mut xstate_mask);
        }
        (xstate_mask & XSTATE_MASK_AVX) != 0
    } else {
        false
    };
    for i in 0..16 {
        cpu.ymm[i].set_xmm_preserve_upper(xmm_slice[i]);
        if !xstate_ymm_hi.is_null() {
            // If XSTATE_AVX bit is clear in the saved context, hardware YMM upper halves are zero (init state).
            cpu.ymm[i].set_ymm_hi(if avx_active { *xstate_ymm_hi.add(i) } else { [0u8; 16] });
        } else {
            cpu.ymm[i].set_ymm_hi(ymm_hi[i]);
        }
    }

    let mnemonic = emulate_one(&mut cpu, &mut mem)?;

    ctx.Rax = cpu.gprs[0];
    ctx.Rcx = cpu.gprs[1];
    ctx.Rdx = cpu.gprs[2];
    ctx.Rbx = cpu.gprs[3];
    ctx.Rsp = cpu.gprs[4];
    ctx.Rbp = cpu.gprs[5];
    ctx.Rsi = cpu.gprs[6];
    ctx.Rdi = cpu.gprs[7];
    ctx.R8 = cpu.gprs[8];
    ctx.R9 = cpu.gprs[9];
    ctx.R10 = cpu.gprs[10];
    ctx.R11 = cpu.gprs[11];
    ctx.R12 = cpu.gprs[12];
    ctx.R13 = cpu.gprs[13];
    ctx.R14 = cpu.gprs[14];
    ctx.R15 = cpu.gprs[15];
    ctx.Rip = cpu.rip;
    ctx.EFlags = cpu.rflags as u32;
    ctx.MxCsr = cpu.mxcsr;

    let xmm_mut = std::slice::from_raw_parts_mut(&mut ctx.Anonymous.Anonymous.Xmm0 as *mut _ as *mut [u8; 16], 16);
    let mut any_hi_nonzero = false;
    for i in 0..16 {
        xmm_mut[i] = cpu.ymm[i].xmm();
        let hi = cpu.ymm[i].ymm_hi();
        ymm_hi[i] = hi;
        if !xstate_ymm_hi.is_null() {
            *xstate_ymm_hi.add(i) = hi;
            if hi != [0u8; 16] {
                any_hi_nonzero = true;
            }
        }
    }
    if !xstate_ymm_hi.is_null() && (any_hi_nonzero || avx_active) {
        if let Some(set_mask) = SET_XSTATE_MASK_FN {
            set_mask(ctx, xstate_mask | XSTATE_MASK_AVX);
        }
    }

    Ok(mnemonic)
}
