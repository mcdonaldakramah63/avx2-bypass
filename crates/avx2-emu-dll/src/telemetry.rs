use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;

pub const TELEMETRY_MAGIC: u32 = 0x4156_5832; // "AVX2"
pub const TELEMETRY_VERSION: u32 = 1;

#[repr(C)]
pub struct EmuTelemetry {
    pub magic: u32,
    pub version: u32,
    pub emulated_count: AtomicU64,
    pub unsupported_count: AtomicU64,
    pub spoofed_checks: AtomicU64,
    pub jit_patched_count: AtomicU64,
    pub last_rip: AtomicU64,
    pub spoof_enabled: AtomicU32,
    pub last_mnemonic: [u8; 32],
    pub last_error: [u8; 128],
}

static mut TELEMETRY_PTR: *mut EmuTelemetry = std::ptr::null_mut();
static mut MAPPING_HANDLE: HANDLE = 0 as HANDLE;

pub fn mapping_name_wide(pid: u32) -> Vec<u16> {
    let s = format!("Local\\Avx2EmuStats_{pid}\0");
    s.encode_utf16().collect()
}

pub unsafe fn init(spoof_enabled: bool) {
    let pid = GetCurrentProcessId();
    let name = mapping_name_wide(pid);
    let h = CreateFileMappingW(
        INVALID_HANDLE_VALUE,
        std::ptr::null(),
        PAGE_READWRITE,
        0,
        std::mem::size_of::<EmuTelemetry>() as u32,
        name.as_ptr(),
    );
    if h.is_null() {
        return;
    }
    let view = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, std::mem::size_of::<EmuTelemetry>());
    if view.Value.is_null() {
        CloseHandle(h);
        return;
    }
    MAPPING_HANDLE = h;
    let ptr = view.Value as *mut EmuTelemetry;
    (*ptr).magic = TELEMETRY_MAGIC;
    (*ptr).version = TELEMETRY_VERSION;
    (*ptr).spoof_enabled.store(if spoof_enabled { 1 } else { 0 }, Ordering::Relaxed);
    TELEMETRY_PTR = ptr;
}

pub unsafe fn shutdown() {
    TELEMETRY_PTR = std::ptr::null_mut();
    if !MAPPING_HANDLE.is_null() {
        CloseHandle(MAPPING_HANDLE);
        MAPPING_HANDLE = std::ptr::null_mut();
    }
}

#[inline]
pub fn record_emulated(rip: u64, mnemonic: iced_x86::Mnemonic) {
    unsafe {
        let ptr = TELEMETRY_PTR;
        if ptr.is_null() {
            return;
        }
        let n = (*ptr).emulated_count.fetch_add(1, Ordering::Relaxed);
        // Only format/copy the mnemonic string periodically to keep the hot VEH path fast.
        if (n & 0x3FF) == 0 {
            (*ptr).last_rip.store(rip, Ordering::Relaxed);
            let s = format!("{mnemonic:?}");
            write_cstr(&mut (*ptr).last_mnemonic, s.as_bytes());
        }
    }
}

#[inline]
pub fn record_jit_patch() {
    unsafe {
        let ptr = TELEMETRY_PTR;
        if !ptr.is_null() {
            (*ptr).jit_patched_count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn record_unsupported(rip: u64, msg: &str) {
    unsafe {
        let ptr = TELEMETRY_PTR;
        if ptr.is_null() {
            return;
        }
        (*ptr).unsupported_count.fetch_add(1, Ordering::Relaxed);
        (*ptr).last_rip.store(rip, Ordering::Relaxed);
        write_cstr(&mut (*ptr).last_error, msg.as_bytes());
    }
}

#[inline]
pub fn record_spoof() {
    unsafe {
        let ptr = TELEMETRY_PTR;
        if !ptr.is_null() {
            (*ptr).spoofed_checks.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn write_cstr(dst: &mut [u8], src: &[u8]) {
    let n = src.len().min(dst.len().saturating_sub(1));
    dst[..n].copy_from_slice(&src[..n]);
    dst[n] = 0;
}

#[allow(dead_code)]
fn _unused(_: *const c_void) {}
