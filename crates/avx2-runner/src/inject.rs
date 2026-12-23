use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, STILL_ACTIVE};
use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualAllocEx, VirtualFreeEx,
    FILE_MAP_READ, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::{
    CreateProcessW, CreateRemoteThread, GetExitCodeProcess, GetExitCodeThread, ResumeThread,
    WaitForSingleObject, CREATE_SUSPENDED, INFINITE, PROCESS_INFORMATION, STARTUPINFOW,
};

pub const TELEMETRY_MAGIC: u32 = 0x4156_5832;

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

#[derive(Clone, Debug, Default)]
pub struct TelemetrySnapshot {
    pub emulated_count: u64,
    pub unsupported_count: u64,
    pub spoofed_checks: u64,
    pub jit_patched_count: u64,
    pub last_rip: u64,
    pub last_mnemonic: String,
    pub last_error: String,
}

pub struct RunningTarget {
    pub pid: u32,
    pub process_handle: HANDLE,
    map_handle: HANDLE,
    map_view: *const EmuTelemetry,
}

unsafe impl Send for RunningTarget {}

impl RunningTarget {
    pub fn poll_exit_code(&self) -> Option<u32> {
        unsafe {
            let mut code = 0u32;
            if GetExitCodeProcess(self.process_handle, &mut code) != 0 && code != STILL_ACTIVE as u32 {
                return Some(code);
            }
            None
        }
    }

    pub fn wait(&self) -> u32 {
        unsafe {
            WaitForSingleObject(self.process_handle, INFINITE);
            let mut code = 0u32;
            GetExitCodeProcess(self.process_handle, &mut code);
            code
        }
    }

    pub fn read_telemetry(&mut self) -> Option<TelemetrySnapshot> {
        unsafe {
            if self.map_view.is_null() {
                let name: Vec<u16> = format!("Local\\Avx2EmuStats_{}\0", self.pid)
                    .encode_utf16()
                    .collect();
                let h = OpenFileMappingW(FILE_MAP_READ, 0, name.as_ptr());
                if !h.is_null() {
                    let view = MapViewOfFile(h, FILE_MAP_READ, 0, 0, std::mem::size_of::<EmuTelemetry>());
                    if !view.Value.is_null() {
                        self.map_handle = h;
                        self.map_view = view.Value as *const EmuTelemetry;
                    } else {
                        CloseHandle(h);
                    }
                }
            }
            if self.map_view.is_null() {
                return None;
            }
            let t = &*self.map_view;
            if t.magic != TELEMETRY_MAGIC {
                return None;
            }
            Some(TelemetrySnapshot {
                emulated_count: t.emulated_count.load(Ordering::Relaxed),
                unsupported_count: t.unsupported_count.load(Ordering::Relaxed),
                spoofed_checks: t.spoofed_checks.load(Ordering::Relaxed),
                jit_patched_count: t.jit_patched_count.load(Ordering::Relaxed),
                last_rip: t.last_rip.load(Ordering::Relaxed),
                last_mnemonic: cstr_to_string(&t.last_mnemonic),
                last_error: cstr_to_string(&t.last_error),
            })
        }
    }
}

impl Drop for RunningTarget {
    fn drop(&mut self) {
        unsafe {
            if !self.map_view.is_null() {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.map_view as *mut c_void,
                });
            }
            if !self.map_handle.is_null() {
                CloseHandle(self.map_handle);
            }
            if !self.process_handle.is_null() {
                CloseHandle(self.process_handle);
            }
        }
    }
}

fn cstr_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn check_pe64(exe_path: &Path) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(exe_path)
        .map_err(|e| format!("Failed to open {}: {e}", exe_path.display()))?;
    let mut dos = [0u8; 64];
    f.read_exact(&mut dos)
        .map_err(|e| format!("Failed to read DOS header: {e}"))?;
    if &dos[0..2] != b"MZ" {
        return Err("Target file is not a valid PE executable (missing MZ header)".into());
    }
    let e_lfanew = i32::from_le_bytes(dos[60..64].try_into().unwrap()) as u64;
    f.seek(SeekFrom::Start(e_lfanew))
        .map_err(|e| format!("Invalid PE header offset: {e}"))?;
    let mut pe = [0u8; 26];
    f.read_exact(&mut pe)
        .map_err(|e| format!("Failed to read PE header: {e}"))?;
    if &pe[0..4] != b"PE\0\0" {
        return Err("Target file is not a valid PE executable (missing PE signature)".into());
    }
    let machine = u16::from_le_bytes(pe[4..6].try_into().unwrap());
    let opt_magic = u16::from_le_bytes(pe[24..26].try_into().unwrap());
    if machine != 0x8664 || opt_magic != 0x020B {
        return Err(format!(
            "Target is not a 64-bit (x64) executable (machine=0x{machine:04X}, magic=0x{opt_magic:04X}). Only 64-bit apps are supported."
        ));
    }
    Ok(())
}

pub fn find_emulator_dll() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let dir = exe.parent().ok_or("no exe parent dir")?;
    let candidate = dir.join("avx2emu.dll");
    if candidate.exists() {
        return Ok(candidate);
    }
    Err(format!(
        "Could not find avx2emu.dll next to {} (expected at {})",
        exe.display(),
        candidate.display()
    ))
}

fn quote_arg(arg: &str) -> String {
    if arg.is_empty() || arg.contains([' ', '\t', '"']) {
        let mut out = String::from("\"");
        let mut backslashes = 0;
        for ch in arg.chars() {
            if ch == '\\' {
                backslashes += 1;
            } else if ch == '"' {
                out.push_str(&"\\".repeat(backslashes * 2 + 1));
                out.push('"');
                backslashes = 0;
            } else {
                out.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                out.push(ch);
            }
        }
        out.push_str(&"\\".repeat(backslashes * 2));
        out.push('"');
        out
    } else {
        arg.to_string()
    }
}

pub fn launch_with_avx2(
    exe_path: &Path,
    args: &[String],
    working_dir: Option<&Path>,
    spoof_features: bool,
    enable_jit: bool,
) -> Result<RunningTarget, String> {
    let dll_path = find_emulator_dll()?;
    if !exe_path.exists() {
        return Err(format!("Target executable not found: {}", exe_path.display()));
    }
    check_pe64(exe_path)?;

    let mut cmd_str = quote_arg(&exe_path.to_string_lossy());
    for a in args {
        cmd_str.push(' ');
        cmd_str.push_str(&quote_arg(a));
    }
    let mut cmd_wide: Vec<u16> = cmd_str.encode_utf16().chain(std::iter::once(0)).collect();

    let cwd_wide: Option<Vec<u16>> = working_dir.map(|p| {
        p.to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect()
    });

    if spoof_features {
        std::env::remove_var("AVX2EMU_NO_SPOOF");
    } else {
        std::env::set_var("AVX2EMU_NO_SPOOF", "1");
    }
    if enable_jit {
        std::env::remove_var("AVX2EMU_NO_JIT");
    } else {
        std::env::set_var("AVX2EMU_NO_JIT", "1");
    }

    unsafe {

        let mut si: STARTUPINFOW = std::mem::zeroed();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = std::mem::zeroed();

        let ok = CreateProcessW(
            std::ptr::null(),
            cmd_wide.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_SUSPENDED,
            std::ptr::null(),
            cwd_wide.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
            &si,
            &mut pi,
        );
        if ok == 0 {
            return Err(format!("CreateProcessW failed (Win32 error {})", GetLastError()));
        }

        if let Err(e) = inject_dll(pi.hProcess, &dll_path) {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            return Err(e);
        }

        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);

        let mut target = RunningTarget {
            pid: pi.dwProcessId,
            process_handle: pi.hProcess,
            map_handle: std::ptr::null_mut(),
            map_view: std::ptr::null(),
        };
        let _ = target.read_telemetry();
        Ok(target)
    }
}

unsafe fn inject_dll(h_process: HANDLE, dll_path: &Path) -> Result<(), String> {
    let dll_wide: Vec<u16> = dll_path
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let byte_len = dll_wide.len() * 2;

    let remote_buf = VirtualAllocEx(
        h_process,
        std::ptr::null(),
        byte_len,
        MEM_COMMIT | MEM_RESERVE,
        PAGE_READWRITE,
    );
    if remote_buf.is_null() {
        return Err(format!("VirtualAllocEx failed (Win32 error {})", GetLastError()));
    }

    let mut written = 0usize;
    let w_ok = WriteProcessMemory(
        h_process,
        remote_buf,
        dll_wide.as_ptr() as *const c_void,
        byte_len,
        &mut written,
    );
    if w_ok == 0 || written != byte_len {
        VirtualFreeEx(h_process, remote_buf, 0, MEM_RELEASE);
        return Err(format!("WriteProcessMemory failed (Win32 error {})", GetLastError()));
    }

    let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
    let load_lib = GetProcAddress(k32, b"LoadLibraryW\0".as_ptr())
        .ok_or_else(|| "GetProcAddress(LoadLibraryW) failed".to_string())?;

    let start_routine: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(load_lib);
    let h_thread = CreateRemoteThread(
        h_process,
        std::ptr::null(),
        0,
        Some(start_routine),
        remote_buf,
        0,
        std::ptr::null_mut(),
    );
    if h_thread.is_null() {
        VirtualFreeEx(h_process, remote_buf, 0, MEM_RELEASE);
        return Err(format!("CreateRemoteThread failed (Win32 error {})", GetLastError()));
    }

    WaitForSingleObject(h_thread, INFINITE);
    let mut exit_code = 0u32;
    GetExitCodeThread(h_thread, &mut exit_code);
    CloseHandle(h_thread);
    VirtualFreeEx(h_process, remote_buf, 0, MEM_RELEASE);
    if exit_code == 0 {
        return Err(format!(
            "Remote LoadLibraryW({}) returned NULL (DLL failed to load in target process)",
            dll_path.display()
        ));
    }
    Ok(())
}
