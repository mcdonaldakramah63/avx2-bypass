use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::IMAGE_NT_HEADERS64;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};

use crate::telemetry;

const PF_AVX_INSTRUCTIONS_AVAILABLE: u32 = 39;
const PF_AVX2_INSTRUCTIONS_AVAILABLE: u32 = 40;
const XSTATE_MASK_AVX: u64 = 0x4;

static ORIG_IS_PROC_FEATURE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_XSTATE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn hooked_is_processor_feature_present(feature: u32) -> i32 {
    if feature == PF_AVX_INSTRUCTIONS_AVAILABLE || feature == PF_AVX2_INSTRUCTIONS_AVAILABLE {
        telemetry::record_spoof();
        return 1;
    }
    let orig = ORIG_IS_PROC_FEATURE.load(Ordering::Relaxed);
    if orig != 0 {
        let f: unsafe extern "system" fn(u32) -> i32 = std::mem::transmute(orig);
        return f(feature);
    }
    0
}

unsafe extern "system" fn hooked_get_enabled_xstate_features() -> u64 {
    telemetry::record_spoof();
    let orig = ORIG_GET_XSTATE.load(Ordering::Relaxed);
    let base = if orig != 0 {
        let f: unsafe extern "system" fn() -> u64 = std::mem::transmute(orig);
        f()
    } else {
        0
    };
    base | XSTATE_MASK_AVX
}

#[repr(C)]
struct ImageDosHeader {
    e_magic: u16,
    _pad: [u8; 58],
    e_lfanew: i32,
}

#[repr(C)]
struct ImageImportDescriptor {
    original_first_thunk: u32,
    time_date_stamp: u32,
    forwarder_chain: u32,
    name: u32,
    first_thunk: u32,
}

pub unsafe fn install_iat_hooks() {
    let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
    if !k32.is_null() {
        if let Some(p) = GetProcAddress(k32, b"IsProcessorFeaturePresent\0".as_ptr()) {
            ORIG_IS_PROC_FEATURE.store(p as usize, Ordering::Relaxed);
        }
        if let Some(p) = GetProcAddress(k32, b"GetEnabledXStateFeatures\0".as_ptr()) {
            ORIG_GET_XSTATE.store(p as usize, Ordering::Relaxed);
        }
    }

    // Patch only the main executable IAT inside DllMain (avoids CreateToolhelp32Snapshot under loader lock).
    let main_base = GetModuleHandleW(std::ptr::null()) as usize;
    if main_base != 0 {
        patch_module_iat(main_base);
    }
}

unsafe fn patch_module_iat(base: usize) {
    let dos = &*(base as *const ImageDosHeader);
    if dos.e_magic != 0x5A4D {
        return;
    }
    let nt = &*((base + dos.e_lfanew as usize) as *const IMAGE_NT_HEADERS64);
    if nt.Signature != 0x0000_4550
        || nt.FileHeader.Machine != 0x8664
        || nt.OptionalHeader.Magic != 0x020B
        || nt.OptionalHeader.NumberOfRvaAndSizes <= 1
    {
        return;
    }
    // DataDirectory[1] = IMAGE_DIRECTORY_ENTRY_IMPORT
    let import_dir = nt.OptionalHeader.DataDirectory[1];
    if import_dir.VirtualAddress == 0 || import_dir.Size == 0 {
        return;
    }

    // Skip IAT entries that lack an OriginalFirstThunk (INT), since FirstThunk may already hold bound VAs.
    let img_size = nt.OptionalHeader.SizeOfImage as u64;
    let mut desc = (base + import_dir.VirtualAddress as usize) as *const ImageImportDescriptor;
    while (*desc).name != 0 && (*desc).first_thunk != 0 {
        if (*desc).original_first_thunk == 0 {
            desc = desc.add(1);
            continue;
        }
        let mut oft = (base + (*desc).original_first_thunk as usize) as *const u64;
        let mut ft = (base + (*desc).first_thunk as usize) as *mut usize;

        while *oft != 0 {
            let thunk_val = *oft;
            // Skip ordinal imports (bit 63 set) and any out-of-image RVA
            if (thunk_val & (1u64 << 63)) == 0 && thunk_val + 2 < img_size {
                let name_ptr = (base + thunk_val as usize + 2) as *const i8;
                if let Ok(name) = CStr::from_ptr(name_ptr).to_str() {
                    let replacement = match name {
                        "IsProcessorFeaturePresent" => Some(hooked_is_processor_feature_present as *const () as usize),
                        "GetEnabledXStateFeatures" => Some(hooked_get_enabled_xstate_features as *const () as usize),
                        _ => None,
                    };
                    if let Some(new_fn) = replacement {
                        let mut old_prot = 0u32;
                        if VirtualProtect(
                            ft as *const c_void,
                            std::mem::size_of::<usize>(),
                            PAGE_EXECUTE_READWRITE,
                            &mut old_prot,
                        ) != 0
                        {
                            *ft = new_fn;
                            let _ = VirtualProtect(
                                ft as *const c_void,
                                std::mem::size_of::<usize>(),
                                old_prot,
                                &mut old_prot,
                            );
                        }
                    }
                }
            }
            oft = oft.add(1);
            ft = ft.add(1);
        }

        desc = desc.add(1);
    }
}
