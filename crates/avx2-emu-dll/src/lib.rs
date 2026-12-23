#![allow(non_snake_case)]

mod hooks;
mod jit;
mod telemetry;
mod veh;

use std::ffi::c_void;

const DLL_PROCESS_ATTACH: u32 = 1;
const DLL_THREAD_DETACH: u32 = 3;
const DLL_PROCESS_DETACH: u32 = 0;

#[no_mangle]
pub unsafe extern "system" fn DllMain(
    _hinst: *mut c_void,
    reason: u32,
    _reserved: *mut c_void,
) -> i32 {
    match reason {
        DLL_PROCESS_ATTACH => {
            let spoof = std::env::var_os("AVX2EMU_NO_SPOOF").is_none();
            let jit = std::env::var_os("AVX2EMU_NO_JIT").is_none();
            jit::set_enabled(jit);
            telemetry::init(spoof);
            veh::install();
            if spoof {
                hooks::install_iat_hooks();
            }
        }
        DLL_THREAD_DETACH => {
            veh::cleanup_current_thread();
        }
        DLL_PROCESS_DETACH => {
            veh::uninstall();
            telemetry::shutdown();
        }
        _ => {}
    }
    1
}
