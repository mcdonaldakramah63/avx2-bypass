# AVX2 Compatibility Runner (`avx2run`)

Run Windows x64 applications that require **AVX2**, **AVX**, **FMA3**, **BMI1/BMI2**, and **F16C** instructions on older CPUs that lack hardware support.

## How It Works

1. **Launcher (`avx2run.exe`)**:
   - Launches the target `.exe` in a suspended state (`CREATE_SUSPENDED`).
   - Injects `avx2emu.dll` into the process before its entry point executes.
   - Resumes the process and monitors live emulation telemetry via shared memory (`Local\Avx2EmuStats_<pid>`).

2. **In-Process Emulator (`avx2emu.dll`)**:
   - **Windows API Spoofing**: Hooks `IsProcessorFeaturePresent` (reporting `PF_AVX_INSTRUCTIONS_AVAILABLE` and `PF_AVX2_INSTRUCTIONS_AVAILABLE` as supported) and `GetEnabledXStateFeatures` (reporting `XSTATE_MASK_AVX`).
   - **Vectored Exception Handler (VEH)**: Catches `EXCEPTION_ILLEGAL_INSTRUCTION` (`0xC000001D`), decodes the faulting instruction with `iced-x86`, maintains per-thread 256-bit `YMM0`–`YMM15` state in TLS, emulates the instruction in software, updates `RIP` / `RFLAGS` / registers, and resumes execution seamlessly.

## Building

```powershell
cargo build --release --workspace
```

Outputs are placed in `target\release\avx2run.exe` and `target\release\avx2emu.dll` (keep them in the same directory).

## Usage

### GUI Mode
Double-click `avx2run.exe` or run it with no arguments:
```powershell
.\target\release\avx2run.exe
```

### CLI Mode
```powershell
.\target\release\avx2run.exe path\to\app.exe [app arguments...]
```
Pass `--no-spoof` before the target executable to disable `IsProcessorFeaturePresent` / `GetEnabledXStateFeatures` hooking.

## Supported Instruction Sets

- **AVX / AVX2**: 128-bit and 256-bit integer/FP arithmetic, bitwise ops, broadcasts (`vpbroadcast*`, `vbroadcast*`), variable shifts (`vpsllv*`, `vpsrlv*`, `vpsrav*`), permutes/shuffles (`vpermd`, `vpermq`, `vpermps`, `vpermpd`, `vperm2i128`, `vperm2f128`, `vpshufb`, `vpshufd`, `vpblend*`, `vblend*`, `vpunpck*`, `vpack*`, `vpalignr`), gathers (`vpgather*`, `vgather*`), `vzeroupper`/`vzeroall`, and VEX 128-bit upper-half zeroing.
- **FMA3**: `vfmadd*`, `vfmsub*`, `vfnmadd*`, `vfnmsub*`, `vfmaddsub*`, `vfmsubadd*` (132/213/231, packed & scalar f32/f64).
- **BMI1 & BMI2**: `andn`, `bextr`, `blsi`, `blsmsk`, `blsr`, `tzcnt`, `lzcnt`, `bzhi`, `mulx`, `pdep`, `pext`, `rorx`, `sarx`, `shlx`, `shrx`.
- **F16C**: `vcvtph2ps`, `vcvtps2ph`.

## Limitations

- **Trap-and-emulate overhead**: Each emulated instruction incurs a Windows exception round-trip (~microseconds), so compute-heavy AVX2 loops will run slower than native hardware.
- **Inline `CPUID` checks**: Applications that execute `CPUID` directly in user mode (which does not raise `#UD`) and refuse to start without AVX2 are not bypassed by VEH alone; only Windows API feature checks (`IsProcessorFeaturePresent`, `GetEnabledXStateFeatures`) are hooked automatically.
