mod inject;

use std::path::{Path, PathBuf};
use std::time::Duration;

use eframe::egui;
use inject::{launch_with_avx2, RunningTarget, TelemetrySnapshot};

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "--gui") {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([640.0, 440.0])
                .with_min_inner_size([520.0, 360.0]),
            ..Default::default()
        };
        let _ = eframe::run_native(
            "AVX2 Compatibility Runner",
            options,
            Box::new(|_cc| Ok(Box::new(RunnerApp::default()))),
        );
        return;
    }

    let mut spoof = true;
    let mut jit = false;
    let mut idx = 0;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--no-spoof" => {
                spoof = false;
                idx += 1;
            }
            "--jit" => {
                jit = true;
                idx += 1;
            }
            "--no-jit" => {
                jit = false;
                idx += 1;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            _ => break,
        }
    }

    if idx >= raw_args.len() {
        print_usage();
        std::process::exit(1);
    }

    let exe = PathBuf::from(&raw_args[idx]);
    let target_args = &raw_args[idx + 1..];
    let cwd = exe.parent().filter(|p| !p.as_os_str().is_empty());

    match launch_with_avx2(&exe, target_args, cwd, spoof, jit) {
        Ok(mut target) => {
            println!("[avx2run] Launched {} (PID {})", exe.display(), target.pid);
            let code = target.wait();
            if let Some(stats) = target.read_telemetry() {
                println!(
                    "[avx2run] Exited with code {} | Emulated: {} | JIT patched: {} | Spoofed checks: {} | Unsupported: {} | Last: {}",
                    code, stats.emulated_count, stats.jit_patched_count, stats.spoofed_checks, stats.unsupported_count, stats.last_mnemonic
                );
                if !stats.last_error.is_empty() {
                    eprintln!("[avx2run] Last error @ 0x{:X}: {}", stats.last_rip, stats.last_error);
                }
            } else {
                println!("[avx2run] Exited with code {}", code);
            }
            std::process::exit(code as i32);
        }
        Err(e) => {
            eprintln!("[avx2run] Error: {e}");
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!("AVX2 Compatibility Runner");
    println!("Usage:");
    println!("  avx2run.exe                 Launch GUI");
    println!("  avx2run.exe [--no-spoof] [--jit | --no-jit] <target.exe> [args...]");
}

struct RunnerApp {
    exe_path: String,
    args_text: String,
    working_dir: String,
    spoof_features: bool,
    enable_jit: bool,
    status: String,
    running: Option<RunningTarget>,
    last_stats: TelemetrySnapshot,
}

impl Default for RunnerApp {
    fn default() -> Self {
        Self {
            exe_path: String::new(),
            args_text: String::new(),
            working_dir: String::new(),
            spoof_features: true,
            enable_jit: false,
            status: "Select an x64 application (.exe) to run with AVX2/FMA/BMI/F16C emulation.".into(),
            running: None,
            last_stats: TelemetrySnapshot::default(),
        }
    }
}

impl eframe::App for RunnerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(target) = self.running.as_mut() {
            if let Some(stats) = target.read_telemetry() {
                self.last_stats = stats;
            }
            if let Some(code) = target.poll_exit_code() {
                self.status = format!("Process (PID {}) exited with code {code}.", target.pid);
                self.running = None;
            } else {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("AVX2 Compatibility Runner");
            ui.label("Run AVX2 / AVX / FMA / BMI1 / BMI2 / F16C applications on CPUs without hardware AVX2.");
            ui.add_space(10.0);

            egui::Grid::new("launch_grid")
                .num_columns(3)
                .spacing([8.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Target (.exe):");
                    ui.add(egui::TextEdit::singleline(&mut self.exe_path).desired_width(380.0));
                    if ui.button("Browse...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Executables", &["exe"])
                            .pick_file()
                        {
                            self.exe_path = path.to_string_lossy().into_owned();
                            if self.working_dir.is_empty() {
                                if let Some(parent) = path.parent() {
                                    self.working_dir = parent.to_string_lossy().into_owned();
                                }
                            }
                        }
                    }
                    ui.end_row();

                    ui.label("Arguments:");
                    ui.add(egui::TextEdit::singleline(&mut self.args_text).desired_width(380.0));
                    ui.label("");
                    ui.end_row();

                    ui.label("Working Dir:");
                    ui.add(egui::TextEdit::singleline(&mut self.working_dir).desired_width(380.0));
                    if ui.button("Folder...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.working_dir = dir.to_string_lossy().into_owned();
                        }
                    }
                    ui.end_row();
                });

            ui.add_space(6.0);
            ui.checkbox(
                &mut self.spoof_features,
                "Spoof Windows AVX/AVX2 feature checks (IsProcessorFeaturePresent / XState)",
            );
            ui.checkbox(
                &mut self.enable_jit,
                "Enable experimental JIT hot-site patching (modifies .text; may trigger integrity checks)",
            );

            ui.add_space(10.0);
            let can_launch = self.running.is_none() && !self.exe_path.trim().is_empty();
            if ui
                .add_enabled(can_launch, egui::Button::new("  Launch with AVX2 Emulation  "))
                .clicked()
            {
                let exe = PathBuf::from(self.exe_path.trim());
                let args: Vec<String> = self
                    .args_text
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();
                let cwd = if self.working_dir.trim().is_empty() {
                    exe.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf)
                } else {
                    Some(PathBuf::from(self.working_dir.trim()))
                };

                self.last_stats = TelemetrySnapshot::default();
                match launch_with_avx2(&exe, &args, cwd.as_deref(), self.spoof_features, self.enable_jit) {
                    Ok(t) => {
                        self.status = format!("Running PID {}...", t.pid);
                        self.running = Some(t);
                    }
                    Err(e) => {
                        self.status = format!("Launch error: {e}");
                    }
                }
            }

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);

            ui.label(egui::RichText::new(&self.status).strong());
            ui.add_space(6.0);

            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(format!("Emulated instructions: {}", self.last_stats.emulated_count));
                ui.label(format!("JIT patched sites:     {}", self.last_stats.jit_patched_count));
                ui.label(format!("Spoofed API checks:    {}", self.last_stats.spoofed_checks));
                ui.label(format!("Unsupported faults:    {}", self.last_stats.unsupported_count));
                if !self.last_stats.last_mnemonic.is_empty() {
                    ui.label(format!(
                        "Last emulated:         {} @ 0x{:X}",
                        self.last_stats.last_mnemonic, self.last_stats.last_rip
                    ));
                }
                if !self.last_stats.last_error.is_empty() {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        format!(
                            "Last error @ 0x{:X}: {}",
                            self.last_stats.last_rip, self.last_stats.last_error
                        ),
                    );
                }
            });
        });
    }
}
