#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod app;
mod audio;
mod cli;
mod core;
mod platform;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    #[cfg(target_os = "windows")]
    if args.len() > 1 {
        unsafe {
            let _ = windows::Win32::System::Console::AttachConsole(
                windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
            );
        }
    }

    if let Some(code) = cli::run_cli(&args) {
        std::process::exit(code);
    }

    let Some(_instance_guard) = platform::acquire_single_instance() else {
        return;
    };

    if let Err(err) = app::run_gui() {
        eprintln!("启动图形界面失败：{err}");
        std::process::exit(1);
    }
}
