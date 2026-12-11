#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod app;
mod app_config;
mod app_paths;
mod audio;
mod bilibili_live;
mod cli;
mod core;
mod external_tools;
mod logger;
mod ocr_engine;
mod platform;
mod vad_engine;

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

    logger::init();

    let Some(_instance_guard) = platform::acquire_single_instance() else {
        logger::info("app", "检测到已有运行中的实例，当前进程退出。");
        return;
    };

    if let Err(err) = app::run_gui() {
        logger::error("app", format!("启动图形界面失败：{err}"));
        eprintln!("启动图形界面失败：{err}");
        std::process::exit(1);
    }
    logger::info("app", "图形界面正常退出。");
}
