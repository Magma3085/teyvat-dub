use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::app_paths;

#[derive(Debug, Clone, Default)]
pub struct ExternalTools {
    pub yt_dlp: Option<PathBuf>,
    pub ffmpeg: Option<PathBuf>,
    pub demucs: Option<PathBuf>,
    pub demucs_is_mlx: bool,
}

impl ExternalTools {
    pub fn detect() -> Self {
        let tools_dir = &app_paths::get().tools_dir;
        let yt_dlp = find_executable(tools_dir, "yt-dlp");
        let ffmpeg = find_executable(tools_dir, "ffmpeg");
        let (demucs, demucs_is_mlx) =
            if let Some(mlx) = find_executable(tools_dir, "demucs-mlx") {
                (Some(mlx), true)
            } else if let Some(d) = find_executable(tools_dir, "demucs") {
                (Some(d), false)
            } else {
                (None, false)
            };

        Self {
            yt_dlp,
            ffmpeg,
            demucs,
            demucs_is_mlx,
        }
    }

    pub fn live_ready(&self) -> bool {
        self.yt_dlp.is_some() && self.ffmpeg.is_some()
    }

    pub fn missing_required_summary(&self) -> Option<String> {
        let mut missing = Vec::new();
        if self.yt_dlp.is_none() {
            missing.push("yt-dlp");
        }
        if self.ffmpeg.is_none() {
            missing.push("ffmpeg");
        }
        if missing.is_empty() {
            None
        } else {
            Some(format!(
                "缺少外部工具：{}（可安装到系统 PATH，或直接放入启动目录的 tools 文件夹）",
                missing.join("、")
            ))
        }
    }
}

/// Configures a `Command` so it never pops up a flashing console window on Windows.
pub fn configure_background_command(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

fn find_executable(tools_dir: &Path, name: &str) -> Option<PathBuf> {
    let candidates_names: Vec<String> = if cfg!(target_os = "windows") {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };

    // 1. Highest priority: `<launch_dir>/tools/`
    for fname in &candidates_names {
        let p = tools_dir.join(fname);
        if is_executable_file(&p) {
            return Some(p);
        }
    }

    // 2. System PATH
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            for fname in &candidates_names {
                let p = dir.join(fname);
                if is_executable_file(&p) {
                    return Some(p);
                }
            }
        }
    }

    // 3. Common install locations (critical for macOS .app launched from Finder where PATH is stripped)
    for dir in platform_extra_search_dirs() {
        for fname in &candidates_names {
            let p = dir.join(fname);
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }

    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn platform_extra_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
        if let Some(home) = env::var_os("HOME") {
            let h = PathBuf::from(home);
            dirs.push(h.join(".local/bin"));
            dirs.push(h.join(".cargo/bin"));
            dirs.push(h.join("miniconda3/bin"));
            dirs.push(h.join("anaconda3/bin"));
            dirs.push(h.join("miniforge3/bin"));
        }
        // Official python.org installer paths on macOS
        for minor in (9..=14).rev() {
            dirs.push(PathBuf::from(format!(
                "/Library/Frameworks/Python.framework/Versions/3.{minor}/bin"
            )));
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = env::var_os("LOCALAPPDATA") {
            let l = PathBuf::from(local);
            dirs.push(l.join(r"Microsoft\WinGet\Links"));
            for minor in (9..=14).rev() {
                dirs.push(l.join(format!(r"Programs\Python\Python3{minor}\Scripts")));
            }
        }
        if let Some(profile) = env::var_os("USERPROFILE") {
            let p = PathBuf::from(profile);
            dirs.push(p.join(r"scoop\shims"));
            dirs.push(p.join(r".cargo\bin"));
        }
        dirs.push(PathBuf::from(r"C:\ffmpeg\bin"));
        dirs.push(PathBuf::from(r"C:\Program Files\ffmpeg\bin"));
    }
    dirs
}
