use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::app_paths;
use crate::logger;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadableTool {
    YtDlp,
    Ffmpeg,
}

impl DownloadableTool {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::YtDlp => "yt-dlp",
            Self::Ffmpeg => "ffmpeg",
        }
    }

    pub fn target_filename(self) -> &'static str {
        match self {
            Self::YtDlp => {
                if cfg!(target_os = "windows") {
                    "yt-dlp.exe"
                } else {
                    "yt-dlp"
                }
            }
            Self::Ffmpeg => {
                if cfg!(target_os = "windows") {
                    "ffmpeg.exe"
                } else {
                    "ffmpeg"
                }
            }
        }
    }

    pub fn download_url(self) -> &'static str {
        match self {
            Self::YtDlp => {
                #[cfg(target_os = "windows")]
                {
                    "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
                }
                #[cfg(target_os = "macos")]
                {
                    "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos"
                }
                #[cfg(not(any(target_os = "macos", target_os = "windows")))]
                {
                    "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux"
                }
            }
            Self::Ffmpeg => {
                #[cfg(target_os = "windows")]
                {
                    "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-win32-x64"
                }
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-darwin-arm64"
                }
                #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
                {
                    "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-darwin-x64"
                }
                #[cfg(not(any(target_os = "macos", target_os = "windows")))]
                {
                    "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-linux-x64"
                }
            }
        }
    }

    pub fn estimated_bytes(self) -> u64 {
        match self {
            Self::YtDlp => {
                if cfg!(target_os = "windows") {
                    24_000_000
                } else {
                    38_000_000
                }
            }
            Self::Ffmpeg => {
                if cfg!(target_os = "windows") {
                    83_000_000
                } else if cfg!(target_arch = "aarch64") {
                    46_000_000
                } else {
                    79_000_000
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolDownloadProgress {
    pub tool: DownloadableTool,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl ToolDownloadProgress {
    pub fn fraction(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }
}

/// Downloads a standalone `yt-dlp` or `ffmpeg` binary directly into `<launch_dir>/tools/`.
pub fn download_tool(
    tool: DownloadableTool,
    cancel_flag: &AtomicBool,
    mut on_progress: impl FnMut(ToolDownloadProgress),
) -> Result<PathBuf, String> {
    let tools_dir = &app_paths::get().tools_dir;
    fs::create_dir_all(tools_dir)
        .map_err(|e| format!("无法创建 tools 目录（{}）：{e}", tools_dir.display()))?;

    let target = tools_dir.join(tool.target_filename());
    let part = tools_dir.join(format!("{}.part", tool.target_filename()));
    let _ = fs::remove_file(&part);

    let url = tool.download_url();
    logger::info(
        "tools",
        format!("开始下载 {} ({url}) -> {}", tool.display_name(), target.display()),
    );

    let agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_body(Some(Duration::from_secs(120)))
        .build()
        .new_agent();

    let response = agent
        .get(url)
        .header("User-Agent", "teyvat-dub/1.0")
        .call()
        .map_err(|e| {
            let msg = format!("下载 {} 失败：{e}", tool.display_name());
            logger::error("tools", &msg);
            msg
        })?;

    let content_len = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| tool.estimated_bytes());

    let mut reader = response
        .into_body()
        .into_with_config()
        .limit(200 * 1024 * 1024)
        .reader();
    let mut out = File::create(&part)
        .map_err(|e| format!("无法写入临时文件（{}）：{e}", part.display()))?;

    let mut buf = vec![0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_report = Instant::now();

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            drop(out);
            let _ = fs::remove_file(&part);
            logger::info("tools", format!("用户取消下载 {}", tool.display_name()));
            return Err("已取消下载。".to_string());
        }
        let n = reader.read(&mut buf).map_err(|e| {
            let _ = fs::remove_file(&part);
            format!("读取网络流失败（{}）：{e}", tool.display_name())
        })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| {
            let _ = fs::remove_file(&part);
            format!("写入磁盘失败（{}）：{e}", tool.display_name())
        })?;
        downloaded = downloaded.saturating_add(n as u64);

        if last_report.elapsed() >= Duration::from_millis(80) {
            last_report = Instant::now();
            on_progress(ToolDownloadProgress {
                tool,
                downloaded_bytes: downloaded.min(content_len),
                total_bytes: content_len,
            });
        }
    }

    out.flush().map_err(|e| format!("刷新磁盘失败：{e}"))?;
    drop(out);

    if downloaded < 100_000 {
        let _ = fs::remove_file(&part);
        return Err(format!("下载的 {} 文件异常过小（{downloaded} 字节）", tool.display_name()));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&part, fs::Permissions::from_mode(0o755));
    }

    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&part, &target).map_err(|e| {
        let _ = fs::remove_file(&part);
        format!("保存 {} 失败：{e}", tool.display_name())
    })?;

    on_progress(ToolDownloadProgress {
        tool,
        downloaded_bytes: downloaded,
        total_bytes: downloaded,
    });
    logger::info(
        "tools",
        format!("{} 下载完成（{} 字节）-> {}", tool.display_name(), downloaded, target.display()),
    );
    Ok(target)
}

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
