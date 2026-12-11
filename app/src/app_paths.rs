use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Resolved portable runtime directories anchored next to the launched app.
#[derive(Debug, Clone)]
pub struct AppPaths {
    /// Launch directory (next to `.exe` on Windows, next to `.app` bundle on macOS,
    /// or next to the binary when invoked directly).
    pub launch_dir: PathBuf,
    /// `<launch_dir>/models`
    pub models_dir: PathBuf,
    /// `<launch_dir>/logs`
    pub logs_dir: PathBuf,
    /// `<launch_dir>/tools` (optional external `yt-dlp` / `ffmpeg` / `demucs` binaries)
    pub tools_dir: PathBuf,
    /// `<launch_dir>/cache` (live Bilibili parsed voice cache)
    pub cache_dir: PathBuf,
    /// True when the launch directory itself was read-only (e.g. mounted DMG) and
    /// we fell back to a writable directory.
    pub used_fallback: bool,
}

static APP_PATHS: OnceLock<AppPaths> = OnceLock::new();

pub fn get() -> &'static AppPaths {
    APP_PATHS.get_or_init(resolve_app_paths)
}

/// Resolves the logical launch directory for a given executable path.
///
/// - On macOS inside `Foo.app/Contents/MacOS/binary`, returns the parent directory
///   containing `Foo.app` so `models/` and `logs/` sit visibly beside the app bundle.
/// - Otherwise returns the directory containing the executable.
pub fn launch_dir_from_exe(exe_path: &Path) -> Option<PathBuf> {
    let exe_dir = exe_path.parent()?;
    if let Some(bundle_parent) = macos_app_bundle_parent(exe_dir) {
        return Some(bundle_parent);
    }
    Some(exe_dir.to_path_buf())
}

fn macos_app_bundle_parent(exe_dir: &Path) -> Option<PathBuf> {
    let macos_name = exe_dir.file_name()?.to_str()?;
    if macos_name != "MacOS" {
        return None;
    }
    let contents_dir = exe_dir.parent()?;
    if contents_dir.file_name()?.to_str()? != "Contents" {
        return None;
    }
    let bundle_dir = contents_dir.parent()?;
    let bundle_ext = bundle_dir.extension()?.to_str()?;
    if !bundle_ext.eq_ignore_ascii_case("app") {
        return None;
    }
    bundle_dir.parent().map(Path::to_path_buf)
}

fn is_dir_writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".teyvat-dub-write-test-{}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn resolve_app_paths() -> AppPaths {
    let preferred = std::env::current_exe()
        .ok()
        .and_then(|p| launch_dir_from_exe(&p))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(std::env::temp_dir);

    let (base, used_fallback) = if is_dir_writable(&preferred) {
        (preferred, false)
    } else if let Ok(cwd) = std::env::current_dir() {
        if cwd != Path::new("/") && is_dir_writable(&cwd) {
            (cwd, true)
        } else {
            (std::env::temp_dir().join("teyvat-dub"), true)
        }
    } else {
        (std::env::temp_dir().join("teyvat-dub"), true)
    };

    let models_dir = base.join("models");
    let logs_dir = base.join("logs");
    let tools_dir = base.join("tools");
    let cache_dir = base.join("cache");
    let _ = fs::create_dir_all(&models_dir);
    let _ = fs::create_dir_all(&logs_dir);

    AppPaths {
        launch_dir: base,
        models_dir,
        logs_dir,
        tools_dir,
        cache_dir,
        used_fallback,
    }
}

/// Opens a directory in Finder (macOS) or Explorer (Windows).
pub fn open_directory(path: &Path) -> Result<(), String> {
    if let Err(err) = fs::create_dir_all(path) {
        return Err(format!("无法创建目录（{}）：{err}", path.display()));
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(path)
            .spawn()
            .map_err(|e| format!("无法打开访达：{e}"))?;
        Ok(())
    }

    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(path)
            .spawn()
            .map_err(|e| format!("无法打开资源管理器：{e}"))?;
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = path;
        Err("当前系统暂不支持直接打开目录".to_string())
    }
}
