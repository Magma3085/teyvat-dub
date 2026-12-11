use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::app_paths;

const MAX_MEMORY_ENTRIES: usize = 300;
const MAX_LOG_FILES_TO_KEEP: usize = 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
    Debug,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
            Self::Debug => "DEBUG",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub timestamp: String,
    pub level: LogLevel,
    pub module: String,
    pub message: String,
}

impl LogEntry {
    pub fn format_line(&self) -> String {
        format!(
            "[{}] [{}] [{}] {}",
            self.timestamp,
            self.level.as_str(),
            self.module,
            self.message
        )
    }
}

struct LoggerState {
    log_file_path: PathBuf,
    file: Option<File>,
    recent: VecDeque<LogEntry>,
}

static LOGGER: OnceLock<Mutex<LoggerState>> = OnceLock::new();

pub fn init() {
    let _ = LOGGER.get_or_init(|| {
        let paths = app_paths::get();
        let _ = fs::create_dir_all(&paths.logs_dir);
        prune_old_logs(&paths.logs_dir);

        let date_str = format_local_date(SystemTime::now());
        let log_file_path = paths.logs_dir.join(format!("teyvat-dub-{date_str}.log"));
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file_path)
            .ok();

        let mut state = LoggerState {
            log_file_path,
            file,
            recent: VecDeque::with_capacity(MAX_MEMORY_ENTRIES),
        };

        write_entry(
            &mut state,
            LogLevel::Info,
            "app",
            &format!(
                "========== 会话启动 (pid={}, os={}, arch={}) ==========",
                std::process::id(),
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        );
        write_entry(
            &mut state,
            LogLevel::Info,
            "paths",
            &format!(
                "启动目录={} | 模型目录={} | 日志目录={}{}",
                paths.launch_dir.display(),
                paths.models_dir.display(),
                paths.logs_dir.display(),
                if paths.used_fallback {
                    "（原启动目录不可写，已回退）"
                } else {
                    ""
                }
            ),
        );
        Mutex::new(state)
    });
}

pub fn log(level: LogLevel, module: &str, message: impl AsRef<str>) {
    init();
    let Some(lock) = LOGGER.get() else {
        return;
    };
    if let Ok(mut state) = lock.lock() {
        write_entry(&mut state, level, module, message.as_ref());
    }
}

pub fn info(module: &str, message: impl AsRef<str>) {
    log(LogLevel::Info, module, message);
}

pub fn warn(module: &str, message: impl AsRef<str>) {
    log(LogLevel::Warn, module, message);
}

pub fn error(module: &str, message: impl AsRef<str>) {
    log(LogLevel::Error, module, message);
}

#[allow(dead_code)]
pub fn debug(module: &str, message: impl AsRef<str>) {
    log(LogLevel::Debug, module, message);
}

pub fn log_file_path() -> PathBuf {
    init();
    LOGGER
        .get()
        .and_then(|l| l.lock().ok().map(|s| s.log_file_path.clone()))
        .unwrap_or_else(|| app_paths::get().logs_dir.join("teyvat-dub.log"))
}

pub fn recent_entries() -> Vec<LogEntry> {
    init();
    LOGGER
        .get()
        .and_then(|l| l.lock().ok().map(|s| s.recent.iter().cloned().collect()))
        .unwrap_or_default()
}

fn write_entry(state: &mut LoggerState, level: LogLevel, module: &str, message: &str) {
    let cleaned = message.replace(['\r', '\n'], " ");
    let entry = LogEntry {
        timestamp: format_local_timestamp(SystemTime::now()),
        level,
        module: module.to_string(),
        message: cleaned,
    };
    let line = entry.format_line();
    if let Some(file) = state.file.as_mut() {
        let _ = writeln!(file, "{line}");
        let _ = file.flush();
    }
    if state.recent.len() >= MAX_MEMORY_ENTRIES {
        state.recent.pop_front();
    }
    state.recent.push_back(entry);
}

fn prune_old_logs(logs_dir: &Path) {
    let Ok(read_dir) = fs::read_dir(logs_dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = read_dir
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?;
            if name.starts_with("teyvat-dub-") && name.ends_with(".log") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    if files.len() > MAX_LOG_FILES_TO_KEEP {
        let remove_count = files.len() - MAX_LOG_FILES_TO_KEEP;
        for old in &files[..remove_count] {
            let _ = fs::remove_file(old);
        }
    }
}

/// Converts UTC epoch seconds into civil calendar (year, month, day, hour, minute, second).
/// Applies the local system UTC offset when available on Unix/Windows, falling back to UTC+8/UTC.
fn local_offset_seconds() -> i64 {
    #[cfg(unix)]
    {
        // Safe libc-free fallback? Wait: we can query TZ via libc-style FFI on macOS/Unix,
        // or use `time` crate (already pulled in by pure-onnx-ocr, or simple localtime_r).
        extern "C" {
            fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
        }
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            tm_gmtoff: isize,
            tm_zone: *const std::ffi::c_char,
        }
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
        let ptr = unsafe { localtime_r(&secs, tm.as_mut_ptr()) };
        if !ptr.is_null() {
            let tm = unsafe { tm.assume_init() };
            return tm.tm_gmtoff as i64;
        }
        0
    }
    #[cfg(windows)]
    {
        use windows::Win32::System::Time::{GetTimeZoneInformation, TIME_ZONE_INFORMATION};
        let mut tzi = TIME_ZONE_INFORMATION::default();
        let state = unsafe { GetTimeZoneInformation(&mut tzi) };
        // TIME_ZONE_ID_DAYLIGHT == 2
        let bias_minutes = if state == 2 {
            tzi.Bias + tzi.DaylightBias
        } else {
            tzi.Bias + tzi.StandardBias
        };
        // Windows Bias is defined as UTC = local + bias, so local = UTC - bias.
        -(bias_minutes as i64) * 60
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

fn civil_from_unix_secs(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400) as u32;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day, hour, minute, second)
}

pub fn format_local_date(now: SystemTime) -> String {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
        + local_offset_seconds();
    let (y, m, d, _, _, _) = civil_from_unix_secs(secs);
    format!("{y:04}-{m:02}-{d:02}")
}

pub fn format_local_timestamp(now: SystemTime) -> String {
    let dur = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as i64 + local_offset_seconds();
    let ms = dur.subsec_millis();
    let (y, m, d, hh, mm, ss) = civil_from_unix_secs(secs);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02}.{ms:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_date_matches_known_epoch() {
        assert_eq!(civil_from_unix_secs(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix_secs(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    }
}
