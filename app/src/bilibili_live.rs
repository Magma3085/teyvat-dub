use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use pure_onnx_ocr::OcrEngine;
use serde::{Deserialize, Serialize};

use crate::app_paths;
use crate::core::image_preprocess;
use crate::core::pack_loader;
use crate::core::pack_model::{LoadedVoiceEntry, VoicePack};
use crate::core::subtitle_extractor;
use crate::core::text_normalizer;
use crate::external_tools::{configure_background_command, ExternalTools};
use crate::logger;
use crate::ocr_engine::{self, OcrModelId};
use crate::platform::{self, CapturedImage};
use crate::vad_engine;

pub const WINDOW_SECS: f64 = 60.0;
const WINDOW_OVERLAP_SECS: f64 = 2.0;
const AHEAD_BUFFER_SECS: f64 = 180.0;
const MAX_AHEAD_SECS: f64 = 240.0;
const FRAME_FPS: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrowserCookieSource {
    Chrome,
    Edge,
    Firefox,
    Safari,
}

impl BrowserCookieSource {
    pub fn as_ytdlp_arg(self) -> &'static str {
        match self {
            Self::Chrome => "chrome",
            Self::Edge => "edge",
            Self::Firefox => "firefox",
            Self::Safari => "safari",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Chrome => "Chrome",
            Self::Edge => "Edge",
            Self::Firefox => "Firefox",
            Self::Safari => "Safari",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BiliAuthMode {
    Guest,
    BrowserCookies(BrowserCookieSource),
    CookiesFile(PathBuf),
    SessData(String),
}

impl BiliAuthMode {
    pub fn label(&self) -> String {
        match self {
            Self::Guest => "免登录（游客）".to_string(),
            Self::BrowserCookies(b) => format!("读取 {} 登录态", b.label()),
            Self::CookiesFile(_) => "cookies.txt 文件".to_string(),
            Self::SessData(_) => "手动 SESSDATA".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiliChapter {
    pub title: String,
    pub start_time: f64,
    pub end_time: f64,
}

#[derive(Debug, Clone)]
pub struct BiliVideoInfo {
    pub bvid: String,
    pub page: u32,
    pub title: String,
    pub duration_sec: f64,
    pub webpage_url: String,
    pub chapters: Vec<BiliChapter>,
    pub has_cn_subtitle: bool,
    pub cn_subtitle_lang: Option<String>,
    pub video_url: Option<String>,
    pub video_height: Option<u32>,
    pub audio_url: String,
    pub referer: String,
    pub user_agent: String,
    pub suggested_start_sec: f64,
    pub cache_dir: PathBuf,
    pub cached_entries: usize,
    #[allow(dead_code)]
    pub cached_ranges: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct LiveCacheMeta {
    bvid: String,
    page: u32,
    title: String,
    duration_sec: f64,
    parsed_ranges: Vec<(f64, f64)>,
    next_order: u32,
}

#[derive(Debug, Clone)]
pub struct LiveStatusSnapshot {
    pub is_buffering: bool,
    pub is_active: bool,
    pub track_label: String,
    pub status_message: String,
    pub current_target_sec: f64,
    pub buffered_until_sec: f64,
    pub parsed_ranges: Vec<(f64, f64)>,
    pub total_entries: usize,
    pub last_error: Option<String>,
}

impl Default for LiveStatusSnapshot {
    fn default() -> Self {
        Self {
            is_buffering: false,
            is_active: false,
            track_label: String::new(),
            status_message: "尚未启动实时解析".to_string(),
            current_target_sec: 0.0,
            buffered_until_sec: 0.0,
            parsed_ranges: Vec::new(),
            total_entries: 0,
            last_error: None,
        }
    }
}

/// Parses a user-supplied URL or BV id into `(normalized_url, extracted_page, extracted_start_sec)`.
pub fn parse_bili_input(raw: &str, fallback_page: u32) -> Result<(String, u32, f64), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("请先输入 B 站视频链接或 BV 号。".to_string());
    }

    // Extract start time from `?t=` / `&t=` if present.
    let start_sec = extract_query_param(trimmed, "t")
        .and_then(|v| parse_time_input(&v))
        .unwrap_or(0.0);

    let page = extract_query_param(trimmed, "p")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&p| p >= 1)
        .unwrap_or(fallback_page.max(1));

    // Bare BV id like `BV1UDyCzAEY8`
    if is_bare_bvid(trimmed) {
        let url = if page > 1 {
            format!("https://www.bilibili.com/video/{trimmed}/?p={page}")
        } else {
            format!("https://www.bilibili.com/video/{trimmed}/")
        };
        return Ok((url, page, start_sec));
    }

    // Extract BV id inside a bilibili URL or free text (e.g. copied from B站 share button)
    if let Some(bvid) = find_bvid_in_text(trimmed) {
        let url = if page > 1 {
            format!("https://www.bilibili.com/video/{bvid}/?p={page}")
        } else {
            format!("https://www.bilibili.com/video/{bvid}/")
        };
        return Ok((url, page, start_sec));
    }

    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let url = trimmed.split_whitespace().next().unwrap_or(trimmed).to_string();
        return Ok((url, page, start_sec));
    }

    Err("无法识别该输入。请粘贴完整的 B 站视频链接（含 bilibili.com / b23.tv）或 BV 号。".to_string())
}

fn is_bare_bvid(s: &str) -> bool {
    s.len() == 12
        && (s.starts_with("BV1") || s.starts_with("bv1"))
        && s.chars().all(|c| c.is_ascii_alphanumeric())
}

fn find_bvid_in_text(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.len() < 12 {
        return None;
    }
    for i in 0..=(bytes.len() - 12) {
        if (bytes[i] == b'B' || bytes[i] == b'b')
            && (bytes[i + 1] == b'V' || bytes[i + 1] == b'v')
            && bytes[i + 2] == b'1'
        {
            let slice = &s[i..i + 12];
            if slice.chars().all(|c| c.is_ascii_alphanumeric()) {
                let mut out = String::with_capacity(12);
                out.push_str("BV");
                out.push_str(&slice[2..]);
                return Some(out);
            }
        }
    }
    None
}

fn extract_query_param(url: &str, key: &str) -> Option<String> {
    let query = url.split('?').nth(1)?;
    let query = query.split('#').next().unwrap_or(query);
    for pair in query.split('&') {
        let mut parts = pair.splitn(2, '=');
        let k = parts.next()?.trim();
        let v = parts.next()?.trim();
        if k.eq_ignore_ascii_case(key) && !v.is_empty() {
            return Some(v.to_string());
        }
    }
    None
}

/// Parses human time input: `1485`, `24:45`, `00:24:45`, `24m45s`, `1h2m3s`.
pub fn parse_time_input(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(secs) = s.parse::<f64>() {
        if secs.is_finite() && secs >= 0.0 {
            return Some(secs);
        }
        return None;
    }
    // Colon-separated: MM:SS or HH:MM:SS
    if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() == 2 {
            let m = parts[0].trim().parse::<f64>().ok()?;
            let sec = parts[1].trim().parse::<f64>().ok()?;
            if m >= 0.0 && sec >= 0.0 {
                return Some(m * 60.0 + sec);
            }
        } else if parts.len() == 3 {
            let h = parts[0].trim().parse::<f64>().ok()?;
            let m = parts[1].trim().parse::<f64>().ok()?;
            let sec = parts[2].trim().parse::<f64>().ok()?;
            if h >= 0.0 && m >= 0.0 && sec >= 0.0 {
                return Some(h * 3600.0 + m * 60.0 + sec);
            }
        }
        return None;
    }
    // Suffix style: 1h24m45s / 24m45s / 45s
    let lower = s.to_ascii_lowercase();
    let mut total = 0.0;
    let mut num = String::new();
    let mut matched_any = false;
    for ch in lower.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            num.push(ch);
        } else if matches!(ch, 'h' | 'm' | 's') {
            let v = num.parse::<f64>().ok()?;
            num.clear();
            matched_any = true;
            match ch {
                'h' => total += v * 3600.0,
                'm' => total += v * 60.0,
                's' => total += v,
                _ => {}
            }
        } else {
            return None;
        }
    }
    if !num.is_empty() {
        let v = num.parse::<f64>().ok()?;
        total += v;
        matched_any = true;
    }
    if matched_any && total.is_finite() && total >= 0.0 {
        Some(total)
    } else {
        None
    }
}

pub fn format_time_hms(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn prepare_auth_args(auth: &BiliAuthMode, cache_root: &Path) -> Result<Vec<String>, String> {
    match auth {
        BiliAuthMode::Guest => Ok(Vec::new()),
        BiliAuthMode::BrowserCookies(browser) => Ok(vec![
            "--cookies-from-browser".to_string(),
            browser.as_ytdlp_arg().to_string(),
        ]),
        BiliAuthMode::CookiesFile(path) => {
            if !path.is_file() {
                return Err(format!("指定的 cookies 文件不存在：{}", path.display()));
            }
            Ok(vec![
                "--cookies".to_string(),
                path.to_string_lossy().to_string(),
            ])
        }
        BiliAuthMode::SessData(sess) => {
            let clean = sess.trim().trim_start_matches("SESSDATA=");
            if clean.is_empty() {
                return Err("SESSDATA 不能为空（或切换为免登录模式）。".to_string());
            }
            let _ = fs::create_dir_all(cache_root);
            let cookie_path = cache_root.join(".bili_sess_cookie.txt");
            let content = format!(
                "# Netscape HTTP Cookie File\n.bilibili.com\tTRUE\t/\tTRUE\t2147483647\tSESSDATA\t{clean}\n"
            );
            fs::write(&cookie_path, content)
                .map_err(|e| format!("无法写入临时 Cookie 文件：{e}"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&cookie_path, fs::Permissions::from_mode(0o600));
            }
            Ok(vec![
                "--cookies".to_string(),
                cookie_path.to_string_lossy().to_string(),
            ])
        }
    }
}

/// Probes Bilibili video metadata, chapters, subtitles, and DASH stream URLs via `yt-dlp`.
pub fn probe_video(
    raw_input: &str,
    page: u32,
    auth: &BiliAuthMode,
    tools: &ExternalTools,
) -> Result<BiliVideoInfo, String> {
    let yt_dlp = tools
        .yt_dlp
        .as_ref()
        .ok_or_else(|| "未检测到 yt-dlp，请先安装或放入启动目录的 tools 文件夹。".to_string())?;

    let (normalized_url, resolved_page, suggested_start_sec) = parse_bili_input(raw_input, page)?;
    let cache_root = &app_paths::get().cache_dir;
    let auth_args = prepare_auth_args(auth, cache_root)?;

    logger::info(
        "bili",
        format!(
            "开始探测 B 站视频：url={normalized_url}, page={resolved_page}, auth={}",
            auth.label()
        ),
    );

    let mut cmd = Command::new(yt_dlp);
    configure_background_command(&mut cmd);
    cmd.args(["--no-playlist", "-J", "--skip-download", "--no-warnings"]);
    for arg in &auth_args {
        cmd.arg(arg);
    }
    cmd.arg(&normalized_url);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let output = cmd
        .output()
        .map_err(|e| format!("启动 yt-dlp 失败：{e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let snippet = stderr.lines().last().unwrap_or("未知错误").trim();
        logger::error("bili", format!("yt-dlp 探测失败：{stderr}"));
        return Err(format!("yt-dlp 解析视频失败：{snippet}"));
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("解析 yt-dlp 返回 JSON 失败：{e}"))?;

    let raw_id = json
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("bilibili_video");
    let bvid = find_bvid_in_text(raw_id)
        .or_else(|| find_bvid_in_text(&normalized_url))
        .unwrap_or_else(|| {
            raw_id
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .collect()
        });
    let title = json
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("未命名 B 站视频")
        .to_string();
    let duration_sec = json
        .get("duration")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let webpage_url = json
        .get("webpage_url")
        .and_then(|v| v.as_str())
        .unwrap_or(&normalized_url)
        .to_string();

    let mut chapters = Vec::new();
    if let Some(arr) = json.get("chapters").and_then(|v| v.as_array()) {
        for item in arr {
            let ct = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let st = item.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let et = item
                .get("end_time")
                .and_then(|v| v.as_f64())
                .unwrap_or(duration_sec);
            if !ct.is_empty() {
                chapters.push(BiliChapter {
                    title: ct,
                    start_time: st,
                    end_time: et,
                });
            }
        }
    }

    let cn_subtitle_lang = detect_cn_subtitle_lang(&json);
    let has_cn_subtitle = cn_subtitle_lang.is_some();

    let (video_url, video_height, audio_url, referer, user_agent) =
        select_dash_streams(&json, &webpage_url)?;

    let cache_dir = cache_root.join(format!("{bvid}_P{resolved_page}"));
    let (cached_entries, cached_ranges) = inspect_existing_cache(&cache_dir);

    logger::info(
        "bili",
        format!(
            "探测成功：{bvid} P{resolved_page} 「{title}」 时长={} 视频高度={:?} 中文CC/AI字幕={:?} 已缓存条目={cached_entries}",
            format_time_hms(duration_sec),
            video_height,
            cn_subtitle_lang
        ),
    );

    Ok(BiliVideoInfo {
        bvid,
        page: resolved_page,
        title,
        duration_sec,
        webpage_url,
        chapters,
        has_cn_subtitle,
        cn_subtitle_lang,
        video_url,
        video_height,
        audio_url,
        referer,
        user_agent,
        suggested_start_sec: suggested_start_sec.min(duration_sec.max(0.0)),
        cache_dir,
        cached_entries,
        cached_ranges,
    })
}

fn detect_cn_subtitle_lang(json: &serde_json::Value) -> Option<String> {
    let preferred = ["zh-CN", "zh-Hans", "zh", "ai-zh", "zh-SG", "zh-TW", "zh-Hant"];
    for field in ["subtitles", "automatic_captions"] {
        if let Some(map) = json.get(field).and_then(|v| v.as_object()) {
            for lang in preferred {
                if map.contains_key(lang) {
                    return Some(lang.to_string());
                }
            }
            for k in map.keys() {
                let low = k.to_ascii_lowercase();
                if (low.starts_with("zh") || low.contains("ai-zh")) && !low.contains("danmaku") {
                    return Some(k.clone());
                }
            }
        }
    }
    None
}

fn select_dash_streams(
    json: &serde_json::Value,
    fallback_referer: &str,
) -> Result<(Option<String>, Option<u32>, String, String, String), String> {
    let mut best_video_mid: Option<(u32, f64, String)> = None; // 480..=720 preferred
    let mut best_video_any: Option<(u32, f64, String)> = None;
    let mut best_audio: Option<(f64, String)> = None;
    let mut referer = fallback_referer.to_string();
    let mut user_agent =
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            .to_string();

    if let Some(headers) = json.get("http_headers").and_then(|v| v.as_object()) {
        if let Some(r) = headers.get("Referer").and_then(|v| v.as_str()) {
            referer = r.to_string();
        }
        if let Some(ua) = headers.get("User-Agent").and_then(|v| v.as_str()) {
            user_agent = ua.to_string();
        }
    }

    if let Some(formats) = json.get("formats").and_then(|v| v.as_array()) {
        for f in formats {
            let Some(url) = f.get("url").and_then(|v| v.as_str()) else {
                continue;
            };
            if !url.starts_with("http") {
                continue;
            }
            let vcodec = f.get("vcodec").and_then(|v| v.as_str()).unwrap_or("none");
            let acodec = f.get("acodec").and_then(|v| v.as_str()).unwrap_or("none");
            let height = f.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let tbr = f
                .get("abr")
                .or_else(|| f.get("tbr"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            if let Some(headers) = f.get("http_headers").and_then(|v| v.as_object()) {
                if let Some(r) = headers.get("Referer").and_then(|v| v.as_str()) {
                    referer = r.to_string();
                }
                if let Some(ua) = headers.get("User-Agent").and_then(|v| v.as_str()) {
                    user_agent = ua.to_string();
                }
            }

            // Audio stream (prefer pure audio DASH track)
            if acodec != "none" && vcodec == "none" {
                let better = best_audio.as_ref().map(|(b, _)| tbr > *b).unwrap_or(true);
                if better {
                    best_audio = Some((tbr, url.to_string()));
                }
            }

            // Video stream for hard-subtitle OCR: prefer 720p > 480p (clear Chinese glyphs, small bandwidth)
            if vcodec != "none" && height > 0 {
                if (480..=720).contains(&height) {
                    let better = match &best_video_mid {
                        None => true,
                        Some((bh, btbr, _)) => height > *bh || (height == *bh && tbr < *btbr),
                    };
                    if better {
                        best_video_mid = Some((height, tbr, url.to_string()));
                    }
                }
                let better_any = match &best_video_any {
                    None => true,
                    Some((bh, _, _)) => {
                        // Prefer closest to 720p without blowing up to 4K
                        let cur_dist = (*bh as i32 - 720).abs();
                        let new_dist = (height as i32 - 720).abs();
                        new_dist < cur_dist
                    }
                };
                if better_any {
                    best_video_any = Some((height, tbr, url.to_string()));
                }
            }
        }
    }

    // Fallback to muxed format if DASH audio-only wasn't listed
    if best_audio.is_none() {
        if let Some(url) = json.get("url").and_then(|v| v.as_str()) {
            best_audio = Some((0.0, url.to_string()));
        } else if let Some((_, _, vurl)) = &best_video_mid.as_ref().or(best_video_any.as_ref()) {
            best_audio = Some((0.0, vurl.clone()));
        }
    }

    let (_, audio_url) =
        best_audio.ok_or_else(|| "未能从 B 站返回结果中获取可用音频流地址。".to_string())?;
    let chosen_video = best_video_mid.or(best_video_any);
    let (video_url, video_height) = match chosen_video {
        Some((h, _, u)) => (Some(u), Some(h)),
        None => (None, None),
    };

    Ok((video_url, video_height, audio_url, referer, user_agent))
}

fn inspect_existing_cache(cache_dir: &Path) -> (usize, Vec<(f64, f64)>) {
    let entries_count = pack_loader::load_voice_pack(cache_dir)
        .map(|p| p.entries.len())
        .unwrap_or(0);
    let ranges = load_cache_meta(cache_dir)
        .map(|m| m.parsed_ranges)
        .unwrap_or_default();
    (entries_count, ranges)
}

fn load_cache_meta(cache_dir: &Path) -> Option<LiveCacheMeta> {
    let text = fs::read_to_string(cache_dir.join("live-meta.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn save_cache_meta(cache_dir: &Path, meta: &LiveCacheMeta) {
    let _ = fs::create_dir_all(cache_dir);
    if let Ok(json) = serde_json::to_string_pretty(meta) {
        let tmp = cache_dir.join("live-meta.json.part");
        let dst = cache_dir.join("live-meta.json");
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, &dst);
        }
    }
}

fn persist_voice_pack_index(cache_dir: &Path, pack: &VoicePack) {
    let _ = fs::create_dir_all(cache_dir);
    let index = pack.to_player_index();
    if let Ok(data) = serde_json::to_vec_pretty(&index) {
        let tmp = cache_dir.join("player-index.json.part");
        let dst = cache_dir.join("player-index.json");
        if fs::write(&tmp, data).is_ok() {
            let _ = fs::rename(&tmp, &dst);
        }
    }
}

/// Shared control handle for an active live Bilibili sliding-window session.
pub struct LiveBiliController {
    stop_flag: Arc<AtomicBool>,
    target_state: Arc<(Mutex<f64>, Condvar)>,
    pub pack_slot: Arc<RwLock<Arc<VoicePack>>>,
    pub status: Arc<Mutex<LiveStatusSnapshot>>,
}

impl LiveBiliController {
    pub fn set_target_sec(&self, sec: f64) {
        let clamped = sec.max(0.0);
        {
            let mut guard = self.target_state.0.lock().unwrap();
            *guard = clamped;
        }
        if let Ok(mut st) = self.status.lock() {
            st.current_target_sec = clamped;
        }
        self.target_state.1.notify_all();
    }

    pub fn nudge_sec(&self, delta: f64, max_duration: f64) -> f64 {
        let next = {
            let mut guard = self.target_state.0.lock().unwrap();
            let v = (*guard + delta).clamp(0.0, max_duration.max(0.0));
            *guard = v;
            v
        };
        if let Ok(mut st) = self.status.lock() {
            st.current_target_sec = next;
        }
        self.target_state.1.notify_all();
        next
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.target_state.1.notify_all();
    }
}

#[derive(Debug, Clone)]
pub struct LiveParserConfig {
    pub video: BiliVideoInfo,
    pub auth: BiliAuthMode,
    pub start_sec: f64,
    pub ocr_model: OcrModelId,
    pub enable_vocal_separation: bool,
    pub use_silero_vad: bool,
    pub crop_top: f32,
    pub crop_height: f32,
    pub tools: ExternalTools,
}

#[derive(Debug, Clone)]
pub struct CacheSessionSummary {
    pub folder_name: String,
    pub path: PathBuf,
    pub title: String,
    pub entries_count: usize,
    pub size_bytes: u64,
}

pub fn list_cached_sessions(cache_root: &Path) -> Vec<CacheSessionSummary> {
    let Ok(read_dir) = fs::read_dir(cache_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.starts_with('_') {
            continue;
        }
        let meta = load_cache_meta(&path);
        let title = meta
            .as_ref()
            .map(|m| m.title.clone())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| name.to_string());
        let entries_count = pack_loader::load_voice_pack(&path)
            .map(|p| p.entries.len())
            .unwrap_or(0);
        let size_bytes = dir_size_bytes(&path);
        out.push(CacheSessionSummary {
            folder_name: name.to_string(),
            path,
            title,
            entries_count,
            size_bytes,
        });
    }
    out.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    out
}

pub fn delete_cached_session(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        fs::remove_dir_all(dir)
            .map_err(|e| format!("删除缓存目录失败（{}）：{e}", dir.display()))?;
    }
    logger::info("bili", format!("已清理缓存目录：{}", dir.display()));
    Ok(())
}

pub fn clear_all_caches(cache_root: &Path) -> Result<usize, String> {
    let sessions = list_cached_sessions(cache_root);
    let mut removed = 0usize;
    for s in sessions {
        delete_cached_session(&s.path)?;
        removed += 1;
    }
    Ok(removed)
}

/// Exports a cached Bilibili live folder (`player-index.json` + `audio/*.mp3`)
/// as a standalone portable local voice pack into `dest_dir`.
pub fn export_cache_as_pack(cache_dir: &Path, dest_dir: &Path) -> Result<usize, String> {
    let pack = pack_loader::load_voice_pack(cache_dir)
        .map_err(|e| format!("当前缓存尚无可导出的有效语音条目：{e}"))?;
    if pack.entries.is_empty() {
        return Err("当前缓存暂无已解析的语音条目，请先缓冲一段后再导出。".to_string());
    }
    fs::create_dir_all(dest_dir.join("audio"))
        .map_err(|e| format!("无法创建导出目录（{}）：{e}", dest_dir.display()))?;

    let mut copied = 0usize;
    for entry in &pack.entries {
        let dst_audio = dest_dir.join(&entry.file);
        if let Some(parent) = dst_audio.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::copy(&entry.path, &dst_audio)
            .map_err(|e| format!("复制音频失败（{}）：{e}", entry.file))?;
        copied += 1;
    }

    let index_data = serde_json::to_vec_pretty(&pack.to_player_index())
        .map_err(|e| format!("序列化 player-index.json 失败：{e}"))?;
    fs::write(dest_dir.join("player-index.json"), index_data)
        .map_err(|e| format!("写入 player-index.json 失败：{e}"))?;

    logger::info(
        "bili",
        format!(
            "已导出独立本地语音包：{}（{} 条目）",
            dest_dir.display(),
            copied
        ),
    );
    Ok(copied)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            }
        }
    }
    total
}

/// Captures a single full-frame preview image from the Bilibili video stream at `at_sec`
/// so the user can visually verify/adjust the subtitle crop band for letterboxed videos.
pub fn capture_video_sample_frame(
    video: &BiliVideoInfo,
    at_sec: f64,
    tools: &ExternalTools,
) -> Result<CapturedImage, String> {
    let ffmpeg = tools
        .ffmpeg
        .as_ref()
        .ok_or_else(|| "未检测到 ffmpeg，无法截取视频预览帧。".to_string())?;
    let video_url = video
        .video_url
        .as_ref()
        .ok_or_else(|| "当前视频未获取到视频流地址。".to_string())?;

    let tmp_jpg = std::env::temp_dir().join(format!(
        "teyvat-bili-sample-{}-{}.jpg",
        std::process::id(),
        at_sec.floor() as u64
    ));
    let _ = fs::remove_file(&tmp_jpg);

    let headers_arg = format!(
        "Referer: {}\r\nUser-Agent: {}\r\n",
        video.referer, video.user_agent
    );
    run_ffmpeg(
        ffmpeg,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-headers",
            &headers_arg,
            "-ss",
            &format!("{:.3}", at_sec.max(0.0)),
            "-i",
            video_url,
            "-an",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            tmp_jpg.to_str().unwrap_or("sample.jpg"),
        ],
    )?;

    let dyn_img = image::open(&tmp_jpg)
        .map_err(|e| format!("读取视频示例帧失败：{e}"))?;
    let _ = fs::remove_file(&tmp_jpg);
    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(CapturedImage {
        rgba: rgba.into_raw(),
        width,
        height,
    })
}

/// Spawns the background sliding-window parser thread and returns its control handle.
pub fn start_live_parser(
    cfg: LiveParserConfig,
    on_update: Arc<dyn Fn() + Send + Sync>,
) -> Result<LiveBiliController, String> {
    if cfg.tools.ffmpeg.is_none() || cfg.tools.yt_dlp.is_none() {
        return Err("启动实时解析需要同时具备 yt-dlp 与 ffmpeg。".to_string());
    }

    let cache_dir = cfg.video.cache_dir.clone();
    fs::create_dir_all(cache_dir.join("audio"))
        .map_err(|e| format!("无法创建缓存目录（{}）：{e}", cache_dir.display()))?;

    let initial_pack = pack_loader::load_voice_pack(&cache_dir)
        .unwrap_or_else(|_| VoicePack::new(cache_dir.clone(), Vec::new()));
    let initial_entries = initial_pack.entries.len();

    let mut meta = load_cache_meta(&cache_dir).unwrap_or_else(|| LiveCacheMeta {
        bvid: cfg.video.bvid.clone(),
        page: cfg.video.page,
        title: cfg.video.title.clone(),
        duration_sec: cfg.video.duration_sec,
        parsed_ranges: Vec::new(),
        next_order: (initial_entries as u32) + 1,
    });
    if meta.next_order <= initial_entries as u32 {
        meta.next_order = (initial_entries as u32) + 1;
    }

    let pack_slot = Arc::new(RwLock::new(Arc::new(initial_pack)));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let target_state = Arc::new((Mutex::new(cfg.start_sec.max(0.0)), Condvar::new()));

    let track_label = if cfg.video.has_cn_subtitle {
        format!(
            "CC/AI 字幕快轨 ({})",
            cfg.video.cn_subtitle_lang.as_deref().unwrap_or("zh")
        )
    } else {
        format!(
            "硬字幕滑窗 OCR ({}{})",
            cfg.ocr_model.spec().name,
            if cfg.enable_vocal_separation {
                " + 人声分离"
            } else {
                " · 直出"
            }
        )
    };

    let buffered_until = buffered_until_from(&meta.parsed_ranges, cfg.start_sec);
    let status = Arc::new(Mutex::new(LiveStatusSnapshot {
        is_buffering: true,
        is_active: true,
        track_label,
        status_message: format!(
            "正在准备从 {} 起缓冲首段（约 10~20 秒）…",
            format_time_hms(cfg.start_sec)
        ),
        current_target_sec: cfg.start_sec.max(0.0),
        buffered_until_sec: buffered_until,
        parsed_ranges: meta.parsed_ranges.clone(),
        total_entries: initial_entries,
        last_error: None,
    }));

    let worker_stop = Arc::clone(&stop_flag);
    let worker_target = Arc::clone(&target_state);
    let worker_pack = Arc::clone(&pack_slot);
    let worker_status = Arc::clone(&status);

    std::thread::spawn(move || {
        run_live_worker(
            cfg,
            meta,
            worker_stop,
            worker_target,
            worker_pack,
            worker_status,
            on_update,
        );
    });

    Ok(LiveBiliController {
        stop_flag,
        target_state,
        pack_slot,
        status,
    })
}

#[derive(Debug, Clone)]
pub struct SubtitleEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub raw_lines: Vec<String>,
}

fn run_live_worker(
    mut cfg: LiveParserConfig,
    mut meta: LiveCacheMeta,
    stop_flag: Arc<AtomicBool>,
    target_state: Arc<(Mutex<f64>, Condvar)>,
    pack_slot: Arc<RwLock<Arc<VoicePack>>>,
    status: Arc<Mutex<LiveStatusSnapshot>>,
    on_update: Arc<dyn Fn() + Send + Sync>,
) {
    let set_status = |buffering: bool, msg: String, err: Option<String>| {
        if let Ok(mut s) = status.lock() {
            s.is_buffering = buffering;
            s.status_message = msg;
            s.last_error = err;
        }
        on_update();
    };

    // Preload ONNX OCR engine once if needed for hard-subtitle mode
    let onnx_engine: Option<Arc<OcrEngine>> =
        if !cfg.video.has_cn_subtitle && cfg.ocr_model.is_external() {
            match ocr_engine::load_onnx_engine(ocr_engine::default_models_dir(), cfg.ocr_model) {
                Ok(e) => Some(e),
                Err(err) => {
                    logger::warn("bili", format!("滑窗 OCR 加载外置模型失败，回退系统 OCR：{err}"));
                    None
                }
            }
        } else {
            None
        };

    // Track A: If CC/AI subtitle exists, try fetching full subtitle cue list once.
    let cc_cues: Option<Vec<SubtitleEvent>> = if cfg.video.has_cn_subtitle {
        set_status(
            true,
            "检测到中文 CC/AI 字幕，正在拉取字幕时间轴…".to_string(),
            None,
        );
        match fetch_cc_subtitles(&cfg.video, &cfg.auth, &cfg.tools) {
            Ok(cues) if !cues.is_empty() => {
                logger::info(
                    "bili",
                    format!("CC/AI 字幕快轨就绪：共 {} 条字幕时间轴", cues.len()),
                );
                Some(cues)
            }
            Ok(_) => {
                logger::warn("bili", "拉取到的 CC/AI 字幕为空，自动切换为硬字幕滑窗 OCR");
                None
            }
            Err(err) => {
                logger::warn("bili", format!("拉取 CC/AI 字幕失败，自动切换硬字幕滑窗 OCR：{err}"));
                None
            }
        }
    } else {
        None
    };

    // If CC fallback triggered and ONNX engine wasn't loaded yet, load it now.
    let onnx_engine = if cc_cues.is_none() && onnx_engine.is_none() && cfg.ocr_model.is_external() {
        ocr_engine::load_onnx_engine(ocr_engine::default_models_dir(), cfg.ocr_model).ok()
    } else {
        onnx_engine
    };

    let duration = cfg.video.duration_sec.max(1.0);
    let mut consecutive_errors: u32 = 0;

    while !stop_flag.load(Ordering::SeqCst) {
        let target_sec = *target_state.0.lock().unwrap();
        let next_window = pick_next_unparsed_window(
            &meta.parsed_ranges,
            target_sec,
            duration,
            AHEAD_BUFFER_SECS,
            WINDOW_SECS,
        );

        let Some((win_start, win_end)) = next_window else {
            let buffered_until = buffered_until_from(&meta.parsed_ranges, target_sec);
            let total = pack_slot.read().unwrap().entries.len();
            if let Ok(mut s) = status.lock() {
                s.is_buffering = false;
                s.buffered_until_sec = buffered_until;
                s.parsed_ranges = meta.parsed_ranges.clone();
                s.total_entries = total;
                s.status_message = if buffered_until >= duration - 1.0 {
                    format!("当前进度至片尾已全部缓冲完毕（共 {total} 句可播）。")
                } else {
                    format!(
                        "已超前缓冲至 {}（共 {total} 句），等待进度推进…",
                        format_time_hms(buffered_until)
                    )
                };
            }
            on_update();

            // Wait until target moves or stop is requested
            let guard = target_state.0.lock().unwrap();
            let _ = target_state
                .1
                .wait_timeout(guard, Duration::from_secs(2))
                .unwrap();
            continue;
        };

        // Pause if we're already far ahead of target
        if win_start > target_sec + MAX_AHEAD_SECS {
            let guard = target_state.0.lock().unwrap();
            let _ = target_state
                .1
                .wait_timeout(guard, Duration::from_secs(2))
                .unwrap();
            continue;
        }

        let seg_start = (win_start - WINDOW_OVERLAP_SECS).max(0.0);
        let seg_end = (win_end + WINDOW_OVERLAP_SECS).min(duration);
        set_status(
            true,
            format!(
                "正在实时解析 {} ~ {}…",
                format_time_hms(win_start),
                format_time_hms(win_end)
            ),
            None,
        );

        let parse_res = process_window(
            &cfg,
            &mut meta,
            seg_start,
            seg_end,
            cc_cues.as_deref(),
            onnx_engine.as_deref(),
            &stop_flag,
        );

        match parse_res {
            Ok(new_entries) => {
                consecutive_errors = 0;
                let added = new_entries.len();
                if !new_entries.is_empty() {
                    let updated_pack = {
                        let current = pack_slot.read().unwrap().clone();
                        Arc::new(current.with_merged_entries(new_entries))
                    };
                    persist_voice_pack_index(&cfg.video.cache_dir, &updated_pack);
                    *pack_slot.write().unwrap() = updated_pack;
                }
                merge_range(&mut meta.parsed_ranges, win_start, win_end);
                save_cache_meta(&cfg.video.cache_dir, &meta);

                let total = pack_slot.read().unwrap().entries.len();
                let buffered_until = buffered_until_from(&meta.parsed_ranges, target_sec);
                logger::info(
                    "bili",
                    format!(
                        "窗口 {}~{} 解析完成：新增 {} 句，累计 {} 句，连续缓冲至 {}",
                        format_time_hms(win_start),
                        format_time_hms(win_end),
                        added,
                        total,
                        format_time_hms(buffered_until)
                    ),
                );
                if let Ok(mut s) = status.lock() {
                    s.buffered_until_sec = buffered_until;
                    s.parsed_ranges = meta.parsed_ranges.clone();
                    s.total_entries = total;
                    s.last_error = None;
                    s.status_message = format!(
                        "已缓冲至 {}（累计 {total} 句，可直接开始播放）",
                        format_time_hms(buffered_until)
                    );
                }
                on_update();
            }
            Err(err) => {
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                consecutive_errors += 1;
                logger::warn(
                    "bili",
                    format!(
                        "窗口 {}~{} 解析失败（第 {} 次）：{err}",
                        format_time_hms(win_start),
                        format_time_hms(win_end),
                        consecutive_errors
                    ),
                );

                // Auto-refresh expired DASH stream URLs once on failure
                if consecutive_errors == 1 {
                    set_status(
                        true,
                        "流地址可能已过期，正在自动刷新 B 站直链重试…".to_string(),
                        None,
                    );
                    if let Ok(refreshed) = probe_video(
                        &cfg.video.webpage_url,
                        cfg.video.page,
                        &cfg.auth,
                        &cfg.tools,
                    ) {
                        cfg.video.audio_url = refreshed.audio_url;
                        cfg.video.video_url = refreshed.video_url;
                        cfg.video.referer = refreshed.referer;
                        cfg.video.user_agent = refreshed.user_agent;
                        continue;
                    }
                }

                set_status(
                    false,
                    format!("缓冲遇到错误：{err}"),
                    Some(err),
                );
                if consecutive_errors >= 3 {
                    // Sleep longer before retrying so we don't hammer Bilibili
                    let guard = target_state.0.lock().unwrap();
                    let _ = target_state
                        .1
                        .wait_timeout(guard, Duration::from_secs(10))
                        .unwrap();
                } else {
                    std::thread::sleep(Duration::from_secs(2));
                }
            }
        }
    }

    if let Ok(mut s) = status.lock() {
        s.is_buffering = false;
        s.is_active = false;
        s.status_message = "实时解析已停止。".to_string();
    }
    on_update();
    logger::info("bili", "B 站实时解析后台线程已退出。");
}

fn process_window(
    cfg: &LiveParserConfig,
    meta: &mut LiveCacheMeta,
    seg_start: f64,
    seg_end: f64,
    cc_cues: Option<&[SubtitleEvent]>,
    onnx_engine: Option<&OcrEngine>,
    stop_flag: &AtomicBool,
) -> Result<Vec<LoadedVoiceEntry>, String> {
    let seg_dur = (seg_end - seg_start).max(1.0);
    let ffmpeg = cfg
        .tools
        .ffmpeg
        .as_ref()
        .ok_or_else(|| "未找到 ffmpeg".to_string())?;

    let tmp_dir = cfg.video.cache_dir.join(format!(
        "_tmp_{}_{}",
        seg_start.floor() as u64,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("创建临时工作目录失败：{e}"))?;

    let cleanup = || {
        let _ = fs::remove_dir_all(&tmp_dir);
    };

    let headers_arg = format!(
        "Referer: {}\r\nUser-Agent: {}\r\n",
        cfg.video.referer, cfg.video.user_agent
    );
    let raw_wav = tmp_dir.join("window.wav");
    let frames_dir = tmp_dir.join("frames");

    // Step 1 & 2A: Fetch audio chunk and (when hard-subtitle mode) cropped video frames IN PARALLEL!
    let ss_arg = format!("{seg_start:.3}");
    let t_arg = format!("{seg_dur:.3}");
    let crop_y = cfg.crop_top.clamp(0.0, 0.90);
    let crop_h = cfg.crop_height.clamp(0.08, 1.0 - crop_y);
    let vf_arg = format!("fps={FRAME_FPS},crop=iw:ih*{crop_h:.4}:0:ih*{crop_y:.4}");

    let need_frames = cc_cues.is_none();
    if need_frames {
        fs::create_dir_all(&frames_dir).map_err(|e| {
            cleanup();
            format!("创建帧目录失败：{e}")
        })?;
    }

    let video_url_opt = cfg.video.video_url.as_deref();
    if need_frames && video_url_opt.is_none() {
        cleanup();
        return Err("未获取到视频流地址，无法执行硬字幕识别".to_string());
    }

    let headers_ref = headers_arg.as_str();
    let ss_ref = ss_arg.as_str();
    let t_ref = t_arg.as_str();
    let vf_ref = vf_arg.as_str();
    let audio_url_ref = cfg.video.audio_url.as_str();
    let raw_wav_ref = raw_wav.as_path();
    let frames_dir_ref = frames_dir.as_path();

    let (audio_res, frames_res) = std::thread::scope(|s| {
        let audio_handle = s.spawn(move || {
            run_ffmpeg(
                ffmpeg,
                &[
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-headers",
                    headers_ref,
                    "-ss",
                    ss_ref,
                    "-t",
                    t_ref,
                    "-i",
                    audio_url_ref,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_s16le",
                    raw_wav_ref.to_str().unwrap_or("window.wav"),
                ],
            )
        });

        let frames_handle = if need_frames {
            let vurl = video_url_opt.unwrap();
            let frame_pattern = frames_dir_ref.join("f_%04d.jpg");
            Some(s.spawn(move || {
                run_ffmpeg(
                    ffmpeg,
                    &[
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-headers",
                        headers_ref,
                        "-ss",
                        ss_ref,
                        "-t",
                        t_ref,
                        "-i",
                        vurl,
                        "-an",
                        "-vf",
                        vf_ref,
                        "-q:v",
                        "3",
                        frame_pattern.to_str().unwrap_or("f_%04d.jpg"),
                    ],
                )
            }))
        } else {
            None
        };

        let a = audio_handle
            .join()
            .unwrap_or_else(|_| Err("音频拉取线程异常".to_string()));
        let f = match frames_handle {
            Some(h) => h
                .join()
                .unwrap_or_else(|_| Err("视频抽帧线程异常".to_string())),
            None => Ok(()),
        };
        (a, f)
    });

    audio_res.map_err(|e| {
        cleanup();
        format!("拉取音频分片失败：{e}")
    })?;
    frames_res.map_err(|e| {
        cleanup();
        format!("抽帧拉取失败：{e}")
    })?;

    if stop_flag.load(Ordering::SeqCst) {
        cleanup();
        return Err("已停止".to_string());
    }

    // Step 2B: Obtain subtitle events (either from CC/AI fast-track or hard-subtitle OCR)
    let events: Vec<SubtitleEvent> = if let Some(all_cues) = cc_cues {
        all_cues
            .iter()
            .filter(|c| c.end_sec >= seg_start && c.start_sec <= seg_end)
            .cloned()
            .collect()
    } else {
        extract_subtitle_events_from_frames(
            &frames_dir,
            seg_start,
            onnx_engine,
            stop_flag,
        )
    };

    if stop_flag.load(Ordering::SeqCst) {
        cleanup();
        return Err("已停止".to_string());
    }

    if events.is_empty() {
        cleanup();
        return Ok(Vec::new());
    }

    // Step 3: Optional Demucs vocal separation on this 60s window
    let source_wav = if cfg.enable_vocal_separation {
        if let Some(demucs_bin) = &cfg.tools.demucs {
            match run_demucs_vocals(demucs_bin, cfg.tools.demucs_is_mlx, &raw_wav, &tmp_dir) {
                Ok(vocals_wav) => vocals_wav,
                Err(err) => {
                    logger::warn("bili", format!("人声分离失败，本窗口回退原音轨直出：{err}"));
                    raw_wav.clone()
                }
            }
        } else {
            raw_wav.clone()
        }
    } else {
        raw_wav.clone()
    };

    // Step 4: Prefer Silero VAD (when enabled & installed) to distinguish speech from BGM,
    // falling back cleanly to adaptive RMS energy VAD.
    let silero_profile = if cfg.use_silero_vad && vad_engine::is_installed(ocr_engine::default_models_dir()) {
        let vad_path = vad_engine::default_model_path();
        match vad_engine::compute_speech_probs_for_wav(&vad_path, &source_wav) {
            Ok((frame_sec, probs)) => Some(WavEnergyProfile {
                frame_sec,
                rms_frames: probs,
                noise_floor: 0.18, // -> threshold ~0.40 speech probability
            }),
            Err(err) => {
                logger::warn("vad", format!("Silero VAD 执行失败，回退能量 VAD：{err}"));
                None
            }
        }
    } else {
        None
    };
    let vad_profile = silero_profile.or_else(|| compute_wav_energy_profile(&source_wav).ok());
    let audio_dir = cfg.video.cache_dir.join("audio");
    fs::create_dir_all(&audio_dir).map_err(|e| {
        cleanup();
        format!("创建音频缓存目录失败：{e}")
    })?;

    let mut entries = Vec::with_capacity(events.len());
    let mut seen_norm_in_window: HashSet<String> = HashSet::new();

    for (idx, ev) in events.iter().enumerate() {
        if stop_flag.load(Ordering::SeqCst) {
            break;
        }
        let norm = text_normalizer::normalize(&ev.text);
        if norm.chars().count() < 2 {
            continue;
        }
        // Avoid duplicating identical consecutive cut inside the same 60s window
        let dedup_key = format!("{}_{}", (ev.start_sec / 4.0).floor() as u64, norm);
        if !seen_norm_in_window.insert(dedup_key) {
            continue;
        }

        let prev_end_rel = if idx > 0 {
            (events[idx - 1].end_sec - seg_start).max(0.0)
        } else {
            0.0
        };
        let next_start_rel = if idx + 1 < events.len() {
            (events[idx + 1].start_sec - seg_start).min(seg_dur)
        } else {
            seg_dur
        };

        let raw_rel_start = (ev.start_sec - seg_start).clamp(0.0, seg_dur);
        let raw_rel_end = (ev.end_sec - seg_start).clamp(raw_rel_start + 0.35, seg_dur);

        let (slice_start, slice_end) = if let Some(ref prof) = vad_profile {
            refine_bounds_with_vad(
                prof,
                raw_rel_start,
                raw_rel_end,
                prev_end_rel,
                next_start_rel,
                seg_dur,
            )
        } else {
            let s = (raw_rel_start - 0.10).max(prev_end_rel);
            let e = (raw_rel_end + 0.25).min(next_start_rel.max(s + 0.4)).min(seg_dur);
            (s, e)
        };

        let slice_dur = (slice_end - slice_start).max(0.30);
        let abs_start_ms = ((seg_start + slice_start) * 1000.0).round() as u64;
        let order = meta.next_order;
        meta.next_order = meta.next_order.saturating_add(1);

        let rel_file = format!("audio/{order:04}_{abs_start_ms:08}.mp3");
        let abs_file = cfg.video.cache_dir.join(&rel_file);

        let slice_ok = run_ffmpeg(
            ffmpeg,
            &[
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                &format!("{slice_start:.3}"),
                "-t",
                &format!("{slice_dur:.3}"),
                "-i",
                source_wav.to_str().unwrap_or("window.wav"),
                "-af",
                "dynaudnorm=f=150:g=15:p=0.92",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                abs_file.to_str().unwrap_or("clip.mp3"),
            ],
        )
        .is_ok();

        if !slice_ok || !abs_file.is_file() {
            continue;
        }

        let mut signatures = Vec::new();
        let mut sig_digests = HashSet::new();
        let body_sig = text_normalizer::make_signature(&ev.text);
        if body_sig.length >= 1 && sig_digests.insert(body_sig.digest.clone()) {
            signatures.push(body_sig);
        }
        // Also index full concatenated OCR lines (without speaker stripped) as secondary signature
        if ev.raw_lines.len() >= 2 {
            let joined = ev.raw_lines.join("");
            let full_sig = text_normalizer::make_signature(&joined);
            if full_sig.length >= 2 && sig_digests.insert(full_sig.digest.clone()) {
                signatures.push(full_sig);
            }
        }
        if signatures.is_empty() {
            continue;
        }

        let id = text_normalizer::digest(&format!("{}_{}_{}", cfg.video.bvid, abs_start_ms, norm));
        entries.push(LoadedVoiceEntry {
            id,
            file: rel_file,
            path: abs_file,
            order: Some(order),
            video_time_sec: Some(seg_start + slice_start),
            signatures,
        });
    }

    cleanup();
    Ok(entries)
}

fn run_ffmpeg(ffmpeg: &Path, args: &[&str]) -> Result<(), String> {
    let mut cmd = Command::new(ffmpeg);
    configure_background_command(&mut cmd);
    cmd.args(args).stdout(Stdio::null()).stderr(Stdio::piped());
    let output = cmd
        .output()
        .map_err(|e| format!("无法执行 ffmpeg：{e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let last = stderr.lines().last().unwrap_or("未知错误").trim();
        return Err(last.to_string());
    }
    Ok(())
}

fn run_demucs_vocals(
    demucs_bin: &Path,
    is_mlx: bool,
    input_wav: &Path,
    tmp_dir: &Path,
) -> Result<PathBuf, String> {
    let out_dir = tmp_dir.join("demucs_out");
    let _ = fs::create_dir_all(&out_dir);
    let started = Instant::now();

    let mut cmd = Command::new(demucs_bin);
    configure_background_command(&mut cmd);
    if is_mlx {
        cmd.args([
            "--two-stems",
            "vocals",
            "-o",
            out_dir.to_str().unwrap_or("demucs_out"),
            input_wav.to_str().unwrap_or("window.wav"),
        ]);
    } else {
        cmd.args([
            "-n",
            "htdemucs",
            "--two-stems=vocals",
            "-o",
            out_dir.to_str().unwrap_or("demucs_out"),
            input_wav.to_str().unwrap_or("window.wav"),
        ]);
    }
    cmd.stdout(Stdio::null()).stderr(Stdio::piped());

    let output = cmd
        .output()
        .map_err(|e| format!("启动 Demucs 失败：{e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let last = stderr.lines().last().unwrap_or("未知错误").trim();
        return Err(last.to_string());
    }

    // Locate `vocals.wav` anywhere under `out_dir`
    if let Some(found) = find_file_recursive(&out_dir, "vocals.wav") {
        logger::info(
            "bili",
            format!("Demucs 窗口人声分离完成，耗时 {} ms", started.elapsed().as_millis()),
        );
        return Ok(found);
    }
    Err("Demucs 未输出 vocals.wav".to_string())
}

fn find_file_recursive(dir: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.file_name().and_then(|n| n.to_str()) == Some(target_name) {
            return Some(p);
        }
        if p.is_dir() {
            if let Some(found) = find_file_recursive(&p, target_name) {
                return Some(found);
            }
        }
    }
    None
}

/// Runs fast thumbnail deduplication + OCR across extracted video frames and
/// merges consecutive matching frames into clean dialogue events.
fn extract_subtitle_events_from_frames(
    frames_dir: &Path,
    seg_start: f64,
    onnx_engine: Option<&OcrEngine>,
    stop_flag: &AtomicBool,
) -> Vec<SubtitleEvent> {
    let Ok(read_dir) = fs::read_dir(frames_dir) else {
        return Vec::new();
    };
    let mut frame_paths: Vec<PathBuf> = read_dir
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jpg"))
        .collect();
    frame_paths.sort();

    let mut prev_thumb: Option<[u8; 256]> = None;
    let mut last_frame_text: Option<(String, Vec<String>)> = None;
    let mut events: Vec<SubtitleEvent> = Vec::new();

    for (idx, path) in frame_paths.iter().enumerate() {
        if stop_flag.load(Ordering::SeqCst) {
            break;
        }
        let t = seg_start + (idx as f64) / FRAME_FPS;

        let Ok(dyn_img) = image::open(path) else {
            continue;
        };
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let thumb = compute_thumb_32x8(rgba.as_raw(), w, h);

        let changed = match prev_thumb {
            Some(prev) => thumb_mad(&prev, &thumb) >= 4.5,
            None => true,
        };
        prev_thumb = Some(thumb);

        let cur_text = if !changed {
            last_frame_text.clone()
        } else {
            let lines = ocr_video_frame(rgba.as_raw(), w, h, onnx_engine);
            let extracted = extract_dialogue_body(&lines);
            last_frame_text = extracted.clone();
            extracted
        };

        let Some((body, raw_lines)) = cur_text else {
            continue;
        };
        let norm = text_normalizer::normalize(&body);
        if norm.chars().count() < 2 {
            continue;
        }

        if let Some(last_ev) = events.last_mut() {
            let last_norm = text_normalizer::normalize(&last_ev.text);
            let gap = t - last_ev.end_sec;
            if gap <= 1.1 && is_same_dialogue_text(&last_norm, &norm) {
                last_ev.end_sec = t + (1.0 / FRAME_FPS);
                // Keep the longer/cleaner text version
                if norm.chars().count() > last_norm.chars().count() {
                    last_ev.text = body;
                    last_ev.raw_lines = raw_lines;
                }
                continue;
            }
        }

        events.push(SubtitleEvent {
            start_sec: t,
            end_sec: t + (1.0 / FRAME_FPS),
            text: body,
            raw_lines,
        });
    }

    events
}

fn ocr_video_frame(
    rgba: &[u8],
    width: u32,
    height: u32,
    onnx_engine: Option<&OcrEngine>,
) -> Vec<String> {
    let lines = if let Some(engine) = onnx_engine {
        ocr_engine::recognize_with_onnx(engine, rgba, width, height, false).unwrap_or_default()
    } else {
        // System native OCR benefits from white-text enhancement on game frames
        let enhanced = image_preprocess::enhance_white_subtitle(rgba, width, height, false);
        let res = if let Some((enh_px, ew, eh)) = enhanced {
            platform::recognize_image(&enh_px, ew, eh, false, 1).unwrap_or_default()
        } else {
            Vec::new()
        };
        if !res.is_empty() {
            res
        } else {
            platform::recognize_image(rgba, width, height, false, 1).unwrap_or_default()
        }
    };
    let raw: Vec<String> = lines.into_iter().map(|l| l.text).collect();
    subtitle_extractor::sanitize_ocr_lines(&raw)
}

/// Extracts the primary dialogue body from sanitized OCR lines, stripping a
/// standalone Genshin speaker-name header line when present.
fn extract_dialogue_body(lines: &[String]) -> Option<(String, Vec<String>)> {
    if lines.is_empty() {
        return None;
    }
    if lines.len() == 1 {
        let single = strip_colon_speaker(&lines[0]);
        if text_normalizer::normalize(&single).chars().count() >= 2 {
            return Some((single, lines.to_vec()));
        }
        return None;
    }

    // If first line looks like a short speaker name (<= 14 chars, no sentence punctuation),
    // treat remaining lines as the dialogue body.
    let first = lines[0].trim();
    let first_chars = first.chars().count();
    let has_punct = first
        .chars()
        .any(|c| matches!(c, '。' | '！' | '？' | '!' | '?' | '，' | ',' | '…'));
    let body = if first_chars <= 14 && !has_punct {
        lines[1..].join("")
    } else {
        lines.join("")
    };

    let cleaned = strip_colon_speaker(&body);
    if text_normalizer::normalize(&cleaned).chars().count() >= 2 {
        Some((cleaned, lines.to_vec()))
    } else {
        None
    }
}

fn strip_colon_speaker(s: &str) -> String {
    for delim in ['：', ':'] {
        if let Some((prefix, rest)) = s.split_once(delim) {
            let p_len = prefix.trim().chars().count();
            if p_len >= 1 && p_len <= 12 && !rest.trim().is_empty() {
                return rest.trim().to_string();
            }
        }
    }
    s.trim().to_string()
}

fn is_same_dialogue_text(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.contains(b) || b.contains(a) {
        let shorter = a.chars().count().min(b.chars().count());
        let longer = a.chars().count().max(b.chars().count());
        if shorter >= 4 && (shorter as f64 / longer as f64) >= 0.6 {
            return true;
        }
    }
    // Character bigram Dice similarity >= 0.65 handles minor 1-2 char OCR flicker
    let set_a: HashSet<(char, char)> = a
        .chars()
        .collect::<Vec<_>>()
        .windows(2)
        .map(|w| (w[0], w[1]))
        .collect();
    let set_b: HashSet<(char, char)> = b
        .chars()
        .collect::<Vec<_>>()
        .windows(2)
        .map(|w| (w[0], w[1]))
        .collect();
    if set_a.is_empty() || set_b.is_empty() {
        return false;
    }
    let inter = set_a.intersection(&set_b).count();
    let dice = (2.0 * inter as f64) / ((set_a.len() + set_b.len()) as f64);
    dice >= 0.65
}

fn compute_thumb_32x8(rgba: &[u8], w: u32, h: u32) -> [u8; 256] {
    let mut out = [0u8; 256];
    if w == 0 || h == 0 {
        return out;
    }
    for ty in 0..8usize {
        let sy = (ty * h as usize) / 8;
        for tx in 0..32usize {
            let sx = (tx * w as usize) / 32;
            let idx = (sy * w as usize + sx) * 4;
            if idx + 2 < rgba.len() {
                let r = rgba[idx] as u32;
                let g = rgba[idx + 1] as u32;
                let b = rgba[idx + 2] as u32;
                out[ty * 32 + tx] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            }
        }
    }
    out
}

fn thumb_mad(a: &[u8; 256], b: &[u8; 256]) -> f32 {
    let sum: u32 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u32)
        .sum();
    sum as f32 / 256.0
}

// MARK: - Lightweight adaptive RMS energy VAD on 16-bit mono WAV

struct WavEnergyProfile {
    frame_sec: f64,
    rms_frames: Vec<f32>,
    noise_floor: f32,
}

fn compute_wav_energy_profile(wav_path: &Path) -> Result<WavEnergyProfile, String> {
    let mut file = File::open(wav_path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        return Err("无效 WAV 文件".to_string());
    }

    let sample_rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap_or([0; 4])).max(8000);
    // Locate "data" chunk
    let mut pos = 12usize;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let data_end = (data_start + chunk_size).min(bytes.len());
        if chunk_id == b"data" {
            data_slice = &bytes[data_start..data_end];
            break;
        }
        pos = data_start + chunk_size + (chunk_size % 2);
    }

    let frame_samples = ((sample_rate as f64) * 0.02) as usize; // 20 ms frames
    let frame_bytes = frame_samples * 2;
    if frame_bytes == 0 || data_slice.len() < frame_bytes {
        return Err("WAV 数据过短".to_string());
    }

    let mut rms_frames = Vec::with_capacity(data_slice.len() / frame_bytes);
    for chunk in data_slice.chunks_exact(frame_bytes) {
        let mut sum_sq: f64 = 0.0;
        for s in chunk.chunks_exact(2) {
            let val = i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.0;
            sum_sq += val * val;
        }
        rms_frames.push((sum_sq / frame_samples as f64).sqrt() as f32);
    }

    let mut sorted = rms_frames.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p20 = sorted[(sorted.len() / 5).min(sorted.len().saturating_sub(1))];
    let noise_floor = p20.max(0.004);

    Ok(WavEnergyProfile {
        frame_sec: 0.02,
        rms_frames,
        noise_floor,
    })
}

fn refine_bounds_with_vad(
    prof: &WavEnergyProfile,
    sub_start: f64,
    sub_end: f64,
    prev_end: f64,
    next_start: f64,
    seg_dur: f64,
) -> (f64, f64) {
    let search_start = (sub_start - 0.50).max(prev_end).max(0.0);
    let search_end = (sub_end + 0.60).min(next_start).min(seg_dur);
    if search_end <= search_start + 0.20 || prof.rms_frames.is_empty() {
        return (sub_start.max(prev_end), sub_end.min(next_start).max(sub_start + 0.35));
    }

    let i0 = ((search_start / prof.frame_sec).floor() as usize).min(prof.rms_frames.len() - 1);
    let i1 = ((search_end / prof.frame_sec).ceil() as usize).min(prof.rms_frames.len() - 1);
    let threshold = (prof.noise_floor * 2.2).max(0.015);

    let first_speech = (i0..=i1).find(|&i| prof.rms_frames[i] >= threshold);
    let last_speech = (i0..=i1).rev().find(|&i| prof.rms_frames[i] >= threshold);

    match (first_speech, last_speech) {
        (Some(s_idx), Some(e_idx)) if e_idx >= s_idx => {
            let s = ((s_idx as f64) * prof.frame_sec - 0.08).max(prev_end).max(0.0);
            let e = (((e_idx + 1) as f64) * prof.frame_sec + 0.15)
                .min(next_start)
                .min(seg_dur);
            if e - s >= 0.30 {
                (s, e)
            } else {
                (sub_start.max(prev_end), sub_end.min(next_start).max(sub_start + 0.35))
            }
        }
        _ => (sub_start.max(prev_end), sub_end.min(next_start).max(sub_start + 0.35)),
    }
}

// MARK: - CC/AI subtitle fetcher & WebVTT/SRT parser

fn fetch_cc_subtitles(
    video: &BiliVideoInfo,
    auth: &BiliAuthMode,
    tools: &ExternalTools,
) -> Result<Vec<SubtitleEvent>, String> {
    let yt_dlp = tools
        .yt_dlp
        .as_ref()
        .ok_or_else(|| "未检测到 yt-dlp".to_string())?;
    let subs_dir = video.cache_dir.join("_subs");
    let _ = fs::remove_dir_all(&subs_dir);
    fs::create_dir_all(&subs_dir).map_err(|e| e.to_string())?;

    let auth_args = prepare_auth_args(auth, &app_paths::get().cache_dir)?;
    let lang = video.cn_subtitle_lang.as_deref().unwrap_or("zh-CN,zh-Hans,zh,ai-zh");

    let mut cmd = Command::new(yt_dlp);
    configure_background_command(&mut cmd);
    cmd.args([
        "--no-playlist",
        "--skip-download",
        "--write-sub",
        "--write-auto-sub",
        "--sub-lang",
        lang,
        "--sub-format",
        "vtt/srt/best",
        "--no-warnings",
        "-o",
        subs_dir.join("sub.%(ext)s").to_str().unwrap_or("sub.%(ext)s"),
    ]);
    for arg in &auth_args {
        cmd.arg(arg);
    }
    cmd.arg(&video.webpage_url);
    cmd.stdout(Stdio::null()).stderr(Stdio::piped());

    let output = cmd.output().map_err(|e| format!("拉取字幕失败：{e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(stderr.lines().last().unwrap_or("拉取字幕失败").to_string());
    }

    let mut sub_file: Option<PathBuf> = None;
    if let Ok(entries) = fs::read_dir(&subs_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if matches!(ext, "vtt" | "srt") {
                    sub_file = Some(p);
                    break;
                }
            }
        }
    }

    let Some(path) = sub_file else {
        return Ok(Vec::new());
    };
    let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
    Ok(parse_vtt_or_srt(&content))
}

pub fn parse_vtt_or_srt(content: &str) -> Vec<SubtitleEvent> {
    let mut events = Vec::new();
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.contains("-->") {
            let mut parts = line.split("-->");
            let start = parts.next().and_then(|s| parse_subtitle_ts(s.trim()));
            let end = parts
                .next()
                .and_then(|s| s.split_whitespace().next())
                .and_then(parse_subtitle_ts);
            i += 1;
            let mut text_lines = Vec::new();
            while i < lines.len() && !lines[i].trim().is_empty() {
                let cleaned = strip_html_tags(lines[i].trim());
                if !cleaned.is_empty() {
                    text_lines.push(cleaned);
                }
                i += 1;
            }
            if let (Some(s), Some(e)) = (start, end) {
                if !text_lines.is_empty() && e > s {
                    let joined = text_lines.join("");
                    let body = strip_colon_speaker(&joined);
                    if text_normalizer::normalize(&body).chars().count() >= 2 {
                        events.push(SubtitleEvent {
                            start_sec: s,
                            end_sec: e,
                            text: body,
                            raw_lines: text_lines,
                        });
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    events
}

fn parse_subtitle_ts(raw: &str) -> Option<f64> {
    let s = raw.trim().replace(',', ".");
    parse_time_input(&s)
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_string()
}

// MARK: - Interval tracking helpers

pub fn merge_range(ranges: &mut Vec<(f64, f64)>, start: f64, end: f64) {
    if end <= start {
        return;
    }
    ranges.push((start, end));
    ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1.0 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    *ranges = merged;
}

/// Returns how far continuous coverage extends starting from `from_sec`.
pub fn buffered_until_from(ranges: &[(f64, f64)], from_sec: f64) -> f64 {
    let mut cur = from_sec.max(0.0);
    for &(s, e) in ranges {
        if s <= cur + 1.0 && e > cur {
            cur = e;
        }
    }
    cur
}

/// Picks the next unparsed window inside `[target_sec, min(duration, target_sec + ahead)]`.
pub fn pick_next_unparsed_window(
    ranges: &[(f64, f64)],
    target_sec: f64,
    duration: f64,
    ahead: f64,
    window_len: f64,
) -> Option<(f64, f64)> {
    let start_cursor = buffered_until_from(ranges, target_sec);
    let horizon = (target_sec + ahead).min(duration);
    if start_cursor >= horizon - 1.0 || start_cursor >= duration - 1.0 {
        return None;
    }
    let end = (start_cursor + window_len).min(duration);
    if end - start_cursor < 1.0 {
        return None;
    }
    Some((start_cursor, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "live network test against Bilibili BV1UDyCzAEY8; run with --ignored --nocapture"]
    fn live_probe_and_parse_bv1udyczaey8_window() {
        let tools = ExternalTools::detect();
        println!(
            "Tools: yt-dlp={:?}, ffmpeg={:?}, demucs={:?}",
            tools.yt_dlp, tools.ffmpeg, tools.demucs
        );
        assert!(tools.live_ready(), "yt-dlp and ffmpeg must be installed");

        let t0 = Instant::now();
        let mut video = probe_video(
            "https://www.bilibili.com/video/BV1UDyCzAEY8/?t=1485",
            1,
            &BiliAuthMode::Guest,
            &tools,
        )
        .expect("probe_video should succeed");
        println!(
            "Probed in {} ms: bvid={}, title={}, dur={:.1}s, height={:?}, cc={:?}, suggested_start={}",
            t0.elapsed().as_millis(),
            video.bvid,
            video.title,
            video.duration_sec,
            video.video_height,
            video.cn_subtitle_lang,
            video.suggested_start_sec
        );

        let tmp_cache = std::env::temp_dir().join(format!("teyvat-bili-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_cache);
        video.cache_dir = tmp_cache.clone();

        let cfg = LiveParserConfig {
            video,
            auth: BiliAuthMode::Guest,
            start_sec: 1485.0,
            ocr_model: OcrModelId::SystemNative,
            enable_vocal_separation: false,
            use_silero_vad: false,
            crop_top: 0.75,
            crop_height: 0.25,
            tools,
        };
        let mut meta = LiveCacheMeta {
            bvid: cfg.video.bvid.clone(),
            page: 1,
            title: cfg.video.title.clone(),
            duration_sec: cfg.video.duration_sec,
            parsed_ranges: Vec::new(),
            next_order: 1,
        };
        let stop = AtomicBool::new(false);

        let t1 = Instant::now();
        let entries = process_window(&cfg, &mut meta, 1485.0, 1515.0, None, None, &stop)
            .expect("process_window should succeed");
        println!(
            "Parsed 30s window in {} ms -> {} entries:",
            t1.elapsed().as_millis(),
            entries.len()
        );
        for e in &entries {
            let sz = fs::metadata(&e.path).map(|m| m.len()).unwrap_or(0);
            println!(
                "  #{:?} t={:?} file={} ({} bytes) sigs={}",
                e.order,
                e.video_time_sec.map(format_time_hms),
                e.file,
                sz,
                e.signatures.len()
            );
        }
        assert!(
            !entries.is_empty(),
            "30s dialogue window at 00:24:45 should produce at least 1 voice entry"
        );
        let _ = fs::remove_dir_all(&tmp_cache);
    }
}
