use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::app_paths;
use crate::bilibili_live::BrowserCookieSource;
use crate::core::crop_geometry::{NormalizedRect, SubtitlePreset};
use crate::logger;

const MAX_RECENT_ITEMS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SavedSourceMode {
    LocalPack,
    BilibiliLive,
}

impl Default for SavedSourceMode {
    fn default() -> Self {
        Self::LocalPack
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SavedAuthChoice {
    Guest,
    Browser,
    CookiesFile,
    SessData,
}

impl Default for SavedAuthChoice {
    fn default() -> Self {
        Self::Guest
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentBiliItem {
    pub bvid: String,
    pub url: String,
    pub page: u32,
    pub title: String,
    pub last_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub source_mode: SavedSourceMode,
    pub last_pack_path: String,
    pub recent_packs: Vec<String>,
    pub last_bili_url: String,
    pub last_bili_page: u32,
    pub last_bili_start_sec: f64,
    pub recent_bili: Vec<RecentBiliItem>,
    pub auth_choice: SavedAuthChoice,
    pub browser_source: BrowserCookieSource,
    pub cookies_file: String,
    pub enable_vocal_sep: bool,
    pub use_silero_vad: bool,
    pub bili_crop_top: f32,
    pub bili_crop_height: f32,
    pub volume: f32,
    pub auto_advance_space: bool,
    pub hotkeys_enabled: bool,
    pub preset_manual: bool,
    pub manual_selection: Option<NormalizedRect>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            source_mode: SavedSourceMode::LocalPack,
            last_pack_path: String::new(),
            recent_packs: Vec::new(),
            last_bili_url: String::new(),
            last_bili_page: 1,
            last_bili_start_sec: 0.0,
            recent_bili: Vec::new(),
            auth_choice: SavedAuthChoice::Guest,
            browser_source: BrowserCookieSource::Chrome,
            cookies_file: String::new(),
            enable_vocal_sep: false,
            use_silero_vad: true,
            bili_crop_top: 0.75,
            bili_crop_height: 0.25,
            volume: 1.0,
            auto_advance_space: false,
            hotkeys_enabled: true,
            preset_manual: false,
            manual_selection: None,
        }
    }
}

impl AppConfig {
    pub fn preset(&self) -> SubtitlePreset {
        if self.preset_manual {
            SubtitlePreset::Manual
        } else {
            SubtitlePreset::GenshinAuto
        }
    }

    pub fn push_recent_pack(&mut self, path: &str) {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return;
        }
        self.last_pack_path = trimmed.to_string();
        self.recent_packs.retain(|p| p != trimmed);
        self.recent_packs.insert(0, trimmed.to_string());
        self.recent_packs.truncate(MAX_RECENT_ITEMS);
    }

    pub fn upsert_recent_bili(&mut self, item: RecentBiliItem) {
        self.last_bili_url = item.url.clone();
        self.last_bili_page = item.page;
        self.last_bili_start_sec = item.last_sec;
        self.recent_bili
            .retain(|existing| !(existing.bvid == item.bvid && existing.page == item.page));
        self.recent_bili.insert(0, item);
        self.recent_bili.truncate(MAX_RECENT_ITEMS);
    }

    pub fn update_bili_resume_sec(&mut self, bvid: &str, page: u32, sec: f64) {
        self.last_bili_start_sec = sec;
        if let Some(existing) = self
            .recent_bili
            .iter_mut()
            .find(|item| item.bvid == bvid && item.page == page)
        {
            existing.last_sec = sec;
        }
    }
}

pub fn config_path_in(launch_dir: &Path) -> std::path::PathBuf {
    launch_dir.join("config.json")
}

pub fn load_from(launch_dir: &Path) -> AppConfig {
    let path = config_path_in(launch_dir);
    let Ok(text) = fs::read_to_string(&path) else {
        return AppConfig::default();
    };
    match serde_json::from_str::<AppConfig>(&text) {
        Ok(mut cfg) => {
            cfg.volume = cfg.volume.clamp(0.0, 2.0);
            cfg.bili_crop_top = cfg.bili_crop_top.clamp(0.0, 0.90);
            cfg.bili_crop_height = cfg.bili_crop_height.clamp(0.08, 1.0 - cfg.bili_crop_top);
            cfg.last_bili_page = cfg.last_bili_page.max(1);
            // Never auto-select SessData without user entering it in this session
            if cfg.auth_choice == SavedAuthChoice::SessData {
                cfg.auth_choice = SavedAuthChoice::Guest;
            }
            cfg
        }
        Err(err) => {
            logger::warn("config", format!("读取 config.json 失败，使用默认配置：{err}"));
            AppConfig::default()
        }
    }
}

pub fn save_to(launch_dir: &Path, cfg: &AppConfig) {
    let path = config_path_in(launch_dir);
    let tmp = launch_dir.join("config.json.part");
    if let Ok(json) = serde_json::to_string_pretty(cfg) {
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}

pub fn load() -> AppConfig {
    load_from(&app_paths::get().launch_dir)
}

pub fn save(cfg: &AppConfig) {
    save_to(&app_paths::get().launch_dir, cfg);
}
