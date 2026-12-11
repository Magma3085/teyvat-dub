use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, Rounding, Stroke, TextureHandle, TextureOptions, Vec2,
    ViewportCommand, WindowLevel,
};

use crate::app_config::{self, AppConfig, RecentBiliItem, SavedAuthChoice, SavedSourceMode};
use crate::app_paths;
use crate::audio::VoiceAudioPlayer;
use crate::bilibili_live::{
    self, BiliAuthMode, BiliVideoInfo, BrowserCookieSource, CacheSessionSummary,
    LiveBiliController, LiveParserConfig, LiveStatusSnapshot,
};
use crate::core::crop_geometry::{self, NormalizedRect, RectF, SubtitlePreset};
use crate::core::image_preprocess;
use crate::core::pack_loader;
use crate::core::pack_model::VoicePack;
use crate::core::subtitle_extractor::{self, SubtitleMatchKind, SubtitleResolution};
use crate::core::voice_gate::{VoiceGate, VoiceGateAction};
use crate::external_tools::{self, DownloadableTool, ExternalTools, ToolDownloadProgress};
use crate::logger::{self, LogLevel};
use crate::ocr_engine::{self, DownloadProgress, OcrModelId, ALL_MODELS};
use crate::platform::{self, CapturedImage, GlobalHotkeyAction, ShareableWindow};
use crate::vad_engine::{self, VadDownloadProgress};
use pure_onnx_ocr::OcrEngine;

const CAPTURE_INTERVAL: Duration = Duration::from_millis(150);
const RUNTIME_MISS_LIMIT: usize = 6; // ~900 ms at 150 ms interval
const CURSOR_EXPIRY: Duration = Duration::from_secs(120);
const AUTO_ADVANCE_DELAY: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusKind {
    Idle,
    Working,
    Playing,
    Warning,
    Error,
}

impl StatusKind {
    fn color(self) -> Color32 {
        match self {
            Self::Idle => Color32::from_rgb(130, 138, 148),
            Self::Working => Color32::from_rgb(56, 132, 244),
            Self::Playing => Color32::from_rgb(46, 174, 96),
            Self::Warning => Color32::from_rgb(230, 148, 36),
            Self::Error => Color32::from_rgb(220, 68, 68),
        }
    }
}

#[derive(Debug, Clone)]
struct OcrDiagEntry {
    time: String,
    engine: String,
    ms: u128,
    outcome: String,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceSourceMode {
    LocalPack,
    BilibiliLive,
}

impl From<SavedSourceMode> for VoiceSourceMode {
    fn from(v: SavedSourceMode) -> Self {
        match v {
            SavedSourceMode::LocalPack => Self::LocalPack,
            SavedSourceMode::BilibiliLive => Self::BilibiliLive,
        }
    }
}

impl From<VoiceSourceMode> for SavedSourceMode {
    fn from(v: VoiceSourceMode) -> Self {
        match v {
            VoiceSourceMode::LocalPack => Self::LocalPack,
            VoiceSourceMode::BilibiliLive => Self::BilibiliLive,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthChoice {
    Guest,
    Browser,
    CookiesFile,
    SessData,
}

impl From<SavedAuthChoice> for AuthChoice {
    fn from(v: SavedAuthChoice) -> Self {
        match v {
            SavedAuthChoice::Guest => Self::Guest,
            SavedAuthChoice::Browser => Self::Browser,
            SavedAuthChoice::CookiesFile => Self::CookiesFile,
            SavedAuthChoice::SessData => Self::SessData,
        }
    }
}

impl From<AuthChoice> for SavedAuthChoice {
    fn from(v: AuthChoice) -> Self {
        match v {
            AuthChoice::Guest => Self::Guest,
            AuthChoice::Browser => Self::Browser,
            AuthChoice::CookiesFile => Self::CookiesFile,
            AuthChoice::SessData => Self::SessData,
        }
    }
}

struct SharedState {
    config: AppConfig,
    source_mode: VoiceSourceMode,

    pack: Option<Arc<VoicePack>>,
    pack_path: String,
    package_status: String,
    is_loading_pack: bool,

    // Bilibili live parsing state
    tools: ExternalTools,
    tool_download: Option<ToolDownloadProgress>,
    bili_url_input: String,
    bili_page_input: String,
    bili_start_time_input: String,
    bili_jump_time_input: String,
    bili_auth_choice: AuthChoice,
    bili_browser_source: BrowserCookieSource,
    bili_cookies_file: String,
    bili_sessdata: String,
    bili_enable_vocal_sep: bool,
    bili_use_silero_vad: bool,
    bili_crop_top: f32,
    bili_crop_height: f32,
    bili_is_probing: bool,
    bili_probe_notice: Option<(String, StatusKind)>,
    bili_video: Option<BiliVideoInfo>,
    live_matched_video_sec: Option<f64>,

    // Bilibili sample frame crop preview & cache manager
    show_bili_crop_modal: bool,
    bili_sample_loading: bool,
    pending_bili_sample: Option<CapturedImage>,
    bili_sample_size: Option<(u32, u32)>,
    show_cache_manager: bool,
    cached_sessions: Vec<CacheSessionSummary>,
    cache_notice: Option<(String, StatusKind)>,

    windows: Vec<ShareableWindow>,
    show_window_picker: bool,
    is_fetching_windows: bool,
    selected_window: Option<ShareableWindow>,

    pending_preview: Option<CapturedImage>,
    preview_size: Option<(u32, u32)>,
    has_preview: bool,
    is_preview_loading: bool,
    preset: SubtitlePreset,
    selection: Option<NormalizedRect>,

    is_running: bool,
    status_text: String,
    status_kind: StatusKind,
    last_ocr_text: String,
    last_matched_file: String,
    cursor_order: Option<u32>,
    auto_advance_space: bool,
    hotkeys_enabled: bool,
    volume: f32,
    compact_hud: bool,
    permission_needed: bool,
    ocr_diag: VecDeque<OcrDiagEntry>,

    selected_ocr_model: OcrModelId,
    show_model_manager: bool,
    show_log_viewer: bool,
    active_download: Option<DownloadProgress>,
    vad_download: Option<VadDownloadProgress>,
    model_notice: Option<(String, StatusKind)>,
}

impl Default for SharedState {
    fn default() -> Self {
        let cfg = app_config::load();
        let initial_model = ocr_engine::load_saved_selection(ocr_engine::default_models_dir());
        let tools = ExternalTools::detect();
        logger::info(
            "ocr",
            format!("启动默认 OCR 引擎：{}", initial_model.spec().name),
        );
        logger::info(
            "tools",
            format!(
                "外部工具检测：yt-dlp={:?} | ffmpeg={:?} | demucs={:?}",
                tools.yt_dlp, tools.ffmpeg, tools.demucs
            ),
        );
        let enable_vocal_sep = cfg.enable_vocal_sep && tools.demucs.is_some();
        Self {
            source_mode: cfg.source_mode.into(),

            pack: None,
            pack_path: cfg.last_pack_path.clone(),
            package_status: if cfg.last_pack_path.is_empty() {
                "尚未选择提取包".to_string()
            } else {
                "正在恢复上次使用的提取包…".to_string()
            },
            is_loading_pack: false,

            tools,
            tool_download: None,
            bili_url_input: cfg.last_bili_url.clone(),
            bili_page_input: cfg.last_bili_page.max(1).to_string(),
            bili_start_time_input: bilibili_live::format_time_hms(cfg.last_bili_start_sec),
            bili_jump_time_input: String::new(),
            bili_auth_choice: cfg.auth_choice.into(),
            bili_browser_source: cfg.browser_source,
            bili_cookies_file: cfg.cookies_file.clone(),
            bili_sessdata: String::new(),
            bili_enable_vocal_sep: enable_vocal_sep,
            bili_use_silero_vad: cfg.use_silero_vad,
            bili_crop_top: cfg.bili_crop_top,
            bili_crop_height: cfg.bili_crop_height,
            bili_is_probing: false,
            bili_probe_notice: None,
            bili_video: None,
            live_matched_video_sec: None,

            show_bili_crop_modal: false,
            bili_sample_loading: false,
            pending_bili_sample: None,
            bili_sample_size: None,
            show_cache_manager: false,
            cached_sessions: Vec::new(),
            cache_notice: None,

            windows: Vec::new(),
            show_window_picker: false,
            is_fetching_windows: false,
            selected_window: None,

            pending_preview: None,
            preview_size: None,
            has_preview: false,
            is_preview_loading: false,
            preset: cfg.preset(),
            selection: cfg.manual_selection,

            is_running: false,
            status_text: "请选择提取包（或切换到 B 站视频实时解析），再选择游戏或浏览器窗口。"
                .to_string(),
            status_kind: StatusKind::Idle,
            last_ocr_text: String::new(),
            last_matched_file: String::new(),
            cursor_order: None,
            auto_advance_space: cfg.auto_advance_space,
            hotkeys_enabled: cfg.hotkeys_enabled,
            volume: cfg.volume,
            compact_hud: false,
            permission_needed: false,
            ocr_diag: VecDeque::with_capacity(8),

            selected_ocr_model: initial_model,
            show_model_manager: false,
            show_log_viewer: false,
            active_download: None,
            vad_download: None,
            model_notice: None,
            config: cfg,
        }
    }
}

pub fn run_gui() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("提瓦特伴音 · teyvat-dub")
            .with_inner_size([840.0, 780.0])
            .with_min_inner_size([700.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "提瓦特伴音",
        options,
        Box::new(|cc| {
            install_cjk_fonts(&cc.egui_ctx);
            Ok(Box::new(WorkshopApp::new(cc.egui_ctx.clone())))
        }),
    )
}

fn install_cjk_fonts(ctx: &egui::Context) {
    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
        ]
    } else if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
    };

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "system_cjk".to_owned(),
                egui::FontData::from_owned(bytes),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "system_cjk".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("system_cjk".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

struct WorkshopApp {
    ctx: egui::Context,
    shared: Arc<Mutex<SharedState>>,
    run_generation: Arc<AtomicU64>,
    preview_generation: Arc<AtomicU64>,
    pack_generation: Arc<AtomicU64>,
    cursor_reset_gen: Arc<AtomicU64>,
    preview_refresh_requested: Arc<AtomicBool>,
    auto_advance_enabled: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU32>,
    replay_gen: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    download_cancel: Arc<AtomicBool>,
    tool_download_cancel: Arc<AtomicBool>,
    vad_download_cancel: Arc<AtomicBool>,
    bili_probe_generation: Arc<AtomicU64>,
    live_controller: Option<Arc<LiveBiliController>>,

    preview_texture: Option<TextureHandle>,
    bili_sample_texture: Option<TextureHandle>,
    drag_start: Option<Pos2>,
    drag_current: Option<Pos2>,
    last_hotkey_mask: u32,
}

impl WorkshopApp {
    fn new(ctx: egui::Context) -> Self {
        let state = SharedState::default();
        let initial_vol = state.volume;
        let initial_auto = state.auto_advance_space;
        let initial_pack_path = state.pack_path.clone();
        let mut app = Self {
            ctx,
            shared: Arc::new(Mutex::new(state)),
            run_generation: Arc::new(AtomicU64::new(0)),
            preview_generation: Arc::new(AtomicU64::new(0)),
            pack_generation: Arc::new(AtomicU64::new(0)),
            cursor_reset_gen: Arc::new(AtomicU64::new(0)),
            preview_refresh_requested: Arc::new(AtomicBool::new(false)),
            auto_advance_enabled: Arc::new(AtomicBool::new(initial_auto)),
            volume_bits: Arc::new(AtomicU32::new(initial_vol.to_bits())),
            replay_gen: Arc::new(AtomicU64::new(0)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            download_cancel: Arc::new(AtomicBool::new(false)),
            tool_download_cancel: Arc::new(AtomicBool::new(false)),
            vad_download_cancel: Arc::new(AtomicBool::new(false)),
            bili_probe_generation: Arc::new(AtomicU64::new(0)),
            live_controller: None,
            preview_texture: None,
            bili_sample_texture: None,
            drag_start: None,
            drag_current: None,
            last_hotkey_mask: 0,
        };
        if !initial_pack_path.is_empty() {
            let p = PathBuf::from(&initial_pack_path);
            if p.is_dir() {
                app.load_package_path(p);
            } else {
                let mut s = app.shared.lock().unwrap();
                s.package_status = "尚未选择提取包".to_string();
                s.pack_path.clear();
            }
        }
        app
    }

    fn persist_config(&self) {
        let cfg = {
            let mut s = self.shared.lock().unwrap();
            s.config.source_mode = s.source_mode.into();
            s.config.auth_choice = s.bili_auth_choice.into();
            s.config.browser_source = s.bili_browser_source;
            s.config.cookies_file = s.bili_cookies_file.clone();
            s.config.enable_vocal_sep = s.bili_enable_vocal_sep;
            s.config.use_silero_vad = s.bili_use_silero_vad;
            s.config.bili_crop_top = s.bili_crop_top;
            s.config.bili_crop_height = s.bili_crop_height;
            s.config.volume = s.volume;
            s.config.auto_advance_space = s.auto_advance_space;
            s.config.hotkeys_enabled = s.hotkeys_enabled;
            s.config.preset_manual = s.preset == SubtitlePreset::Manual;
            s.config.manual_selection = if s.preset == SubtitlePreset::Manual {
                s.selection
            } else {
                None
            };
            let resume_info = s
                .bili_video
                .as_ref()
                .zip(s.live_matched_video_sec)
                .map(|(v, sec)| (v.bvid.clone(), v.page, sec));
            if let Some((bvid, page, sec)) = resume_info {
                s.config.update_bili_resume_sec(&bvid, page, sec);
            }
            s.config.clone()
        };
        app_config::save(&cfg);
    }

    fn set_volume(&mut self, vol: f32) {
        let clamped = vol.clamp(0.0, 2.0);
        self.volume_bits.store(clamped.to_bits(), Ordering::SeqCst);
        {
            let mut s = self.shared.lock().unwrap();
            s.volume = clamped;
        }
        self.persist_config();
    }

    fn trigger_replay(&mut self) {
        self.replay_gen.fetch_add(1, Ordering::SeqCst);
    }

    fn set_compact_hud(&mut self, compact: bool, ctx: &egui::Context) {
        {
            let mut s = self.shared.lock().unwrap();
            s.compact_hud = compact;
        }
        if compact {
            ctx.send_viewport_cmd(ViewportCommand::WindowLevel(WindowLevel::AlwaysOnTop));
            ctx.send_viewport_cmd(ViewportCommand::MinInnerSize(Vec2::new(420.0, 108.0)));
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(Vec2::new(560.0, 126.0)));
        } else {
            ctx.send_viewport_cmd(ViewportCommand::WindowLevel(WindowLevel::Normal));
            ctx.send_viewport_cmd(ViewportCommand::MinInnerSize(Vec2::new(700.0, 620.0)));
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(Vec2::new(860.0, 820.0)));
        }
    }

    fn start_tool_download(&mut self, tool: DownloadableTool) {
        {
            let mut s = self.shared.lock().unwrap();
            if s.tool_download.is_some() {
                return;
            }
            s.tool_download = Some(ToolDownloadProgress {
                tool,
                downloaded_bytes: 0,
                total_bytes: tool.estimated_bytes(),
            });
            s.bili_probe_notice = Some((
                format!("正在下载 {} 到 tools 文件夹…", tool.display_name()),
                StatusKind::Working,
            ));
        }
        self.tool_download_cancel.store(false, Ordering::SeqCst);
        let cancel = Arc::clone(&self.tool_download_cancel);
        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let shared_p = Arc::clone(&shared);
            let ctx_p = ctx.clone();
            let res = external_tools::download_tool(tool, &cancel, move |p| {
                if let Ok(mut s) = shared_p.lock() {
                    s.tool_download = Some(p);
                }
                ctx_p.request_repaint();
            });
            let mut s = shared.lock().unwrap();
            s.tool_download = None;
            match res {
                Ok(_) => {
                    s.tools = ExternalTools::detect();
                    s.bili_probe_notice = Some((
                        format!("{} 已下载到 tools 目录并就绪。", tool.display_name()),
                        StatusKind::Playing,
                    ));
                }
                Err(err) => {
                    let kind = if err.contains("取消") {
                        StatusKind::Warning
                    } else {
                        StatusKind::Error
                    };
                    s.bili_probe_notice = Some((err, kind));
                }
            }
            ctx.request_repaint();
        });
    }

    fn cancel_tool_download(&mut self) {
        self.tool_download_cancel.store(true, Ordering::SeqCst);
    }

    fn start_vad_download(&mut self) {
        {
            let mut s = self.shared.lock().unwrap();
            if s.vad_download.is_some() {
                return;
            }
            s.vad_download = Some(VadDownloadProgress {
                downloaded_bytes: 0,
                total_bytes: vad_engine::SILERO_VAD_BYTES,
            });
            s.model_notice = Some(("正在下载 Silero VAD v5（约 2.1 MB）…".to_string(), StatusKind::Working));
        }
        self.vad_download_cancel.store(false, Ordering::SeqCst);
        let cancel = Arc::clone(&self.vad_download_cancel);
        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();
        let models_dir = ocr_engine::default_models_dir().to_path_buf();

        thread::spawn(move || {
            let shared_p = Arc::clone(&shared);
            let ctx_p = ctx.clone();
            let res = vad_engine::download_model(&models_dir, &cancel, move |p| {
                if let Ok(mut s) = shared_p.lock() {
                    s.vad_download = Some(p);
                }
                ctx_p.request_repaint();
            });
            let mut s = shared.lock().unwrap();
            s.vad_download = None;
            match res {
                Ok(()) => {
                    s.bili_use_silero_vad = true;
                    s.model_notice = Some((
                        "Silero VAD v5 下载并校验完成，B 站实时切句将自动启用精准人声边界检测。"
                            .to_string(),
                        StatusKind::Playing,
                    ));
                }
                Err(err) => {
                    let kind = if err.contains("取消") {
                        StatusKind::Warning
                    } else {
                        StatusKind::Error
                    };
                    s.model_notice = Some((err, kind));
                }
            }
            ctx.request_repaint();
        });
    }

    fn cancel_vad_download(&mut self) {
        self.vad_download_cancel.store(true, Ordering::SeqCst);
    }

    fn delete_vad_model(&mut self) {
        let models_dir = ocr_engine::default_models_dir();
        match vad_engine::delete_model(models_dir) {
            Ok(()) => {
                let mut s = self.shared.lock().unwrap();
                s.model_notice = Some(("已删除 Silero VAD 模型。".to_string(), StatusKind::Idle));
            }
            Err(err) => {
                let mut s = self.shared.lock().unwrap();
                s.model_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn capture_bili_sample_frame(&mut self) {
        let (video, at_sec, tools) = {
            let mut s = self.shared.lock().unwrap();
            let Some(v) = s.bili_video.clone() else {
                return;
            };
            if s.bili_sample_loading {
                return;
            }
            let t = bilibili_live::parse_time_input(&s.bili_start_time_input)
                .unwrap_or(v.suggested_start_sec);
            s.show_bili_crop_modal = true;
            s.bili_sample_loading = true;
            (v, t, s.tools.clone())
        };

        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();
        thread::spawn(move || {
            let res = bilibili_live::capture_video_sample_frame(&video, at_sec, &tools);
            let mut s = shared.lock().unwrap();
            s.bili_sample_loading = false;
            match res {
                Ok(img) => {
                    s.bili_sample_size = Some((img.width, img.height));
                    s.pending_bili_sample = Some(img);
                }
                Err(err) => {
                    s.bili_probe_notice = Some((format!("抓取示例帧失败：{err}"), StatusKind::Warning));
                }
            }
            ctx.request_repaint();
        });
    }

    fn open_cache_manager(&mut self) {
        let sessions = bilibili_live::list_cached_sessions(&app_paths::get().cache_dir);
        let mut s = self.shared.lock().unwrap();
        s.cached_sessions = sessions;
        s.cache_notice = None;
        s.show_cache_manager = true;
    }

    fn delete_cached_item(&mut self, dir: PathBuf) {
        let is_current = self
            .shared
            .lock()
            .unwrap()
            .bili_video
            .as_ref()
            .map(|v| v.cache_dir == dir)
            .unwrap_or(false);
        if is_current {
            self.stop_live_buffering();
        }
        match bilibili_live::delete_cached_session(&dir) {
            Ok(()) => {
                let sessions = bilibili_live::list_cached_sessions(&app_paths::get().cache_dir);
                let mut s = self.shared.lock().unwrap();
                s.cached_sessions = sessions;
                s.cache_notice = Some(("已清理所选缓存目录。".to_string(), StatusKind::Playing));
            }
            Err(err) => {
                let mut s = self.shared.lock().unwrap();
                s.cache_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn clear_all_caches(&mut self) {
        self.stop_live_buffering();
        match bilibili_live::clear_all_caches(&app_paths::get().cache_dir) {
            Ok(n) => {
                let mut s = self.shared.lock().unwrap();
                s.cached_sessions.clear();
                s.cache_notice = Some((format!("已清理全部 {n} 个缓存目录。"), StatusKind::Playing));
            }
            Err(err) => {
                let mut s = self.shared.lock().unwrap();
                s.cache_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn export_cache_folder(&mut self, cache_dir: PathBuf) {
        let Some(dest) = rfd::FileDialog::new()
            .set_title("选择导出独立本地语音包的目标文件夹")
            .pick_folder()
        else {
            return;
        };
        match bilibili_live::export_cache_as_pack(&cache_dir, &dest) {
            Ok(count) => {
                let mut s = self.shared.lock().unwrap();
                s.cache_notice = Some((
                    format!("已导出 {count} 个语音条目至：{}", dest.display()),
                    StatusKind::Playing,
                ));
            }
            Err(err) => {
                let mut s = self.shared.lock().unwrap();
                s.cache_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn set_source_mode(&mut self, mode: VoiceSourceMode) {
        let changed = {
            let s = self.shared.lock().unwrap();
            s.source_mode != mode
        };
        if !changed {
            return;
        }
        self.stop_with_reason(Some("已停止：配音来源模式已切换"), StatusKind::Idle);
        {
            let mut s = self.shared.lock().unwrap();
            s.source_mode = mode;
        }
        self.persist_config();
        logger::info("app", format!("切换配音来源模式：{mode:?}"));
    }

    fn refresh_external_tools(&mut self) {
        let tools = ExternalTools::detect();
        logger::info(
            "tools",
            format!(
                "重新检测外部工具：yt-dlp={:?} | ffmpeg={:?} | demucs={:?}",
                tools.yt_dlp, tools.ffmpeg, tools.demucs
            ),
        );
        let mut s = self.shared.lock().unwrap();
        if tools.demucs.is_none() {
            s.bili_enable_vocal_sep = false;
        }
        s.tools = tools;
    }

    fn pick_cookies_file(&mut self) {
        let Some(file) = rfd::FileDialog::new()
            .set_title("选择 Netscape 格式的 B 站 cookies.txt 文件")
            .add_filter("Cookie 文件", &["txt"])
            .pick_file()
        else {
            return;
        };
        let mut s = self.shared.lock().unwrap();
        s.bili_cookies_file = file.display().to_string();
        s.bili_auth_choice = AuthChoice::CookiesFile;
    }

    fn build_auth_mode(s: &SharedState) -> BiliAuthMode {
        match s.bili_auth_choice {
            AuthChoice::Guest => BiliAuthMode::Guest,
            AuthChoice::Browser => BiliAuthMode::BrowserCookies(s.bili_browser_source),
            AuthChoice::CookiesFile => BiliAuthMode::CookiesFile(PathBuf::from(&s.bili_cookies_file)),
            AuthChoice::SessData => BiliAuthMode::SessData(s.bili_sessdata.clone()),
        }
    }

    fn probe_bilibili_video(&mut self) {
        let (raw_url, page, auth, tools) = {
            let mut s = self.shared.lock().unwrap();
            if s.bili_is_probing {
                return;
            }
            if !s.tools.live_ready() {
                let msg = s
                    .tools
                    .missing_required_summary()
                    .unwrap_or_else(|| "请先安装 yt-dlp 和 ffmpeg。".to_string());
                s.bili_probe_notice = Some((msg, StatusKind::Warning));
                return;
            }
            let page = s.bili_page_input.trim().parse::<u32>().unwrap_or(1).max(1);
            let auth = Self::build_auth_mode(&s);
            let raw_url = s.bili_url_input.clone();
            let tools = s.tools.clone();
            s.bili_is_probing = true;
            s.bili_probe_notice = Some(("正在通过 yt-dlp 解析 B 站视频信息…".to_string(), StatusKind::Working));
            (raw_url, page, auth, tools)
        };

        self.stop_live_buffering();

        let gen = self.bili_probe_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let probe_gen = Arc::clone(&self.bili_probe_generation);
        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let result = bilibili_live::probe_video(&raw_url, page, &auth, &tools);
            if probe_gen.load(Ordering::SeqCst) != gen {
                return;
            }
            let mut s = shared.lock().unwrap();
            s.bili_is_probing = false;
            match result {
                Ok(info) => {
                    s.bili_page_input = info.page.to_string();
                    s.bili_start_time_input = bilibili_live::format_time_hms(info.suggested_start_sec);
                    let cache_hint = if info.cached_entries > 0 {
                        format!("（已发现本地缓存 {} 句，可秒载复用）", info.cached_entries)
                    } else {
                        String::new()
                    };
                    let mode_hint = if info.has_cn_subtitle {
                        "检测到中文 CC/AI 字幕，将走字幕快轨"
                    } else {
                        "无 CC 字幕，将走硬字幕滑窗 OCR 实时解析"
                    };
                    s.bili_probe_notice = Some((
                        format!("视频解析成功：{mode_hint}{cache_hint}"),
                        StatusKind::Playing,
                    ));
                    s.config.upsert_recent_bili(RecentBiliItem {
                        bvid: info.bvid.clone(),
                        url: info.webpage_url.clone(),
                        page: info.page,
                        title: info.title.clone(),
                        last_sec: info.suggested_start_sec,
                    });
                    let cfg_clone = s.config.clone();
                    s.bili_video = Some(info);
                    drop(s);
                    app_config::save(&cfg_clone);
                }
                Err(err) => {
                    s.bili_video = None;
                    s.bili_probe_notice = Some((err, StatusKind::Error));
                }
            }
            ctx.request_repaint();
        });
    }

    fn start_live_buffering(&mut self) {
        self.stop_live_buffering();

        let cfg = {
            let mut s = self.shared.lock().unwrap();
            let Some(video) = s.bili_video.clone() else {
                s.bili_probe_notice = Some(("请先解析 B 站视频链接。".to_string(), StatusKind::Warning));
                return;
            };
            let start_sec = bilibili_live::parse_time_input(&s.bili_start_time_input)
                .unwrap_or(0.0)
                .min(video.duration_sec.max(0.0));
            s.bili_start_time_input = bilibili_live::format_time_hms(start_sec);
            s.live_matched_video_sec = Some(start_sec);
            let auth = Self::build_auth_mode(&s);
            LiveParserConfig {
                video,
                auth,
                start_sec,
                ocr_model: s.selected_ocr_model,
                enable_vocal_separation: s.bili_enable_vocal_sep && s.tools.demucs.is_some(),
                use_silero_vad: s.bili_use_silero_vad,
                crop_top: s.bili_crop_top,
                crop_height: s.bili_crop_height,
                tools: s.tools.clone(),
            }
        };

        let ctx = self.ctx.clone();
        let on_update: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            ctx.request_repaint();
        });

        match bilibili_live::start_live_parser(cfg, on_update) {
            Ok(controller) => {
                self.live_controller = Some(Arc::new(controller));
                let mut s = self.shared.lock().unwrap();
                s.bili_probe_notice = Some((
                    "实时滑窗缓冲已启动，约 10~20 秒出首段即可点击“开始播放”边缓冲边玩。".to_string(),
                    StatusKind::Working,
                ));
            }
            Err(err) => {
                logger::error("bili", &err);
                let mut s = self.shared.lock().unwrap();
                s.bili_probe_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn stop_live_buffering(&mut self) {
        if let Some(ctrl) = self.live_controller.take() {
            let was_running_bili = {
                let s = self.shared.lock().unwrap();
                s.is_running && s.source_mode == VoiceSourceMode::BilibiliLive
            };
            if was_running_bili {
                self.stop_with_reason(Some("已停止：B 站实时缓冲已关闭"), StatusKind::Idle);
            }
            ctrl.stop();
        }
    }

    fn nudge_live_time(&mut self, delta_sec: f64) {
        let max_dur = self
            .shared
            .lock()
            .unwrap()
            .bili_video
            .as_ref()
            .map(|v| v.duration_sec)
            .unwrap_or(0.0);
        if let Some(ctrl) = &self.live_controller {
            let next = ctrl.nudge_sec(delta_sec, max_dur);
            self.reset_cursor();
            let mut s = self.shared.lock().unwrap();
            s.live_matched_video_sec = Some(next);
            s.bili_start_time_input = bilibili_live::format_time_hms(next);
            s.status_text = format!(
                "已微调目标视频进度至 {}，后台优先缓冲该位置附近片段。",
                bilibili_live::format_time_hms(next)
            );
            s.status_kind = StatusKind::Working;
            logger::info(
                "bili",
                format!(
                    "用户微调实时进度 ({delta_sec:+.0}s) -> {}",
                    bilibili_live::format_time_hms(next)
                ),
            );
        }
    }

    fn jump_live_time(&mut self) {
        let (target_opt, max_dur) = {
            let s = self.shared.lock().unwrap();
            let parsed = bilibili_live::parse_time_input(&s.bili_jump_time_input);
            let dur = s.bili_video.as_ref().map(|v| v.duration_sec).unwrap_or(0.0);
            (parsed, dur)
        };
        let Some(raw_sec) = target_opt else {
            let mut s = self.shared.lock().unwrap();
            s.status_text = "跳转时间格式无效，请输入如 24:45、00:24:45 或 1485。".to_string();
            s.status_kind = StatusKind::Warning;
            return;
        };
        let clamped = if max_dur > 0.0 {
            raw_sec.clamp(0.0, max_dur)
        } else {
            raw_sec.max(0.0)
        };
        if let Some(ctrl) = &self.live_controller {
            ctrl.set_target_sec(clamped);
            self.reset_cursor();
            let mut s = self.shared.lock().unwrap();
            s.live_matched_video_sec = Some(clamped);
            s.bili_start_time_input = bilibili_live::format_time_hms(clamped);
            s.status_text = format!(
                "已跳转目标视频进度至 {}，后台优先缓冲中…",
                bilibili_live::format_time_hms(clamped)
            );
            s.status_kind = StatusKind::Working;
            logger::info(
                "bili",
                format!("用户手动跳转实时进度 -> {}", bilibili_live::format_time_hms(clamped)),
            );
        }
    }

    fn open_tools_folder(&mut self) {
        let dir = &app_paths::get().tools_dir;
        if let Err(err) = app_paths::open_directory(dir) {
            logger::error("paths", &err);
            let mut s = self.shared.lock().unwrap();
            s.bili_probe_notice = Some((err, StatusKind::Error));
        }
    }

    fn open_bili_cache_folder(&mut self) {
        let dir = {
            let s = self.shared.lock().unwrap();
            s.bili_video
                .as_ref()
                .map(|v| v.cache_dir.clone())
                .unwrap_or_else(|| app_paths::get().cache_dir.clone())
        };
        if let Err(err) = app_paths::open_directory(&dir) {
            logger::error("paths", &err);
            let mut s = self.shared.lock().unwrap();
            s.bili_probe_notice = Some((err, StatusKind::Error));
        }
    }

    fn select_ocr_model(&mut self, id: OcrModelId) {
        let models_dir = ocr_engine::default_models_dir();
        if !ocr_engine::is_model_installed(models_dir, id) {
            let mut s = self.shared.lock().unwrap();
            s.model_notice = Some((
                format!("模型 {} 尚未下载，请先点击下载。", id.spec().name),
                StatusKind::Warning,
            ));
            return;
        }
        let was_running = self.shared.lock().unwrap().is_running;
        if was_running {
            self.stop_with_reason(Some("已停止：OCR 识别引擎已切换"), StatusKind::Idle);
        }
        ocr_engine::save_selection(models_dir, id);
        logger::info("ocr", format!("用户切换 OCR 识别引擎为：{}", id.spec().name));
        let mut s = self.shared.lock().unwrap();
        s.selected_ocr_model = id;
        s.model_notice = Some((
            format!("已切换为「{}」，点击“开始播放”即生效。", id.spec().name),
            StatusKind::Playing,
        ));
    }

    fn start_model_download(&mut self, id: OcrModelId) {
        if !id.is_external() {
            return;
        }
        {
            let mut s = self.shared.lock().unwrap();
            if s.active_download.is_some() {
                s.model_notice = Some((
                    "当前已有模型正在下载中，请等待完成或先取消。".to_string(),
                    StatusKind::Warning,
                ));
                return;
            }
            let spec = id.spec();
            s.active_download = Some(DownloadProgress {
                model_id: id,
                file_index: 1,
                file_count: spec.files.len(),
                current_file_label: "正在连接下载源…".to_string(),
                downloaded_bytes: 0,
                total_bytes: spec.total_bytes(),
            });
            s.model_notice = Some((
                format!("正在下载 {}（{}）…", spec.name, spec.size_label),
                StatusKind::Working,
            ));
        }

        self.download_cancel.store(false, Ordering::SeqCst);
        let cancel = Arc::clone(&self.download_cancel);
        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();
        let models_dir = ocr_engine::default_models_dir().to_path_buf();

        thread::spawn(move || {
            let shared_prog = Arc::clone(&shared);
            let ctx_prog = ctx.clone();
            let result = ocr_engine::download_model(&models_dir, id, &cancel, move |progress| {
                if let Ok(mut s) = shared_prog.lock() {
                    s.active_download = Some(progress);
                }
                ctx_prog.request_repaint();
            });

            let mut s = shared.lock().unwrap();
            s.active_download = None;
            match result {
                Ok(()) => {
                    if !s.is_running {
                        s.selected_ocr_model = id;
                        ocr_engine::save_selection(&models_dir, id);
                        s.model_notice = Some((
                            format!(
                                "「{}」下载并校验完成，已自动切换为当前 OCR 引擎。",
                                id.spec().name
                            ),
                            StatusKind::Playing,
                        ));
                    } else {
                        s.model_notice = Some((
                            format!(
                                "「{}」下载并校验完成，停止播放后可立即切换使用。",
                                id.spec().name
                            ),
                            StatusKind::Playing,
                        ));
                    }
                }
                Err(err) => {
                    let kind = if err.contains("取消") {
                        StatusKind::Warning
                    } else {
                        StatusKind::Error
                    };
                    s.model_notice = Some((err, kind));
                }
            }
            ctx.request_repaint();
        });
    }

    fn cancel_model_download(&mut self) {
        self.download_cancel.store(true, Ordering::SeqCst);
        let mut s = self.shared.lock().unwrap();
        s.model_notice = Some(("正在取消下载…".to_string(), StatusKind::Warning));
    }

    fn delete_ocr_model(&mut self, id: OcrModelId) {
        let models_dir = ocr_engine::default_models_dir();
        let deleting_active = self.shared.lock().unwrap().selected_ocr_model == id;
        if deleting_active {
            self.stop_with_reason(Some("已停止：当前 OCR 模型已删除"), StatusKind::Idle);
        }
        match ocr_engine::delete_model(models_dir, id) {
            Ok(()) => {
                let mut s = self.shared.lock().unwrap();
                if s.selected_ocr_model == id {
                    s.selected_ocr_model = OcrModelId::SystemNative;
                    ocr_engine::save_selection(models_dir, OcrModelId::SystemNative);
                }
                s.model_notice = Some((
                    format!("已删除本地模型「{}」。", id.spec().name),
                    StatusKind::Idle,
                ));
            }
            Err(err) => {
                logger::error("ocr", &err);
                let mut s = self.shared.lock().unwrap();
                s.model_notice = Some((err, StatusKind::Error));
            }
        }
    }

    fn open_models_folder(&mut self) {
        let dir = ocr_engine::default_models_dir();
        if let Err(err) = app_paths::open_directory(dir) {
            logger::error("paths", &err);
            let mut s = self.shared.lock().unwrap();
            s.model_notice = Some((err, StatusKind::Error));
        }
    }

    fn open_logs_folder(&mut self) {
        let dir = &app_paths::get().logs_dir;
        if let Err(err) = app_paths::open_directory(dir) {
            logger::error("paths", &err);
            let mut s = self.shared.lock().unwrap();
            s.status_text = err;
            s.status_kind = StatusKind::Error;
        }
    }

    fn choose_package(&mut self) {
        let Some(folder) = rfd::FileDialog::new()
            .set_title("选择已解压的配音包根目录（含 player-index.json）")
            .pick_folder()
        else {
            return;
        };
        self.load_package_path(folder);
    }

    fn load_package_path(&mut self, folder: PathBuf) {
        self.stop_with_reason(Some("已停止：正在更换提取包"), StatusKind::Idle);

        let gen = self.pack_generation.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut s = self.shared.lock().unwrap();
            s.pack = None;
            s.pack_path = folder.display().to_string();
            s.package_status = "正在校验提取包…".to_string();
            s.is_loading_pack = true;
            s.status_text = "正在读取并校验 player-index.json…".to_string();
            s.status_kind = StatusKind::Working;
        }

        let shared = Arc::clone(&self.shared);
        let pack_gen = Arc::clone(&self.pack_generation);
        let ctx = self.ctx.clone();
        thread::spawn(move || {
            let result = pack_loader::load_voice_pack(&folder);
            if pack_gen.load(Ordering::SeqCst) != gen {
                return;
            }
            let mut s = shared.lock().unwrap();
            s.is_loading_pack = false;
            match result {
                Ok(loaded) => {
                    let count = loaded.entries.len();
                    let sigs = loaded.signature_count();
                    let path_str = folder.display().to_string();
                    logger::info(
                        "pack",
                        format!(
                            "提取包加载成功：{path_str}（{count} 条目 / {sigs} 签名）"
                        ),
                    );
                    s.pack = Some(Arc::new(loaded));
                    s.package_status = format!("已加载 {count} 个条目 / {sigs} 个签名");
                    s.config.push_recent_pack(&path_str);
                    let cfg_clone = s.config.clone();
                    if s.selected_window.is_none() {
                        s.status_text = "提取包校验通过。请选择游戏或浏览器窗口。".to_string();
                    } else if !s.selection.map(|r| r.is_usable(0.01)).unwrap_or(false) {
                        s.status_text = "提取包校验通过。请在预览上框选字幕区域。".to_string();
                    } else {
                        s.status_text = "提取包校验通过。点击“开始播放”即可使用。".to_string();
                    }
                    s.status_kind = StatusKind::Idle;
                    drop(s);
                    app_config::save(&cfg_clone);
                }
                Err(err) => {
                    logger::error(
                        "pack",
                        format!("提取包校验失败（{}）：{err}", folder.display()),
                    );
                    s.pack = None;
                    s.package_status = err.to_string();
                    s.status_text = err.to_string();
                    s.status_kind = StatusKind::Error;
                }
            }
            ctx.request_repaint();
        });
    }

    fn refresh_windows(&mut self) {
        {
            let mut s = self.shared.lock().unwrap();
            if s.is_fetching_windows {
                return;
            }
            if !platform::preflight_permission() {
                s.windows.clear();
                s.permission_needed = true;
                s.status_text = platform::CaptureError::PermissionDenied.to_string();
                s.status_kind = StatusKind::Warning;
                return;
            }
            s.is_fetching_windows = true;
            s.status_text = "正在列出可见窗口…".to_string();
            s.status_kind = StatusKind::Working;
        }

        let shared = Arc::clone(&self.shared);
        let ctx = self.ctx.clone();
        thread::spawn(move || {
            let res = platform::list_windows();
            let mut s = shared.lock().unwrap();
            s.is_fetching_windows = false;
            match res {
                Ok(list) => {
                    let count = list.len();
                    s.windows = list;
                    s.permission_needed = false;
                    s.show_window_picker = true;
                    s.status_text = format!("找到 {count} 个可见窗口，请选择游戏或浏览器窗口。");
                    s.status_kind = StatusKind::Idle;
                }
                Err(err) => {
                    s.windows.clear();
                    if err.is_permission_denied() {
                        s.permission_needed = true;
                        s.status_kind = StatusKind::Warning;
                    } else {
                        s.status_kind = StatusKind::Error;
                    }
                    s.status_text = err.to_string();
                }
            }
            ctx.request_repaint();
        });
    }

    fn request_permission(&mut self) {
        let granted = platform::request_permission();
        let ready = granted || platform::preflight_permission();
        if ready {
            {
                let mut s = self.shared.lock().unwrap();
                s.permission_needed = false;
                s.status_text = "屏幕录制权限已就绪，正在重新列出窗口…".to_string();
                s.status_kind = StatusKind::Working;
            }
            self.refresh_windows();
        } else {
            let mut s = self.shared.lock().unwrap();
            s.permission_needed = true;
            s.status_text =
                "尚未授权屏幕录制。请在系统设置中允许“提瓦特伴音”，然后重新启动应用再试。"
                    .to_string();
            s.status_kind = StatusKind::Warning;
        }
    }

    fn select_window(&mut self, window: ShareableWindow) {
        self.stop_with_reason(Some("已停止：已切换游戏窗口"), StatusKind::Idle);
        logger::info(
            "window",
            format!(
                "已选择目标窗口：{} · {} ({}x{}, id={})",
                window.app_name,
                window.display_title(),
                window.width,
                window.height,
                window.id
            ),
        );
        self.preview_texture = None;
        self.drag_start = None;
        self.drag_current = None;
        {
            let mut s = self.shared.lock().unwrap();
            s.show_window_picker = false;
            s.selected_window = Some(window);
            s.pending_preview = None;
            s.preview_size = None;
            s.has_preview = false;
            s.selection = None;
            s.status_text = "正在截取窗口静态预览…".to_string();
            s.status_kind = StatusKind::Working;
        }
        self.refresh_preview();
    }

    fn refresh_preview(&mut self) {
        let window_id = {
            let mut s = self.shared.lock().unwrap();
            let Some(win_id) = s.selected_window.as_ref().map(|w| w.id) else {
                s.status_text = "请先选择游戏窗口。".to_string();
                s.status_kind = StatusKind::Warning;
                return;
            };
            if s.is_preview_loading {
                return;
            }
            if s.is_running {
                // Reuse the active persistent capture session (zero extra WGC sessions,
                // no flickering, and playback continues uninterrupted).
                s.is_preview_loading = true;
                self.preview_refresh_requested.store(true, Ordering::SeqCst);
                return;
            }
            s.is_preview_loading = true;
            s.status_text = "正在截取窗口静态预览…".to_string();
            s.status_kind = StatusKind::Working;
            win_id
        };

        let gen = self.preview_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let shared = Arc::clone(&self.shared);
        let preview_gen = Arc::clone(&self.preview_generation);
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let res = platform::capture_window(window_id);
            if preview_gen.load(Ordering::SeqCst) != gen {
                return;
            }
            let mut s = shared.lock().unwrap();
            if s.selected_window.as_ref().map(|w| w.id) != Some(window_id) {
                return;
            }
            s.is_preview_loading = false;
            match res {
                Ok(frame) => {
                    let img_w = frame.image.width;
                    let img_h = frame.image.height;
                    s.selected_window = Some(frame.window);
                    s.preview_size = Some((img_w, img_h));
                    s.pending_preview = Some(frame.image);
                    s.has_preview = true;
                    s.permission_needed = false;
                    if s.preset != SubtitlePreset::Manual {
                        s.selection = s.preset.normalized_rect(img_w, img_h);
                        s.status_text =
                            "预览已更新，已自动定位原神字幕区域。可直接点“开始播放”，也可手动拖动微调。"
                                .to_string();
                    } else {
                        s.status_text = "预览已更新。请在截图上拖动，框选字幕区域。".to_string();
                    }
                    s.status_kind = StatusKind::Idle;
                }
                Err(err) => {
                    s.pending_preview = None;
                    s.preview_size = None;
                    s.has_preview = false;
                    if err.is_permission_denied() {
                        s.permission_needed = true;
                        s.status_kind = StatusKind::Warning;
                    } else {
                        s.status_kind = StatusKind::Error;
                    }
                    s.status_text = err.to_string();
                }
            }
            ctx.request_repaint();
        });
    }

    fn apply_preset(&mut self, preset: SubtitlePreset) {
        let was_running = self.shared.lock().unwrap().is_running;
        if was_running {
            self.stop_with_reason(Some("已停止：字幕区域预设已切换"), StatusKind::Idle);
        }
        let mut s = self.shared.lock().unwrap();
        s.preset = preset;
        if let Some((w, h)) = s.preview_size {
            s.selection = preset.normalized_rect(w, h);
        }
        let label = match preset {
            SubtitlePreset::GenshinAuto => "自动字幕区域（兼容 PC 键鼠与手柄）",
            SubtitlePreset::Manual => "手动框选",
        };
        s.status_text = format!("已切换为「{label}」。点击“开始播放”即可使用。");
        s.status_kind = StatusKind::Idle;
    }

    fn update_selection(&mut self, new_selection: Option<NormalizedRect>) {
        let was_running = self.shared.lock().unwrap().is_running;
        if was_running {
            self.stop_with_reason(Some("已停止：字幕区域已更改"), StatusKind::Idle);
        }
        let mut s = self.shared.lock().unwrap();
        s.selection = new_selection;
        s.preset = SubtitlePreset::Manual;
        if new_selection.is_some() {
            s.status_text = "已使用手动框选字幕区域。点击“开始播放”后开始实时识别。".to_string();
        } else {
            s.status_text = "已清除字幕框选。".to_string();
        }
        s.status_kind = StatusKind::Idle;
    }

    fn start(&mut self) {
        let live_ctrl = self.live_controller.clone();
        let (pack_slot, live_ctrl_opt, window_id, selection, ocr_model) = {
            let mut s = self.shared.lock().unwrap();
            if s.is_running {
                return;
            }
            let (pack_slot, active_live_ctrl) = match s.source_mode {
                VoiceSourceMode::LocalPack => {
                    let Some(pack) = s.pack.clone() else {
                        s.status_text = "请先选择提取包、游戏窗口和字幕区域。".to_string();
                        s.status_kind = StatusKind::Warning;
                        return;
                    };
                    (Arc::new(RwLock::new(pack)), None)
                }
                VoiceSourceMode::BilibiliLive => {
                    let Some(ctrl) = live_ctrl else {
                        s.status_text =
                            "请先解析 B 站视频并点击“开始实时缓冲”，再开始播放。".to_string();
                        s.status_kind = StatusKind::Warning;
                        return;
                    };
                    (Arc::clone(&ctrl.pack_slot), Some(ctrl))
                }
            };
            let Some(win_id) = s.selected_window.as_ref().map(|w| w.id) else {
                s.status_text = "请先选择游戏或浏览器窗口。".to_string();
                s.status_kind = StatusKind::Warning;
                return;
            };
            if !s.has_preview {
                s.status_text = "请先等待窗口预览完成并框选字幕区域。".to_string();
                s.status_kind = StatusKind::Warning;
                return;
            }
            let Some(sel) = s.selection else {
                s.status_text = "请先框选字幕区域。".to_string();
                s.status_kind = StatusKind::Warning;
                return;
            };
            if !sel.is_usable(0.01) {
                s.status_text = "字幕框选太小或为空，请重新框选。".to_string();
                s.status_kind = StatusKind::Warning;
                return;
            }
            if !platform::preflight_permission() {
                s.permission_needed = true;
                s.status_text = platform::CaptureError::PermissionDenied.to_string();
                s.status_kind = StatusKind::Warning;
                return;
            }
            let model = s.selected_ocr_model;
            s.is_running = true;
            s.permission_needed = false;
            s.last_matched_file.clear();
            s.last_ocr_text.clear();
            s.cursor_order = None;
            s.status_text = if model.is_external() {
                format!("正在加载 OCR 模型「{}」…", model.spec().name)
            } else {
                "正在运行：每 150 ms 识别字幕，精确命中秒播，局部进度优先容错。".to_string()
            };
            s.status_kind = StatusKind::Working;
            (pack_slot, active_live_ctrl, win_id, sel, model)
        };

        logger::info(
            "player",
            format!(
                "开始监听播放：mode={}, window_id={window_id}, ocr={}, selection=({:.3},{:.3},{:.3},{:.3})",
                if live_ctrl_opt.is_some() {
                    "bilibili-live"
                } else {
                    "local-pack"
                },
                ocr_model.as_str(),
                selection.x,
                selection.y,
                selection.width,
                selection.height
            ),
        );

        self.stop_flag.store(false, Ordering::SeqCst);
        self.preview_refresh_requested.store(false, Ordering::SeqCst);
        let token = self.run_generation.fetch_add(1, Ordering::SeqCst) + 1;

        let shared = Arc::clone(&self.shared);
        let run_gen = Arc::clone(&self.run_generation);
        let cursor_reset = Arc::clone(&self.cursor_reset_gen);
        let preview_req = Arc::clone(&self.preview_refresh_requested);
        let auto_advance = Arc::clone(&self.auto_advance_enabled);
        let volume_bits = Arc::clone(&self.volume_bits);
        let replay_gen = Arc::clone(&self.replay_gen);
        let stop_flag = Arc::clone(&self.stop_flag);
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            run_capture_loop(
                token,
                pack_slot,
                live_ctrl_opt,
                window_id,
                selection,
                ocr_model,
                shared,
                run_gen,
                cursor_reset,
                preview_req,
                auto_advance,
                volume_bits,
                replay_gen,
                stop_flag,
                ctx,
            );
        });
    }

    fn set_auto_advance(&mut self, enabled: bool) {
        self.auto_advance_enabled.store(enabled, Ordering::SeqCst);
        {
            let mut s = self.shared.lock().unwrap();
            s.auto_advance_space = enabled;
        }
        self.persist_config();
    }

    fn reset_cursor(&mut self) {
        self.cursor_reset_gen.fetch_add(1, Ordering::SeqCst);
        let mut s = self.shared.lock().unwrap();
        s.cursor_order = None;
        if s.is_running {
            s.status_text = "已重置进度锚点，将按全量语音包重新定位。".to_string();
            s.status_kind = StatusKind::Working;
        }
    }

    fn stop_with_reason(&mut self, reason: Option<&str>, kind: StatusKind) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.preview_refresh_requested.store(false, Ordering::SeqCst);
        self.run_generation.fetch_add(1, Ordering::SeqCst);
        let mut s = self.shared.lock().unwrap();
        let was_running = s.is_running;
        s.is_running = false;
        if was_running {
            s.is_preview_loading = false;
            logger::info(
                "player",
                format!("停止监听播放：{}", reason.unwrap_or("无附加原因")),
            );
        }
        s.last_matched_file.clear();
        s.cursor_order = None;
        if let Some(msg) = reason {
            s.status_text = msg.to_string();
            s.status_kind = kind;
        }
    }

    fn sync_pending_texture(&mut self, ctx: &egui::Context) {
        let (pending, pending_sample) = {
            let mut s = self.shared.lock().unwrap();
            if !s.has_preview {
                self.preview_texture = None;
            }
            (s.pending_preview.take(), s.pending_bili_sample.take())
        };
        if let Some(img) = pending {
            let color_image = ColorImage::from_rgba_unmultiplied(
                [img.width as usize, img.height as usize],
                &img.rgba,
            );
            self.preview_texture = Some(ctx.load_texture(
                "window-preview",
                color_image,
                TextureOptions::LINEAR,
            ));
        }
        if let Some(img) = pending_sample {
            let color_image = ColorImage::from_rgba_unmultiplied(
                [img.width as usize, img.height as usize],
                &img.rgba,
            );
            self.bili_sample_texture = Some(ctx.load_texture(
                "bili-sample-frame",
                color_image,
                TextureOptions::LINEAR,
            ));
        }
    }
}

impl Drop for WorkshopApp {
    fn drop(&mut self) {
        self.persist_config();
        self.stop_live_buffering();
        self.stop_with_reason(None, StatusKind::Idle);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_capture_loop(
    token: u64,
    pack_slot: Arc<RwLock<Arc<VoicePack>>>,
    live_controller: Option<Arc<LiveBiliController>>,
    window_id: u64,
    selection: NormalizedRect,
    ocr_model: OcrModelId,
    shared: Arc<Mutex<SharedState>>,
    run_gen: Arc<AtomicU64>,
    cursor_reset: Arc<AtomicU64>,
    preview_refresh_requested: Arc<AtomicBool>,
    auto_advance_enabled: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU32>,
    replay_gen: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let mut gate = VoiceGate::with_miss_limit(RUNTIME_MISS_LIMIT);
    let mut audio = VoiceAudioPlayer::new();
    audio.set_volume(f32::from_bits(volume_bits.load(Ordering::SeqCst)));
    let mut seen_volume_bits = volume_bits.load(Ordering::SeqCst);
    let mut seen_replay_gen = replay_gen.load(Ordering::SeqCst);
    let mut cursor: Option<u32> = None;
    let mut last_cursor_activity: Option<Instant> = None;
    let mut seen_reset_gen = cursor_reset.load(Ordering::SeqCst);
    let mut playing_entry_id: Option<String> = None;
    let mut pending_advance: Option<(String, Instant)> = None;
    let mut consecutive_non_match: u8 = 0;

    let is_active = || !stop_flag.load(Ordering::SeqCst) && run_gen.load(Ordering::SeqCst) == token;

    let stop_with_error = |msg: String, is_perm: bool, audio: &mut VoiceAudioPlayer| {
        audio.stop();
        preview_refresh_requested.store(false, Ordering::SeqCst);
        if run_gen.load(Ordering::SeqCst) != token {
            return;
        }
        logger::error("player", &msg);
        let mut s = shared.lock().unwrap();
        s.is_running = false;
        s.is_preview_loading = false;
        s.last_matched_file.clear();
        s.cursor_order = None;
        if is_perm {
            s.permission_needed = true;
        }
        s.status_text = msg;
        s.status_kind = StatusKind::Error;
        ctx.request_repaint();
    };

    let onnx_engine: Option<Arc<OcrEngine>> = if ocr_model.is_external() {
        match ocr_engine::load_onnx_engine(ocr_engine::default_models_dir(), ocr_model) {
            Ok(engine) => {
                if !is_active() {
                    return;
                }
                {
                    let mut s = shared.lock().unwrap();
                    s.status_text = format!(
                        "正在运行（{}）：每 150 ms 识别字幕，精确命中秒播。",
                        ocr_model.spec().name
                    );
                    s.status_kind = StatusKind::Working;
                }
                ctx.request_repaint();
                Some(engine)
            }
            Err(err) => {
                logger::warn(
                    "ocr",
                    format!(
                        "加载 {} 失败，自动回退到系统原生 OCR：{err}",
                        ocr_model.spec().name
                    ),
                );
                if is_active() {
                    let mut s = shared.lock().unwrap();
                    s.status_text = format!(
                        "模型 {} 加载失败，已回退系统原生 OCR：{err}",
                        ocr_model.spec().name
                    );
                    s.status_kind = StatusKind::Warning;
                    ctx.request_repaint();
                }
                None
            }
        }
    } else {
        None
    };

    let mut session = match platform::WindowCaptureSession::open(window_id) {
        Ok(s) => s,
        Err(err) => {
            if is_active() {
                stop_with_error(
                    format!("截取已停止：{err}"),
                    err.is_permission_denied(),
                    &mut audio,
                );
            }
            return;
        }
    };

    let mut last_frame_hash: Option<(u32, u32, u64)> = None;
    let mut last_pack_len: usize = pack_slot.read().unwrap().entries.len();
    let mut last_resolution: Option<(String, bool, SubtitleResolution)> = None;
    let mut last_logged_ocr = String::new();
    let mut preview_unchanged_retries: u8 = 0;

    while is_active() {
        let tick_start = Instant::now();

        let cur_vol_bits = volume_bits.load(Ordering::SeqCst);
        if cur_vol_bits != seen_volume_bits {
            seen_volume_bits = cur_vol_bits;
            audio.set_volume(f32::from_bits(cur_vol_bits));
        }

        let cur_replay = replay_gen.load(Ordering::SeqCst);
        if cur_replay != seen_replay_gen {
            seen_replay_gen = cur_replay;
            match audio.replay_last() {
                Ok(Some(rel)) => {
                    logger::info("audio", format!("用户触发重播：{rel}"));
                    let mut s = shared.lock().unwrap();
                    s.status_text = format!("正在重播：{rel}");
                    s.status_kind = StatusKind::Playing;
                    ctx.request_repaint();
                }
                Ok(None) => {}
                Err(err) => {
                    logger::warn("audio", format!("重播失败：{err}"));
                }
            }
        }

        let pack = pack_slot.read().unwrap().clone();
        if pack.entries.len() != last_pack_len {
            // New live-parsed lines arrived: invalidate cached frame match so the
            // currently visible subtitle immediately gets re-evaluated against them.
            last_pack_len = pack.entries.len();
            last_frame_hash = None;
            last_resolution = None;
        }

        let current_reset = cursor_reset.load(Ordering::SeqCst);
        if current_reset != seen_reset_gen {
            seen_reset_gen = current_reset;
            cursor = None;
            last_cursor_activity = None;
            last_frame_hash = None;
            last_resolution = None;
        } else if let (Some(_), Some(last_at)) = (cursor, last_cursor_activity) {
            if last_at.elapsed() >= CURSOR_EXPIRY {
                cursor = None;
                last_cursor_activity = None;
                let mut s = shared.lock().unwrap();
                if s.cursor_order.is_some() {
                    s.cursor_order = None;
                    ctx.request_repaint();
                }
            }
        }

        let want_preview = preview_refresh_requested.load(Ordering::SeqCst);
        let tick = match session.next_cropped_frame(selection, want_preview) {
            Ok(t) => t,
            Err(err) => {
                if is_active() {
                    stop_with_error(
                        format!("截取已停止：{err}"),
                        err.is_permission_denied(),
                        &mut audio,
                    );
                }
                return;
            }
        };
        if !is_active() {
            break;
        }

        let (ocr_preview, has_text, resolution) = match tick {
            platform::CaptureTick::Unchanged { window } => {
                let mut need_repaint = false;
                {
                    let mut s = shared.lock().unwrap();
                    if s.selected_window.as_ref().map(|w| w.id) == Some(window.id) {
                        s.selected_window = Some(window);
                    }
                    if want_preview {
                        preview_unchanged_retries = preview_unchanged_retries.saturating_add(1);
                        if preview_unchanged_retries >= 3 {
                            preview_refresh_requested.store(false, Ordering::SeqCst);
                            preview_unchanged_retries = 0;
                            s.is_preview_loading = false;
                            need_repaint = true;
                        }
                    } else {
                        preview_unchanged_retries = 0;
                    }
                }
                if need_repaint {
                    ctx.request_repaint();
                }
                match last_resolution.clone() {
                    Some(cached) => cached,
                    None => {
                        sleep_remainder(tick_start, &is_active);
                        continue;
                    }
                }
            }
            platform::CaptureTick::Frame {
                window,
                cropped,
                is_bgra,
                full_preview,
            } => {
                let mut preview_updated = false;
                {
                    let mut s = shared.lock().unwrap();
                    if s.selected_window.as_ref().map(|w| w.id) == Some(window.id) {
                        s.selected_window = Some(window);
                    }
                    if let Some(preview_img) = full_preview {
                        preview_refresh_requested.store(false, Ordering::SeqCst);
                        preview_unchanged_retries = 0;
                        s.preview_size = Some((preview_img.width, preview_img.height));
                        s.pending_preview = Some(preview_img);
                        s.has_preview = true;
                        s.is_preview_loading = false;
                        preview_updated = true;
                    } else if want_preview {
                        preview_refresh_requested.store(false, Ordering::SeqCst);
                        preview_unchanged_retries = 0;
                        s.is_preview_loading = false;
                        preview_updated = true;
                    }
                }
                if preview_updated {
                    ctx.request_repaint();
                }

                let frame_sig = (
                    cropped.width,
                    cropped.height,
                    hash_pixels_fnv1a(&cropped.rgba),
                );
                if last_frame_hash == Some(frame_sig) {
                    if let Some(cached) = last_resolution.clone() {
                        cached
                    } else {
                        sleep_remainder(tick_start, &is_active);
                        continue;
                    }
                } else {
                    let ocr_start = Instant::now();
                    let recognized = recognize_frame_with_engine(
                        onnx_engine.as_deref(),
                        &cropped.rgba,
                        cropped.width,
                        cropped.height,
                        is_bgra,
                        &pack,
                        cursor,
                    );
                    let ocr_ms = ocr_start.elapsed().as_millis();
                    let (ocr_preview, has_text, resolution) = match recognized {
                        Ok(res) => res,
                        Err(err) => {
                            if !is_active() {
                                break;
                            }
                            logger::warn("ocr", format!("单帧识别失败 ({ocr_ms} ms)：{err}"));
                            last_frame_hash = None;
                            last_resolution = None;
                            let action = gate.consume(None);
                            let mut s = shared.lock().unwrap();
                            if action == VoiceGateAction::StoppedAfterMisses {
                                audio.stop();
                                playing_entry_id = None;
                                pending_advance = None;
                                s.last_matched_file.clear();
                                s.status_text =
                                    "字幕已消失，已停止并重置；同一句再次出现时会重新播放。"
                                        .to_string();
                                s.status_kind = StatusKind::Working;
                            } else {
                                s.status_text = format!("文字识别失败，正在重试：{err}");
                                s.status_kind = StatusKind::Warning;
                            }
                            ctx.request_repaint();
                            sleep_remainder(tick_start, &is_active);
                            continue;
                        }
                    };
                    if !is_active() {
                        break;
                    }
                    if has_text && ocr_preview != last_logged_ocr {
                        last_logged_ocr = ocr_preview.clone();
                        let engine_tag = if onnx_engine.is_some() {
                            ocr_model.as_str()
                        } else {
                            "system-native"
                        };
                        let res_tag = match &resolution {
                            SubtitleResolution::Matched(m) => match m.kind {
                                SubtitleMatchKind::Exact => format!("精确命中({})", &m.entry_id[..m.entry_id.len().min(8)]),
                                SubtitleMatchKind::Fuzzy => format!("容错命中({})", &m.entry_id[..m.entry_id.len().min(8)]),
                            },
                            SubtitleResolution::Ambiguous(_) => "歧义".to_string(),
                            SubtitleResolution::NoMatch => "未匹配".to_string(),
                        };
                        logger::info(
                            "ocr",
                            format!("[{engine_tag} | {ocr_ms}ms | {res_tag}] {ocr_preview}"),
                        );
                        if let Ok(mut s) = shared.lock() {
                            if s.ocr_diag.len() >= 8 {
                                s.ocr_diag.pop_front();
                            }
                            let now_ts = logger::format_local_timestamp(std::time::SystemTime::now());
                            let hhmmss = now_ts.get(11..19).unwrap_or(&now_ts).to_string();
                            s.ocr_diag.push_back(OcrDiagEntry {
                                time: hhmmss,
                                engine: engine_tag.to_string(),
                                ms: ocr_ms,
                                outcome: res_tag,
                                text: ocr_preview.clone(),
                            });
                        }
                    }
                    last_frame_hash = Some(frame_sig);
                    last_resolution = Some((ocr_preview.clone(), has_text, resolution.clone()));
                    (ocr_preview, has_text, resolution)
                }
            }
        };

        let update_ui = |s: &mut SharedState,
                         ocr: Option<&str>,
                         status: &str,
                         kind: StatusKind,
                         matched_file: Option<Option<&str>>|
         -> bool {
            let mut changed = false;
            if let Some(text) = ocr {
                if s.last_ocr_text != text {
                    s.last_ocr_text.clear();
                    s.last_ocr_text.push_str(text);
                    changed = true;
                }
            }
            if s.status_text != status {
                s.status_text.clear();
                s.status_text.push_str(status);
                changed = true;
            }
            if s.status_kind != kind {
                s.status_kind = kind;
                changed = true;
            }
            if let Some(file_opt) = matched_file {
                match file_opt {
                    Some(f) if s.last_matched_file != f => {
                        s.last_matched_file.clear();
                        s.last_matched_file.push_str(f);
                        changed = true;
                    }
                    None if !s.last_matched_file.is_empty() => {
                        s.last_matched_file.clear();
                        changed = true;
                    }
                    _ => {}
                }
            }
            changed
        };

        let frame_matched_id: Option<String> = match &resolution {
            SubtitleResolution::Matched(m) => Some(m.entry_id.clone()),
            _ => None,
        };

        let ui_changed = match resolution {
            SubtitleResolution::Ambiguous(_) => {
                let action = gate.consume(None);
                let mut s = shared.lock().unwrap();
                if action == VoiceGateAction::StoppedAfterMisses {
                    audio.stop();
                    playing_entry_id = None;
                    pending_advance = None;
                    update_ui(
                        &mut s,
                        Some(&ocr_preview),
                        "字幕已消失，已停止并重置；同一句再次出现时会重新播放。",
                        StatusKind::Working,
                        Some(None),
                    )
                } else {
                    update_ui(
                        &mut s,
                        Some(&ocr_preview),
                        "识别到多个冲突候选，不猜测、不切换。",
                        StatusKind::Warning,
                        None,
                    )
                }
            }
            SubtitleResolution::NoMatch => {
                let action = gate.consume(None);
                let mut s = shared.lock().unwrap();
                if action == VoiceGateAction::StoppedAfterMisses {
                    audio.stop();
                    playing_entry_id = None;
                    pending_advance = None;
                    update_ui(
                        &mut s,
                        Some(&ocr_preview),
                        "字幕已消失，已停止并重置；同一句再次出现时会重新播放。",
                        StatusKind::Working,
                        Some(None),
                    )
                } else {
                    let msg = if !has_text {
                        "字幕框选内暂无文字。"
                    } else {
                        "未匹配到本地语音。"
                    };
                    update_ui(
                        &mut s,
                        Some(&ocr_preview),
                        msg,
                        StatusKind::Working,
                        None,
                    )
                }
            }
            SubtitleResolution::Matched(matched) => {
                let Some(entry) = pack.entry(&matched.entry_id) else {
                    let action = gate.consume(None);
                    if action == VoiceGateAction::StoppedAfterMisses {
                        audio.stop();
                        playing_entry_id = None;
                        pending_advance = None;
                        let mut s = shared.lock().unwrap();
                        if update_ui(
                            &mut s,
                            Some(&ocr_preview),
                            "字幕已消失，已停止并重置；同一句再次出现时会重新播放。",
                            StatusKind::Working,
                            Some(None),
                        ) {
                            ctx.request_repaint();
                        }
                    }
                    sleep_remainder(tick_start, &is_active);
                    continue;
                };

                let required_frames = matched.required_confirm_frames();
                let action = gate.consume_with_confirm(Some(&matched.entry_id), required_frames);
                match action {
                    VoiceGateAction::Started(_) | VoiceGateAction::Interrupted(_) => {
                        if let Err(err) = audio.play(&entry.path, &entry.file) {
                            stop_with_error(format!("本地音频播放失败：{err}"), false, &mut audio);
                            return;
                        }
                        playing_entry_id = Some(matched.entry_id.clone());
                        pending_advance = None;
                        consecutive_non_match = 0;
                        if let Some(ord) = entry.order {
                            cursor = Some(ord);
                            last_cursor_activity = Some(Instant::now());
                        }
                        if let Some(vsec) = entry.video_time_sec {
                            if let Some(ref ctrl) = live_controller {
                                ctrl.set_target_sec(vsec);
                            }
                        }
                        let kind = match (matched.kind, matched.used_local_window) {
                            (SubtitleMatchKind::Exact, true) => "精确匹配（进度消歧）",
                            (SubtitleMatchKind::Exact, false) => "精确匹配",
                            (SubtitleMatchKind::Fuzzy, true) => "局部窗口容错匹配",
                            (SubtitleMatchKind::Fuzzy, false) => "全量容错匹配",
                        };
                        logger::info(
                            "audio",
                            format!(
                                "播放语音：{} ({kind}, order={:?}, video_sec={:?})",
                                entry.file, entry.order, entry.video_time_sec
                            ),
                        );
                        let msg = format!("{kind}，正在播放：{}", entry.file);
                        let mut s = shared.lock().unwrap();
                        let mut changed = update_ui(
                            &mut s,
                            Some(&ocr_preview),
                            &msg,
                            StatusKind::Playing,
                            Some(Some(&entry.file)),
                        );
                        if let Some(vsec) = entry.video_time_sec {
                            s.live_matched_video_sec = Some(vsec);
                            changed = true;
                        }
                        if s.cursor_order != cursor {
                            s.cursor_order = cursor;
                            changed = true;
                        }
                        changed
                    }
                    VoiceGateAction::None => {
                        let mut s = shared.lock().unwrap();
                        if gate.held_entry_id() == Some(matched.entry_id.as_str()) {
                            if cursor.is_some() {
                                last_cursor_activity = Some(Instant::now());
                            }
                            if audio.is_playing() {
                                let msg = format!("同一字幕保持中，不重复播放：{}", entry.file);
                                update_ui(
                                    &mut s,
                                    Some(&ocr_preview),
                                    &msg,
                                    StatusKind::Playing,
                                    None,
                                )
                            } else if s.last_ocr_text != ocr_preview {
                                s.last_ocr_text.clear();
                                s.last_ocr_text.push_str(&ocr_preview);
                                true
                            } else {
                                false
                            }
                        } else {
                            update_ui(
                                &mut s,
                                Some(&ocr_preview),
                                "已识别，等待连续 2 帧确认…",
                                StatusKind::Working,
                                None,
                            )
                        }
                    }
                    VoiceGateAction::StoppedAfterMisses => {
                        audio.stop();
                        playing_entry_id = None;
                        pending_advance = None;
                        let mut s = shared.lock().unwrap();
                        update_ui(
                            &mut s,
                            Some(&ocr_preview),
                            "字幕已消失，已停止并重置；同一句再次出现时会重新播放。",
                            StatusKind::Working,
                            Some(None),
                        )
                    }
                }
            }
        };

        // Track whether the active line is still visibly on screen.
        if let Some(active_id) = pending_advance
            .as_ref()
            .map(|(id, _)| id.as_str())
            .or(playing_entry_id.as_deref())
        {
            if frame_matched_id.as_deref() == Some(active_id) {
                consecutive_non_match = 0;
            } else {
                consecutive_non_match = consecutive_non_match.saturating_add(1);
            }
        } else {
            consecutive_non_match = 0;
        }

        // Guard 1 & 2: Arm auto-advance only when the audio clip finishes
        // naturally (not stopped/interrupted) and the same subtitle is still held.
        if audio.take_finished() {
            if let Some(finished_id) = playing_entry_id.take() {
                if auto_advance_enabled.load(Ordering::SeqCst)
                    && gate.held_entry_id() == Some(finished_id.as_str())
                    && consecutive_non_match <= 1
                {
                    pending_advance = Some((finished_id, Instant::now() + AUTO_ADVANCE_DELAY));
                }
            }
        }

        // Guard 3: Fire Space only after the brief natural pause, while the same
        // subtitle is visibly present AND the target game window is foreground.
        let mut advance_ui_changed = false;
        if let Some((armed_id, due)) = pending_advance.clone() {
            if !auto_advance_enabled.load(Ordering::SeqCst)
                || gate.held_entry_id() != Some(armed_id.as_str())
                || consecutive_non_match >= 2
            {
                pending_advance = None;
            } else if Instant::now() >= due && consecutive_non_match == 0 {
                pending_advance = None;
                match platform::send_space_if_foreground(window_id) {
                    Ok(platform::AutoAdvanceOutcome::Sent) => {
                        let mut s = shared.lock().unwrap();
                        advance_ui_changed = update_ui(
                            &mut s,
                            None,
                            "本句语音已播完，已自动按空格进入下一句。",
                            StatusKind::Working,
                            None,
                        );
                    }
                    Ok(platform::AutoAdvanceOutcome::NotForeground) => {
                        let mut s = shared.lock().unwrap();
                        advance_ui_changed = update_ui(
                            &mut s,
                            None,
                            "本句语音已播完（游戏窗口未在前台，已跳过自动空格）。",
                            StatusKind::Working,
                            None,
                        );
                    }
                    Err(err) => {
                        let mut s = shared.lock().unwrap();
                        advance_ui_changed = update_ui(
                            &mut s,
                            None,
                            &format!("自动按空格失败：{err}"),
                            StatusKind::Warning,
                            None,
                        );
                    }
                }
            }
        }

        if ui_changed || advance_ui_changed {
            ctx.request_repaint();
        }
        sleep_remainder(tick_start, &is_active);
    }

    audio.stop();
}

/// Runs OCR using either the active downloaded PaddleOCR ONNX model or the
/// system native OCR engine.
///
/// - For PaddleOCR ONNX models: tries the original color cropped image FIRST
///   (since DBNet/SVTR natively handles dark subtitle outlines and gold speaker
///   names even on bright snowy/sky backgrounds), falling back to white-subtitle
///   enhancement only when no match was found.
/// - For System Native OCR (Vision / Windows.Media.Ocr): tries white-subtitle
///   enhancement first and falls back to the original cropped image.
fn recognize_frame_with_engine(
    onnx_engine: Option<&OcrEngine>,
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
    pack: &VoicePack,
    cursor: Option<u32>,
) -> Result<(String, bool, SubtitleResolution), String> {
    if let Some(engine) = onnx_engine {
        let raw_lines = ocr_engine::recognize_with_onnx(engine, pixels, width, height, is_bgra)?;
        let raw_collected: Vec<String> = raw_lines.into_iter().map(|l| l.text).collect();
        let raw_texts = subtitle_extractor::sanitize_ocr_lines(&raw_collected);
        let raw_has_text = !raw_texts.is_empty();
        let raw_preview = if !raw_has_text {
            "（未识别到文字）".to_string()
        } else {
            raw_texts.join(" / ")
        };
        let raw_res = subtitle_extractor::resolve_subtitle_with_cursor(&raw_texts, pack, cursor);
        if matches!(raw_res, SubtitleResolution::Matched(_)) {
            return Ok((raw_preview, raw_has_text, raw_res));
        }

        // Fallback to white-text enhanced bitmap when raw color image failed to match.
        if let Some((enh_pixels, enh_w, enh_h)) =
            image_preprocess::enhance_white_subtitle(pixels, width, height, is_bgra)
        {
            if let Ok(lines) =
                ocr_engine::recognize_with_onnx(engine, &enh_pixels, enh_w, enh_h, is_bgra)
            {
                let enh_collected: Vec<String> = lines.into_iter().map(|l| l.text).collect();
                let enh_texts = subtitle_extractor::sanitize_ocr_lines(&enh_collected);
                let enh_has_text = !enh_texts.is_empty();
                let enh_preview = if !enh_has_text {
                    "（未识别到文字）".to_string()
                } else {
                    enh_texts.join(" / ")
                };
                let enh_res =
                    subtitle_extractor::resolve_subtitle_with_cursor(&enh_texts, pack, cursor);
                if matches!(enh_res, SubtitleResolution::Matched(_)) || (!raw_has_text && enh_has_text)
                {
                    return Ok((enh_preview, enh_has_text, enh_res));
                }
            }
        }

        return Ok((raw_preview, raw_has_text, raw_res));
    }

    let mut enhanced_fallback: Option<(String, bool, SubtitleResolution)> = None;

    if let Some((enh_pixels, enh_w, enh_h)) =
        image_preprocess::enhance_white_subtitle(pixels, width, height, is_bgra)
    {
        if let Ok(lines) = platform::recognize_image(&enh_pixels, enh_w, enh_h, is_bgra, 1) {
            let raw_texts: Vec<String> = lines.into_iter().map(|l| l.text).collect();
            let texts = subtitle_extractor::sanitize_ocr_lines(&raw_texts);
            let has_text = !texts.is_empty();
            let preview = if !has_text {
                "（未识别到文字）".to_string()
            } else {
                texts.join(" / ")
            };
            let res = subtitle_extractor::resolve_subtitle_with_cursor(&texts, pack, cursor);
            if matches!(res, SubtitleResolution::Matched(_)) {
                return Ok((preview, has_text, res));
            }
            enhanced_fallback = Some((preview, has_text, res));
        }
    }

    // Fallback to original cropped image (covers non-white subtitles or edge cases).
    let raw_lines = platform::recognize_image(pixels, width, height, is_bgra, 1)?;
    let raw_collected: Vec<String> = raw_lines.into_iter().map(|l| l.text).collect();
    let raw_texts = subtitle_extractor::sanitize_ocr_lines(&raw_collected);
    let raw_has_text = !raw_texts.is_empty();
    let raw_preview = if !raw_has_text {
        "（未识别到文字）".to_string()
    } else {
        raw_texts.join(" / ")
    };
    let raw_res = subtitle_extractor::resolve_subtitle_with_cursor(&raw_texts, pack, cursor);
    if matches!(raw_res, SubtitleResolution::Matched(_)) || raw_has_text {
        return Ok((raw_preview, raw_has_text, raw_res));
    }

    if let Some(prev) = enhanced_fallback {
        return Ok(prev);
    }
    Ok((raw_preview, raw_has_text, raw_res))
}

fn hash_pixels_fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
        hash ^= word;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in bytes.chunks_exact(8).remainder() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn sleep_remainder(tick_start: Instant, is_active: &impl Fn() -> bool) {
    let step = Duration::from_millis(20);
    while is_active() {
        let elapsed = tick_start.elapsed();
        if elapsed >= CAPTURE_INTERVAL {
            break;
        }
        let remain = CAPTURE_INTERVAL - elapsed;
        thread::sleep(remain.min(step));
    }
}

impl eframe::App for WorkshopApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.sync_pending_texture(ctx);

        let live_status = self
            .live_controller
            .as_ref()
            .and_then(|c| c.status.lock().ok().map(|st| st.clone()));
        let live_session_active = self.live_controller.is_some();

        // Snapshot UI state so we never hold the mutex during button callbacks.
        let snapshot = {
            let s = self.shared.lock().unwrap();
            UiSnapshot {
                source_mode: s.source_mode,
                has_pack: s.pack.is_some(),
                pack_path: s.pack_path.clone(),
                recent_packs: s.config.recent_packs.clone(),
                recent_bili: s.config.recent_bili.clone(),
                package_status: s.package_status.clone(),
                is_loading_pack: s.is_loading_pack,
                tools: s.tools.clone(),
                tool_download: s.tool_download.clone(),
                bili_auth_choice: s.bili_auth_choice,
                bili_enable_vocal_sep: s.bili_enable_vocal_sep,
                bili_use_silero_vad: s.bili_use_silero_vad,
                bili_crop_top: s.bili_crop_top,
                bili_crop_height: s.bili_crop_height,
                bili_is_probing: s.bili_is_probing,
                bili_probe_notice: s.bili_probe_notice.clone(),
                bili_video: s.bili_video.clone(),
                live_matched_video_sec: s.live_matched_video_sec,
                live_session_active,
                live_status: live_status.clone(),
                show_bili_crop_modal: s.show_bili_crop_modal,
                bili_sample_loading: s.bili_sample_loading,
                bili_sample_size: s.bili_sample_size,
                show_cache_manager: s.show_cache_manager,
                cached_sessions: s.cached_sessions.clone(),
                cache_notice: s.cache_notice.clone(),
                windows: s.windows.clone(),
                show_window_picker: s.show_window_picker,
                is_fetching_windows: s.is_fetching_windows,
                selected_window: s.selected_window.clone(),
                preview_size: s.preview_size,
                has_preview: s.has_preview,
                is_preview_loading: s.is_preview_loading,
                preset: s.preset,
                selection: s.selection,
                is_running: s.is_running,
                status_text: s.status_text.clone(),
                status_kind: s.status_kind,
                last_ocr_text: s.last_ocr_text.clone(),
                last_matched_file: s.last_matched_file.clone(),
                cursor_order: s.cursor_order,
                auto_advance_space: s.auto_advance_space,
                hotkeys_enabled: s.hotkeys_enabled,
                volume: s.volume,
                compact_hud: s.compact_hud,
                permission_needed: s.permission_needed,
                ocr_diag: s.ocr_diag.iter().cloned().collect(),
                selected_ocr_model: s.selected_ocr_model,
                show_model_manager: s.show_model_manager,
                show_log_viewer: s.show_log_viewer,
                active_download: s.active_download.clone(),
                vad_download: s.vad_download.clone(),
                model_notice: s.model_notice.clone(),
            }
        };

        let mut want_source_mode: Option<VoiceSourceMode> = None;
        let mut want_choose_pack = false;
        let mut want_load_pack_path: Option<PathBuf> = None;
        let mut want_refresh_tools = false;
        let mut want_open_tools_dir = false;
        let mut want_download_tool: Option<DownloadableTool> = None;
        let mut want_cancel_tool_download = false;
        let mut want_open_bili_cache = false;
        let mut want_open_cache_manager = false;
        let mut want_close_cache_manager = false;
        let mut want_delete_cache: Option<PathBuf> = None;
        let mut want_clear_all_caches = false;
        let mut want_export_cache: Option<PathBuf> = None;
        let mut want_capture_bili_sample = false;
        let mut want_close_bili_crop = false;
        let mut want_pick_cookies_file = false;
        let mut want_probe_bili = false;
        let mut want_start_live = false;
        let mut want_stop_live = false;
        let mut want_nudge_live: Option<f64> = None;
        let mut want_jump_live = false;
        let mut want_open_model_manager = false;
        let mut want_close_model_manager = false;
        let mut want_open_models_dir = false;
        let mut want_download_vad = false;
        let mut want_cancel_vad_download = false;
        let mut want_delete_vad = false;
        let mut want_open_log_viewer = false;
        let mut want_close_log_viewer = false;
        let mut want_open_logs_dir = false;
        let mut want_select_model: Option<OcrModelId> = None;
        let mut want_download_model: Option<OcrModelId> = None;
        let mut want_cancel_download = false;
        let mut want_delete_model: Option<OcrModelId> = None;
        let mut want_refresh_windows = false;
        let mut want_request_perm = false;
        let mut want_open_settings = false;
        let mut want_refresh_preview = false;
        let mut want_clear_selection = false;
        let mut want_preset: Option<SubtitlePreset> = None;
        let mut want_reset_cursor = false;
        let mut new_auto_advance: Option<bool> = None;
        let mut new_hotkeys_enabled: Option<bool> = None;
        let mut new_volume: Option<f32> = None;
        let mut want_replay = false;
        let mut want_toggle_compact: Option<bool> = None;
        let mut want_start = false;
        let mut want_stop = false;
        let mut picked_window: Option<ShareableWindow> = None;
        let mut close_picker = false;
        let mut new_selection: Option<NormalizedRect> = None;
        let mut want_persist_config = false;

        // Global hotkey polling (edge-triggered, works even while Genshin is foreground)
        if snapshot.hotkeys_enabled {
            ctx.request_repaint_after(Duration::from_millis(80));
            let cur_mask = platform::poll_hotkey_mask();
            let actions = platform::decode_hotkey_edges(self.last_hotkey_mask, cur_mask);
            self.last_hotkey_mask = cur_mask;
            for act in actions {
                match act {
                    GlobalHotkeyAction::ToggleStartStop => {
                        if snapshot.is_running {
                            want_stop = true;
                        } else if snapshot.can_start() {
                            want_start = true;
                        }
                    }
                    GlobalHotkeyAction::ReplayLast => {
                        if snapshot.is_running {
                            want_replay = true;
                        }
                    }
                    GlobalHotkeyAction::BiliSeekBack => {
                        if snapshot.live_session_active {
                            want_nudge_live = Some(-30.0);
                        }
                    }
                    GlobalHotkeyAction::BiliSeekForward => {
                        if snapshot.live_session_active {
                            want_nudge_live = Some(30.0);
                        }
                    }
                }
            }
        } else {
            self.last_hotkey_mask = 0;
        }

        // Compact Always-on-Top Floating HUD Mode
        if snapshot.compact_hud {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                ui.horizontal(|ui| {
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    ui.painter().circle_filled(
                        dot_rect.center(),
                        5.0,
                        snapshot.status_kind.color(),
                    );
                    let ocr_display = if snapshot.last_ocr_text.is_empty() {
                        snapshot.status_text.as_str()
                    } else {
                        snapshot.last_ocr_text.as_str()
                    };
                    let truncated: String = ocr_display.chars().take(30).collect();
                    ui.strong(truncated);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("展开主界面").clicked() {
                            want_toggle_compact = Some(false);
                        }
                        if snapshot.live_session_active {
                            if let Some(st) = &snapshot.live_status {
                                let cur = snapshot
                                    .live_matched_video_sec
                                    .unwrap_or(st.current_target_sec);
                                ui.small(
                                    egui::RichText::new(format!(
                                        "{} / {}",
                                        bilibili_live::format_time_hms(cur),
                                        bilibili_live::format_time_hms(st.buffered_until_sec)
                                    ))
                                    .monospace()
                                    .weak(),
                                );
                            }
                        }
                    });
                });

                ui.horizontal(|ui| {
                    if snapshot.is_running {
                        if ui.button("停止").clicked() {
                            want_stop = true;
                        }
                        if ui.button("重播").clicked() {
                            want_replay = true;
                        }
                    } else if ui
                        .add_enabled(snapshot.can_start(), egui::Button::new("开始播放"))
                        .clicked()
                    {
                        want_start = true;
                    }

                    if snapshot.live_session_active {
                        if ui.small_button("⏪ -30s").clicked() {
                            want_nudge_live = Some(-30.0);
                        }
                        if ui.small_button("⏩ +30s").clicked() {
                            want_nudge_live = Some(30.0);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mut vol_pct = (snapshot.volume * 100.0).round();
                        if ui
                            .add(
                                egui::Slider::new(&mut vol_pct, 0.0..=200.0)
                                    .suffix("%")
                                    .max_decimals(0),
                            )
                            .changed()
                        {
                            new_volume = Some(vol_pct / 100.0);
                        }
                        ui.small("音量");
                    });
                });
            });
        } else {

        // Bottom bar
        egui::TopBottomPanel::bottom("bottom_bar")
            .exact_height(52.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    ui.painter().circle_filled(
                        dot_rect.center(),
                        5.0,
                        snapshot.status_kind.color(),
                    );
                    ui.label(snapshot.readiness_text());

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let start_btn = egui::Button::new("开始播放")
                            .min_size(Vec2::new(92.0, 30.0));
                        if ui.add_enabled(snapshot.can_start(), start_btn).clicked() {
                            want_start = true;
                        }
                        let stop_btn = egui::Button::new("停止")
                            .min_size(Vec2::new(72.0, 30.0));
                        if ui.add_enabled(snapshot.is_running, stop_btn).clicked() {
                            want_stop = true;
                        }
                    });
                });
            });

        // Main content
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(10.0, 12.0);

                // Header
                ui.horizontal(|ui| {
                    ui.heading("提瓦特伴音 (teyvat-dub)");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("置顶小窗").clicked() {
                            want_toggle_compact = Some(true);
                        }
                        ui.weak(platform::platform_label());
                    });
                });
                ui.weak("原神支线/世界任务本地配音播放器 · 纯原生跨平台（零 WebView）");

                // 1. Voice source card (Local Pack OR Bilibili Live Parsing)
                section_card(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong("1. 配音来源");
                        if ui
                            .selectable_label(
                                snapshot.source_mode == VoiceSourceMode::LocalPack,
                                "本地语音包（已分离音频）",
                            )
                            .clicked()
                        {
                            want_source_mode = Some(VoiceSourceMode::LocalPack);
                        }
                        if ui
                            .selectable_label(
                                snapshot.source_mode == VoiceSourceMode::BilibiliLive,
                                "B 站视频实时解析",
                            )
                            .clicked()
                        {
                            want_source_mode = Some(VoiceSourceMode::BilibiliLive);
                        }
                    });
                    ui.separator();

                    match snapshot.source_mode {
                        VoiceSourceMode::LocalPack => {
                            ui.horizontal(|ui| {
                                ui.label(&snapshot.package_status);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add_enabled(
                                                !snapshot.is_loading_pack,
                                                egui::Button::new("选择提取包…"),
                                            )
                                            .clicked()
                                        {
                                            want_choose_pack = true;
                                        }
                                        if snapshot.is_loading_pack {
                                            ui.spinner();
                                        }
                                    },
                                );
                            });
                            if !snapshot.pack_path.is_empty() {
                                ui.small(
                                    egui::RichText::new(&snapshot.pack_path)
                                        .monospace()
                                        .weak(),
                                );
                            }
                            if !snapshot.recent_packs.is_empty() {
                                ui.horizontal(|ui| {
                                    ui.small("最近使用：");
                                    egui::ComboBox::from_id_salt("recent_packs_combo")
                                        .selected_text("从历史记录快速切换…")
                                        .width(360.0)
                                        .show_ui(ui, |ui| {
                                            for p in &snapshot.recent_packs {
                                                let label = PathBuf::from(p)
                                                    .file_name()
                                                    .and_then(|n| n.to_str())
                                                    .unwrap_or(p)
                                                    .to_string();
                                                if ui
                                                    .selectable_label(p == &snapshot.pack_path, label)
                                                    .on_hover_text(p)
                                                    .clicked()
                                                {
                                                    want_load_pack_path = Some(PathBuf::from(p));
                                                }
                                            }
                                        });
                                });
                            }
                        }
                        VoiceSourceMode::BilibiliLive => {
                            // External tools status bar
                            ui.horizontal_wrapped(|ui| {
                                let ok_color = Color32::from_rgb(46, 174, 96);
                                let miss_color = Color32::from_rgb(230, 148, 36);
                                ui.colored_label(
                                    if snapshot.tools.yt_dlp.is_some() {
                                        ok_color
                                    } else {
                                        miss_color
                                    },
                                    if snapshot.tools.yt_dlp.is_some() {
                                        "yt-dlp ✓"
                                    } else {
                                        "yt-dlp ✗"
                                    },
                                );
                                ui.colored_label(
                                    if snapshot.tools.ffmpeg.is_some() {
                                        ok_color
                                    } else {
                                        miss_color
                                    },
                                    if snapshot.tools.ffmpeg.is_some() {
                                        "ffmpeg ✓"
                                    } else {
                                        "ffmpeg ✗"
                                    },
                                );
                                ui.colored_label(
                                    if snapshot.tools.demucs.is_some() {
                                        ok_color
                                    } else {
                                        Color32::from_rgb(130, 138, 148)
                                    },
                                    if snapshot.tools.demucs.is_some() {
                                        if snapshot.tools.demucs_is_mlx {
                                            "demucs-mlx ✓"
                                        } else {
                                            "demucs ✓"
                                        }
                                    } else {
                                        "demucs（可选未装）"
                                    },
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("打开 tools 目录").clicked() {
                                            want_open_tools_dir = true;
                                        }
                                        if ui.small_button("重新检测").clicked() {
                                            want_refresh_tools = true;
                                        }
                                        if snapshot.tools.ffmpeg.is_none()
                                            && ui
                                                .add_enabled(
                                                    snapshot.tool_download.is_none(),
                                                    egui::Button::new("一键下载 ffmpeg").small(),
                                                )
                                                .clicked()
                                        {
                                            want_download_tool = Some(DownloadableTool::Ffmpeg);
                                        }
                                        if snapshot.tools.yt_dlp.is_none()
                                            && ui
                                                .add_enabled(
                                                    snapshot.tool_download.is_none(),
                                                    egui::Button::new("一键下载 yt-dlp").small(),
                                                )
                                                .clicked()
                                        {
                                            want_download_tool = Some(DownloadableTool::YtDlp);
                                        }
                                    },
                                );
                            });

                            if let Some(dl) = &snapshot.tool_download {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.small(format!(
                                        "正在下载 {}：{:.1} / {:.1} MB",
                                        dl.tool.display_name(),
                                        dl.downloaded_bytes as f64 / (1024.0 * 1024.0),
                                        dl.total_bytes as f64 / (1024.0 * 1024.0),
                                    ));
                                    if ui.small_button("取消").clicked() {
                                        want_cancel_tool_download = true;
                                    }
                                });
                                ui.add(egui::ProgressBar::new(dl.fraction()).show_percentage());
                            }

                            if let Some(missing) = snapshot.tools.missing_required_summary() {
                                ui.small(
                                    egui::RichText::new(missing)
                                        .color(Color32::from_rgb(230, 148, 36)),
                                );
                                ui.small(
                                    egui::RichText::new(if cfg!(target_os = "windows") {
                                        "安装示例：winget install yt-dlp.yt-dlp Gyan.FFmpeg（或将 yt-dlp.exe 与 ffmpeg.exe 放入启动目录 tools 文件夹）"
                                    } else {
                                        "安装示例：brew install yt-dlp ffmpeg（或将可执行文件放入启动目录 tools 文件夹）"
                                    })
                                    .weak(),
                                );
                            }

                            // URL & page row
                            ui.horizontal(|ui| {
                                {
                                    let mut s = self.shared.lock().unwrap();
                                    ui.add(
                                        egui::TextEdit::singleline(&mut s.bili_url_input)
                                            .desired_width((ui.available_width() - 175.0).max(200.0))
                                            .hint_text("粘贴 B 站视频链接或 BV 号（支持带 ?t=1485 起点参数）"),
                                    );
                                    ui.label("分P:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut s.bili_page_input)
                                            .desired_width(32.0),
                                    );
                                }
                                if ui
                                    .add_enabled(
                                        !snapshot.bili_is_probing && snapshot.tools.live_ready(),
                                        egui::Button::new(if snapshot.bili_is_probing {
                                            "解析中…"
                                        } else {
                                            "解析视频"
                                        }),
                                    )
                                    .clicked()
                                {
                                    want_probe_bili = true;
                                }
                                if snapshot.bili_is_probing {
                                    ui.spinner();
                                }
                            });

                            if !snapshot.recent_bili.is_empty() {
                                ui.horizontal(|ui| {
                                    ui.small("历史续播：");
                                    egui::ComboBox::from_id_salt("recent_bili_combo")
                                        .selected_text("选择历史 B 站视频（自动续播上次进度）…")
                                        .width(420.0)
                                        .show_ui(ui, |ui| {
                                            for item in &snapshot.recent_bili {
                                                let title_short: String =
                                                    item.title.chars().take(24).collect();
                                                let label = format!(
                                                    "[{}] {} P{} · {}",
                                                    bilibili_live::format_time_hms(item.last_sec),
                                                    title_short,
                                                    item.page,
                                                    item.bvid
                                                );
                                                if ui.selectable_label(false, label).clicked() {
                                                    let mut s = self.shared.lock().unwrap();
                                                    s.bili_url_input = format!(
                                                        "{}?t={}",
                                                        item.url.split('?').next().unwrap_or(&item.url),
                                                        item.last_sec.floor() as u64
                                                    );
                                                    s.bili_page_input = item.page.to_string();
                                                    s.bili_start_time_input =
                                                        bilibili_live::format_time_hms(item.last_sec);
                                                    want_probe_bili = true;
                                                }
                                            }
                                        });
                                });
                            }

                            // Collapsible optional login & vocal separation settings
                            egui::CollapsingHeader::new("可选增强：B 站登录态与人声分离（默认免登录 · 音频直出）")
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("登录态：");
                                        let mut s = self.shared.lock().unwrap();
                                        ui.radio_value(&mut s.bili_auth_choice, AuthChoice::Guest, "免登录");
                                        ui.radio_value(
                                            &mut s.bili_auth_choice,
                                            AuthChoice::Browser,
                                            "浏览器 Cookie",
                                        );
                                        ui.radio_value(
                                            &mut s.bili_auth_choice,
                                            AuthChoice::CookiesFile,
                                            "cookies.txt",
                                        );
                                        ui.radio_value(
                                            &mut s.bili_auth_choice,
                                            AuthChoice::SessData,
                                            "SESSDATA",
                                        );
                                    });

                                    match snapshot.bili_auth_choice {
                                        AuthChoice::Guest => {
                                            ui.small(
                                                egui::RichText::new(
                                                    "免登录即可解析公开视频；登录后可解锁更高清字幕流与 B 站 AI 字幕快轨。",
                                                )
                                                .weak(),
                                            );
                                        }
                                        AuthChoice::Browser => {
                                            ui.horizontal(|ui| {
                                                ui.label("读取浏览器：");
                                                let mut s = self.shared.lock().unwrap();
                                                for b in [
                                                    BrowserCookieSource::Chrome,
                                                    BrowserCookieSource::Edge,
                                                    BrowserCookieSource::Firefox,
                                                    BrowserCookieSource::Safari,
                                                ] {
                                                    ui.selectable_value(
                                                        &mut s.bili_browser_source,
                                                        b,
                                                        b.label(),
                                                    );
                                                }
                                            });
                                        }
                                        AuthChoice::CookiesFile => {
                                            ui.horizontal(|ui| {
                                                {
                                                    let mut s = self.shared.lock().unwrap();
                                                    ui.add(
                                                        egui::TextEdit::singleline(
                                                            &mut s.bili_cookies_file,
                                                        )
                                                        .desired_width(340.0)
                                                        .hint_text("Netscape 格式 cookies.txt 路径"),
                                                    );
                                                }
                                                if ui.button("选择文件…").clicked() {
                                                    want_pick_cookies_file = true;
                                                }
                                            });
                                        }
                                        AuthChoice::SessData => {
                                            ui.horizontal(|ui| {
                                                ui.label("SESSDATA：");
                                                let mut s = self.shared.lock().unwrap();
                                                ui.add(
                                                    egui::TextEdit::singleline(&mut s.bili_sessdata)
                                                        .password(true)
                                                        .desired_width(340.0)
                                                        .hint_text("粘贴 B 站 Cookie 中的 SESSDATA 值（仅本机使用）"),
                                                );
                                            });
                                        }
                                    }

                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        let has_demucs = snapshot.tools.demucs.is_some();
                                        let mut sep = snapshot.bili_enable_vocal_sep;
                                        if ui
                                            .add_enabled(
                                                has_demucs,
                                                egui::Checkbox::new(
                                                    &mut sep,
                                                    "启用人声分离（去 BGM，较耗算力）",
                                                ),
                                            )
                                            .changed()
                                        {
                                            self.shared.lock().unwrap().bili_enable_vocal_sep = sep;
                                        }
                                        ui.small(
                                            egui::RichText::new(if has_demucs {
                                                "默认关闭走极速直出（建议调低游戏音乐）；开启后对每个 60 秒窗口自动跑 Demucs 分离人声。"
                                            } else {
                                                "未检测到 demucs / demucs-mlx，当前使用极速直出模式（建议游玩时调低游戏内音乐）。"
                                            })
                                            .weak(),
                                        );
                                    });
                                });

                            if let Some((msg, kind)) = &snapshot.bili_probe_notice {
                                ui.small(egui::RichText::new(msg).color(kind.color()));
                            }

                            // Probed video info + chapter / start time + buffering controls
                            if let Some(video) = &snapshot.bili_video {
                                ui.separator();
                                ui.horizontal_wrapped(|ui| {
                                    ui.strong(&video.title);
                                    ui.small(
                                        egui::RichText::new(format!(
                                            "{} P{} · 时长 {}",
                                            video.bvid,
                                            video.page,
                                            bilibili_live::format_time_hms(video.duration_sec)
                                        ))
                                        .monospace()
                                        .weak(),
                                    );
                                    if let Some(h) = video.video_height {
                                        ui.small(
                                            egui::RichText::new(format!("视频流 {h}P"))
                                                .monospace()
                                                .weak(),
                                        );
                                    }
                                });

                                if !video.chapters.is_empty() {
                                    ui.horizontal(|ui| {
                                        ui.label("章节定位：");
                                        egui::ComboBox::from_id_salt("bili_chapter_combo")
                                            .selected_text("选择视频章节快速填入起点…")
                                            .width(360.0)
                                            .show_ui(ui, |ui| {
                                                for ch in &video.chapters {
                                                    let label = format!(
                                                        "{}  {}",
                                                        bilibili_live::format_time_hms(
                                                            ch.start_time
                                                        ),
                                                        ch.title
                                                    );
                                                    if ui.selectable_label(false, label).clicked() {
                                                        self.shared
                                                            .lock()
                                                            .unwrap()
                                                            .bili_start_time_input =
                                                            bilibili_live::format_time_hms(
                                                                ch.start_time,
                                                            );
                                                    }
                                                }
                                            });
                                    });
                                }

                                ui.horizontal_wrapped(|ui| {
                                    ui.label("起始时间：");
                                    {
                                        let mut s = self.shared.lock().unwrap();
                                        ui.add(
                                            egui::TextEdit::singleline(&mut s.bili_start_time_input)
                                                .desired_width(82.0)
                                                .hint_text("00:24:45"),
                                        );
                                    }
                                    if snapshot.live_session_active {
                                        if ui.button("停止实时缓冲").clicked() {
                                            want_stop_live = true;
                                        }
                                    } else if ui.button("开始实时缓冲").clicked() {
                                        want_start_live = true;
                                    }
                                    if ui.small_button("预览字幕区").clicked() {
                                        want_capture_bili_sample = true;
                                    }
                                    if ui.small_button("管理缓存 / 导出").clicked() {
                                        want_open_cache_manager = true;
                                    }
                                    if ui.small_button("打开缓存目录").clicked() {
                                        want_open_bili_cache = true;
                                    }
                                });

                                if let Some(st) = &snapshot.live_status {
                                    ui.horizontal_wrapped(|ui| {
                                        if st.is_buffering {
                                            ui.spinner();
                                        }
                                        ui.small(
                                            egui::RichText::new(format!(
                                                "[{}] {}",
                                                st.track_label, st.status_message
                                            ))
                                            .color(if st.last_error.is_some() {
                                                StatusKind::Error.color()
                                            } else if st.total_entries > 0 {
                                                StatusKind::Playing.color()
                                            } else {
                                                StatusKind::Working.color()
                                            }),
                                        );
                                    });
                                }
                            }
                        }
                    }
                });

                // 2. OCR engine & model download card
                section_card(ui, |ui| {
                    let active_spec = snapshot.selected_ocr_model.spec();
                    ui.horizontal(|ui| {
                        ui.strong("2. OCR 识别引擎");
                        ui.colored_label(
                            if snapshot.selected_ocr_model.is_external() {
                                Color32::from_rgb(46, 174, 96)
                            } else {
                                Color32::from_rgb(56, 132, 244)
                            },
                            format!("{}（{}）", active_spec.name, active_spec.badge),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("选择 / 下载模型…").clicked() {
                                want_open_model_manager = true;
                            }
                            if ui.button("打开模型目录").clicked() {
                                want_open_models_dir = true;
                            }
                        });
                    });
                    ui.small(egui::RichText::new(active_spec.summary).weak());
                    if let Some(dl) = &snapshot.active_download {
                        let spec = dl.model_id.spec();
                        let pct = (dl.fraction() * 100.0).round() as u32;
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.small(format!(
                                "正在下载 {}（{}/{}）：{} — {:.1} / {:.1} MB ({pct}%)",
                                spec.name,
                                dl.file_index,
                                dl.file_count,
                                dl.current_file_label,
                                dl.downloaded_bytes as f64 / (1024.0 * 1024.0),
                                dl.total_bytes as f64 / (1024.0 * 1024.0),
                            ));
                            if ui.small_button("取消").clicked() {
                                want_cancel_download = true;
                            }
                        });
                        ui.add(egui::ProgressBar::new(dl.fraction()).show_percentage());
                    } else if let Some((msg, kind)) = &snapshot.model_notice {
                        ui.small(egui::RichText::new(msg).color(kind.color()));
                    }
                    ui.small(
                        egui::RichText::new(format!(
                            "模型存放目录：{}",
                            ocr_engine::default_models_dir().display()
                        ))
                        .monospace()
                        .weak(),
                    );
                });

                // 3. Window card
                section_card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("3. 游戏 / 浏览器窗口");
                        if snapshot.is_fetching_windows {
                            ui.spinner();
                        }
                    });
                    ui.label(snapshot.window_status());

                    if snapshot.permission_needed && platform::needs_screen_permission_flow() {
                        egui::Frame::group(ui.style())
                            .fill(Color32::from_rgba_unmultiplied(230, 148, 36, 30))
                            .rounding(Rounding::same(6.0))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.colored_label(
                                        Color32::from_rgb(230, 148, 36),
                                        "屏幕录制权限未开启，授权后通常需要重新启动应用。",
                                    );
                                    if ui.button("请求权限").clicked() {
                                        want_request_perm = true;
                                    }
                                    if ui.button("打开系统设置").clicked() {
                                        want_open_settings = true;
                                    }
                                });
                            });
                    }

                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                !snapshot.is_fetching_windows,
                                egui::Button::new("选择游戏窗口…"),
                            )
                            .clicked()
                        {
                            want_refresh_windows = true;
                        }
                        if ui
                            .add_enabled(
                                snapshot.selected_window.is_some()
                                    && !snapshot.is_preview_loading,
                                egui::Button::new(if snapshot.is_preview_loading {
                                    "刷新中…"
                                } else {
                                    "刷新预览"
                                }),
                            )
                            .clicked()
                        {
                            want_refresh_preview = true;
                        }
                        if ui
                            .add_enabled(
                                snapshot.selection.is_some() && !snapshot.is_running,
                                egui::Button::new("清除框选"),
                            )
                            .clicked()
                        {
                            want_clear_selection = true;
                        }
                    });
                });

                // 4. Preview & selection card
                section_card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("4. 字幕区域（已自动定位，可免框选）");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.small(
                                egui::RichText::new(snapshot.selection_summary())
                                    .monospace()
                                    .weak(),
                            );
                        });
                    });

                    ui.horizontal_wrapped(|ui| {
                        let auto_btn = egui::SelectableLabel::new(
                            snapshot.preset == SubtitlePreset::GenshinAuto,
                            "自动定位（兼容 PC 键鼠 & 手柄）",
                        );
                        if ui.add_enabled(!snapshot.is_running, auto_btn).clicked() {
                            want_preset = Some(SubtitlePreset::GenshinAuto);
                        }
                        if snapshot.preset == SubtitlePreset::Manual {
                            ui.weak("当前：手动框选（点击左侧可恢复自动定位）");
                        } else {
                            ui.weak("也可直接在下方预览图拖动微调");
                        }
                    });

                    let preview_height = if self.preview_texture.is_some() {
                        300.0
                    } else {
                        190.0
                    };
                    let desired = Vec2::new(ui.available_width(), preview_height);
                    let (canvas_rect, response) =
                        ui.allocate_exact_size(desired, egui::Sense::drag());

                    let painter = ui.painter_at(canvas_rect);
                    painter.rect_filled(
                        canvas_rect,
                        Rounding::same(8.0),
                        Color32::from_rgb(20, 22, 26),
                    );

                    if let (Some(tex), Some((img_w, img_h))) =
                        (&self.preview_texture, snapshot.preview_size)
                    {
                        let fit_rel = crop_geometry::aspect_fit_rect(
                            img_w as f64,
                            img_h as f64,
                            canvas_rect.width() as f64,
                            canvas_rect.height() as f64,
                        );
                        let fit_rect = Rect::from_min_size(
                            Pos2::new(
                                canvas_rect.min.x + fit_rel.x as f32,
                                canvas_rect.min.y + fit_rel.y as f32,
                            ),
                            Vec2::new(fit_rel.width as f32, fit_rel.height as f32),
                        );

                        painter.image(
                            tex.id(),
                            fit_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );

                        // Handle drag selection when not running.
                        if !snapshot.is_running {
                            if response.drag_started() {
                                if let Some(pos) = response.interact_pointer_pos() {
                                    if fit_rect.contains(pos) {
                                        self.drag_start = Some(pos);
                                        self.drag_current = Some(pos);
                                    }
                                }
                            } else if response.dragged() {
                                if self.drag_start.is_some() {
                                    if let Some(pos) = response.interact_pointer_pos() {
                                        self.drag_current = Some(clamp_pos(pos, fit_rect));
                                    }
                                }
                            } else if response.drag_stopped() {
                                if let (Some(start), Some(end)) =
                                    (self.drag_start.take(), self.drag_current.take())
                                {
                                    let sel_rect = Rect::from_two_pos(start, end);
                                    if sel_rect.width() >= 8.0 && sel_rect.height() >= 8.0 {
                                        let rel_view = RectF {
                                            x: (sel_rect.min.x - canvas_rect.min.x) as f64,
                                            y: (sel_rect.min.y - canvas_rect.min.y) as f64,
                                            width: sel_rect.width() as f64,
                                            height: sel_rect.height() as f64,
                                        };
                                        if let Some(norm) = crop_geometry::normalized_selection(
                                            rel_view,
                                            img_w as f64,
                                            img_h as f64,
                                            canvas_rect.width() as f64,
                                            canvas_rect.height() as f64,
                                        ) {
                                            if norm.is_usable(0.01) {
                                                new_selection = Some(norm);
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            self.drag_start = None;
                            self.drag_current = None;
                        }

                        // Draw active drag rect or saved selection rect.
                        let visible_sel = if let (Some(a), Some(b)) =
                            (self.drag_start, self.drag_current)
                        {
                            Some(Rect::from_two_pos(a, b).intersect(fit_rect))
                        } else {
                            snapshot.selection.map(|sel| {
                                Rect::from_min_size(
                                    Pos2::new(
                                        fit_rect.min.x + (sel.x as f32) * fit_rect.width(),
                                        fit_rect.min.y + (sel.y as f32) * fit_rect.height(),
                                    ),
                                    Vec2::new(
                                        (sel.width as f32) * fit_rect.width(),
                                        (sel.height as f32) * fit_rect.height(),
                                    ),
                                )
                            })
                        };

                        if let Some(r) = visible_sel {
                            if r.width() > 0.0 && r.height() > 0.0 {
                                painter.rect_filled(
                                    r,
                                    Rounding::ZERO,
                                    Color32::from_rgba_unmultiplied(64, 156, 255, 45),
                                );
                                painter.rect_stroke(
                                    r,
                                    Rounding::ZERO,
                                    Stroke::new(2.0_f32, Color32::from_rgb(64, 156, 255)),
                                );
                            }
                        } else if snapshot.selection.is_none() && self.drag_start.is_none() {
                            painter.text(
                                fit_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "在截图上按住鼠标拖动，框选字幕区域",
                                egui::FontId::proportional(14.0),
                                Color32::WHITE,
                            );
                        }

                        if snapshot.is_running {
                            let badge_text = if snapshot.is_preview_loading {
                                "运行中 · 正在刷新预览…"
                            } else {
                                "运行中（停止后可重新框选，可随时点“刷新预览”查看当前画面）"
                            };
                            let galley = painter.layout_no_wrap(
                                badge_text.to_string(),
                                egui::FontId::proportional(12.0),
                                Color32::WHITE,
                            );
                            let badge_size = galley.size() + Vec2::new(16.0, 8.0);
                            let badge_rect = Rect::from_center_size(
                                Pos2::new(canvas_rect.center().x, canvas_rect.min.y + 18.0),
                                badge_size,
                            );
                            painter.rect_filled(
                                badge_rect,
                                Rounding::same(6.0),
                                Color32::from_rgba_unmultiplied(0, 0, 0, 150),
                            );
                            painter.galley(
                                badge_rect.min + Vec2::new(8.0, 4.0),
                                galley,
                                Color32::WHITE,
                            );
                        } else if snapshot.is_preview_loading {
                            painter.rect_filled(
                                canvas_rect,
                                Rounding::same(8.0),
                                Color32::from_rgba_unmultiplied(0, 0, 0, 100),
                            );
                            painter.text(
                                canvas_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "正在截取窗口静态预览…",
                                egui::FontId::proportional(14.0),
                                Color32::WHITE,
                            );
                        }
                    } else {
                        let msg = if snapshot.is_preview_loading {
                            "正在截取窗口静态预览…"
                        } else {
                            "选择游戏窗口后会自动截取静态预览"
                        };
                        painter.text(
                            canvas_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            msg,
                            egui::FontId::proportional(14.0),
                            Color32::from_gray(190),
                        );
                    }

                    ui.small(
                        egui::RichText::new(
                            "在截图上拖动框选字幕区域。坐标按原始图像归一化保存，预览黑边不计入选区。",
                        )
                        .weak(),
                    );
                });

                // 4. Live status card
                section_card(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                        ui.painter().circle_filled(
                            dot_rect.center(),
                            5.0,
                            snapshot.status_kind.color(),
                        );
                        ui.label(&snapshot.status_text);
                    });
                    if !snapshot.last_ocr_text.is_empty() {
                        ui.small(format!("最近 OCR：{}", snapshot.last_ocr_text));
                    }
                    if !snapshot.last_matched_file.is_empty() {
                        ui.small(
                            egui::RichText::new(format!(
                                "当前语音：{}",
                                snapshot.last_matched_file
                            ))
                            .monospace(),
                        );
                    }
                    if let Some(order) = snapshot.cursor_order {
                        ui.horizontal(|ui| {
                            ui.small(
                                egui::RichText::new(format!(
                                    "当前进度锚点：#{order:04}（优先匹配附近台词）"
                                ))
                                .monospace()
                                .weak(),
                            );
                            if ui.small_button("重置进度").clicked() {
                                want_reset_cursor = true;
                            }
                        });
                    }
                    if snapshot.source_mode == VoiceSourceMode::BilibiliLive
                        && snapshot.live_session_active
                    {
                        if let Some(st) = &snapshot.live_status {
                            ui.separator();
                            let cur_sec = snapshot
                                .live_matched_video_sec
                                .unwrap_or(st.current_target_sec);
                            ui.horizontal_wrapped(|ui| {
                                ui.small(
                                    egui::RichText::new(format!(
                                        "实时进度：{}  ｜  连续缓冲至：{}  ｜  已解析 {} 句",
                                        bilibili_live::format_time_hms(cur_sec),
                                        bilibili_live::format_time_hms(st.buffered_until_sec),
                                        st.total_entries
                                    ))
                                    .monospace(),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.small("运行中微调：");
                                if ui.small_button("⏪ -30秒").clicked() {
                                    want_nudge_live = Some(-30.0);
                                }
                                if ui.small_button("⏩ +30秒").clicked() {
                                    want_nudge_live = Some(30.0);
                                }
                                {
                                    let mut s = self.shared.lock().unwrap();
                                    ui.add(
                                        egui::TextEdit::singleline(&mut s.bili_jump_time_input)
                                            .desired_width(74.0)
                                            .hint_text("MM:SS"),
                                    );
                                }
                                if ui.small_button("跳转定位").clicked() {
                                    want_jump_live = true;
                                }
                            });
                        }
                    }
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.label("语音音量：");
                        let mut vol_pct = (snapshot.volume * 100.0).round();
                        if ui
                            .add(
                                egui::Slider::new(&mut vol_pct, 0.0..=200.0)
                                    .suffix("%")
                                    .max_decimals(0),
                            )
                            .changed()
                        {
                            new_volume = Some(vol_pct / 100.0);
                        }
                        if ui
                            .add_enabled(snapshot.is_running, egui::Button::new("重播上一句").small())
                            .clicked()
                        {
                            want_replay = true;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        let mut enabled = snapshot.auto_advance_space;
                        if ui
                            .checkbox(&mut enabled, "语音播完自动按空格下一句")
                            .changed()
                        {
                            new_auto_advance = Some(enabled);
                        }
                        ui.small(
                            egui::RichText::new(if cfg!(target_os = "windows") {
                                "请关闭游戏内「自动」；仅键鼠模式且游戏在前台时生效；本地原神需右键以管理员运行"
                            } else {
                                "请关闭游戏内「自动」；仅游戏窗口在前台时生效，需授予辅助功能权限"
                            })
                            .weak(),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        let mut hk = snapshot.hotkeys_enabled;
                        if ui
                            .checkbox(
                                &mut hk,
                                if cfg!(target_os = "macos") {
                                    "全局快捷键（Ctrl+Option+P 启停 · R 重播 · ←/→ 微调±30s）"
                                } else {
                                    "全局快捷键（Ctrl+Alt+P 启停 · R 重播 · ←/→ 微调±30s）"
                                },
                            )
                            .changed()
                        {
                            new_hotkeys_enabled = Some(hk);
                        }
                    });
                    if !snapshot.ocr_diag.is_empty() {
                        egui::CollapsingHeader::new(format!(
                            "最近识别诊断（近 {} 次）",
                            snapshot.ocr_diag.len()
                        ))
                        .default_open(false)
                        .show(ui, |ui| {
                            for item in snapshot.ocr_diag.iter().rev() {
                                let color = if item.outcome.contains("命中") {
                                    Color32::from_rgb(46, 174, 96)
                                } else if item.outcome.contains("歧义") {
                                    Color32::from_rgb(230, 148, 36)
                                } else {
                                    ui.visuals().weak_text_color()
                                };
                                ui.small(
                                    egui::RichText::new(format!(
                                        "[{}] {} {}ms [{}] {}",
                                        item.time, item.engine, item.ms, item.outcome, item.text
                                    ))
                                    .monospace()
                                    .color(color),
                                );
                            }
                        });
                    }
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        let log_path = logger::log_file_path();
                        ui.small(
                            egui::RichText::new(format!("日志文件：{}", log_path.display()))
                                .monospace()
                                .weak(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("打开日志目录").clicked() {
                                want_open_logs_dir = true;
                            }
                            if ui.small_button("查看运行日志").clicked() {
                                want_open_log_viewer = true;
                            }
                        });
                    });
                });
            });
        });
        } // end full main view (!snapshot.compact_hud)

        // Window picker modal
        if snapshot.show_window_picker {
            let mut open = true;
            egui::Window::new("选择游戏 / 浏览器窗口")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([580.0, 420.0])
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.weak("仅列出当前可见窗口（已忽略本应用）。请选择游戏或云游戏浏览器窗口。");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !snapshot.is_fetching_windows,
                                    egui::Button::new("重新扫描"),
                                )
                                .clicked()
                            {
                                want_refresh_windows = true;
                            }
                        });
                    });
                    ui.separator();

                    if snapshot.is_fetching_windows {
                        ui.vertical_centered(|ui| {
                            ui.add_space(40.0);
                            ui.spinner();
                            ui.label("正在扫描可见窗口…");
                        });
                    } else if snapshot.windows.is_empty() {
                        ui.vertical_centered(|ui| {
                            ui.add_space(32.0);
                            ui.label(&snapshot.status_text);
                            if snapshot.permission_needed && platform::needs_screen_permission_flow()
                            {
                                ui.add_space(8.0);
                                ui.horizontal(|ui| {
                                    if ui.button("请求屏幕录制权限").clicked() {
                                        want_request_perm = true;
                                    }
                                    if ui.button("打开系统设置").clicked() {
                                        want_open_settings = true;
                                    }
                                });
                            }
                        });
                    } else {
                        egui::ScrollArea::vertical()
                            .max_height(310.0)
                            .show(ui, |ui| {
                                for item in &snapshot.windows {
                                    ui.group(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.strong(&item.app_name);
                                                ui.small(item.display_title());
                                            });
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.button("选择").clicked() {
                                                        picked_window = Some(item.clone());
                                                    }
                                                    ui.small(
                                                        egui::RichText::new(format!(
                                                            "{}×{}",
                                                            item.width, item.height
                                                        ))
                                                        .monospace()
                                                        .weak(),
                                                    );
                                                },
                                            );
                                        });
                                    });
                                }
                            });
                    }

                    ui.separator();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("取消").clicked() {
                            close_picker = true;
                        }
                    });
                });
            if !open {
                close_picker = true;
            }
        }

        // OCR model manager modal
        if snapshot.show_model_manager {
            let mut open = true;
            let models_dir = ocr_engine::default_models_dir();
            egui::Window::new("选择 / 下载 OCR 模型")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([660.0, 540.0])
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.weak("下载的模型保存在启动目录的 models 文件夹下，纯本地 CPU 离线推理，不占用显卡。");
                    });
                    ui.horizontal(|ui| {
                        ui.small(
                            egui::RichText::new(format!("模型目录：{}", models_dir.display()))
                                .monospace()
                                .weak(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("打开目录").clicked() {
                                want_open_models_dir = true;
                            }
                        });
                    });
                    if let Some((msg, kind)) = &snapshot.model_notice {
                        ui.add_space(4.0);
                        ui.colored_label(kind.color(), msg);
                    }
                    ui.separator();

                    egui::ScrollArea::vertical()
                        .max_height(400.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(8.0, 10.0);
                            for spec in ALL_MODELS {
                                let installed = ocr_engine::is_model_installed(models_dir, spec.id);
                                let is_active = snapshot.selected_ocr_model == spec.id;
                                let is_downloading_this = snapshot
                                    .active_download
                                    .as_ref()
                                    .map(|d| d.model_id == spec.id)
                                    .unwrap_or(false);
                                let any_downloading = snapshot.active_download.is_some();

                                let frame = egui::Frame::group(ui.style())
                                    .rounding(Rounding::same(8.0))
                                    .inner_margin(egui::Margin::same(10.0))
                                    .stroke(if is_active {
                                        Stroke::new(1.5_f32, Color32::from_rgb(46, 174, 96))
                                    } else {
                                        ui.visuals().widgets.noninteractive.bg_stroke
                                    });

                                frame.show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        ui.strong(spec.name);
                                        ui.colored_label(
                                            if spec.id == OcrModelId::PpOcrV5Mobile {
                                                Color32::from_rgb(46, 174, 96)
                                            } else {
                                                Color32::from_rgb(56, 132, 244)
                                            },
                                            format!("[{}]", spec.badge),
                                        );
                                        ui.small(
                                            egui::RichText::new(spec.size_label)
                                                .monospace()
                                                .weak(),
                                        );

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if is_downloading_this {
                                                    if ui.button("取消下载").clicked() {
                                                        want_cancel_download = true;
                                                    }
                                                } else if is_active {
                                                    ui.colored_label(
                                                        Color32::from_rgb(46, 174, 96),
                                                        "✓ 当前使用中",
                                                    );
                                                    if spec.id.is_external()
                                                        && ui
                                                            .add_enabled(
                                                                !any_downloading,
                                                                egui::Button::new("删除"),
                                                            )
                                                            .clicked()
                                                    {
                                                        want_delete_model = Some(spec.id);
                                                    }
                                                } else if installed {
                                                    if ui.button("切换使用").clicked() {
                                                        want_select_model = Some(spec.id);
                                                    }
                                                    if spec.id.is_external()
                                                        && ui
                                                            .add_enabled(
                                                                !any_downloading,
                                                                egui::Button::new("删除"),
                                                            )
                                                            .clicked()
                                                    {
                                                        want_delete_model = Some(spec.id);
                                                    }
                                                } else if ui
                                                    .add_enabled(
                                                        !any_downloading,
                                                        egui::Button::new("下载模型"),
                                                    )
                                                    .clicked()
                                                {
                                                    want_download_model = Some(spec.id);
                                                }
                                            },
                                        );
                                    });

                                    ui.label(spec.summary);
                                    ui.small(egui::RichText::new(spec.detail).weak());
                                    ui.small(
                                        egui::RichText::new(format!("资源占用：{}", spec.resource_note))
                                            .monospace()
                                            .weak(),
                                    );

                                    if is_downloading_this {
                                        if let Some(dl) = &snapshot.active_download {
                                            ui.add_space(4.0);
                                            ui.small(format!(
                                                "({}/{}) {} — {:.1} / {:.1} MB",
                                                dl.file_index,
                                                dl.file_count,
                                                dl.current_file_label,
                                                dl.downloaded_bytes as f64 / (1024.0 * 1024.0),
                                                dl.total_bytes as f64 / (1024.0 * 1024.0),
                                            ));
                                            ui.add(
                                                egui::ProgressBar::new(dl.fraction())
                                                    .show_percentage(),
                                            );
                                        }
                                    }
                                });
                            }

                            // Optional Silero VAD v5 model for clean Bilibili live speech slicing
                            ui.add_space(4.0);
                            let vad_installed = vad_engine::is_installed(models_dir);
                            let vad_frame = egui::Frame::group(ui.style())
                                .rounding(Rounding::same(8.0))
                                .inner_margin(egui::Margin::same(10.0))
                                .stroke(if vad_installed && snapshot.bili_use_silero_vad {
                                    Stroke::new(1.5_f32, Color32::from_rgb(56, 132, 244))
                                } else {
                                    ui.visuals().widgets.noninteractive.bg_stroke
                                });
                            vad_frame.show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    ui.strong("Silero VAD v5");
                                    ui.colored_label(
                                        Color32::from_rgb(56, 132, 244),
                                        "[可选 · 实时切句人声检测]",
                                    );
                                    ui.small(
                                        egui::RichText::new("约 2.1 MB").monospace().weak(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if snapshot.vad_download.is_some() {
                                                if ui.button("取消下载").clicked() {
                                                    want_cancel_vad_download = true;
                                                }
                                            } else if vad_installed {
                                                if ui.button("删除").clicked() {
                                                    want_delete_vad = true;
                                                }
                                                let mut use_vad = snapshot.bili_use_silero_vad;
                                                if ui
                                                    .checkbox(&mut use_vad, "启用")
                                                    .changed()
                                                {
                                                    self.shared.lock().unwrap().bili_use_silero_vad =
                                                        use_vad;
                                                    want_persist_config = true;
                                                }
                                            } else if ui.button("下载模型").clicked() {
                                                want_download_vad = true;
                                            }
                                        },
                                    );
                                });
                                ui.label("纯 Rust 神经网络语音活动检测，可在 B 站直出模式（带 BGM）下更精准区分人声与背景音乐边界。");
                                ui.small(
                                    egui::RichText::new(
                                        "纯 CPU 推理 · 极低占用 · 未安装时自动使用内置能量切点",
                                    )
                                    .monospace()
                                    .weak(),
                                );
                                if let Some(vdl) = &snapshot.vad_download {
                                    ui.add_space(4.0);
                                    ui.small(format!(
                                        "正在下载 Silero VAD：{:.2} / {:.2} MB",
                                        vdl.downloaded_bytes as f64 / (1024.0 * 1024.0),
                                        vdl.total_bytes as f64 / (1024.0 * 1024.0),
                                    ));
                                    ui.add(egui::ProgressBar::new(vdl.fraction()).show_percentage());
                                }
                            });
                        });

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.small(
                            egui::RichText::new(
                                "模型来源：ModelScope RapidAI/RapidOCR 官方 ONNX 权重（自动 SHA-256 校验）",
                            )
                            .weak(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("关闭").clicked() {
                                want_close_model_manager = true;
                            }
                        });
                    });
                });
            if !open {
                want_close_model_manager = true;
            }
        }

        // Log viewer modal
        if snapshot.show_log_viewer {
            let mut open = true;
            let entries = logger::recent_entries();
            let log_path = logger::log_file_path();
            egui::Window::new("运行日志")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([680.0, 440.0])
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.small(
                            egui::RichText::new(format!("文件：{}", log_path.display()))
                                .monospace()
                                .weak(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("打开日志目录").clicked() {
                                want_open_logs_dir = true;
                            }
                            if ui.small_button("复制全部").clicked() {
                                let all_text = entries
                                    .iter()
                                    .map(|e| e.format_line())
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                ctx.copy_text(all_text);
                            }
                        });
                    });
                    ui.separator();

                    egui::ScrollArea::both()
                        .max_height(340.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            if entries.is_empty() {
                                ui.weak("暂无日志记录。");
                            } else {
                                for entry in &entries {
                                    let color = match entry.level {
                                        LogLevel::Error => Color32::from_rgb(220, 68, 68),
                                        LogLevel::Warn => Color32::from_rgb(230, 148, 36),
                                        LogLevel::Info => ui.visuals().text_color(),
                                        LogLevel::Debug => Color32::from_rgb(130, 138, 148),
                                    };
                                    ui.label(
                                        egui::RichText::new(entry.format_line())
                                            .monospace()
                                            .size(11.5)
                                            .color(color),
                                    );
                                }
                            }
                        });

                    ui.separator();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("关闭").clicked() {
                            want_close_log_viewer = true;
                        }
                    });
                });
            if !open {
                want_close_log_viewer = true;
            }
        }

        // Bilibili video subtitle crop preview modal
        if snapshot.show_bili_crop_modal {
            let mut open = true;
            egui::Window::new("B 站视频字幕区预览与裁剪")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([640.0, 480.0])
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.weak("若视频带上下黑边（如 21:9 压成 16:9），可微调蓝色字幕裁剪带，让实时硬字幕 OCR 精准覆盖对白。");
                    let desired = Vec2::new(ui.available_width(), 300.0);
                    let (canvas_rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
                    let painter = ui.painter_at(canvas_rect);
                    painter.rect_filled(
                        canvas_rect,
                        Rounding::same(8.0),
                        Color32::from_rgb(20, 22, 26),
                    );

                    if let (Some(tex), Some((iw, ih))) =
                        (&self.bili_sample_texture, snapshot.bili_sample_size)
                    {
                        let fit_rel = crop_geometry::aspect_fit_rect(
                            iw as f64,
                            ih as f64,
                            canvas_rect.width() as f64,
                            canvas_rect.height() as f64,
                        );
                        let fit_rect = Rect::from_min_size(
                            Pos2::new(
                                canvas_rect.min.x + fit_rel.x as f32,
                                canvas_rect.min.y + fit_rel.y as f32,
                            ),
                            Vec2::new(fit_rel.width as f32, fit_rel.height as f32),
                        );
                        painter.image(
                            tex.id(),
                            fit_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        let crop_rect = Rect::from_min_size(
                            Pos2::new(
                                fit_rect.min.x,
                                fit_rect.min.y + snapshot.bili_crop_top * fit_rect.height(),
                            ),
                            Vec2::new(
                                fit_rect.width(),
                                snapshot.bili_crop_height * fit_rect.height(),
                            ),
                        );
                        painter.rect_filled(
                            crop_rect,
                            Rounding::ZERO,
                            Color32::from_rgba_unmultiplied(64, 156, 255, 55),
                        );
                        painter.rect_stroke(
                            crop_rect,
                            Rounding::ZERO,
                            Stroke::new(2.0_f32, Color32::from_rgb(64, 156, 255)),
                        );
                    } else {
                        let msg = if snapshot.bili_sample_loading {
                            "正在从 B 站抓取当前时间点的示例帧…"
                        } else {
                            "点击下方“重新抓帧”预览视频画面"
                        };
                        painter.text(
                            canvas_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            msg,
                            egui::FontId::proportional(14.0),
                            Color32::from_gray(200),
                        );
                    }

                    ui.add_space(6.0);
                    let mut top_pct = snapshot.bili_crop_top * 100.0;
                    let mut height_pct = snapshot.bili_crop_height * 100.0;
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("顶部起始：");
                        if ui
                            .add(egui::Slider::new(&mut top_pct, 45.0..=90.0).suffix("%").max_decimals(0))
                            .changed()
                        {
                            changed = true;
                        }
                        ui.label("裁剪高度：");
                        let max_h = (100.0 - top_pct).max(10.0);
                        if height_pct > max_h {
                            height_pct = max_h;
                            changed = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut height_pct, 10.0..=max_h).suffix("%").max_decimals(0))
                            .changed()
                        {
                            changed = true;
                        }
                    });
                    if changed {
                        let mut s = self.shared.lock().unwrap();
                        s.bili_crop_top = (top_pct / 100.0).clamp(0.0, 0.90);
                        s.bili_crop_height = (height_pct / 100.0).clamp(0.08, 1.0 - s.bili_crop_top);
                        want_persist_config = true;
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("恢复默认（底部 25%）").clicked() {
                            let mut s = self.shared.lock().unwrap();
                            s.bili_crop_top = 0.75;
                            s.bili_crop_height = 0.25;
                            want_persist_config = true;
                        }
                        if ui
                            .add_enabled(!snapshot.bili_sample_loading, egui::Button::new("重新抓帧"))
                            .clicked()
                        {
                            want_capture_bili_sample = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("完成").clicked() {
                                want_close_bili_crop = true;
                            }
                        });
                    });
                });
            if !open {
                want_close_bili_crop = true;
            }
        }

        // Bilibili cache manager & standalone voice pack exporter modal
        if snapshot.show_cache_manager {
            let mut open = true;
            let total_mb: f64 = snapshot
                .cached_sessions
                .iter()
                .map(|c| c.size_bytes as f64 / (1024.0 * 1024.0))
                .sum();
            egui::Window::new("B 站实时缓存管理与语音包导出")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([640.0, 440.0])
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "共 {} 个缓存项目，总占用约 {:.1} MB",
                            snapshot.cached_sessions.len(),
                            total_mb
                        ));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !snapshot.cached_sessions.is_empty(),
                                    egui::Button::new("清理全部缓存"),
                                )
                                .clicked()
                            {
                                want_clear_all_caches = true;
                            }
                            if ui.small_button("打开 cache 目录").clicked() {
                                want_open_bili_cache = true;
                            }
                        });
                    });
                    if let Some((msg, kind)) = &snapshot.cache_notice {
                        ui.colored_label(kind.color(), msg);
                    }
                    ui.separator();

                    egui::ScrollArea::vertical()
                        .max_height(310.0)
                        .show(ui, |ui| {
                            if snapshot.cached_sessions.is_empty() {
                                ui.weak("暂无 B 站实时解析缓存。");
                            } else {
                                for item in &snapshot.cached_sessions {
                                    ui.group(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.strong(&item.title);
                                                ui.small(
                                                    egui::RichText::new(format!(
                                                        "{} · {} 句 · {:.1} MB",
                                                        item.folder_name,
                                                        item.entries_count,
                                                        item.size_bytes as f64 / (1024.0 * 1024.0)
                                                    ))
                                                    .monospace()
                                                    .weak(),
                                                );
                                            });
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("删除").clicked() {
                                                        want_delete_cache = Some(item.path.clone());
                                                    }
                                                    if ui
                                                        .add_enabled(
                                                            item.entries_count > 0,
                                                            egui::Button::new("导出为本地语音包…")
                                                                .small(),
                                                        )
                                                        .clicked()
                                                    {
                                                        want_export_cache = Some(item.path.clone());
                                                    }
                                                },
                                            );
                                        });
                                    });
                                }
                            }
                        });

                    ui.separator();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("关闭").clicked() {
                            want_close_cache_manager = true;
                        }
                    });
                });
            if !open {
                want_close_cache_manager = true;
            }
        }

        // Dispatch UI actions
        if close_picker {
            self.shared.lock().unwrap().show_window_picker = false;
        }
        if let Some(compact) = want_toggle_compact {
            self.set_compact_hud(compact, ctx);
        }
        if let Some(vol) = new_volume {
            self.set_volume(vol);
        }
        if want_replay {
            self.trigger_replay();
        }
        if let Some(hk) = new_hotkeys_enabled {
            self.shared.lock().unwrap().hotkeys_enabled = hk;
            want_persist_config = true;
        }
        if let Some(mode) = want_source_mode {
            self.set_source_mode(mode);
        }
        if let Some(path) = want_load_pack_path {
            self.load_package_path(path);
        }
        if want_refresh_tools {
            self.refresh_external_tools();
        }
        if want_open_tools_dir {
            self.open_tools_folder();
        }
        if let Some(tool) = want_download_tool {
            self.start_tool_download(tool);
        }
        if want_cancel_tool_download {
            self.cancel_tool_download();
        }
        if want_open_bili_cache {
            self.open_bili_cache_folder();
        }
        if want_open_cache_manager {
            self.open_cache_manager();
        }
        if want_close_cache_manager {
            self.shared.lock().unwrap().show_cache_manager = false;
        }
        if let Some(dir) = want_delete_cache {
            self.delete_cached_item(dir);
        }
        if want_clear_all_caches {
            self.clear_all_caches();
        }
        if let Some(dir) = want_export_cache {
            self.export_cache_folder(dir);
        }
        if want_capture_bili_sample {
            self.capture_bili_sample_frame();
        }
        if want_close_bili_crop {
            self.shared.lock().unwrap().show_bili_crop_modal = false;
        }
        if want_download_vad {
            self.start_vad_download();
        }
        if want_cancel_vad_download {
            self.cancel_vad_download();
        }
        if want_delete_vad {
            self.delete_vad_model();
        }
        if want_persist_config {
            self.persist_config();
        }
        if want_pick_cookies_file {
            self.pick_cookies_file();
        }
        if want_probe_bili {
            self.probe_bilibili_video();
        }
        if want_start_live {
            self.start_live_buffering();
        }
        if want_stop_live {
            self.stop_live_buffering();
        }
        if let Some(delta) = want_nudge_live {
            self.nudge_live_time(delta);
        }
        if want_jump_live {
            self.jump_live_time();
        }
        if want_open_model_manager {
            self.shared.lock().unwrap().show_model_manager = true;
        }
        if want_close_model_manager {
            self.shared.lock().unwrap().show_model_manager = false;
        }
        if want_open_log_viewer {
            self.shared.lock().unwrap().show_log_viewer = true;
        }
        if want_close_log_viewer {
            self.shared.lock().unwrap().show_log_viewer = false;
        }
        if want_open_models_dir {
            self.open_models_folder();
        }
        if want_open_logs_dir {
            self.open_logs_folder();
        }
        if let Some(id) = want_select_model {
            self.select_ocr_model(id);
        }
        if let Some(id) = want_download_model {
            self.start_model_download(id);
        }
        if want_cancel_download {
            self.cancel_model_download();
        }
        if let Some(id) = want_delete_model {
            self.delete_ocr_model(id);
        }
        if want_choose_pack {
            self.choose_package();
        }
        if want_refresh_windows {
            self.refresh_windows();
        }
        if want_request_perm {
            self.request_permission();
        }
        if want_open_settings {
            platform::open_screen_settings();
        }
        if let Some(win) = picked_window {
            self.select_window(win);
        }
        if want_refresh_preview {
            self.refresh_preview();
        }
        if want_clear_selection {
            self.update_selection(None);
        }
        if let Some(preset) = want_preset {
            self.apply_preset(preset);
        }
        if want_reset_cursor {
            self.reset_cursor();
        }
        if let Some(enabled) = new_auto_advance {
            self.set_auto_advance(enabled);
        }
        if let Some(norm) = new_selection {
            self.update_selection(Some(norm));
        }
        if want_start {
            self.start();
        }
        if want_stop {
            self.stop_with_reason(Some("已停止。"), StatusKind::Idle);
        }
    }
}

fn section_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .rounding(Rounding::same(10.0))
        .inner_margin(egui::Margin::same(12.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn clamp_pos(pos: Pos2, rect: Rect) -> Pos2 {
    Pos2::new(
        pos.x.clamp(rect.min.x, rect.max.x),
        pos.y.clamp(rect.min.y, rect.max.y),
    )
}

struct UiSnapshot {
    source_mode: VoiceSourceMode,
    has_pack: bool,
    pack_path: String,
    recent_packs: Vec<String>,
    recent_bili: Vec<RecentBiliItem>,
    package_status: String,
    is_loading_pack: bool,
    tools: ExternalTools,
    tool_download: Option<ToolDownloadProgress>,
    bili_auth_choice: AuthChoice,
    bili_enable_vocal_sep: bool,
    bili_use_silero_vad: bool,
    bili_crop_top: f32,
    bili_crop_height: f32,
    bili_is_probing: bool,
    bili_probe_notice: Option<(String, StatusKind)>,
    bili_video: Option<BiliVideoInfo>,
    live_matched_video_sec: Option<f64>,
    live_session_active: bool,
    live_status: Option<LiveStatusSnapshot>,
    show_bili_crop_modal: bool,
    bili_sample_loading: bool,
    bili_sample_size: Option<(u32, u32)>,
    show_cache_manager: bool,
    cached_sessions: Vec<CacheSessionSummary>,
    cache_notice: Option<(String, StatusKind)>,
    windows: Vec<ShareableWindow>,
    show_window_picker: bool,
    is_fetching_windows: bool,
    selected_window: Option<ShareableWindow>,
    preview_size: Option<(u32, u32)>,
    has_preview: bool,
    is_preview_loading: bool,
    preset: SubtitlePreset,
    selection: Option<NormalizedRect>,
    is_running: bool,
    status_text: String,
    status_kind: StatusKind,
    last_ocr_text: String,
    last_matched_file: String,
    cursor_order: Option<u32>,
    auto_advance_space: bool,
    hotkeys_enabled: bool,
    volume: f32,
    compact_hud: bool,
    permission_needed: bool,
    ocr_diag: Vec<OcrDiagEntry>,
    selected_ocr_model: OcrModelId,
    show_model_manager: bool,
    show_log_viewer: bool,
    active_download: Option<DownloadProgress>,
    vad_download: Option<VadDownloadProgress>,
    model_notice: Option<(String, StatusKind)>,
}

impl UiSnapshot {
    fn has_voice_source(&self) -> bool {
        match self.source_mode {
            VoiceSourceMode::LocalPack => self.has_pack,
            VoiceSourceMode::BilibiliLive => self.live_session_active,
        }
    }

    fn can_start(&self) -> bool {
        !self.is_running
            && !self.is_loading_pack
            && self.has_voice_source()
            && self.selected_window.is_some()
            && self.has_preview
            && self.selection.map(|r| r.is_usable(0.01)).unwrap_or(false)
    }

    fn window_status(&self) -> String {
        match &self.selected_window {
            Some(w) => format!("{} · {}", w.app_name, w.display_title()),
            None => "尚未选择窗口".to_string(),
        }
    }

    fn readiness_text(&self) -> &'static str {
        if self.is_running {
            "运行中"
        } else if self.is_loading_pack {
            "读取提取包中"
        } else if !self.has_voice_source() {
            match self.source_mode {
                VoiceSourceMode::LocalPack => "先选择提取包",
                VoiceSourceMode::BilibiliLive => "先解析并开启 B 站实时缓冲",
            }
        } else if self.selected_window.is_none() {
            "再选择游戏窗口"
        } else if !self.has_preview {
            "等待窗口预览"
        } else if !self.selection.map(|r| r.is_usable(0.01)).unwrap_or(false) {
            "请框选字幕区域"
        } else {
            "可以开始"
        }
    }

    fn selection_summary(&self) -> String {
        match self.selection {
            Some(sel) => format!(
                "x {:.1}% · y {:.1}% · 宽 {:.1}% · 高 {:.1}%",
                sel.x * 100.0,
                sel.y * 100.0,
                sel.width * 100.0,
                sel.height * 100.0
            ),
            None => "尚未框选字幕区域".to_string(),
        }
    }
}

#[allow(dead_code)]
fn _keep_pathbuf_used(_: PathBuf) {}
