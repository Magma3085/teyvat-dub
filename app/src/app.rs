use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Rounding, Stroke, TextureHandle, TextureOptions, Vec2};

use crate::audio::VoiceAudioPlayer;
use crate::core::crop_geometry::{self, NormalizedRect, RectF, SubtitlePreset};
use crate::core::image_preprocess;
use crate::core::pack_loader;
use crate::core::pack_model::VoicePack;
use crate::core::subtitle_extractor::{self, SubtitleMatchKind, SubtitleResolution};
use crate::core::voice_gate::{VoiceGate, VoiceGateAction};
use crate::platform::{self, CapturedImage, ShareableWindow};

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

struct SharedState {
    pack: Option<Arc<VoicePack>>,
    pack_path: String,
    package_status: String,
    is_loading_pack: bool,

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
    permission_needed: bool,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            pack: None,
            pack_path: String::new(),
            package_status: "尚未选择提取包".to_string(),
            is_loading_pack: false,

            windows: Vec::new(),
            show_window_picker: false,
            is_fetching_windows: false,
            selected_window: None,

            pending_preview: None,
            preview_size: None,
            has_preview: false,
            is_preview_loading: false,
            preset: SubtitlePreset::GenshinAuto,
            selection: None,

            is_running: false,
            status_text: "请选择提取包，再选择游戏或浏览器窗口。".to_string(),
            status_kind: StatusKind::Idle,
            last_ocr_text: String::new(),
            last_matched_file: String::new(),
            cursor_order: None,
            auto_advance_space: false,
            permission_needed: false,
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
    stop_flag: Arc<AtomicBool>,

    preview_texture: Option<TextureHandle>,
    drag_start: Option<Pos2>,
    drag_current: Option<Pos2>,
}

impl WorkshopApp {
    fn new(ctx: egui::Context) -> Self {
        Self {
            ctx,
            shared: Arc::new(Mutex::new(SharedState::default())),
            run_generation: Arc::new(AtomicU64::new(0)),
            preview_generation: Arc::new(AtomicU64::new(0)),
            pack_generation: Arc::new(AtomicU64::new(0)),
            cursor_reset_gen: Arc::new(AtomicU64::new(0)),
            preview_refresh_requested: Arc::new(AtomicBool::new(false)),
            auto_advance_enabled: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            preview_texture: None,
            drag_start: None,
            drag_current: None,
        }
    }

    fn choose_package(&mut self) {
        let Some(folder) = rfd::FileDialog::new()
            .set_title("选择已解压的配音包根目录（含 player-index.json）")
            .pick_folder()
        else {
            return;
        };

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
                    s.pack = Some(Arc::new(loaded));
                    s.package_status = format!("已加载 {count} 个条目 / {sigs} 个签名");
                    if s.selected_window.is_none() {
                        s.status_text = "提取包校验通过。请选择游戏或浏览器窗口。".to_string();
                    } else if !s.selection.map(|r| r.is_usable(0.01)).unwrap_or(false) {
                        s.status_text = "提取包校验通过。请在预览上框选字幕区域。".to_string();
                    } else {
                        s.status_text = "提取包校验通过。点击“开始播放”即可使用。".to_string();
                    }
                    s.status_kind = StatusKind::Idle;
                }
                Err(err) => {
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
        let (pack, window_id, selection) = {
            let mut s = self.shared.lock().unwrap();
            if s.is_running {
                return;
            }
            let (Some(pack), Some(win_id)) =
                (s.pack.clone(), s.selected_window.as_ref().map(|w| w.id))
            else {
                s.status_text = "请先选择提取包、游戏窗口和字幕区域。".to_string();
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
            s.is_running = true;
            s.permission_needed = false;
            s.last_matched_file.clear();
            s.last_ocr_text.clear();
            s.cursor_order = None;
            s.status_text =
                "正在运行：每 150 ms 识别字幕，精确命中秒播，局部进度优先容错。".to_string();
            s.status_kind = StatusKind::Working;
            (pack, win_id, sel)
        };

        self.stop_flag.store(false, Ordering::SeqCst);
        self.preview_refresh_requested.store(false, Ordering::SeqCst);
        let token = self.run_generation.fetch_add(1, Ordering::SeqCst) + 1;

        let shared = Arc::clone(&self.shared);
        let run_gen = Arc::clone(&self.run_generation);
        let cursor_reset = Arc::clone(&self.cursor_reset_gen);
        let preview_req = Arc::clone(&self.preview_refresh_requested);
        let auto_advance = Arc::clone(&self.auto_advance_enabled);
        let stop_flag = Arc::clone(&self.stop_flag);
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            run_capture_loop(
                token,
                pack,
                window_id,
                selection,
                shared,
                run_gen,
                cursor_reset,
                preview_req,
                auto_advance,
                stop_flag,
                ctx,
            );
        });
    }

    fn set_auto_advance(&mut self, enabled: bool) {
        self.auto_advance_enabled.store(enabled, Ordering::SeqCst);
        let mut s = self.shared.lock().unwrap();
        s.auto_advance_space = enabled;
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
        }
        s.last_matched_file.clear();
        s.cursor_order = None;
        if let Some(msg) = reason {
            s.status_text = msg.to_string();
            s.status_kind = kind;
        }
    }

    fn sync_pending_texture(&mut self, ctx: &egui::Context) {
        let pending = {
            let mut s = self.shared.lock().unwrap();
            if !s.has_preview {
                self.preview_texture = None;
            }
            s.pending_preview.take()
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
    }
}

impl Drop for WorkshopApp {
    fn drop(&mut self) {
        self.stop_with_reason(None, StatusKind::Idle);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_capture_loop(
    token: u64,
    pack: Arc<VoicePack>,
    window_id: u64,
    selection: NormalizedRect,
    shared: Arc<Mutex<SharedState>>,
    run_gen: Arc<AtomicU64>,
    cursor_reset: Arc<AtomicU64>,
    preview_refresh_requested: Arc<AtomicBool>,
    auto_advance_enabled: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let mut gate = VoiceGate::with_miss_limit(RUNTIME_MISS_LIMIT);
    let mut audio = VoiceAudioPlayer::new();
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
    let mut last_resolution: Option<(String, bool, SubtitleResolution)> = None;
    let mut preview_unchanged_retries: u8 = 0;

    while is_active() {
        let tick_start = Instant::now();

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
                    let recognized = recognize_with_white_enhancement(
                        &cropped.rgba,
                        cropped.width,
                        cropped.height,
                        is_bgra,
                        &pack,
                        cursor,
                    );
                    let (ocr_preview, has_text, resolution) = match recognized {
                        Ok(res) => res,
                        Err(err) => {
                            if !is_active() {
                                break;
                            }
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
                        let kind = match (matched.kind, matched.used_local_window) {
                            (SubtitleMatchKind::Exact, true) => "精确匹配（进度消歧）",
                            (SubtitleMatchKind::Exact, false) => "精确匹配",
                            (SubtitleMatchKind::Fuzzy, true) => "局部窗口容错匹配",
                            (SubtitleMatchKind::Fuzzy, false) => "全量容错匹配",
                        };
                        let msg = format!("{kind}，正在播放：{}", entry.file);
                        let mut s = shared.lock().unwrap();
                        let mut changed = update_ui(
                            &mut s,
                            Some(&ocr_preview),
                            &msg,
                            StatusKind::Playing,
                            Some(Some(&entry.file)),
                        );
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

/// Runs OCR first on the white-on-scene enhanced (black-on-white 2x padded)
/// bitmap for maximum accuracy on bright game backgrounds, and falls back to
/// the original cropped image when enhanced OCR does not yield a match.
fn recognize_with_white_enhancement(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
    pack: &VoicePack,
    cursor: Option<u32>,
) -> Result<(String, bool, SubtitleResolution), String> {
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

        // Snapshot UI state so we never hold the mutex during button callbacks.
        let snapshot = {
            let s = self.shared.lock().unwrap();
            UiSnapshot {
                has_pack: s.pack.is_some(),
                pack_path: s.pack_path.clone(),
                package_status: s.package_status.clone(),
                is_loading_pack: s.is_loading_pack,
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
                permission_needed: s.permission_needed,
            }
        };

        let mut want_choose_pack = false;
        let mut want_refresh_windows = false;
        let mut want_request_perm = false;
        let mut want_open_settings = false;
        let mut want_refresh_preview = false;
        let mut want_clear_selection = false;
        let mut want_preset: Option<SubtitlePreset> = None;
        let mut want_reset_cursor = false;
        let mut new_auto_advance: Option<bool> = None;
        let mut want_start = false;
        let mut want_stop = false;
        let mut picked_window: Option<ShareableWindow> = None;
        let mut close_picker = false;
        let mut new_selection: Option<NormalizedRect> = None;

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
                        ui.weak(platform::platform_label());
                    });
                });
                ui.weak("原神支线/世界任务本地配音播放器 · 纯原生跨平台（零 WebView）");

                // 1. Package card
                section_card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("1. 提取包");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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
                        });
                    });
                    ui.label(&snapshot.package_status);
                    if !snapshot.pack_path.is_empty() {
                        ui.small(
                            egui::RichText::new(&snapshot.pack_path)
                                .monospace()
                                .weak(),
                        );
                    }
                });

                // 2. Window card
                section_card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("2. 游戏 / 浏览器窗口");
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

                // 3. Preview & selection card
                section_card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("3. 字幕区域（已自动定位，可免框选）");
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
                    ui.separator();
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
                });
            });
        });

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

        // Dispatch UI actions
        if close_picker {
            self.shared.lock().unwrap().show_window_picker = false;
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
    has_pack: bool,
    pack_path: String,
    package_status: String,
    is_loading_pack: bool,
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
    permission_needed: bool,
}

impl UiSnapshot {
    fn can_start(&self) -> bool {
        !self.is_running
            && !self.is_loading_pack
            && self.has_pack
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
        } else if !self.has_pack {
            "先选择提取包"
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
