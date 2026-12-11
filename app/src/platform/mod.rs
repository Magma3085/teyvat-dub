use std::fmt;

#[cfg(not(target_os = "windows"))]
use crate::core::crop_geometry;
use crate::core::crop_geometry::{NormalizedRect, PixelRect};
use crate::core::ocr_grouping::OcrLine;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

#[derive(Debug, Clone)]
pub struct ShareableWindow {
    pub id: u64,
    pub app_name: String,
    pub title: String,
    pub width: u32,
    pub height: u32,
}

impl ShareableWindow {
    pub fn display_title(&self) -> &str {
        if self.title.is_empty() {
            "（无标题窗口）"
        } else {
            &self.title
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapturedImage {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl CapturedImage {
    pub fn crop(&self, rect: PixelRect) -> Option<CapturedImage> {
        if rect.width == 0
            || rect.height == 0
            || rect.x.checked_add(rect.width)? > self.width
            || rect.y.checked_add(rect.height)? > self.height
        {
            return None;
        }
        let src_stride = self.width as usize * 4;
        let dst_stride = rect.width as usize * 4;
        let mut out = vec![0u8; dst_stride * rect.height as usize];
        for row in 0..rect.height as usize {
            let src_start = (rect.y as usize + row) * src_stride + rect.x as usize * 4;
            let dst_start = row * dst_stride;
            out[dst_start..dst_start + dst_stride]
                .copy_from_slice(&self.rgba[src_start..src_start + dst_stride]);
        }
        Some(CapturedImage {
            rgba: out,
            width: rect.width,
            height: rect.height,
        })
    }
}

#[derive(Debug, Clone)]
pub enum CaptureError {
    PermissionDenied,
    NoWindows,
    WindowUnavailable,
    EmptyImage,
    Failed(String),
}

impl CaptureError {
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied)
    }
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PermissionDenied => write!(
                f,
                "未获得屏幕录制权限。请到“系统设置 > 隐私与安全性 > 屏幕与系统音频录制”中允许“提瓦特伴音”，授权后重新启动应用。"
            ),
            Self::NoWindows => write!(
                f,
                "未找到可共享的可见窗口。请确认游戏或浏览器窗口已打开且未最小化。"
            ),
            Self::WindowUnavailable => write!(
                f,
                "所选窗口已关闭、最小化或不在当前桌面。请确认窗口可见后刷新预览或重新选择窗口。"
            ),
            Self::EmptyImage => write!(f, "窗口截取没有返回图像，窗口可能已最小化或关闭。"),
            Self::Failed(detail) => {
                write!(f, "窗口截取失败：{detail}。请确认窗口仍然打开，然后刷新预览。")
            }
        }
    }
}

impl std::error::Error for CaptureError {}

#[derive(Debug, Clone)]
pub struct CaptureFrame {
    pub window: ShareableWindow,
    pub image: CapturedImage,
}

pub fn platform_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "macOS 原生 · ScreenCaptureKit + Vision"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows 原生 · WGC + Windows.Media.Ocr"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "跨平台核心"
    }
}

pub fn needs_screen_permission_flow() -> bool {
    cfg!(target_os = "macos")
}

pub fn preflight_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos::preflight_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn request_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos::request_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn open_screen_settings() {
    #[cfg(target_os = "macos")]
    {
        macos::open_screen_settings();
    }
}

pub fn list_windows() -> Result<Vec<ShareableWindow>, CaptureError> {
    #[cfg(target_os = "macos")]
    {
        macos::list_windows()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_windows()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Err(CaptureError::Failed("当前操作系统不支持窗口捕获".to_string()))
    }
}

pub fn capture_window(window_id: u64) -> Result<CaptureFrame, CaptureError> {
    #[cfg(target_os = "macos")]
    {
        macos::capture_window(window_id)
    }
    #[cfg(target_os = "windows")]
    {
        windows::capture_window(window_id)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = window_id;
        Err(CaptureError::Failed("当前操作系统不支持窗口捕获".to_string()))
    }
}

#[derive(Debug, Clone)]
pub enum CaptureTick {
    /// A new cropped subtitle frame ready for OCR, optionally bundled with a
    /// full-window RGBA preview snapshot requested by the user while running.
    Frame {
        window: ShareableWindow,
        cropped: CapturedImage,
        /// True when pixel bytes are already in BGRA8 order (avoids swap for Windows OCR).
        is_bgra: bool,
        full_preview: Option<CapturedImage>,
    },
    /// The window is still active and produced no new frame since the previous tick.
    #[allow(dead_code)]
    Unchanged { window: ShareableWindow },
}

/// Long-lived capture session used by the 350 ms playback loop.
/// On Windows this keeps a single GraphicsCaptureSession alive for the entire
/// run instead of starting/stopping WGC every tick (which causes DWM
/// DirectFlip/MPO transitions and overlay flickering), and copies only the
/// cropped subtitle sub-rectangle from GPU memory.
pub struct WindowCaptureSession {
    #[cfg(target_os = "windows")]
    inner: windows::PersistentCaptureSession,
    #[cfg(not(target_os = "windows"))]
    window_id: u64,
}

impl WindowCaptureSession {
    pub fn open(window_id: u64) -> Result<Self, CaptureError> {
        #[cfg(target_os = "windows")]
        {
            Ok(Self {
                inner: windows::PersistentCaptureSession::open(window_id)?,
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(Self { window_id })
        }
    }

    pub fn next_cropped_frame(
        &mut self,
        selection: NormalizedRect,
        include_preview: bool,
    ) -> Result<CaptureTick, CaptureError> {
        #[cfg(target_os = "windows")]
        {
            self.inner.next_cropped_frame(selection, include_preview)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let frame = capture_window(self.window_id)?;
            let rect =
                crop_geometry::pixel_crop_rect(selection, frame.image.width, frame.image.height)
                    .ok_or_else(|| {
                        CaptureError::Failed("字幕框选区域无效，请重新框选".to_string())
                    })?;
            let cropped = frame.image.crop(rect).ok_or_else(|| {
                CaptureError::Failed("字幕框选区域越界，请重新框选".to_string())
            })?;
            Ok(CaptureTick::Frame {
                window: frame.window,
                cropped,
                is_bgra: false,
                full_preview: if include_preview {
                    Some(frame.image)
                } else {
                    None
                },
            })
        }
    }
}

pub fn recognize_image(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
    orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    #[cfg(target_os = "windows")]
    {
        windows::recognize_pixels(pixels, width, height, is_bgra, orientation)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = is_bgra;
        recognize_rgba(pixels, width, height, orientation)
    }
}

pub struct SingleInstanceGuard {
    #[cfg(target_os = "macos")]
    _inner: macos::SingleInstanceLock,
    #[cfg(target_os = "windows")]
    _inner: windows::SingleInstanceLock,
}

/// Acquires a per-user single-instance lock for the GUI process.
/// Returns `None` when another instance is already running (after attempting
/// to focus the existing window or notify the user).
pub fn acquire_single_instance() -> Option<SingleInstanceGuard> {
    #[cfg(target_os = "macos")]
    {
        macos::SingleInstanceLock::acquire().map(|_inner| SingleInstanceGuard { _inner })
    }
    #[cfg(target_os = "windows")]
    {
        windows::SingleInstanceLock::acquire().map(|_inner| SingleInstanceGuard { _inner })
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Some(SingleInstanceGuard {})
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoAdvanceOutcome {
    Sent,
    NotForeground,
}

pub fn send_space_if_foreground(window_id: u64) -> Result<AutoAdvanceOutcome, String> {
    #[cfg(target_os = "macos")]
    {
        macos::send_space_if_foreground(window_id)
    }
    #[cfg(target_os = "windows")]
    {
        windows::send_space_if_foreground(window_id)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = window_id;
        Err("当前操作系统不支持模拟空格键".to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalHotkeyAction {
    ToggleStartStop,
    ReplayLast,
    BiliSeekBack,
    BiliSeekForward,
}

pub fn poll_hotkey_mask() -> u32 {
    #[cfg(target_os = "macos")]
    {
        macos::poll_hotkey_mask()
    }
    #[cfg(target_os = "windows")]
    {
        windows::poll_hotkey_mask()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        0
    }
}

pub fn decode_hotkey_edges(prev_mask: u32, cur_mask: u32) -> Vec<GlobalHotkeyAction> {
    let rising = cur_mask & !prev_mask;
    let mut actions = Vec::new();
    if (rising & 1) != 0 {
        actions.push(GlobalHotkeyAction::ToggleStartStop);
    }
    if (rising & 2) != 0 {
        actions.push(GlobalHotkeyAction::ReplayLast);
    }
    if (rising & 4) != 0 {
        actions.push(GlobalHotkeyAction::BiliSeekBack);
    }
    if (rising & 8) != 0 {
        actions.push(GlobalHotkeyAction::BiliSeekForward);
    }
    actions
}

pub fn recognize_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    #[cfg(target_os = "macos")]
    {
        macos::recognize_rgba(rgba, width, height, orientation)
    }
    #[cfg(target_os = "windows")]
    {
        windows::recognize_rgba(rgba, width, height, orientation)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (rgba, width, height, orientation);
        Err("当前操作系统不支持离线 OCR".to_string())
    }
}
