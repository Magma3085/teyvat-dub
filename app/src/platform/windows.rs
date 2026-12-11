use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows::core::{factory, HSTRING, Interface, PWSTR};
use windows::Foundation::{EventRegistrationToken, TypedEventHandler};
use windows::Globalization::Language;
use windows::Graphics::Capture::{
    Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem,
    GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap};
use windows::Graphics::SizeInt32;
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::Foundation::{
    BOOL, CloseHandle, GetLastError, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, HANDLE, HWND,
    LPARAM, RECT,
};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D, D3D11_BOX,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDIBits, GetWindowDC,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
};
use windows::Win32::Storage::Xps::PrintWindow;
use windows::Win32::System::Threading::{
    CreateMutexW, GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RoInitialize, RO_INIT_MULTITHREADED};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT,
    KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, VK_CONTROL, VK_LEFT, VK_MENU, VK_RIGHT,
    VK_SPACE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, FindWindowW, GetAncestor, GetForegroundWindow, GetWindowLongW, GetWindowRect,
    GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow,
    IsWindowVisible, MessageBoxW, SetForegroundWindow, ShowWindow, GA_ROOT, GWL_EXSTYLE,
    MB_ICONINFORMATION, MB_OK, SW_RESTORE, WS_EX_TOOLWINDOW,
};

use crate::core::crop_geometry::{self, NormalizedRect, PixelRect};
use crate::core::ocr_grouping::{group_ocr_lines, OcrBox, OcrLine, OcrRawItem};
use crate::platform::{
    AutoAdvanceOutcome, CaptureError, CaptureFrame, CaptureTick, CapturedImage, ShareableWindow,
};

const PW_RENDERFULLCONTENT: u32 = 0x0000_0002;

fn ensure_winrt_initialized() {
    let _ = unsafe { RoInitialize(RO_INIT_MULTITHREADED) };
}

fn hwnd_from_id(id: u64) -> HWND {
    HWND(id as usize as *mut c_void)
}

fn id_from_hwnd(hwnd: HWND) -> u64 {
    hwnd.0 as usize as u64
}

fn window_title(hwnd: HWND) -> String {
    unsafe {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let written = GetWindowTextW(hwnd, &mut buf);
        if written <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..written as usize])
    }
}

fn process_name_for_pid(pid: u32) -> String {
    unsafe {
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return String::new();
        };
        let mut buf = vec![0u16; 512];
        let mut size = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut size,
        )
        .is_ok();
        let _ = CloseHandle(handle);
        if !ok || size == 0 {
            return String::new();
        }
        let full = String::from_utf16_lossy(&buf[..size as usize]);
        Path::new(&full)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&full)
            .to_string()
    }
}

fn is_cloaked(hwnd: HWND) -> bool {
    unsafe {
        let mut cloaked: u32 = 0;
        let res = DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&mut cloaked as *mut u32).cast::<c_void>(),
            std::mem::size_of::<u32>() as u32,
        );
        res.is_ok() && cloaked != 0
    }
}

fn inspect_window(hwnd: HWND, own_pid: u32, filter_small: bool) -> Option<ShareableWindow> {
    unsafe {
        if !IsWindow(hwnd).as_bool() || !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool()
        {
            return None;
        }
        if is_cloaked(hwnd) {
            return None;
        }
        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if filter_small && (ex_style & WS_EX_TOOLWINDOW.0) != 0 {
            return None;
        }
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 || pid == own_pid {
            return None;
        }

        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return None;
        }
        let width = rect.right.saturating_sub(rect.left);
        let height = rect.bottom.saturating_sub(rect.top);
        if filter_small && (width < 80 || height < 60) {
            return None;
        }
        if width <= 0 || height <= 0 {
            return None;
        }

        let title = window_title(hwnd);
        if filter_small && title.is_empty() {
            return None;
        }
        let app_name = process_name_for_pid(pid);
        Some(ShareableWindow {
            id: id_from_hwnd(hwnd),
            app_name: if app_name.is_empty() {
                format!("PID {pid}")
            } else {
                app_name
            },
            title,
            width: width as u32,
            height: height as u32,
        })
    }
}

struct EnumState {
    own_pid: u32,
    windows: Vec<ShareableWindow>,
}

unsafe extern "system" fn enum_window_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let state = &mut *(lparam.0 as *mut EnumState);
    if let Some(info) = inspect_window(hwnd, state.own_pid, true) {
        state.windows.push(info);
    }
    BOOL(1)
}

pub fn list_windows() -> Result<Vec<ShareableWindow>, CaptureError> {
    let mut state = EnumState {
        own_pid: unsafe { GetCurrentProcessId() },
        windows: Vec::new(),
    };
    unsafe {
        let _ = EnumWindows(
            Some(enum_window_proc),
            LPARAM((&mut state as *mut EnumState) as isize),
        );
    }
    state.windows.sort_by(|a, b| {
        a.app_name
            .to_lowercase()
            .cmp(&b.app_name.to_lowercase())
            .then_with(|| {
                a.display_title()
                    .to_lowercase()
                    .cmp(&b.display_title().to_lowercase())
            })
    });
    if state.windows.is_empty() {
        return Err(CaptureError::NoWindows);
    }
    Ok(state.windows)
}

pub fn capture_window(window_id: u64) -> Result<CaptureFrame, CaptureError> {
    let mut session = PersistentCaptureSession::open(window_id)?;
    session.next_frame()
}

struct FrameSlot {
    latest: Mutex<Option<Direct3D11CaptureFrame>>,
    ready: Condvar,
}

struct StagingCache {
    texture: ID3D11Texture2D,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
}

struct WgcState {
    d3d_device: ID3D11Device,
    d3d_context: ID3D11DeviceContext,
    winrt_device: IDirect3DDevice,
    _item: GraphicsCaptureItem,
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    token: EventRegistrationToken,
    pool_size: SizeInt32,
    slot: Arc<FrameSlot>,
    staging: Option<StagingCache>,
    has_received_frame: bool,
}

enum WgcRead {
    Image {
        image: CapturedImage,
        full_preview: Option<CapturedImage>,
    },
    Unchanged,
}

impl WgcState {
    fn open(hwnd: HWND) -> Result<Self, String> {
        ensure_winrt_initialized();

        let (d3d_device, d3d_context) = create_d3d11_device()?;
        let dxgi_device: IDXGIDevice = d3d_device.cast().map_err(|e| e.to_string())?;
        let inspectable = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device) }
            .map_err(|e| e.to_string())?;
        let winrt_device: IDirect3DDevice = inspectable.cast().map_err(|e| e.to_string())?;

        let interop = factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .map_err(|e| e.to_string())?;
        let item: GraphicsCaptureItem =
            unsafe { interop.CreateForWindow(hwnd) }.map_err(|e| e.to_string())?;
        let pool_size = item.Size().map_err(|e| e.to_string())?;
        if pool_size.Width <= 0 || pool_size.Height <= 0 {
            return Err("WGC 窗口尺寸无效".to_string());
        }

        // Keep 2 buffers in the frame pool and always replace the slot with
        // the freshest frame without stalling DWM or reading back every frame.
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            pool_size,
        )
        .map_err(|e| e.to_string())?;
        let session = pool.CreateCaptureSession(&item).map_err(|e| e.to_string())?;
        let _ = session.SetIsCursorCaptureEnabled(false);
        let _ = session.SetIsBorderRequired(false);

        let slot = Arc::new(FrameSlot {
            latest: Mutex::new(None),
            ready: Condvar::new(),
        });
        let slot_cb = Arc::clone(&slot);

        let token = pool
            .FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, _>::new(
                move |sender, _| {
                    let Some(pool) = sender.as_ref() else {
                        return Ok(());
                    };
                    if let Ok(frame) = pool.TryGetNextFrame() {
                        if let Ok(mut guard) = slot_cb.latest.lock() {
                            if let Some(old) = guard.replace(frame) {
                                let _ = old.Close();
                            }
                            slot_cb.ready.notify_one();
                        } else {
                            let _ = frame.Close();
                        }
                    }
                    Ok(())
                },
            ))
            .map_err(|e| e.to_string())?;

        session.StartCapture().map_err(|e| e.to_string())?;

        Ok(Self {
            d3d_device,
            d3d_context,
            winrt_device,
            _item: item,
            pool,
            session,
            token,
            pool_size,
            slot,
            staging: None,
            has_received_frame: false,
        })
    }

    fn take_latest_image(
        &mut self,
        crop: Option<NormalizedRect>,
        keep_bgra: bool,
        include_full_preview: bool,
    ) -> Result<WgcRead, String> {
        // First tick waits up to 1.5s for the initial frame; if the user explicitly
        // asked for a live preview snapshot, wait briefly (up to 120ms) for a fresh
        // frame; otherwise grab whatever new frame arrived or signal Unchanged.
        let wait_ms = if !self.has_received_frame {
            Some(1500)
        } else if include_full_preview {
            Some(120)
        } else {
            None
        };

        let frame_opt = if let Some(timeout_ms) = wait_ms {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            let mut guard = self
                .slot
                .latest
                .lock()
                .map_err(|_| "WGC 帧锁异常".to_string())?;
            while guard.is_none() {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (g, _) = self
                    .slot
                    .ready
                    .wait_timeout(guard, deadline - now)
                    .map_err(|_| "WGC 等待帧失败".to_string())?;
                guard = g;
            }
            guard.take()
        } else {
            self.slot
                .latest
                .lock()
                .map_err(|_| "WGC 帧锁异常".to_string())?
                .take()
        };

        let Some(frame) = frame_opt else {
            if self.has_received_frame {
                return Ok(WgcRead::Unchanged);
            }
            return Err("WGC 捕获首帧超时".to_string());
        };

        let content_size = frame.ContentSize().map_err(|e| e.to_string())?;
        let resized = content_size.Width > 0
            && content_size.Height > 0
            && (content_size.Width != self.pool_size.Width
                || content_size.Height != self.pool_size.Height);

        let image_result = (|| -> Result<(CapturedImage, Option<CapturedImage>), String> {
            let surface = frame.Surface().map_err(|e| e.to_string())?;
            let access: IDirect3DDxgiInterfaceAccess =
                surface.cast().map_err(|e| e.to_string())?;
            let texture: ID3D11Texture2D =
                unsafe { access.GetInterface() }.map_err(|e| e.to_string())?;
            let primary = read_texture_region(
                &self.d3d_device,
                &self.d3d_context,
                &texture,
                &mut self.staging,
                crop,
                keep_bgra,
            )?;
            let full_preview = if include_full_preview && crop.is_some() {
                let mut preview_staging = None;
                read_texture_region(
                    &self.d3d_device,
                    &self.d3d_context,
                    &texture,
                    &mut preview_staging,
                    None,
                    false,
                )
                .ok()
            } else {
                None
            };
            Ok((primary, full_preview))
        })();
        let _ = frame.Close();

        if resized {
            self.pool_size = content_size;
            let _ = self.pool.Recreate(
                &self.winrt_device,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                content_size,
            );
        }

        let (image, full_preview) = image_result?;
        self.has_received_frame = true;
        Ok(WgcRead::Image {
            image,
            full_preview,
        })
    }
}

impl Drop for WgcState {
    fn drop(&mut self) {
        let _ = self.pool.RemoveFrameArrived(self.token);
        if let Ok(mut guard) = self.slot.latest.lock() {
            if let Some(frame) = guard.take() {
                let _ = frame.Close();
            }
        }
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

pub struct PersistentCaptureSession {
    hwnd: HWND,
    own_pid: u32,
    wgc: Option<WgcState>,
}

impl PersistentCaptureSession {
    pub fn open(window_id: u64) -> Result<Self, CaptureError> {
        let hwnd = hwnd_from_id(window_id);
        let own_pid = unsafe { GetCurrentProcessId() };
        let _ = inspect_window(hwnd, own_pid, false).ok_or(CaptureError::WindowUnavailable)?;
        let wgc = WgcState::open(hwnd).ok();
        Ok(Self { hwnd, own_pid, wgc })
    }

    pub fn next_frame(&mut self) -> Result<CaptureFrame, CaptureError> {
        let window =
            inspect_window(self.hwnd, self.own_pid, false).ok_or(CaptureError::WindowUnavailable)?;

        if let Some(wgc) = self.wgc.as_mut() {
            match wgc.take_latest_image(None, false, false) {
                Ok(WgcRead::Image { image, .. }) => return Ok(CaptureFrame { window, image }),
                Ok(WgcRead::Unchanged) => {}
                Err(_) => {
                    self.wgc = None;
                }
            }
        }

        let image = capture_window_print_window(self.hwnd, window.width, window.height)?;
        Ok(CaptureFrame { window, image })
    }

    pub fn next_cropped_frame(
        &mut self,
        selection: NormalizedRect,
        include_preview: bool,
    ) -> Result<CaptureTick, CaptureError> {
        let window =
            inspect_window(self.hwnd, self.own_pid, false).ok_or(CaptureError::WindowUnavailable)?;

        if let Some(wgc) = self.wgc.as_mut() {
            match wgc.take_latest_image(Some(selection), true, include_preview) {
                Ok(WgcRead::Image {
                    image: cropped,
                    full_preview,
                }) => {
                    return Ok(CaptureTick::Frame {
                        window,
                        cropped,
                        is_bgra: true,
                        full_preview,
                    });
                }
                Ok(WgcRead::Unchanged) => {
                    if include_preview {
                        if let Ok(full) =
                            capture_window_print_window(self.hwnd, window.width, window.height)
                        {
                            if let Some(rect) =
                                crop_geometry::pixel_crop_rect(selection, full.width, full.height)
                            {
                                if let Some(cropped) = full.crop(rect) {
                                    return Ok(CaptureTick::Frame {
                                        window,
                                        cropped,
                                        is_bgra: false,
                                        full_preview: Some(full),
                                    });
                                }
                            }
                        }
                    }
                    return Ok(CaptureTick::Unchanged { window });
                }
                Err(_) => {
                    self.wgc = None;
                }
            }
        }

        let full = capture_window_print_window(self.hwnd, window.width, window.height)?;
        let rect = crop_geometry::pixel_crop_rect(selection, full.width, full.height)
            .ok_or_else(|| CaptureError::Failed("字幕框选区域无效，请重新框选".to_string()))?;
        let cropped = full
            .crop(rect)
            .ok_or_else(|| CaptureError::Failed("字幕框选区域越界，请重新框选".to_string()))?;
        Ok(CaptureTick::Frame {
            window,
            cropped,
            is_bgra: false,
            full_preview: if include_preview { Some(full) } else { None },
        })
    }
}

fn create_d3d11_device() -> Result<(ID3D11Device, ID3D11DeviceContext), String> {
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;
    let levels = [D3D_FEATURE_LEVEL_11_0];
    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            None,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((
        device.ok_or_else(|| "D3D11Device 创建失败".to_string())?,
        context.ok_or_else(|| "D3D11DeviceContext 创建失败".to_string())?,
    ))
}

fn read_texture_region(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    texture: &ID3D11Texture2D,
    staging_cache: &mut Option<StagingCache>,
    crop: Option<NormalizedRect>,
    keep_bgra: bool,
) -> Result<CapturedImage, String> {
    unsafe {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut desc);
        if desc.Width == 0 || desc.Height == 0 {
            return Err("纹理尺寸为空".to_string());
        }

        let region: PixelRect = match crop {
            Some(norm) => crop_geometry::pixel_crop_rect(norm, desc.Width, desc.Height)
                .ok_or_else(|| "字幕框选区域无效".to_string())?,
            None => PixelRect {
                x: 0,
                y: 0,
                width: desc.Width,
                height: desc.Height,
            },
        };

        let need_new_staging = match staging_cache {
            Some(c) => {
                c.width != region.width || c.height != region.height || c.format != desc.Format
            }
            None => true,
        };
        if need_new_staging {
            let staging_desc = D3D11_TEXTURE2D_DESC {
                Width: region.width,
                Height: region.height,
                MipLevels: 1,
                ArraySize: 1,
                Format: desc.Format,
                SampleDesc: desc.SampleDesc,
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging: Option<ID3D11Texture2D> = None;
            device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging))
                .map_err(|e| e.to_string())?;
            let staging = staging.ok_or_else(|| "创建 staging texture 失败".to_string())?;
            *staging_cache = Some(StagingCache {
                texture: staging,
                width: region.width,
                height: region.height,
                format: desc.Format,
            });
        }

        let staging = &staging_cache.as_ref().unwrap().texture;
        if region.x == 0
            && region.y == 0
            && region.width == desc.Width
            && region.height == desc.Height
        {
            context.CopyResource(staging, texture);
        } else {
            let src_box = D3D11_BOX {
                left: region.x,
                top: region.y,
                front: 0,
                right: region.x + region.width,
                bottom: region.y + region.height,
                back: 1,
            };
            context.CopySubresourceRegion(staging, 0, 0, 0, 0, texture, 0, Some(&src_box));
        }

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context
            .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .map_err(|e| e.to_string())?;

        let width = region.width;
        let height = region.height;
        let row_bytes = width as usize * 4;
        let mut out = vec![0u8; row_bytes * height as usize];
        let src_base = mapped.pData as *const u8;
        let row_pitch = mapped.RowPitch as usize;

        if keep_bgra {
            for y in 0..height as usize {
                let src_row = std::slice::from_raw_parts(src_base.add(y * row_pitch), row_bytes);
                let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
                dst_row.copy_from_slice(src_row);
                for px in dst_row.chunks_exact_mut(4) {
                    px[3] = 255;
                }
            }
        } else {
            for y in 0..height as usize {
                let src_row = std::slice::from_raw_parts(src_base.add(y * row_pitch), row_bytes);
                let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..width as usize {
                    let i = x * 4;
                    dst_row[i] = src_row[i + 2]; // R
                    dst_row[i + 1] = src_row[i + 1]; // G
                    dst_row[i + 2] = src_row[i]; // B
                    dst_row[i + 3] = 255; // A
                }
            }
        }

        context.Unmap(staging, 0);
        Ok(CapturedImage {
            rgba: out,
            width,
            height,
        })
    }
}

fn capture_window_print_window(
    hwnd: HWND,
    width: u32,
    height: u32,
) -> Result<CapturedImage, CaptureError> {
    if width == 0 || height == 0 {
        return Err(CaptureError::EmptyImage);
    }
    unsafe {
        let hdc_window = GetWindowDC(hwnd);
        if hdc_window.is_invalid() {
            return Err(CaptureError::Failed("GetWindowDC 失败".to_string()));
        }
        let hdc_mem = CreateCompatibleDC(hdc_window);
        if hdc_mem.is_invalid() {
            ReleaseDC(hwnd, hdc_window);
            return Err(CaptureError::Failed("CreateCompatibleDC 失败".to_string()));
        }
        let hbm = CreateCompatibleBitmap(hdc_window, width as i32, height as i32);
        if hbm.is_invalid() {
            let _ = DeleteDC(hdc_mem);
            ReleaseDC(hwnd, hdc_window);
            return Err(CaptureError::Failed("CreateCompatibleBitmap 失败".to_string()));
        }
        let old = SelectObject(hdc_mem, hbm);
        let ok = PrintWindow(hwnd, hdc_mem, windows::Win32::Storage::Xps::PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT)).as_bool();

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width as i32,
                biHeight: -(height as i32), // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bgra = vec![0u8; width as usize * height as usize * 4];
        let lines = if ok {
            GetDIBits(
                hdc_mem,
                hbm,
                0,
                height,
                Some(bgra.as_mut_ptr().cast::<c_void>()),
                &mut bmi,
                DIB_RGB_COLORS,
            )
        } else {
            0
        };

        SelectObject(hdc_mem, old);
        let _ = DeleteObject(hbm);
        let _ = DeleteDC(hdc_mem);
        ReleaseDC(hwnd, hdc_window);

        if !ok || lines == 0 {
            return Err(CaptureError::EmptyImage);
        }

        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2);
            px[3] = 255;
        }
        Ok(CapturedImage {
            rgba: bgra,
            width,
            height,
        })
    }
}

thread_local! {
    static CACHED_OCR_ENGINE: RefCell<Option<OcrEngine>> = const { RefCell::new(None) };
}

pub fn recognize_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    recognize_pixels(rgba, width, height, false, orientation)
}

pub fn recognize_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
    _orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || pixels.len() < expected {
        return Err("图像数据无效".to_string());
    }
    ensure_winrt_initialized();

    let engine = get_or_create_ocr_engine()?;

    let writer = DataWriter::new().map_err(|e| format!("Windows OCR DataWriter 失败：{e}"))?;
    if is_bgra {
        writer
            .WriteBytes(&pixels[..expected])
            .map_err(|e| format!("Windows OCR 写入像素失败：{e}"))?;
    } else {
        let mut bgra = vec![0u8; expected];
        for (src, dst) in pixels[..expected]
            .chunks_exact(4)
            .zip(bgra.chunks_exact_mut(4))
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
        }
        writer
            .WriteBytes(&bgra)
            .map_err(|e| format!("Windows OCR 写入像素失败：{e}"))?;
    }
    let buffer = writer
        .DetachBuffer()
        .map_err(|e| format!("Windows OCR 构造缓冲失败：{e}"))?;

    let bitmap = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
        &buffer,
        BitmapPixelFormat::Bgra8,
        width as i32,
        height as i32,
        BitmapAlphaMode::Premultiplied,
    )
    .map_err(|e| format!("Windows OCR 构造 SoftwareBitmap 失败：{e}"))?;

    let ocr_result = engine
        .RecognizeAsync(&bitmap)
        .map_err(|e| format!("Windows OCR 启动失败：{e}"))?
        .get()
        .map_err(|e| format!("Windows OCR 执行失败：{e}"))?;

    let lines = ocr_result
        .Lines()
        .map_err(|e| format!("读取 OCR 结果失败：{e}"))?;

    let w_f = width as f32;
    let h_f = height as f32;
    let mut raw_items = Vec::new();

    for line in lines {
        let text = line.Text().map_err(|e| e.to_string())?.to_string();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut bbox: Option<OcrBox> = None;
        if let Ok(words) = line.Words() {
            for word in words {
                if let Ok(r) = word.BoundingRect() {
                    let b = OcrBox {
                        x: (r.X / w_f).clamp(0.0, 1.0),
                        y: (r.Y / h_f).clamp(0.0, 1.0),
                        width: (r.Width / w_f).clamp(0.0, 1.0),
                        height: (r.Height / h_f).clamp(0.0, 1.0),
                    };
                    bbox = Some(match bbox {
                        Some(prev) => prev.union(b),
                        None => b,
                    });
                }
            }
        }
        raw_items.push(OcrRawItem {
            text: trimmed.to_string(),
            confidence: 1.0,
            bbox: bbox.unwrap_or(OcrBox {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 0.05,
            }),
        });
    }

    Ok(group_ocr_lines(raw_items))
}

fn get_or_create_ocr_engine() -> Result<OcrEngine, String> {
    CACHED_OCR_ENGINE.with(|cell| {
        if let Some(engine) = cell.borrow().as_ref() {
            return Ok(engine.clone());
        }
        let created = create_ocr_engine()?;
        *cell.borrow_mut() = Some(created.clone());
        Ok(created)
    })
}

fn create_ocr_engine() -> Result<OcrEngine, String> {
    if let Ok(lang) = Language::CreateLanguage(&HSTRING::from("zh-Hans")) {
        if let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang) {
            return Ok(engine);
        }
    }
    if let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() {
        return Ok(engine);
    }
    Err("无法初始化 Windows 简体中文 OCR 引擎。请在“Windows 设置 > 时间和语言 > 语言”中添加“中文（简体）”语言包后重试。".to_string())
}

pub fn send_space_if_foreground(window_id: u64) -> Result<AutoAdvanceOutcome, String> {
    let target = hwnd_from_id(window_id);
    if target.0.is_null() {
        return Ok(AutoAdvanceOutcome::NotForeground);
    }
    let fg = unsafe { GetForegroundWindow() };
    if fg.0.is_null() {
        return Ok(AutoAdvanceOutcome::NotForeground);
    }
    let fg_root = unsafe { GetAncestor(fg, GA_ROOT) };
    if fg != target && fg_root != target {
        return Ok(AutoAdvanceOutcome::NotForeground);
    }

    let raw_scan = unsafe { MapVirtualKeyW(VK_SPACE.0 as u32, MAPVK_VK_TO_VSC) } as u16;
    let scan = if raw_scan == 0 { 0x39 } else { raw_scan };

    let make_key = |flags: KEYBD_EVENT_FLAGS| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VK_SPACE,
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };

    let down = [make_key(KEYBD_EVENT_FLAGS(0))];
    let up = [make_key(KEYEVENTF_KEYUP)];
    let input_size = std::mem::size_of::<INPUT>() as i32;

    let sent_down = unsafe { SendInput(&down, input_size) };
    if sent_down == 0 {
        return Err("系统拦截了模拟空格（本地原神请右键以管理员身份运行本工具）".to_string());
    }
    std::thread::sleep(Duration::from_millis(50));
    let sent_up = unsafe { SendInput(&up, input_size) };
    if sent_up == 0 {
        return Err("释放空格键被系统拦截".to_string());
    }
    Ok(AutoAdvanceOutcome::Sent)
}

pub struct SingleInstanceLock {
    handle: HANDLE,
}

impl SingleInstanceLock {
    pub fn acquire() -> Option<Self> {
        let mutex_name = HSTRING::from(r"Local\TeyvatDubSingleInstanceMutex_v1");
        match unsafe { CreateMutexW(None, false, &mutex_name) } {
            Ok(handle) => {
                if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
                    unsafe {
                        let _ = CloseHandle(handle);
                    }
                    focus_existing_window_or_notify();
                    None
                } else {
                    Some(Self { handle })
                }
            }
            Err(err) if err.code() == ERROR_ACCESS_DENIED.to_hresult() => {
                // Another instance (likely running as Administrator) already owns the mutex.
                focus_existing_window_or_notify();
                None
            }
            Err(_) => {
                // Unexpected OS error creating mutex; do not block launching.
                Some(Self {
                    handle: HANDLE(std::ptr::null_mut()),
                })
            }
        }
    }
}

impl Drop for SingleInstanceLock {
    fn drop(&mut self) {
        if !self.handle.0.is_null() {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

fn focus_existing_window_or_notify() {
    let title = HSTRING::from("提瓦特伴音 · teyvat-dub");
    let focused = if let Ok(hwnd) = unsafe { FindWindowW(None, &title) } {
        if !hwnd.0.is_null() {
            unsafe {
                if IsIconic(hwnd).as_bool() {
                    let _ = ShowWindow(hwnd, SW_RESTORE);
                }
                SetForegroundWindow(hwnd).as_bool()
            }
        } else {
            false
        }
    } else {
        false
    };

    if !focused {
        let msg = HSTRING::from("「提瓦特伴音」已经在运行中，同一时间仅允许打开一个窗口。");
        let caption = HSTRING::from("提瓦特伴音");
        unsafe {
            let _ = MessageBoxW(None, &msg, &caption, MB_OK | MB_ICONINFORMATION);
        }
    }
}

pub fn poll_hotkey_mask() -> u32 {
    unsafe {
        let down = |vk: i32| (GetAsyncKeyState(vk) as u16 & 0x8000) != 0;
        if !down(VK_CONTROL.0 as i32) || !down(VK_MENU.0 as i32) {
            return 0;
        }
        let mut mask = 0u32;
        if down(0x50) {
            mask |= 1; // P
        }
        if down(0x52) {
            mask |= 2; // R
        }
        if down(VK_LEFT.0 as i32) {
            mask |= 4;
        }
        if down(VK_RIGHT.0 as i32) {
            mask |= 8;
        }
        mask
    }
}
