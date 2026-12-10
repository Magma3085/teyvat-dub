use std::ffi::c_void;
use std::path::Path;
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use windows::core::{factory, HSTRING, Interface, PWSTR};
use windows::Foundation::TypedEventHandler;
use windows::Globalization::Language;
use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem};
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::Foundation::{BOOL, CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDIBits, GetWindowDC,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
};
use windows::Win32::Storage::Xps::PrintWindow;
use windows::Win32::System::Threading::{
    GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RoInitialize, RO_INIT_MULTITHREADED};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetWindowLongW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, GWL_EXSTYLE, WS_EX_TOOLWINDOW,
};

use crate::core::ocr_grouping::{group_ocr_lines, OcrBox, OcrLine, OcrRawItem};
use crate::platform::{CaptureError, CaptureFrame, CapturedImage, ShareableWindow};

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
    let hwnd = hwnd_from_id(window_id);
    let own_pid = unsafe { GetCurrentProcessId() };
    let window = inspect_window(hwnd, own_pid, false).ok_or(CaptureError::WindowUnavailable)?;

    // Prefer Windows.Graphics.Capture (supports DirectX games & hardware-accelerated browsers).
    let image = match capture_window_wgc(hwnd) {
        Ok(img) => img,
        Err(_) => capture_window_print_window(hwnd, window.width, window.height)?,
    };

    Ok(CaptureFrame { window, image })
}

fn capture_window_wgc(hwnd: HWND) -> Result<CapturedImage, String> {
    ensure_winrt_initialized();

    let (d3d_device, d3d_context) = create_d3d11_device()?;
    let dxgi_device: IDXGIDevice = d3d_device.cast().map_err(|e| e.to_string())?;
    let inspectable =
        unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device) }.map_err(|e| e.to_string())?;
    let winrt_device: windows::Graphics::DirectX::Direct3D11::IDirect3DDevice =
        inspectable.cast().map_err(|e| e.to_string())?;

    let interop =
        factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>().map_err(|e| e.to_string())?;
    let item: GraphicsCaptureItem =
        unsafe { interop.CreateForWindow(hwnd) }.map_err(|e| e.to_string())?;
    let size = item.Size().map_err(|e| e.to_string())?;
    if size.Width <= 0 || size.Height <= 0 {
        return Err("WGC 窗口尺寸无效".to_string());
    }

    let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
        &winrt_device,
        DirectXPixelFormat::B8G8R8A8UIntNormalized,
        1,
        size,
    )
    .map_err(|e| e.to_string())?;
    let session = pool.CreateCaptureSession(&item).map_err(|e| e.to_string())?;
    let _ = session.SetIsCursorCaptureEnabled(false);
    let _ = session.SetIsBorderRequired(false);

    let (tx, rx) = mpsc::sync_channel::<Result<CapturedImage, String>>(1);
    let tx_guard = Mutex::new(Some(tx));
    let dev_clone = d3d_device.clone();
    let ctx_clone = d3d_context.clone();

    let token = pool
        .FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, _>::new(
            move |sender, _| {
                let mut slot = match tx_guard.lock() {
                    Ok(g) => g,
                    Err(_) => return Ok(()),
                };
                let Some(tx) = slot.take() else {
                    return Ok(());
                };
                let res = (|| -> Result<CapturedImage, String> {
                    let pool = sender
                        .as_ref()
                        .ok_or_else(|| "WGC FramePool 为空".to_string())?;
                    let frame = pool.TryGetNextFrame().map_err(|e| e.to_string())?;
                    let surface = frame.Surface().map_err(|e| e.to_string())?;
                    let access: IDirect3DDxgiInterfaceAccess =
                        surface.cast().map_err(|e| e.to_string())?;
                    let texture: ID3D11Texture2D =
                        unsafe { access.GetInterface() }.map_err(|e| e.to_string())?;
                    let img = read_texture_rgba(&dev_clone, &ctx_clone, &texture)?;
                    let _ = frame.Close();
                    Ok(img)
                })();
                let _ = tx.send(res);
                Ok(())
            },
        ))
        .map_err(|e| e.to_string())?;

    session.StartCapture().map_err(|e| e.to_string())?;
    let result = rx
        .recv_timeout(Duration::from_millis(1500))
        .map_err(|_| "WGC 捕获首帧超时".to_string())?;

    let _ = pool.RemoveFrameArrived(token);
    let _ = session.Close();
    let _ = pool.Close();

    result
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

fn read_texture_rgba(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    texture: &ID3D11Texture2D,
) -> Result<CapturedImage, String> {
    unsafe {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut desc);
        if desc.Width == 0 || desc.Height == 0 {
            return Err("纹理尺寸为空".to_string());
        }

        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: desc.Width,
            Height: desc.Height,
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

        context.CopyResource(&staging, texture);

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context
            .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .map_err(|e| e.to_string())?;

        let width = desc.Width;
        let height = desc.Height;
        let mut rgba = vec![0u8; width as usize * height as usize * 4];
        let src_base = mapped.pData as *const u8;
        let row_pitch = mapped.RowPitch as usize;

        for y in 0..height as usize {
            let src_row = std::slice::from_raw_parts(src_base.add(y * row_pitch), width as usize * 4);
            let dst_row = &mut rgba[y * width as usize * 4..(y + 1) * width as usize * 4];
            for x in 0..width as usize {
                let i = x * 4;
                dst_row[i] = src_row[i + 2]; // R
                dst_row[i + 1] = src_row[i + 1]; // G
                dst_row[i + 2] = src_row[i]; // B
                dst_row[i + 3] = 255; // A
            }
        }

        context.Unmap(&staging, 0);
        Ok(CapturedImage {
            rgba,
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

pub fn recognize_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    _orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    if width == 0 || height == 0 || rgba.len() < width as usize * height as usize * 4 {
        return Err("图像数据无效".to_string());
    }
    ensure_winrt_initialized();

    let engine = create_ocr_engine()?;

    let mut bgra = vec![0u8; width as usize * height as usize * 4];
    for (src, dst) in rgba.chunks_exact(4).zip(bgra.chunks_exact_mut(4)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }

    let writer = DataWriter::new().map_err(|e| format!("Windows OCR DataWriter 失败：{e}"))?;
    writer
        .WriteBytes(&bgra)
        .map_err(|e| format!("Windows OCR 写入像素失败：{e}"))?;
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
