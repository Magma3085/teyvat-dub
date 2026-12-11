use std::ffi::{c_char, CStr};
use std::ptr;

use crate::core::ocr_grouping::{group_ocr_lines, OcrBox, OcrLine, OcrRawItem};
use crate::platform::{
    AutoAdvanceOutcome, CaptureError, CaptureFrame, CapturedImage, ShareableWindow,
};

const GVW_OK: i32 = 0;
const GVW_ERR_PERMISSION_DENIED: i32 = 1;
const GVW_ERR_NO_WINDOWS: i32 = 2;
const GVW_ERR_WINDOW_UNAVAILABLE: i32 = 3;
const GVW_ERR_EMPTY_IMAGE: i32 = 4;
const GVW_NOT_FOREGROUND: i32 = 10;

#[repr(C)]
struct GvwWindowInfo {
    window_id: u32,
    app_name: *mut c_char,
    title: *mut c_char,
    width: u32,
    height: u32,
}

#[repr(C)]
struct GvwWindowList {
    items: *mut GvwWindowInfo,
    count: usize,
}

#[repr(C)]
struct GvwImageRGBA {
    rgba: *mut u8,
    width: u32,
    height: u32,
}

#[repr(C)]
struct GvwOcrItem {
    text: *mut c_char,
    confidence: f32,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

#[repr(C)]
struct GvwOcrList {
    items: *mut GvwOcrItem,
    count: usize,
}

extern "C" {
    fn gvw_macos_preflight_permission() -> bool;
    fn gvw_macos_request_permission() -> bool;
    fn gvw_macos_open_screen_settings();
    fn gvw_macos_free_string(s: *mut c_char);
    fn gvw_macos_free_window_info(info: *mut GvwWindowInfo);
    fn gvw_macos_free_window_list(list: *mut GvwWindowList);
    fn gvw_macos_free_image(img: *mut GvwImageRGBA);
    fn gvw_macos_free_ocr_list(list: *mut GvwOcrList);
    fn gvw_macos_list_windows(out_list: *mut GvwWindowList, out_err: *mut *mut c_char) -> i32;
    fn gvw_macos_capture_window(
        window_id: u32,
        out_info: *mut GvwWindowInfo,
        out_img: *mut GvwImageRGBA,
        out_err: *mut *mut c_char,
    ) -> i32;
    fn gvw_macos_ocr_rgba(
        rgba: *const u8,
        width: u32,
        height: u32,
        orientation: u32,
        out_list: *mut GvwOcrList,
        out_err: *mut *mut c_char,
    ) -> i32;
    fn gvw_macos_send_space_if_foreground(window_id: u32, out_err: *mut *mut c_char) -> i32;
    fn gvw_macos_acquire_single_instance_lock() -> i32;
    fn gvw_macos_release_single_instance_lock(fd: i32);
    fn gvw_macos_activate_existing_instance();
    fn gvw_macos_poll_hotkey_mask() -> u32;
}

unsafe fn take_c_string(ptr: *mut c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    gvw_macos_free_string(ptr);
    s
}

unsafe fn borrow_c_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

fn map_capture_error(code: i32, detail: String) -> CaptureError {
    match code {
        GVW_ERR_PERMISSION_DENIED => CaptureError::PermissionDenied,
        GVW_ERR_NO_WINDOWS => CaptureError::NoWindows,
        GVW_ERR_WINDOW_UNAVAILABLE => CaptureError::WindowUnavailable,
        GVW_ERR_EMPTY_IMAGE => CaptureError::EmptyImage,
        _ => CaptureError::Failed(if detail.is_empty() {
            "ScreenCaptureKit 调用失败".to_string()
        } else {
            detail
        }),
    }
}

pub fn preflight_permission() -> bool {
    unsafe { gvw_macos_preflight_permission() }
}

pub fn request_permission() -> bool {
    unsafe { gvw_macos_request_permission() }
}

pub fn open_screen_settings() {
    unsafe { gvw_macos_open_screen_settings() }
}

pub fn list_windows() -> Result<Vec<ShareableWindow>, CaptureError> {
    unsafe {
        let mut raw_list = GvwWindowList {
            items: ptr::null_mut(),
            count: 0,
        };
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let status = gvw_macos_list_windows(&mut raw_list, &mut err_ptr);
        let err_msg = take_c_string(err_ptr);

        if status != GVW_OK {
            gvw_macos_free_window_list(&mut raw_list);
            return Err(map_capture_error(status, err_msg));
        }

        let mut windows = Vec::with_capacity(raw_list.count);
        if !raw_list.items.is_null() {
            let slice = std::slice::from_raw_parts(raw_list.items, raw_list.count);
            for item in slice {
                windows.push(ShareableWindow {
                    id: item.window_id as u64,
                    app_name: borrow_c_string(item.app_name),
                    title: borrow_c_string(item.title),
                    width: item.width,
                    height: item.height,
                });
            }
        }
        gvw_macos_free_window_list(&mut raw_list);
        Ok(windows)
    }
}

pub fn capture_window(window_id: u64) -> Result<CaptureFrame, CaptureError> {
    let win_id = u32::try_from(window_id).map_err(|_| CaptureError::WindowUnavailable)?;
    unsafe {
        let mut info = GvwWindowInfo {
            window_id: 0,
            app_name: ptr::null_mut(),
            title: ptr::null_mut(),
            width: 0,
            height: 0,
        };
        let mut img = GvwImageRGBA {
            rgba: ptr::null_mut(),
            width: 0,
            height: 0,
        };
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let status = gvw_macos_capture_window(win_id, &mut info, &mut img, &mut err_ptr);
        let err_msg = take_c_string(err_ptr);

        if status != GVW_OK {
            gvw_macos_free_window_info(&mut info);
            gvw_macos_free_image(&mut img);
            return Err(map_capture_error(status, err_msg));
        }

        let window = ShareableWindow {
            id: info.window_id as u64,
            app_name: borrow_c_string(info.app_name),
            title: borrow_c_string(info.title),
            width: info.width,
            height: info.height,
        };
        let byte_len = img.width as usize * img.height as usize * 4;
        let rgba = if !img.rgba.is_null() && byte_len > 0 {
            std::slice::from_raw_parts(img.rgba, byte_len).to_vec()
        } else {
            Vec::new()
        };
        let width = img.width;
        let height = img.height;

        gvw_macos_free_window_info(&mut info);
        gvw_macos_free_image(&mut img);

        if rgba.is_empty() {
            return Err(CaptureError::EmptyImage);
        }

        Ok(CaptureFrame {
            window,
            image: CapturedImage {
                rgba,
                width,
                height,
            },
        })
    }
}

pub fn recognize_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    orientation: u32,
) -> Result<Vec<OcrLine>, String> {
    if rgba.len() < width as usize * height as usize * 4 || width == 0 || height == 0 {
        return Err("图像数据无效".to_string());
    }
    unsafe {
        let mut raw_list = GvwOcrList {
            items: ptr::null_mut(),
            count: 0,
        };
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let status = gvw_macos_ocr_rgba(
            rgba.as_ptr(),
            width,
            height,
            orientation,
            &mut raw_list,
            &mut err_ptr,
        );
        let err_msg = take_c_string(err_ptr);

        if status != GVW_OK {
            gvw_macos_free_ocr_list(&mut raw_list);
            return Err(format!(
                "Vision 文字识别失败：{}",
                if err_msg.is_empty() {
                    "未知错误"
                } else {
                    &err_msg
                }
            ));
        }

        let mut raw_items = Vec::with_capacity(raw_list.count);
        if !raw_list.items.is_null() {
            let slice = std::slice::from_raw_parts(raw_list.items, raw_list.count);
            for item in slice {
                raw_items.push(OcrRawItem {
                    text: borrow_c_string(item.text),
                    confidence: item.confidence,
                    bbox: OcrBox {
                        x: item.x,
                        y: item.y,
                        width: item.width,
                        height: item.height,
                    },
                });
            }
        }
        gvw_macos_free_ocr_list(&mut raw_list);
        Ok(group_ocr_lines(raw_items))
    }
}

pub fn send_space_if_foreground(window_id: u64) -> Result<AutoAdvanceOutcome, String> {
    let Ok(win_id) = u32::try_from(window_id) else {
        return Ok(AutoAdvanceOutcome::NotForeground);
    };
    unsafe {
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let status = gvw_macos_send_space_if_foreground(win_id, &mut err_ptr);
        let err_msg = take_c_string(err_ptr);
        match status {
            GVW_OK => Ok(AutoAdvanceOutcome::Sent),
            GVW_NOT_FOREGROUND => Ok(AutoAdvanceOutcome::NotForeground),
            _ => Err(if err_msg.is_empty() {
                "发送空格键事件失败".to_string()
            } else {
                err_msg
            }),
        }
    }
}

pub struct SingleInstanceLock {
    fd: i32,
}

impl SingleInstanceLock {
    pub fn acquire() -> Option<Self> {
        let fd = unsafe { gvw_macos_acquire_single_instance_lock() };
        if fd >= 0 {
            Some(Self { fd })
        } else {
            unsafe { gvw_macos_activate_existing_instance() };
            None
        }
    }
}

impl Drop for SingleInstanceLock {
    fn drop(&mut self) {
        unsafe { gvw_macos_release_single_instance_lock(self.fd) };
    }
}

pub fn poll_hotkey_mask() -> u32 {
    unsafe { gvw_macos_poll_hotkey_mask() }
}
