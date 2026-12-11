#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <Vision/Vision.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

enum {
    GVW_OK = 0,
    GVW_ERR_PERMISSION_DENIED = 1,
    GVW_ERR_NO_WINDOWS = 2,
    GVW_ERR_WINDOW_UNAVAILABLE = 3,
    GVW_ERR_EMPTY_IMAGE = 4,
    GVW_ERR_FAILED = 5,
    GVW_NOT_FOREGROUND = 10
};

typedef struct {
    uint32_t window_id;
    char *app_name;
    char *title;
    uint32_t width;
    uint32_t height;
} GvwWindowInfo;

typedef struct {
    GvwWindowInfo *items;
    size_t count;
} GvwWindowList;

typedef struct {
    uint8_t *rgba;
    uint32_t width;
    uint32_t height;
} GvwImageRGBA;

typedef struct {
    char *text;
    float confidence;
    float x;
    float y;
    float width;
    float height;
} GvwOcrItem;

typedef struct {
    GvwOcrItem *items;
    size_t count;
} GvwOcrList;

static char *gvw_strdup_ns(NSString *str) {
    const char *utf8 = str ? [str UTF8String] : "";
    if (!utf8) utf8 = "";
    return strdup(utf8);
}

static void gvw_set_err(char **out_err, NSString *msg) {
    if (out_err) {
        *out_err = gvw_strdup_ns(msg ?: @"未知错误");
    }
}

static bool gvw_is_permission_error(NSError *error) {
    if (!error) return false;
    return [error.domain isEqualToString:SCStreamErrorDomain]
        && error.code == SCStreamErrorUserDeclined;
}

static double gvw_display_scale_thread_safe(void) {
    CGDirectDisplayID displayID = CGMainDisplayID();
    CGDisplayModeRef mode = CGDisplayCopyDisplayMode(displayID);
    double scale = 2.0;
    if (mode) {
        size_t pixelW = CGDisplayModeGetPixelWidth(mode);
        size_t pointW = CGDisplayModeGetWidth(mode);
        if (pointW > 0 && pixelW > 0) {
            scale = (double)pixelW / (double)pointW;
        }
        CGDisplayModeRelease(mode);
    }
    if (scale < 1.0) scale = 1.0;
    if (scale > 2.0) scale = 2.0;
    return scale;
}

bool gvw_macos_preflight_permission(void) {
    return CGPreflightScreenCaptureAccess();
}

bool gvw_macos_request_permission(void) {
    return CGRequestScreenCaptureAccess();
}

void gvw_macos_open_screen_settings(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSURL *url = [NSURL URLWithString:@"x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"];
        if (url) {
            [[NSWorkspace sharedWorkspace] openURL:url];
        }
    });
}

void gvw_macos_free_string(char *s) {
    if (s) free(s);
}

void gvw_macos_free_window_info(GvwWindowInfo *info) {
    if (!info) return;
    if (info->app_name) { free(info->app_name); info->app_name = NULL; }
    if (info->title) { free(info->title); info->title = NULL; }
}

void gvw_macos_free_window_list(GvwWindowList *list) {
    if (!list) return;
    if (list->items) {
        for (size_t i = 0; i < list->count; i++) {
            gvw_macos_free_window_info(&list->items[i]);
        }
        free(list->items);
        list->items = NULL;
    }
    list->count = 0;
}

void gvw_macos_free_image(GvwImageRGBA *img) {
    if (!img) return;
    if (img->rgba) { free(img->rgba); img->rgba = NULL; }
    img->width = 0;
    img->height = 0;
}

void gvw_macos_free_ocr_list(GvwOcrList *list) {
    if (!list) return;
    if (list->items) {
        for (size_t i = 0; i < list->count; i++) {
            if (list->items[i].text) free(list->items[i].text);
        }
        free(list->items);
        list->items = NULL;
    }
    list->count = 0;
}

static int32_t gvw_fetch_shareable_content(SCShareableContent **out_content, char **out_err) {
    if (!CGPreflightScreenCaptureAccess()) {
        return GVW_ERR_PERMISSION_DENIED;
    }

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block SCShareableContent *capturedContent = nil;
    __block NSError *capturedError = nil;

    [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                              onScreenWindowsOnly:YES
                                                completionHandler:^(SCShareableContent *content, NSError *error) {
        capturedContent = content;
        capturedError = error;
        dispatch_semaphore_signal(sem);
    }];

    dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_SEC));
    if (dispatch_semaphore_wait(sem, timeout) != 0) {
        gvw_set_err(out_err, @"读取可共享窗口列表超时");
        return GVW_ERR_FAILED;
    }

    if (capturedError) {
        if (gvw_is_permission_error(capturedError)) {
            return GVW_ERR_PERMISSION_DENIED;
        }
        gvw_set_err(out_err, capturedError.localizedDescription);
        return GVW_ERR_FAILED;
    }
    if (!capturedContent) {
        return GVW_ERR_NO_WINDOWS;
    }
    *out_content = capturedContent;
    return GVW_OK;
}

int32_t gvw_macos_list_windows(GvwWindowList *out_list, char **out_err) {
    @autoreleasepool {
        memset(out_list, 0, sizeof(*out_list));
        SCShareableContent *content = nil;
        int32_t status = gvw_fetch_shareable_content(&content, out_err);
        if (status != GVW_OK) {
            return status;
        }

        pid_t ownPID = [[NSProcessInfo processInfo] processIdentifier];
        NSString *ownBundleID = [[NSBundle mainBundle] bundleIdentifier];

        NSMutableArray<SCWindow *> *filtered = [NSMutableArray array];
        for (SCWindow *w in content.windows) {
            if (!w.isOnScreen) continue;
            if (w.windowLayer != 0) continue;
            if (w.frame.size.width < 80.0 || w.frame.size.height < 60.0) continue;
            SCRunningApplication *app = w.owningApplication;
            if (!app) continue;
            if (app.processID == ownPID) continue;
            if (ownBundleID && app.bundleIdentifier && [app.bundleIdentifier isEqualToString:ownBundleID]) {
                continue;
            }
            [filtered addObject:w];
        }

        if (filtered.count == 0) {
            return GVW_ERR_NO_WINDOWS;
        }

        [filtered sortUsingComparator:^NSComparisonResult(SCWindow *a, SCWindow *b) {
            NSString *aApp = a.owningApplication.applicationName ?: @"";
            NSString *bApp = b.owningApplication.applicationName ?: @"";
            NSComparisonResult cmp = [aApp localizedCaseInsensitiveCompare:bApp];
            if (cmp != NSOrderedSame) return cmp;
            NSString *aTitle = a.title.length > 0 ? a.title : @"（无标题窗口）";
            NSString *bTitle = b.title.length > 0 ? b.title : @"（无标题窗口）";
            return [aTitle localizedCaseInsensitiveCompare:bTitle];
        }];

        GvwWindowInfo *items = (GvwWindowInfo *)calloc(filtered.count, sizeof(GvwWindowInfo));
        if (!items) {
            gvw_set_err(out_err, @"内存不足");
            return GVW_ERR_FAILED;
        }

        for (NSUInteger i = 0; i < filtered.count; i++) {
            SCWindow *w = filtered[i];
            items[i].window_id = (uint32_t)w.windowID;
            items[i].app_name = gvw_strdup_ns(w.owningApplication.applicationName ?: @"");
            items[i].title = gvw_strdup_ns(w.title ?: @"");
            items[i].width = (uint32_t)llround(w.frame.size.width);
            items[i].height = (uint32_t)llround(w.frame.size.height);
        }

        out_list->items = items;
        out_list->count = filtered.count;
        return GVW_OK;
    }
}

int32_t gvw_macos_capture_window(
    uint32_t window_id,
    GvwWindowInfo *out_info,
    GvwImageRGBA *out_img,
    char **out_err
) {
    @autoreleasepool {
        if (out_info) memset(out_info, 0, sizeof(*out_info));
        memset(out_img, 0, sizeof(*out_img));

        SCShareableContent *content = nil;
        int32_t status = gvw_fetch_shareable_content(&content, out_err);
        if (status != GVW_OK) {
            return status;
        }

        SCWindow *target = nil;
        for (SCWindow *w in content.windows) {
            if ((uint32_t)w.windowID == window_id) {
                target = w;
                break;
            }
        }
        if (!target || !target.isOnScreen || target.frame.size.width <= 0 || target.frame.size.height <= 0) {
            return GVW_ERR_WINDOW_UNAVAILABLE;
        }

        if (out_info) {
            out_info->window_id = (uint32_t)target.windowID;
            out_info->app_name = gvw_strdup_ns(target.owningApplication.applicationName ?: @"");
            out_info->title = gvw_strdup_ns(target.title ?: @"");
            out_info->width = (uint32_t)llround(target.frame.size.width);
            out_info->height = (uint32_t)llround(target.frame.size.height);
        }

        SCContentFilter *filter = [[SCContentFilter alloc] initWithDesktopIndependentWindow:target];
        SCStreamConfiguration *config = [[SCStreamConfiguration alloc] init];
        config.showsCursor = NO;
        config.capturesAudio = NO;
        config.ignoreShadowsSingleWindow = YES;
        config.scalesToFit = YES;
        config.preservesAspectRatio = YES;
        config.pixelFormat = kCVPixelFormatType_32BGRA;

        double scale = gvw_display_scale_thread_safe();
        int width = (int)llround(target.frame.size.width * scale);
        int height = (int)llround(target.frame.size.height * scale);
        if (width < 1) width = 1;
        if (height < 1) height = 1;
        int longest = width > height ? width : height;
        if (longest > 3200) {
            double factor = 3200.0 / (double)longest;
            width = (int)llround((double)width * factor);
            height = (int)llround((double)height * factor);
            if (width < 1) width = 1;
            if (height < 1) height = 1;
        }
        config.width = (size_t)width;
        config.height = (size_t)height;

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block CGImageRef capturedImage = NULL;
        __block NSError *capturedError = nil;

        [SCScreenshotManager captureImageWithFilter:filter
                                      configuration:config
                                  completionHandler:^(CGImageRef image, NSError *error) {
            if (image) {
                capturedImage = CGImageRetain(image);
            }
            capturedError = error;
            dispatch_semaphore_signal(sem);
        }];

        dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_SEC));
        if (dispatch_semaphore_wait(sem, timeout) != 0) {
            if (out_info) gvw_macos_free_window_info(out_info);
            gvw_set_err(out_err, @"窗口截图超时");
            return GVW_ERR_FAILED;
        }

        if (capturedError) {
            if (capturedImage) CGImageRelease(capturedImage);
            if (out_info) gvw_macos_free_window_info(out_info);
            if (gvw_is_permission_error(capturedError)) {
                return GVW_ERR_PERMISSION_DENIED;
            }
            gvw_set_err(out_err, capturedError.localizedDescription);
            return GVW_ERR_FAILED;
        }

        if (!capturedImage) {
            if (out_info) gvw_macos_free_window_info(out_info);
            return GVW_ERR_EMPTY_IMAGE;
        }

        size_t imgW = CGImageGetWidth(capturedImage);
        size_t imgH = CGImageGetHeight(capturedImage);
        if (imgW == 0 || imgH == 0) {
            CGImageRelease(capturedImage);
            if (out_info) gvw_macos_free_window_info(out_info);
            return GVW_ERR_EMPTY_IMAGE;
        }

        size_t bytesPerRow = imgW * 4;
        uint8_t *rgba = (uint8_t *)calloc(imgH, bytesPerRow);
        if (!rgba) {
            CGImageRelease(capturedImage);
            if (out_info) gvw_macos_free_window_info(out_info);
            gvw_set_err(out_err, @"分配图像内存失败");
            return GVW_ERR_FAILED;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba,
            imgW,
            imgH,
            8,
            bytesPerRow,
            cs,
            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
        );
        CGColorSpaceRelease(cs);

        if (!ctx) {
            free(rgba);
            CGImageRelease(capturedImage);
            if (out_info) gvw_macos_free_window_info(out_info);
            gvw_set_err(out_err, @"创建位图上下文失败");
            return GVW_ERR_FAILED;
        }

        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)imgW, (CGFloat)imgH), capturedImage);
        CGContextRelease(ctx);
        CGImageRelease(capturedImage);

        out_img->rgba = rgba;
        out_img->width = (uint32_t)imgW;
        out_img->height = (uint32_t)imgH;
        return GVW_OK;
    }
}

int32_t gvw_macos_ocr_rgba(
    const uint8_t *rgba,
    uint32_t width,
    uint32_t height,
    uint32_t orientation,
    GvwOcrList *out_list,
    char **out_err
) {
    @autoreleasepool {
        memset(out_list, 0, sizeof(*out_list));
        if (!rgba || width == 0 || height == 0) {
            gvw_set_err(out_err, @"图像数据为空");
            return GVW_ERR_FAILED;
        }

        size_t byteCount = (size_t)width * (size_t)height * 4;
        CFDataRef cfData = CFDataCreate(kCFAllocatorDefault, rgba, (CFIndex)byteCount);
        if (!cfData) {
            gvw_set_err(out_err, @"无法复制图像缓冲");
            return GVW_ERR_FAILED;
        }

        CGDataProviderRef provider = CGDataProviderCreateWithCFData(cfData);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGImageRef cgImage = CGImageCreate(
            width,
            height,
            8,
            32,
            (size_t)width * 4,
            cs,
            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big,
            provider,
            NULL,
            false,
            kCGRenderingIntentDefault
        );
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(provider);
        CFRelease(cfData);

        if (!cgImage) {
            gvw_set_err(out_err, @"无法构造 CGImage");
            return GVW_ERR_FAILED;
        }

        VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
        request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        request.recognitionLanguages = @[@"zh-Hans"];
        request.usesLanguageCorrection = YES;

        CGImagePropertyOrientation cgOrient =
            (orientation >= 1 && orientation <= 8)
                ? (CGImagePropertyOrientation)orientation
                : kCGImagePropertyOrientationUp;

        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:cgImage
                                                                            orientation:cgOrient
                                                                                options:@{}];
        NSError *error = nil;
        BOOL ok = [handler performRequests:@[request] error:&error];
        CGImageRelease(cgImage);

        if (!ok) {
            gvw_set_err(out_err, error ? error.localizedDescription : @"Vision 识别失败");
            return GVW_ERR_FAILED;
        }

        NSArray<VNRecognizedTextObservation *> *results = request.results;
        if (!results || results.count == 0) {
            return GVW_OK;
        }

        GvwOcrItem *items = (GvwOcrItem *)calloc(results.count, sizeof(GvwOcrItem));
        if (!items) {
            gvw_set_err(out_err, @"分配 OCR 结果内存失败");
            return GVW_ERR_FAILED;
        }

        size_t outCount = 0;
        for (VNRecognizedTextObservation *obs in results) {
            VNRecognizedText *top = [obs topCandidates:1].firstObject;
            if (!top) continue;
            NSString *trimmed = [top.string stringByTrimmingCharactersInSet:
                                 [NSCharacterSet whitespaceAndNewlineCharacterSet]];
            if (trimmed.length == 0) continue;

            CGRect b = obs.boundingBox;
            // Convert Vision bottom-left origin to top-left origin.
            float topY = (float)(1.0 - (b.origin.y + b.size.height));
            if (topY < 0.0f) topY = 0.0f;

            items[outCount].text = gvw_strdup_ns(trimmed);
            items[outCount].confidence = top.confidence;
            items[outCount].x = (float)b.origin.x;
            items[outCount].y = topY;
            items[outCount].width = (float)b.size.width;
            items[outCount].height = (float)b.size.height;
            outCount++;
        }

        if (outCount == 0) {
            free(items);
            return GVW_OK;
        }

        out_list->items = items;
        out_list->count = outCount;
        return GVW_OK;
    }
}

/// Sends a Spacebar press if the owning application of `window_id` is currently
/// frontmost. Returns GVW_OK when sent, GVW_NOT_FOREGROUND when not frontmost,
/// or GVW_ERR_PERMISSION_DENIED / GVW_ERR_FAILED on error.
int32_t gvw_macos_send_space_if_foreground(uint32_t window_id, char **out_err) {
    @autoreleasepool {
        if (out_err) *out_err = NULL;

        CFArrayRef list = CGWindowListCopyWindowInfo(
            kCGWindowListOptionIncludingWindow,
            (CGWindowID)window_id
        );
        if (!list) {
            return GVW_NOT_FOREGROUND;
        }
        pid_t targetPid = 0;
        if (CFArrayGetCount(list) > 0) {
            CFDictionaryRef info = (CFDictionaryRef)CFArrayGetValueAtIndex(list, 0);
            CFNumberRef pidNum = (CFNumberRef)CFDictionaryGetValue(info, kCGWindowOwnerPID);
            if (pidNum) {
                int pidVal = 0;
                if (CFNumberGetValue(pidNum, kCFNumberIntType, &pidVal)) {
                    targetPid = (pid_t)pidVal;
                }
            }
        }
        CFRelease(list);

        if (targetPid <= 0) {
            return GVW_NOT_FOREGROUND;
        }

        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (!front || front.processIdentifier != targetPid) {
            return GVW_NOT_FOREGROUND;
        }

        if (!CGPreflightPostEventAccess()) {
            CGRequestPostEventAccess();
            gvw_set_err(out_err, @"未获得辅助功能权限，请在“系统设置 > 隐私与安全性 > 辅助功能”中允许“提瓦特伴音”");
            return GVW_ERR_PERMISSION_DENIED;
        }

        // macOS virtual key code 49 = kVK_Space.
        CGEventRef down = CGEventCreateKeyboardEvent(NULL, (CGKeyCode)49, true);
        CGEventRef up = CGEventCreateKeyboardEvent(NULL, (CGKeyCode)49, false);
        if (!down || !up) {
            if (down) CFRelease(down);
            if (up) CFRelease(up);
            gvw_set_err(out_err, @"创建空格键盘事件失败");
            return GVW_ERR_FAILED;
        }
        CGEventPost(kCGHIDEventTap, down);
        usleep(45000);
        CGEventPost(kCGHIDEventTap, up);
        CFRelease(down);
        CFRelease(up);
        return GVW_OK;
    }
}

/// Acquires an exclusive non-blocking file lock for single-instance enforcement.
/// Returns a valid file descriptor (>= 0) on success, or -1 when another
/// instance already holds the lock.
int32_t gvw_macos_acquire_single_instance_lock(void) {
    @autoreleasepool {
        NSString *lockPath = [NSTemporaryDirectory()
            stringByAppendingPathComponent:@"teyvat-dub-single-instance.lock"];
        const char *cpath = [lockPath fileSystemRepresentation];
        if (!cpath) return -1;

        int fd = open(cpath, O_CREAT | O_RDWR, 0600);
        if (fd < 0) return -1;

        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            return -1;
        }
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        return (int32_t)fd;
    }
}

void gvw_macos_release_single_instance_lock(int32_t fd) {
    if (fd >= 0) {
        flock(fd, LOCK_UN);
        close(fd);
    }
}

void gvw_macos_activate_existing_instance(void) {
    @autoreleasepool {
        NSRunningApplication *current = [NSRunningApplication currentApplication];
        pid_t myPid = current.processIdentifier;
        NSString *bundleId = current.bundleIdentifier;
        NSURL *execUrl = current.executableURL;

        for (NSRunningApplication *app in [[NSWorkspace sharedWorkspace] runningApplications]) {
            if (app.processIdentifier == myPid) continue;
            BOOL sameBundle = bundleId.length > 0 && [app.bundleIdentifier isEqualToString:bundleId];
            BOOL sameExec = execUrl != nil && app.executableURL != nil
                && [app.executableURL.path isEqualToString:execUrl.path];
            if (sameBundle || sameExec) {
                [app activateWithOptions:NSApplicationActivateAllWindows];
                break;
            }
        }
    }
}

/// Polls global modifier+key chord state without requiring Input Monitoring or
/// Accessibility hooks. Returns a bitmask:
/// bit 0 (1): Ctrl + Option + P (toggle start/stop)
/// bit 1 (2): Ctrl + Option + R (replay last line)
/// bit 2 (4): Ctrl + Option + Left (Bilibili live -30s)
/// bit 3 (8): Ctrl + Option + Right (Bilibili live +30s)
uint32_t gvw_macos_poll_hotkey_mask(void) {
    CGEventSourceStateID state = kCGEventSourceStateCombinedSessionState;
    bool ctrl = CGEventSourceKeyState(state, 59) || CGEventSourceKeyState(state, 62);
    bool opt = CGEventSourceKeyState(state, 58) || CGEventSourceKeyState(state, 61);
    if (!ctrl || !opt) {
        return 0;
    }
    uint32_t mask = 0;
    if (CGEventSourceKeyState(state, 35)) mask |= 1u;  // P
    if (CGEventSourceKeyState(state, 15)) mask |= 2u;  // R
    if (CGEventSourceKeyState(state, 123)) mask |= 4u; // Left
    if (CGEventSourceKeyState(state, 124)) mask |= 8u; // Right
    return mask;
}
