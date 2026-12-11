#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectF {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl RectF {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    pub fn min_x(self) -> f64 {
        self.x
    }
    pub fn min_y(self) -> f64 {
        self.y
    }
    pub fn max_x(self) -> f64 {
        self.x + self.width
    }
    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let left = self.min_x().max(other.min_x());
        let top = self.min_y().max(other.min_y());
        let right = self.max_x().min(other.max_x());
        let bottom = self.max_y().min(other.max_y());
        if right > left && bottom > top {
            Some(Self {
                x: left,
                y: top,
                width: right - left,
                height: bottom - top,
            })
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NormalizedRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedRect {
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        let safe_x = if x.is_finite() { x } else { 0.0 };
        let safe_y = if y.is_finite() { y } else { 0.0 };
        let safe_w = if width.is_finite() { width } else { 0.0 };
        let safe_h = if height.is_finite() { height } else { 0.0 };

        let clamped_x = safe_x.clamp(0.0, 1.0);
        let clamped_y = safe_y.clamp(0.0, 1.0);
        let clamped_w = safe_w.clamp(0.0, 1.0 - clamped_x);
        let clamped_h = safe_h.clamp(0.0, 1.0 - clamped_y);
        Self {
            x: clamped_x,
            y: clamped_y,
            width: clamped_w,
            height: clamped_h,
        }
    }

    pub fn is_usable(self, minimum_fraction: f64) -> bool {
        self.width >= minimum_fraction && self.height >= minimum_fraction
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

pub fn aspect_fit_rect(image_w: f64, image_h: f64, view_w: f64, view_h: f64) -> RectF {
    if image_w <= 0.0 || image_h <= 0.0 || view_w <= 0.0 || view_h <= 0.0 {
        return RectF::ZERO;
    }
    let scale = (view_w / image_w).min(view_h / image_h);
    let w = image_w * scale;
    let h = image_h * scale;
    RectF {
        x: (view_w - w) / 2.0,
        y: (view_h - h) / 2.0,
        width: w,
        height: h,
    }
}

pub fn normalized_selection(
    view_rect: RectF,
    image_w: f64,
    image_h: f64,
    view_w: f64,
    view_h: f64,
) -> Option<NormalizedRect> {
    let fit = aspect_fit_rect(image_w, image_h, view_w, view_h);
    if fit.width <= 0.0 || fit.height <= 0.0 {
        return None;
    }
    let clipped = view_rect.intersect(fit)?;
    Some(NormalizedRect::new(
        (clipped.min_x() - fit.min_x()) / fit.width,
        (clipped.min_y() - fit.min_y()) / fit.height,
        clipped.width / fit.width,
        clipped.height / fit.height,
    ))
}

#[allow(dead_code)]
pub fn view_rect_from_normalized(
    normalized: NormalizedRect,
    image_w: f64,
    image_h: f64,
    view_w: f64,
    view_h: f64,
) -> RectF {
    let fit = aspect_fit_rect(image_w, image_h, view_w, view_h);
    RectF {
        x: fit.x + normalized.x * fit.width,
        y: fit.y + normalized.y * fit.height,
        width: normalized.width * fit.width,
        height: normalized.height * fit.height,
    }
}

/// Built-in automatic subtitle region presets so players do not need to
/// manually draw a selection box for standard Genshin Impact layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitlePreset {
    /// Unified automatic preset covering both PC keyboard/mouse (y=0.845..0.935)
    /// and Gamepad (without title y=0.805..0.895, with title y=0.819..0.910)
    /// dialogue areas in one box (x=0.12..0.86, y=0.792..0.937), while
    /// physically excluding:
    /// - gamepad speaker line above (y <= 0.782)
    /// - bottom-right gamepad prompts `X 自动 / A 确认` (x >= 0.862)
    /// - bottom-right `UID: xxxxx` watermark (x >= 0.885, y >= 0.975)
    /// - PC bottom continue diamond (y >= 0.970)
    GenshinAuto,
    /// User dragged a custom rectangle on the preview.
    Manual,
}

impl SubtitlePreset {
    /// Computes the normalized subtitle rectangle for a captured window image.
    /// Automatically compensates for a top window title bar when a windowed
    /// capture is slightly taller than 16:9.
    pub fn normalized_rect(self, image_width: u32, image_height: u32) -> Option<NormalizedRect> {
        let (rel_x, rel_y, rel_w, rel_h) = match self {
            Self::GenshinAuto => (0.12, 0.792, 0.74, 0.145),
            Self::Manual => return None,
        };

        if image_width == 0 || image_height == 0 {
            return Some(NormalizedRect::new(rel_x, rel_y, rel_w, rel_h));
        }

        let w = image_width as f64;
        let h = image_height as f64;
        let target_16_9_h = w * 9.0 / 16.0;

        // If captured window includes a top title bar (height slightly taller
        // than 16:9, e.g. 1920x1112), anchor the 16:9 game viewport to the bottom.
        let (vp_y, vp_h) = if h > target_16_9_h * 1.01 && h < target_16_9_h * 1.18 {
            (h - target_16_9_h, target_16_9_h)
        } else {
            (0.0, h)
        };

        let y = (vp_y + rel_y * vp_h) / h;
        let height = (rel_h * vp_h) / h;
        Some(NormalizedRect::new(rel_x, y, rel_w, height))
    }
}

/// Pixel crop in top-left-origin pixel space.
pub fn pixel_crop_rect(
    normalized: NormalizedRect,
    image_width: u32,
    image_height: u32,
) -> Option<PixelRect> {
    if image_width == 0
        || image_height == 0
        || normalized.width <= 0.0
        || normalized.height <= 0.0
    {
        return None;
    }
    let w = image_width as f64;
    let h = image_height as f64;
    let min_x = ((normalized.x * w).floor() as i64).clamp(0, image_width as i64 - 1) as u32;
    let min_y = ((normalized.y * h).floor() as i64).clamp(0, image_height as i64 - 1) as u32;
    let raw_max_x = (((normalized.x + normalized.width) * w).ceil() as i64).max(0) as u32;
    let raw_max_y = (((normalized.y + normalized.height) * h).ceil() as i64).max(0) as u32;
    let max_x = raw_max_x.max(min_x + 1).min(image_width);
    let max_y = raw_max_y.max(min_y + 1).min(image_height);
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    Some(PixelRect {
        x: min_x,
        y: min_y,
        width: max_x - min_x,
        height: max_y - min_y,
    })
}
