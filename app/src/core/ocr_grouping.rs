/// Normalized top-left-origin bounding box for OCR observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcrBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl OcrBox {
    pub fn min_x(self) -> f32 {
        self.x
    }
    pub fn min_y(self) -> f32 {
        self.y
    }
    pub fn max_x(self) -> f32 {
        self.x + self.width
    }
    pub fn max_y(self) -> f32 {
        self.y + self.height
    }
    pub fn mid_y(self) -> f32 {
        self.y + self.height * 0.5
    }

    pub fn union(self, other: Self) -> Self {
        let left = self.min_x().min(other.min_x());
        let top = self.min_y().min(other.min_y());
        let right = self.max_x().max(other.max_x());
        let bottom = self.max_y().max(other.max_y());
        Self {
            x: left,
            y: top,
            width: (right - left).max(0.0),
            height: (bottom - top).max(0.0),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrRawItem {
    pub text: String,
    pub confidence: f32,
    /// Top-left origin bounding box (y increases downward).
    pub bbox: OcrBox,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    pub confidence: f32,
    pub bbox: OcrBox,
}

/// Groups OCR observations in top-left-origin space into ordered visual rows
/// (top-to-bottom, left-to-right) using a strict total order.
pub fn group_ocr_lines(raw_items: Vec<OcrRawItem>) -> Vec<OcrLine> {
    let mut items: Vec<OcrRawItem> = raw_items
        .into_iter()
        .filter_map(|mut item| {
            let trimmed = item.text.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                item.text = trimmed;
                Some(item)
            }
        })
        .collect();

    items.sort_by(|left, right| {
        left.bbox
            .mid_y()
            .total_cmp(&right.bbox.mid_y())
            .then_with(|| left.bbox.min_x().total_cmp(&right.bbox.min_x()))
            .then_with(|| left.bbox.min_y().total_cmp(&right.bbox.min_y()))
            .then_with(|| left.text.cmp(&right.text))
    });

    let mut rows: Vec<(Vec<OcrRawItem>, OcrBox)> = Vec::new();
    for item in items {
        if let Some((row_items, row_box)) = rows.last_mut() {
            let overlap = vertical_overlap(*row_box, item.bbox);
            let min_height = row_box.height.min(item.bbox.height).max(0.0001);
            if overlap >= min_height * 0.45 {
                *row_box = row_box.union(item.bbox);
                row_items.push(item);
                continue;
            }
        }
        let b = item.bbox;
        rows.push((vec![item], b));
    }

    rows.into_iter()
        .map(|(mut row_items, row_box)| {
            row_items.sort_by(|left, right| {
                left.bbox
                    .min_x()
                    .total_cmp(&right.bbox.min_x())
                    .then_with(|| left.bbox.mid_y().total_cmp(&right.bbox.mid_y()))
            });
            let text = row_items
                .iter()
                .map(|i| i.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let confidence = row_items
                .iter()
                .map(|i| i.confidence)
                .fold(f32::INFINITY, f32::min);
            OcrLine {
                text,
                confidence: if confidence.is_finite() {
                    confidence
                } else {
                    0.0
                },
                bbox: row_box,
            }
        })
        .collect()
}

fn vertical_overlap(left: OcrBox, right: OcrBox) -> f32 {
    let top = left.min_y().max(right.min_y());
    let bottom = left.max_y().min(right.max_y());
    (bottom - top).max(0.0)
}
