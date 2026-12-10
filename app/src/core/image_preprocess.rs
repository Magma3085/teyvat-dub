/// Fast, dependency-free image preprocessing tailored for Genshin Impact
/// white-on-scene subtitles.
///
/// Extracts high-luminance, low-saturation subtitle pixels into crisp dark text
/// on a clean white background (preserving anti-aliased stroke edges), upscales
/// 2x when small, and adds a white border margin that significantly improves
/// Windows.Media.Ocr and Apple Vision accuracy on bright game backgrounds.
pub fn enhance_white_subtitle(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
) -> Option<(Vec<u8>, u32, u32)> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || pixels.len() < w * h * 4 {
        return None;
    }

    // Step 1: Produce grayscale mask where white subtitle text -> 0 (black),
    // colored/dark/textured scene background -> 255 (white).
    let mut gray = vec![255u8; w * h];
    for idx in 0..(w * h) {
        let p = idx * 4;
        let (r, g, b) = if is_bgra {
            (pixels[p + 2], pixels[p + 1], pixels[p])
        } else {
            (pixels[p], pixels[p + 1], pixels[p + 2])
        };
        let min_c = r.min(g).min(b);
        let max_c = r.max(g).max(b);
        let sat = max_c - min_c;

        // Genshin dialogue text is bright near-white with soft anti-aliased edges.
        if sat <= 46 && min_c >= 175 {
            let darkness = if min_c >= 218 {
                0u8
            } else {
                let t = (218 - min_c) as u32 * 255 / (218 - 175);
                t.min(255) as u8
            };
            // Softly fade out slightly colored bright background pixels.
            let sat_penalty = if sat <= 24 {
                0u32
            } else {
                (sat - 24) as u32 * 255 / (46 - 24)
            };
            gray[idx] = (darkness as u32).max(sat_penalty).min(255) as u8;
        }
    }

    // Step 2: Upscale 2x (bilinear) when subtitle height is relatively small so
    // OCR engines see comfortable character heights (~40-80px).
    let scale = if h < 220 && w <= 2000 { 2usize } else { 1usize };
    let sw = w * scale;
    let sh = h * scale;

    // Step 3: Add a clean white padding border (24px) around the image.
    let pad = 24usize;
    let out_w = sw + pad * 2;
    let out_h = sh + pad * 2;
    let mut out = vec![255u8; out_w * out_h * 4];

    if scale == 1 {
        for y in 0..h {
            let src_row = y * w;
            let dst_row = (y + pad) * out_w + pad;
            for x in 0..w {
                let v = gray[src_row + x];
                let o = (dst_row + x) * 4;
                out[o] = v;
                out[o + 1] = v;
                out[o + 2] = v;
                out[o + 3] = 255;
            }
        }
    } else {
        for sy in 0..sh {
            let fy = (sy as f32 + 0.5) / 2.0 - 0.5;
            let y0 = fy.floor().clamp(0.0, (h - 1) as f32) as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = (fy - y0 as f32).clamp(0.0, 1.0);
            let dst_row = (sy + pad) * out_w + pad;

            for sx in 0..sw {
                let fx = (sx as f32 + 0.5) / 2.0 - 0.5;
                let x0 = fx.floor().clamp(0.0, (w - 1) as f32) as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = (fx - x0 as f32).clamp(0.0, 1.0);

                let g00 = gray[y0 * w + x0] as f32;
                let g10 = gray[y0 * w + x1] as f32;
                let g01 = gray[y1 * w + x0] as f32;
                let g11 = gray[y1 * w + x1] as f32;

                let top = g00 + (g10 - g00) * wx;
                let bot = g01 + (g11 - g01) * wx;
                let v = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;

                let o = (dst_row + sx) * 4;
                out[o] = v;
                out[o + 1] = v;
                out[o + 2] = v;
                out[o + 3] = 255;
            }
        }
    }

    Some((out, out_w as u32, out_h as u32))
}
