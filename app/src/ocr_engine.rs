use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use image::{DynamicImage, RgbImage};
use pure_onnx_ocr::{OcrEngine, OcrEngineBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::app_paths;
use crate::core::ocr_grouping::{group_ocr_lines, OcrBox, OcrLine, OcrRawItem};
use crate::logger;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OcrModelId {
    #[serde(rename = "system-native")]
    SystemNative,
    #[serde(rename = "pp-ocrv5-mobile")]
    PpOcrV5Mobile,
    #[serde(rename = "pp-ocrv6-tiny")]
    PpOcrV6Tiny,
    #[serde(rename = "pp-ocrv4-mobile")]
    PpOcrV4Mobile,
}

impl OcrModelId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SystemNative => "system-native",
            Self::PpOcrV5Mobile => "pp-ocrv5-mobile",
            Self::PpOcrV6Tiny => "pp-ocrv6-tiny",
            Self::PpOcrV4Mobile => "pp-ocrv4-mobile",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim() {
            "system-native" | "native" => Some(Self::SystemNative),
            "pp-ocrv5-mobile" | "v5" | "ppocrv5" => Some(Self::PpOcrV5Mobile),
            "pp-ocrv6-tiny" | "v6-tiny" | "ppocrv6" => Some(Self::PpOcrV6Tiny),
            "pp-ocrv4-mobile" | "v4" | "ppocrv4" => Some(Self::PpOcrV4Mobile),
            _ => None,
        }
    }

    pub fn spec(self) -> &'static OcrModelSpec {
        ALL_MODELS
            .iter()
            .find(|m| m.id == self)
            .expect("every OcrModelId must exist in ALL_MODELS")
    }

    pub fn is_external(self) -> bool {
        !matches!(self, Self::SystemNative)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModelFileSpec {
    pub filename: &'static str,
    pub label: &'static str,
    pub url: &'static str,
    pub expected_bytes: u64,
    pub sha256: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct OcrModelSpec {
    pub id: OcrModelId,
    pub name: &'static str,
    pub badge: &'static str,
    pub size_label: &'static str,
    pub summary: &'static str,
    pub detail: &'static str,
    pub resource_note: &'static str,
    pub files: &'static [ModelFileSpec],
}

impl OcrModelSpec {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.expected_bytes).sum()
    }
}

const PP_OCRV5_MOBILE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "det.onnx",
        label: "文本检测模型 (PP-OCRv5 Mobile Det)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
        expected_bytes: 4_819_576,
        sha256: "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    },
    ModelFileSpec {
        filename: "rec.onnx",
        label: "文本识别模型 (PP-OCRv5 Mobile Rec)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
        expected_bytes: 16_631_306,
        sha256: "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    },
    ModelFileSpec {
        filename: "dict.txt",
        label: "PP-OCRv5 字符字典 (18,383 字)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile/ppocrv5_dict.txt",
        expected_bytes: 74_012,
        sha256: "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
    },
];

const PP_OCRV6_TINY_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "det.onnx",
        label: "文本检测模型 (PP-OCRv6 Tiny Det)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx",
        expected_bytes: 1_829_618,
        sha256: "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
    },
    ModelFileSpec {
        filename: "rec.onnx",
        label: "文本识别模型 (PP-OCRv6 Tiny Rec)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx",
        expected_bytes: 4_489_813,
        sha256: "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b",
    },
    ModelFileSpec {
        filename: "dict.txt",
        label: "PP-OCRv6 Tiny 字符字典 (6,904 字)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv6/rec/PP-OCRv6_rec_tiny/ppocrv6_tiny_dict.txt",
        expected_bytes: 27_156,
        sha256: "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd",
    },
];

const PP_OCRV4_MOBILE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "det.onnx",
        label: "文本检测模型 (PP-OCRv4 Mobile Det)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx",
        expected_bytes: 4_745_517,
        sha256: "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    },
    ModelFileSpec {
        filename: "rec.onnx",
        label: "文本识别模型 (PP-OCRv4 Mobile Rec)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile.onnx",
        expected_bytes: 10_857_958,
        sha256: "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
    },
    ModelFileSpec {
        filename: "dict.txt",
        label: "PP-OCRv4 字符字典 (6,623 字)",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile/ppocr_keys_v1.txt",
        expected_bytes: 26_249,
        sha256: "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7",
    },
];

pub const ALL_MODELS: &[OcrModelSpec] = &[
    OcrModelSpec {
        id: OcrModelId::SystemNative,
        name: "系统原生 OCR",
        badge: "内置 · 免下载",
        size_label: "0 MB",
        summary: "直接调用操作系统离线识别接口（macOS Vision / Windows.Media.Ocr）。",
        detail: "无需下载外部文件，零额外磁盘占用。macOS 端表现良好；Windows 端在雪地/亮背景白字、发光描边或游戏专有名词场景下容易漏字。",
        resource_note: "内存：极低 · 无需额外模型 · 开箱即用",
        files: &[],
    },
    OcrModelSpec {
        id: OcrModelId::PpOcrV5Mobile,
        name: "PP-OCRv5 Mobile",
        badge: "推荐 · 高精度",
        size_label: "约 20.5 MB",
        summary: "PaddleOCR v5 轻量版（18,383 大字表），对《原神》复杂背景与生僻词识别率最高。",
        detail: "支持简体/繁体中文、生僻字、英文与标点。直接识别彩色原图，可利用字幕深色描边抵抗雪地/强光背景与云游戏压缩模糊；macOS 与 Windows 识别表现完全一致。",
        resource_note: "纯 CPU 2 线程 · 内存约 100~150 MB · 零显卡占用",
        files: PP_OCRV5_MOBILE_FILES,
    },
    OcrModelSpec {
        id: OcrModelId::PpOcrV6Tiny,
        name: "PP-OCRv6 Tiny",
        badge: "超轻极速",
        size_label: "约 6.1 MB",
        summary: "PaddleOCR v6 超轻量版（6,904 字表），体积极小、CPU 推理速度最快。",
        detail: "仅 6 MB 左右即可获得远胜 Windows 系统 OCR 的游戏字幕抗背景干扰能力。适合老旧轻薄本、低配机器或追求极限低占用的玩家。",
        resource_note: "纯 CPU 2 线程 · 内存约 50~90 MB · 推理极快",
        files: PP_OCRV6_TINY_FILES,
    },
    OcrModelSpec {
        id: OcrModelId::PpOcrV4Mobile,
        name: "PP-OCRv4 Mobile",
        badge: "经典均衡",
        size_label: "约 15.0 MB",
        summary: "经过长期验证的经典中文轻量模型（6,623 常用字表），识别稳定、体积适中。",
        detail: "对常规简体中文字幕非常稳健，体积与内存介于 v6 Tiny 和 v5 Mobile 之间。如遇到 v5 偶发偏好差异时可切换对比使用。",
        resource_note: "纯 CPU 2 线程 · 内存约 80~120 MB · 稳定均衡",
        files: PP_OCRV4_MOBILE_FILES,
    },
];

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub model_id: OcrModelId,
    pub file_index: usize,
    pub file_count: usize,
    pub current_file_label: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl DownloadProgress {
    pub fn fraction(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedOcrConfig {
    selected_model: OcrModelId,
}

pub fn model_dir(models_root: &Path, id: OcrModelId) -> PathBuf {
    models_root.join(id.as_str())
}

pub fn is_model_installed(models_root: &Path, id: OcrModelId) -> bool {
    let spec = id.spec();
    if spec.files.is_empty() {
        return true;
    }
    let dir = model_dir(models_root, id);
    spec.files.iter().all(|f| {
        let path = dir.join(f.filename);
        fs::metadata(&path)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false)
    })
}

pub fn load_saved_selection(models_root: &Path) -> OcrModelId {
    let cfg_path = models_root.join("ocr-config.json");
    let Ok(text) = fs::read_to_string(&cfg_path) else {
        return OcrModelId::SystemNative;
    };
    match serde_json::from_str::<PersistedOcrConfig>(&text) {
        Ok(cfg) => {
            if is_model_installed(models_root, cfg.selected_model) {
                cfg.selected_model
            } else {
                logger::warn(
                    "ocr",
                    format!(
                        "上次保存的模型 {} 文件不完整，已回退到系统原生 OCR",
                        cfg.selected_model.as_str()
                    ),
                );
                OcrModelId::SystemNative
            }
        }
        Err(err) => {
            logger::warn("ocr", format!("读取 ocr-config.json 失败：{err}"));
            OcrModelId::SystemNative
        }
    }
}

pub fn save_selection(models_root: &Path, id: OcrModelId) {
    let _ = fs::create_dir_all(models_root);
    let cfg_path = models_root.join("ocr-config.json");
    let cfg = PersistedOcrConfig { selected_model: id };
    if let Ok(json) = serde_json::to_string_pretty(&cfg) {
        if let Err(err) = fs::write(&cfg_path, json) {
            logger::warn("ocr", format!("保存 ocr-config.json 失败：{err}"));
        }
    }
}

pub fn delete_model(models_root: &Path, id: OcrModelId) -> Result<(), String> {
    if !id.is_external() {
        return Err("系统原生 OCR 为内置引擎，不可删除。".to_string());
    }
    clear_cached_engine_if(id);
    let dir = model_dir(models_root, id);
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("删除模型目录失败（{}）：{e}", dir.display()))?;
    }
    logger::info("ocr", format!("已删除本地 OCR 模型：{}", id.as_str()));
    Ok(())
}

/// Downloads all required files for `id` into `<models_root>/<id>/` with SHA-256 verification.
pub fn download_model(
    models_root: &Path,
    id: OcrModelId,
    cancel_flag: &AtomicBool,
    mut on_progress: impl FnMut(DownloadProgress),
) -> Result<(), String> {
    let spec = id.spec();
    if spec.files.is_empty() {
        return Ok(());
    }

    let dir = model_dir(models_root, id);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("无法创建模型目录（{}）：{e}", dir.display()))?;

    let total_bytes = spec.total_bytes();
    let file_count = spec.files.len();
    let mut completed_before: u64 = 0;

    logger::info(
        "ocr",
        format!(
            "开始下载 OCR 模型 {} ({}) 到 {}",
            spec.name,
            spec.size_label,
            dir.display()
        ),
    );

    let agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_body(Some(Duration::from_secs(60)))
        .build()
        .new_agent();

    for (idx, file_spec) in spec.files.iter().enumerate() {
        if cancel_flag.load(Ordering::SeqCst) {
            logger::info("ocr", format!("用户取消下载模型 {}", id.as_str()));
            return Err("已取消下载。".to_string());
        }

        let target_path = dir.join(file_spec.filename);
        if target_path.is_file() && verify_file_sha256(&target_path, file_spec.sha256).unwrap_or(false)
        {
            completed_before = completed_before.saturating_add(file_spec.expected_bytes);
            logger::info(
                "ocr",
                format!("跳过已校验完整的本地文件：{}", file_spec.filename),
            );
            on_progress(DownloadProgress {
                model_id: id,
                file_index: idx + 1,
                file_count,
                current_file_label: file_spec.label.to_string(),
                downloaded_bytes: completed_before.min(total_bytes),
                total_bytes,
            });
            continue;
        }

        let part_path = dir.join(format!("{}.part", file_spec.filename));
        let _ = fs::remove_file(&part_path);

        on_progress(DownloadProgress {
            model_id: id,
            file_index: idx + 1,
            file_count,
            current_file_label: file_spec.label.to_string(),
            downloaded_bytes: completed_before.min(total_bytes),
            total_bytes,
        });

        let response = agent
            .get(file_spec.url)
            .header("User-Agent", "teyvat-dub/1.0")
            .call()
            .map_err(|e| {
                let msg = format!("下载 {} 失败：{e}", file_spec.filename);
                logger::error("ocr", &msg);
                msg
            })?;

        let mut reader = response
            .into_body()
            .into_with_config()
            .limit(200 * 1024 * 1024)
            .reader();
        let mut out_file = File::create(&part_path)
            .map_err(|e| format!("无法写入临时文件（{}）：{e}", part_path.display()))?;

        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        let mut file_downloaded: u64 = 0;
        let mut last_report = Instant::now();

        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                drop(out_file);
                let _ = fs::remove_file(&part_path);
                logger::info("ocr", format!("用户中断下载：{}", file_spec.filename));
                return Err("已取消下载。".to_string());
            }

            let n = reader.read(&mut buf).map_err(|e| {
                let _ = fs::remove_file(&part_path);
                let msg = format!("读取网络数据流失败（{}）：{e}", file_spec.filename);
                logger::error("ocr", &msg);
                msg
            })?;
            if n == 0 {
                break;
            }

            out_file.write_all(&buf[..n]).map_err(|e| {
                let _ = fs::remove_file(&part_path);
                format!("写入本地磁盘失败（{}）：{e}", file_spec.filename)
            })?;
            hasher.update(&buf[..n]);
            file_downloaded = file_downloaded.saturating_add(n as u64);

            if last_report.elapsed() >= Duration::from_millis(80) {
                last_report = Instant::now();
                on_progress(DownloadProgress {
                    model_id: id,
                    file_index: idx + 1,
                    file_count,
                    current_file_label: file_spec.label.to_string(),
                    downloaded_bytes: (completed_before + file_downloaded).min(total_bytes),
                    total_bytes,
                });
            }
        }

        out_file
            .flush()
            .map_err(|e| format!("刷新磁盘缓冲失败（{}）：{e}", file_spec.filename))?;
        drop(out_file);

        let actual_sha256 = hex_lower(&hasher.finalize());
        if actual_sha256 != file_spec.sha256 {
            let _ = fs::remove_file(&part_path);
            let msg = format!(
                "文件 {} SHA-256 校验失败（期望 {}，实际 {}），已自动清理损坏文件。",
                file_spec.filename,
                &file_spec.sha256[..12],
                &actual_sha256[..12]
            );
            logger::error("ocr", &msg);
            return Err(msg);
        }

        if target_path.exists() {
            let _ = fs::remove_file(&target_path);
        }
        fs::rename(&part_path, &target_path).map_err(|e| {
            let _ = fs::remove_file(&part_path);
            format!("保存模型文件失败（{}）：{e}", target_path.display())
        })?;

        completed_before = completed_before.saturating_add(file_spec.expected_bytes);
        logger::info(
            "ocr",
            format!(
                "文件 {} 下载并校验通过（{} 字节）",
                file_spec.filename, file_downloaded
            ),
        );
        on_progress(DownloadProgress {
            model_id: id,
            file_index: idx + 1,
            file_count,
            current_file_label: file_spec.label.to_string(),
            downloaded_bytes: completed_before.min(total_bytes),
            total_bytes,
        });
    }

    clear_cached_engine_if(id);
    logger::info("ocr", format!("OCR 模型 {} 下载完成，已就绪。", spec.name));
    Ok(())
}

fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<bool, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()) == expected_hex)
}

fn hex_lower(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

struct CachedOnnxEngine {
    id: OcrModelId,
    models_root: PathBuf,
    engine: Arc<OcrEngine>,
}

static ENGINE_CACHE: OnceLock<Mutex<Option<CachedOnnxEngine>>> = OnceLock::new();

fn engine_cache() -> &'static Mutex<Option<CachedOnnxEngine>> {
    ENGINE_CACHE.get_or_init(|| Mutex::new(None))
}

fn clear_cached_engine_if(id: OcrModelId) {
    if let Ok(mut guard) = engine_cache().lock() {
        if guard.as_ref().map(|c| c.id) == Some(id) {
            *guard = None;
        }
    }
}

/// Loads (or returns the cached) `pure_onnx_ocr::OcrEngine` for an external model.
pub fn load_onnx_engine(
    models_root: &Path,
    id: OcrModelId,
) -> Result<Arc<OcrEngine>, String> {
    if !id.is_external() {
        return Err("系统原生 OCR 不使用 ONNX 引擎".to_string());
    }

    if let Ok(guard) = engine_cache().lock() {
        if let Some(cached) = guard.as_ref() {
            if cached.id == id && cached.models_root == models_root {
                return Ok(Arc::clone(&cached.engine));
            }
        }
    }

    let dir = model_dir(models_root, id);
    let det_path = dir.join("det.onnx");
    let rec_path = dir.join("rec.onnx");
    let dict_path = dir.join("dict.txt");

    if !det_path.is_file() || !rec_path.is_file() || !dict_path.is_file() {
        return Err(format!(
            "模型 {} 文件缺失，请先下载模型（目录：{}）。",
            id.spec().name,
            dir.display()
        ));
    }

    let started = Instant::now();
    logger::info(
        "ocr",
        format!("正在初始化 {} ONNX 引擎（目录：{}）…", id.spec().name, dir.display()),
    );

    let engine = OcrEngineBuilder::new()
        .det_model_path(&det_path)
        .rec_model_path(&rec_path)
        .dictionary_path(&dict_path)
        .det_limit_side_len(960)
        .rec_batch_size(4)
        .inference_threads(2)
        .build()
        .map_err(|e| {
            let msg = format!("初始化 {} 失败：{e}", id.spec().name);
            logger::error("ocr", &msg);
            msg
        })?;

    let arc = Arc::new(engine);
    logger::info(
        "ocr",
        format!(
            "{} ONNX 引擎加载完成，耗时 {} ms",
            id.spec().name,
            started.elapsed().as_millis()
        ),
    );

    if let Ok(mut guard) = engine_cache().lock() {
        *guard = Some(CachedOnnxEngine {
            id,
            models_root: models_root.to_path_buf(),
            engine: Arc::clone(&arc),
        });
    }

    Ok(arc)
}

/// Runs pure-Rust PaddleOCR inference on RGBA or BGRA pixels and groups lines
/// into the same normalized `OcrLine` format used by the native platform OCRs.
pub fn recognize_with_onnx(
    engine: &OcrEngine,
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
) -> Result<Vec<OcrLine>, String> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || pixels.len() < expected {
        return Err("图像数据无效".to_string());
    }

    let mut rgb = vec![0u8; width as usize * height as usize * 3];
    if is_bgra {
        for (src, dst) in pixels[..expected]
            .chunks_exact(4)
            .zip(rgb.chunks_exact_mut(3))
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
    } else {
        for (src, dst) in pixels[..expected]
            .chunks_exact(4)
            .zip(rgb.chunks_exact_mut(3))
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }

    let rgb_img =
        RgbImage::from_raw(width, height, rgb).ok_or_else(|| "构造 RGB 图像失败".to_string())?;
    let dyn_img = DynamicImage::ImageRgb8(rgb_img);

    let results = engine
        .run_from_image(&dyn_img)
        .map_err(|e| format!("ONNX OCR 推理失败：{e}"))?;

    let w_f = width as f32;
    let h_f = height as f32;
    let mut raw_items = Vec::with_capacity(results.len());

    for item in results {
        let trimmed = item.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for pt in item.bounding_box.exterior().points() {
            min_x = min_x.min(pt.x());
            min_y = min_y.min(pt.y());
            max_x = max_x.max(pt.x());
            max_y = max_y.max(pt.y());
        }
        let bbox = if min_x.is_finite() && max_x > min_x && min_y.is_finite() && max_y > min_y {
            let x = (min_x as f32 / w_f).clamp(0.0, 1.0);
            let y = (min_y as f32 / h_f).clamp(0.0, 1.0);
            let rw = ((max_x - min_x) as f32 / w_f).clamp(0.001, 1.0 - x);
            let rh = ((max_y - min_y) as f32 / h_f).clamp(0.001, 1.0 - y);
            OcrBox {
                x,
                y,
                width: rw,
                height: rh,
            }
        } else {
            OcrBox {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 0.05,
            }
        };

        raw_items.push(OcrRawItem {
            text: trimmed.to_string(),
            confidence: item.confidence,
            bbox,
        });
    }

    Ok(group_ocr_lines(raw_items))
}

/// Convenience helper returning the default models directory under the launch directory.
pub fn default_models_dir() -> &'static Path {
    &app_paths::get().models_dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "live network download test; run with --ignored"]
    fn live_download_and_verify_v6_tiny() {
        let dir = std::env::temp_dir().join(format!(
            "teyvat-dub-dl-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cancel = AtomicBool::new(false);
        let mut last_pct = 0u32;
        download_model(&dir, OcrModelId::PpOcrV6Tiny, &cancel, |p| {
            last_pct = (p.fraction() * 100.0).round() as u32;
        })
        .expect("PP-OCRv6 Tiny download should succeed");
        assert!(is_model_installed(&dir, OcrModelId::PpOcrV6Tiny));
        assert_eq!(last_pct, 100);
        let _ = fs::remove_dir_all(&dir);
    }
}
