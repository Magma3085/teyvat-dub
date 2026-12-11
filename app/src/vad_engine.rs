use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tract_onnx::prelude::*;

use crate::app_paths;
use crate::logger;

pub const SILERO_VAD_URL: &str =
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx";
pub const SILERO_VAD_BYTES: u64 = 2_204_103;
pub const SILERO_VAD_SHA256: &str =
    "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";

const SILERO_SAMPLE_RATE: i64 = 16_000;
const CHUNK_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const EFFECTIVE_INPUT: usize = CHUNK_SAMPLES + CONTEXT_SAMPLES; // 576

pub type SileroRunnable = Arc<TypedRunnableModel>;

#[derive(Debug, Clone)]
pub struct VadDownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl VadDownloadProgress {
    pub fn fraction(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }
}

pub fn model_path_in(models_root: &Path) -> PathBuf {
    models_root.join("silero-vad").join("silero_vad.onnx")
}

pub fn default_model_path() -> PathBuf {
    model_path_in(&app_paths::get().models_dir)
}

pub fn is_installed(models_root: &Path) -> bool {
    let p = model_path_in(models_root);
    fs::metadata(&p)
        .map(|m| m.is_file() && m.len() > 100_000)
        .unwrap_or(false)
}

pub fn delete_model(models_root: &Path) -> Result<(), String> {
    clear_cached_plan();
    let dir = models_root.join("silero-vad");
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("删除 Silero VAD 失败：{e}"))?;
    }
    logger::info("vad", "已删除本地 Silero VAD 模型");
    Ok(())
}

pub fn download_model(
    models_root: &Path,
    cancel_flag: &AtomicBool,
    mut on_progress: impl FnMut(VadDownloadProgress),
) -> Result<(), String> {
    let target = model_path_in(models_root);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("无法创建 Silero VAD 目录：{e}"))?;
    }

    if target.is_file() && verify_sha256(&target, SILERO_VAD_SHA256).unwrap_or(false) {
        on_progress(VadDownloadProgress {
            downloaded_bytes: SILERO_VAD_BYTES,
            total_bytes: SILERO_VAD_BYTES,
        });
        return Ok(());
    }

    logger::info(
        "vad",
        format!("开始下载 Silero VAD v5 ONNX 到 {}", target.display()),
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

    let part_path = target.with_extension("onnx.part");
    let _ = fs::remove_file(&part_path);

    let response = agent
        .get(SILERO_VAD_URL)
        .header("User-Agent", "teyvat-dub/1.0")
        .call()
        .map_err(|e| {
            let msg = format!("下载 Silero VAD 失败：{e}");
            logger::error("vad", &msg);
            msg
        })?;

    let mut reader = response
        .into_body()
        .into_with_config()
        .limit(20 * 1024 * 1024)
        .reader();
    let mut out = File::create(&part_path)
        .map_err(|e| format!("无法创建临时文件：{e}"))?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 32 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_report = Instant::now();

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            drop(out);
            let _ = fs::remove_file(&part_path);
            return Err("已取消下载。".to_string());
        }
        let n = reader.read(&mut buf).map_err(|e| {
            let _ = fs::remove_file(&part_path);
            format!("读取 Silero VAD 网络流失败：{e}")
        })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| {
            let _ = fs::remove_file(&part_path);
            format!("写入 Silero VAD 失败：{e}")
        })?;
        hasher.update(&buf[..n]);
        downloaded = downloaded.saturating_add(n as u64);

        if last_report.elapsed() >= Duration::from_millis(80) {
            last_report = Instant::now();
            on_progress(VadDownloadProgress {
                downloaded_bytes: downloaded.min(SILERO_VAD_BYTES),
                total_bytes: SILERO_VAD_BYTES,
            });
        }
    }

    out.flush().map_err(|e| format!("刷新文件失败：{e}"))?;
    drop(out);

    let actual = hex_lower(&hasher.finalize());
    if actual != SILERO_VAD_SHA256 {
        let _ = fs::remove_file(&part_path);
        let msg = format!(
            "Silero VAD SHA-256 校验失败（期望 {}，实际 {}）",
            &SILERO_VAD_SHA256[..12],
            &actual[..12]
        );
        logger::error("vad", &msg);
        return Err(msg);
    }

    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&part_path, &target).map_err(|e| {
        let _ = fs::remove_file(&part_path);
        format!("保存 Silero VAD 失败：{e}")
    })?;

    clear_cached_plan();
    on_progress(VadDownloadProgress {
        downloaded_bytes: SILERO_VAD_BYTES,
        total_bytes: SILERO_VAD_BYTES,
    });
    logger::info("vad", "Silero VAD v5 下载并校验通过");
    Ok(())
}

static VAD_CACHE: OnceLock<Mutex<Option<(PathBuf, SileroRunnable)>>> = OnceLock::new();

fn vad_cache() -> &'static Mutex<Option<(PathBuf, SileroRunnable)>> {
    VAD_CACHE.get_or_init(|| Mutex::new(None))
}

fn clear_cached_plan() {
    if let Ok(mut g) = vad_cache().lock() {
        *g = None;
    }
}

pub fn load_or_get_plan(model_path: &Path) -> Result<SileroRunnable, String> {
    if let Ok(g) = vad_cache().lock() {
        if let Some((ref p, ref plan)) = *g {
            if p == model_path {
                return Ok(Arc::clone(plan));
            }
        }
    }

    let started = Instant::now();
    let model = tract_onnx::onnx()
        .model_for_path(model_path)
        .map_err(|e| format!("加载 Silero VAD ONNX 失败：{e}"))?
        .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, EFFECTIVE_INPUT)))
        .map_err(|e| format!("设置 VAD input 维度失败：{e}"))?
        .with_input_fact(1, InferenceFact::dt_shape(f32::datum_type(), tvec!(2, 1, 128)))
        .map_err(|e| format!("设置 VAD state 维度失败：{e}"))?
        .with_input_fact(2, InferenceFact::dt_shape(i64::datum_type(), &[] as &[usize]))
        .map_err(|e| format!("设置 VAD sr 维度失败：{e}"))?
        .into_optimized()
        .map_err(|e| format!("优化 Silero VAD 计算图失败：{e}"))?
        .into_runnable()
        .map_err(|e| format!("编译 Silero VAD 执行计划失败：{e}"))?;

    logger::info(
        "vad",
        format!(
            "Silero VAD ONNX 初始化完成，耗时 {} ms",
            started.elapsed().as_millis()
        ),
    );
    if let Ok(mut g) = vad_cache().lock() {
        *g = Some((model_path.to_path_buf(), Arc::clone(&model)));
    }
    Ok(model)
}

/// Runs Silero VAD v5 over a 16-bit mono PCM WAV file (any sample rate >= 8kHz),
/// returning per-32ms speech probabilities (`0.0..=1.0`).
pub fn compute_speech_probs_for_wav(
    model_path: &Path,
    wav_path: &Path,
) -> Result<(f64, Vec<f32>), String> {
    let plan = load_or_get_plan(model_path)?;
    let samples_16k = load_wav_mono_16k_f32(wav_path)?;
    if samples_16k.len() < CHUNK_SAMPLES {
        return Err("音频过短，无法运行 Silero VAD".to_string());
    }

    let mut state = Tensor::zero::<f32>(&[2, 1, 128]).map_err(|e| e.to_string())?;
    let sr = Tensor::from(SILERO_SAMPLE_RATE);
    let mut context = [0.0f32; CONTEXT_SAMPLES];
    let mut probs = Vec::with_capacity(samples_16k.len() / CHUNK_SAMPLES + 1);
    let mut input_buf = vec![0.0f32; EFFECTIVE_INPUT];

    for chunk in samples_16k.chunks(CHUNK_SAMPLES) {
        input_buf[..CONTEXT_SAMPLES].copy_from_slice(&context);
        let copy_len = chunk.len().min(CHUNK_SAMPLES);
        input_buf[CONTEXT_SAMPLES..CONTEXT_SAMPLES + copy_len].copy_from_slice(&chunk[..copy_len]);
        if copy_len < CHUNK_SAMPLES {
            input_buf[CONTEXT_SAMPLES + copy_len..].fill(0.0);
        }

        let input_tensor = tract_ndarray::Array2::from_shape_vec(
            (1, EFFECTIVE_INPUT),
            input_buf.clone(),
        )
        .map_err(|e| e.to_string())?
        .into_tensor();

        let outputs = plan
            .run(tvec!(input_tensor.into(), state.clone().into(), sr.clone().into()))
            .map_err(|e| format!("Silero VAD 推理失败：{e}"))?;

        let prob = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| e.to_string())?
            .iter()
            .next()
            .copied()
            .unwrap_or(0.0);
        probs.push(prob);

        state = outputs[1].clone().into_tensor();
        context.copy_from_slice(&input_buf[EFFECTIVE_INPUT - CONTEXT_SAMPLES..]);
    }

    Ok((CHUNK_SAMPLES as f64 / SILERO_SAMPLE_RATE as f64, probs))
}

fn load_wav_mono_16k_f32(wav_path: &Path) -> Result<Vec<f32>, String> {
    let mut file = File::open(wav_path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        return Err("无效 WAV 文件".to_string());
    }
    let src_rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap_or([0; 4])).max(8000);

    let mut pos = 12usize;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let data_end = (data_start + chunk_size).min(bytes.len());
        if chunk_id == b"data" {
            data_slice = &bytes[data_start..data_end];
            break;
        }
        pos = data_start + chunk_size + (chunk_size % 2);
    }

    let src_samples: Vec<f32> = data_slice
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)
        .collect();
    if src_samples.is_empty() {
        return Err("WAV 数据为空".to_string());
    }
    if src_rate == 16_000 {
        return Ok(src_samples);
    }

    // Fast linear resampling to 16kHz
    let ratio = src_rate as f64 / 16_000.0;
    let dst_len = ((src_samples.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(dst_len);
    for i in 0..dst_len {
        let src_pos = i as f64 * ratio;
        let idx0 = (src_pos.floor() as usize).min(src_samples.len() - 1);
        let idx1 = (idx0 + 1).min(src_samples.len() - 1);
        let frac = (src_pos - idx0 as f64) as f32;
        out.push(src_samples[idx0] * (1.0 - frac) + src_samples[idx1] * frac);
    }
    Ok(out)
}

fn verify_sha256(path: &Path, expected: &str) -> Result<bool, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 32 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()) == expected)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires scratch/silero_vad.onnx; run with --ignored"]
    fn silero_vad_runs_with_tract_onnx() {
        let path = Path::new("/Users/wangzh/.gemini/antigravity/brain/87e94d60-f999-47ae-bbb3-b64432b34ca5/scratch/silero_vad.onnx");
        let plan = load_or_get_plan(path).expect("Silero VAD should load in tract-onnx");
        let input = Tensor::zero::<f32>(&[1, EFFECTIVE_INPUT]).unwrap();
        let state = Tensor::zero::<f32>(&[2, 1, 128]).unwrap();
        let sr = Tensor::from(SILERO_SAMPLE_RATE);
        let out = plan
            .run(tvec!(input.into(), state.into(), sr.into()))
            .expect("Silero VAD inference should succeed");
        let p = out[0].to_plain_array_view::<f32>().unwrap()[[0, 0]];
        assert!((0.0..=1.0).contains(&p), "probability must be in [0, 1], got {p}");
        println!("Silence prob = {p:.5}");
    }
}
