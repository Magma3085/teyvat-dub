use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::core::pack_model::{infer_order_from_file, LoadedVoiceEntry, PlayerIndex, VoicePack};
use crate::core::text_normalizer;

pub const INDEX_FILE_NAME: &str = "player-index.json";

#[derive(Debug, Clone)]
pub enum PackValidationError {
    RootNotDirectory(String),
    IndexMissing(String),
    IndexEscapes(String),
    ReadFailed(String),
    InvalidJson(String),
    UnsupportedVersion(i32),
    InvalidEntry { index: usize, message: String },
}

impl fmt::Display for PackValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RootNotDirectory(p) => write!(f, "提取包目录不存在或不是文件夹：{p}"),
            Self::IndexMissing(p) => write!(f, "提取包根目录缺少 player-index.json：{p}"),
            Self::IndexEscapes(p) => {
                write!(f, "player-index.json 通过符号链接越出提取包目录：{p}")
            }
            Self::ReadFailed(d) => write!(f, "读取提取包失败：{d}"),
            Self::InvalidJson(d) => write!(f, "player-index.json 格式错误：{d}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "不支持的 player-index.json 版本：{v}（需要 1 或 2）")
            }
            Self::InvalidEntry { index, message } => {
                write!(f, "player-index.json 第 {} 个条目无效：{message}", index + 1)
            }
        }
    }
}

impl std::error::Error for PackValidationError {}

pub fn load_voice_pack(root: &Path) -> Result<VoicePack, PackValidationError> {
    let meta = fs::metadata(root)
        .map_err(|_| PackValidationError::RootNotDirectory(root.display().to_string()))?;
    if !meta.is_dir() {
        return Err(PackValidationError::RootNotDirectory(
            root.display().to_string(),
        ));
    }

    let canonical_root = fs::canonicalize(root)
        .map_err(|e| PackValidationError::ReadFailed(e.to_string()))?;

    let index_path = canonical_root.join(INDEX_FILE_NAME);
    if !index_path.exists() {
        return Err(PackValidationError::IndexMissing(
            index_path.display().to_string(),
        ));
    }

    let resolved_index = fs::canonicalize(&index_path)
        .map_err(|e| PackValidationError::ReadFailed(e.to_string()))?;
    if !resolved_index.starts_with(&canonical_root) {
        return Err(PackValidationError::IndexEscapes(
            resolved_index.display().to_string(),
        ));
    }

    let data = fs::read(&resolved_index)
        .map_err(|e| PackValidationError::ReadFailed(e.to_string()))?;
    let index: PlayerIndex = serde_json::from_slice(&data)
        .map_err(|e| PackValidationError::InvalidJson(e.to_string()))?;

    if index.version != 1 && index.version != 2 {
        return Err(PackValidationError::UnsupportedVersion(index.version));
    }

    let mut seen_ids = HashSet::with_capacity(index.entries.len());
    let mut loaded_entries = Vec::with_capacity(index.entries.len());

    for (entry_index, entry) in index.entries.into_iter().enumerate() {
        let fail = |msg: String| PackValidationError::InvalidEntry {
            index: entry_index,
            message: msg,
        };

        if !text_normalizer::is_lowercase_hex32(&entry.id) {
            return Err(fail(format!(
                "id 必须是 32 位小写十六进制 MD5（实际：{}）",
                entry.id
            )));
        }
        if !seen_ids.insert(entry.id.clone()) {
            return Err(fail(format!("id 重复：{}", entry.id)));
        }
        validate_relative_mp3_path(&entry.file, entry_index)?;

        if entry.signatures.is_empty() {
            return Err(fail("signatures 不能为空".to_string()));
        }
        for (sig_index, sig) in entry.signatures.iter().enumerate() {
            if !text_normalizer::is_lowercase_hex32(&sig.digest) {
                return Err(fail(format!(
                    "signatures[{sig_index}].digest 必须是 32 位小写十六进制"
                )));
            }
            if sig.length < 1 {
                return Err(fail(format!("signatures[{sig_index}].length 必须大于 0")));
            }
            if sig.length < 8 && !sig.deletions.is_empty() {
                return Err(fail(format!(
                    "signatures[{sig_index}] 长度小于 8 时 deletions 必须为空"
                )));
            }
            if sig.deletions.len() > sig.length {
                return Err(fail(format!(
                    "signatures[{sig_index}].deletions 数量不能超过 length"
                )));
            }
            let mut unique_deletions = HashSet::with_capacity(sig.deletions.len());
            for deletion in &sig.deletions {
                if !text_normalizer::is_lowercase_hex32(deletion) {
                    return Err(fail(format!(
                        "signatures[{sig_index}].deletions 含非法的 32 位小写十六进制"
                    )));
                }
                if !unique_deletions.insert(deletion.as_str()) {
                    return Err(fail(format!(
                        "signatures[{sig_index}].deletions 未去重"
                    )));
                }
            }
            let mut unique_ngrams = HashSet::with_capacity(sig.ngrams.len());
            for gram in &sig.ngrams {
                if !text_normalizer::is_lowercase_hex16(gram) {
                    return Err(fail(format!(
                        "signatures[{sig_index}].ngrams 含非法的 16 位小写十六进制"
                    )));
                }
                if !unique_ngrams.insert(gram.as_str()) {
                    return Err(fail(format!(
                        "signatures[{sig_index}].ngrams 未去重"
                    )));
                }
            }
        }

        let resolved_file = resolve_file(&entry.file, &canonical_root, entry_index)?;
        let order = entry.order.or_else(|| infer_order_from_file(&entry.file));
        loaded_entries.push(LoadedVoiceEntry {
            id: entry.id,
            file: entry.file,
            path: resolved_file,
            order,
            video_time_sec: entry.video_time_sec,
            signatures: entry.signatures,
        });
    }

    Ok(VoicePack::new(canonical_root, loaded_entries))
}

fn validate_relative_mp3_path(path: &str, index: usize) -> Result<(), PackValidationError> {
    let fail = |msg: String| PackValidationError::InvalidEntry {
        index,
        message: msg,
    };

    if path.is_empty() {
        return Err(fail("file 不能为空".to_string()));
    }
    if path.contains('\0') {
        return Err(fail("file 不能包含 NUL".to_string()));
    }
    if path.starts_with('/') || path.starts_with('\\') || path.contains('\\') {
        return Err(fail(format!(
            "file 必须是使用 / 分隔的相对路径：{path}"
        )));
    }
    // Reject Windows drive-letter paths like "C:foo.mp3".
    if path.as_bytes().get(1) == Some(&b':') {
        return Err(fail(format!("file 不能包含盘符：{path}")));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(fail(format!(
                "file 含空路径段、. 或 ..，拒绝越界路径：{path}"
            )));
        }
    }
    if !path.to_ascii_lowercase().ends_with(".mp3") {
        return Err(fail(format!("仅支持本地 MP3：{path}")));
    }
    Ok(())
}

fn resolve_file(
    relative_path: &str,
    canonical_root: &Path,
    entry_index: usize,
) -> Result<PathBuf, PackValidationError> {
    let mut joined = canonical_root.to_path_buf();
    for segment in relative_path.split('/') {
        joined.push(segment);
    }

    let resolved = fs::canonicalize(&joined).map_err(|_| PackValidationError::InvalidEntry {
        index: entry_index,
        message: format!("引用的本地音频不存在或无法访问：{relative_path}"),
    })?;

    if !resolved.starts_with(canonical_root) {
        return Err(PackValidationError::InvalidEntry {
            index: entry_index,
            message: format!("file 通过符号链接越出提取包目录：{relative_path}"),
        });
    }

    let meta = fs::metadata(&resolved).map_err(|_| PackValidationError::InvalidEntry {
        index: entry_index,
        message: format!("引用的本地音频不存在或不是文件：{relative_path}"),
    })?;
    if !meta.is_file() {
        return Err(PackValidationError::InvalidEntry {
            index: entry_index,
            message: format!("引用的本地音频不是普通文件：{relative_path}"),
        });
    }

    Ok(resolved)
}
