use std::collections::BTreeSet;

use sha2::{Digest, Sha256};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

use crate::core::pack_model::VoiceSignature;

/// Text folding and hashing shared by the pack format and the runtime matcher.
///
/// Contract:
///   NFKC -> lowercase -> keep only letters (Lu/Ll/Lt/Lm/Lo) and numbers (Nd/Nl/No)
///   -> SHA-256 of UTF-8 -> first 16 bytes lowercase hex.
pub fn normalize(text: &str) -> String {
    let compatibility: String = text.nfkc().collect();
    let lowered = compatibility.to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    for ch in lowered.chars() {
        if is_retained_category(ch) {
            out.push(ch);
        }
    }
    out
}

fn is_retained_category(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

pub fn digest_normalized(normalized: &str) -> String {
    let hash = Sha256::digest(normalized.as_bytes());
    let mut hex = String::with_capacity(32);
    for byte in &hash[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

pub fn digest(text: &str) -> String {
    digest_normalized(&normalize(text))
}

pub fn scalar_count(text: &str) -> usize {
    text.chars().count()
}

pub fn is_lowercase_hex32(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 32 {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn is_lowercase_hex16(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 16 {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn parse_hex16_u64(value: &str) -> Option<u64> {
    if !is_lowercase_hex16(value) {
        return None;
    }
    u64::from_str_radix(value, 16).ok()
}

/// Computes deduplicated 4-character sliding-window 64-bit hashes (16-char
/// lowercase hex, first 8 bytes of SHA-256) for normalized text of >= 4 scalars.
pub fn ngram4_hashes_u64(normalized: &str) -> Vec<u64> {
    let chars: Vec<char> = normalized.chars().collect();
    if chars.len() < 4 {
        return Vec::new();
    }
    let mut set = BTreeSet::new();
    let mut buf = String::with_capacity(16);
    for window in chars.windows(4) {
        buf.clear();
        for &ch in window {
            buf.push(ch);
        }
        let hash = Sha256::digest(buf.as_bytes());
        let val = u64::from_be_bytes(hash[..8].try_into().unwrap());
        set.insert(val);
    }
    set.into_iter().collect()
}

pub fn ngram4_hashes_hex(normalized: &str) -> Vec<String> {
    ngram4_hashes_u64(normalized)
        .into_iter()
        .map(|v| format!("{v:016x}"))
        .collect()
}

/// Builds the signature for exactly one normalized text version.
/// Deletion hashes exist for strings of at least 8 Unicode scalars;
/// 4-gram shingle hashes exist for strings of at least 4 Unicode scalars.
pub fn make_signature(text: &str) -> VoiceSignature {
    let normalized = normalize(text);
    let chars: Vec<char> = normalized.chars().collect();
    let length = chars.len();
    let mut deletions = BTreeSet::new();
    if length >= 8 {
        let mut buf = String::with_capacity(normalized.len());
        for skip in 0..length {
            buf.clear();
            for (idx, &ch) in chars.iter().enumerate() {
                if idx != skip {
                    buf.push(ch);
                }
            }
            deletions.insert(digest_normalized(&buf));
        }
    }
    VoiceSignature {
        digest: digest_normalized(&normalized),
        length,
        deletions: deletions.into_iter().collect(),
        ngrams: ngram4_hashes_hex(&normalized),
    }
}
