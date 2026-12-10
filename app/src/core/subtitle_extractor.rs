use std::collections::{BTreeSet, HashMap, HashSet};

use crate::core::pack_model::{MatchResolution, OrderWindow, VoicePack};
use crate::core::text_normalizer;

const SPEAKER_DELIMITERS: [char; 5] = ['：', ':', '﹕', ';', '；'];
const SENTENCE_TERMINATORS: [char; 6] = ['。', '！', '？', '!', '?', '…'];

const UI_CONTROL_WORDS: &[&str] = &[
    "自动", "播放中", "回顾", "对话回顾", "隐藏", "跳过", "确认", "继续", "取消", "快进", "静音",
    "暂停", "auto", "skip", "play", "confirm", "cancel", "review", "hide",
];

const UI_KEY_TOKENS: &[&str] = &[
    "a", "b", "x", "y", "f", "l", "r", "ls", "rs", "lb", "rb", "lt", "rt", "l1", "l2", "l3",
    "r1", "r2", "r3", "esc", "tab", "space", "enter", "menu", "view", "options", "share",
];

/// Strips Genshin Impact HUD/UI noise from raw OCR lines before display or
/// matching:
/// - `UID: 123456789` watermarks (full line or inline suffix);
/// - Dialogue control prompts such as `自动`, `回顾`, `隐藏`, `X 自动`,
///   `A 确认`, `X 自动 A 确认`, `LS`, etc.
pub fn sanitize_ocr_lines(lines: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let stripped = strip_uid_segments(line);
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_ui_control_line(trimmed) {
            continue;
        }
        out.push(trimmed.to_string());
    }
    out
}

fn strip_uid_segments(line: &str) -> String {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut keep = String::with_capacity(line.len());
    let mut i = 0;

    while i < bytes.len() {
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"uid" {
            let mut j = i + 3;
            while j < bytes.len() {
                let ch = lower[j..].chars().next().unwrap();
                if ch.is_whitespace() || matches!(ch, ':' | '：' | '﹕' | '-' | '_' | '.') {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            let digits_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j - digits_start >= 5 {
                // Skip the entire `UID: 123456789` token.
                i = j;
                continue;
            }
        }
        let ch = line[i..].chars().next().unwrap();
        keep.push(ch);
        i += ch.len_utf8();
    }
    keep
}

fn is_ui_control_line(line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return true;
    }

    let mut saw_control_word = false;
    for token in &tokens {
        let norm = text_normalizer::normalize(token);
        if norm.is_empty() {
            continue;
        }
        if UI_CONTROL_WORDS.contains(&norm.as_str()) {
            saw_control_word = true;
            continue;
        }
        if UI_KEY_TOKENS.contains(&norm.as_str()) {
            continue;
        }
        // Handle glued key+word tokens like "X自动", "A确认", "LS静音".
        if is_glued_ui_control(&norm) {
            saw_control_word = true;
            continue;
        }
        // Any non-UI substantive word means this line carries real content.
        return false;
    }

    if saw_control_word {
        return true;
    }

    // Also drop lines consisting exclusively of button labels like "LS" / "X A".
    let full_norm = text_normalizer::normalize(line);
    if full_norm.is_empty() {
        return true;
    }
    tokens.iter().all(|t| {
        let n = text_normalizer::normalize(t);
        n.is_empty() || UI_KEY_TOKENS.contains(&n.as_str())
    })
}

fn is_glued_ui_control(norm: &str) -> bool {
    let mut remaining = norm;
    let mut matched_word = false;
    while !remaining.is_empty() {
        if let Some(word) = UI_CONTROL_WORDS
            .iter()
            .find(|&&w| remaining.starts_with(w))
        {
            remaining = &remaining[word.len()..];
            matched_word = true;
            continue;
        }
        if let Some(key) = UI_KEY_TOKENS.iter().find(|&&k| remaining.starts_with(k)) {
            remaining = &remaining[key.len()..];
            continue;
        }
        return false;
    }
    matched_word
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleCandidate {
    pub text: String,
    pub normalized: String,
}

pub fn candidates_from_lines(lines: &[String]) -> Vec<SubtitleCandidate> {
    let sanitized = sanitize_ocr_lines(lines);
    let cleaned: Vec<&str> = sanitized.iter().map(|s| s.as_str()).collect();
    if cleaned.is_empty() {
        return Vec::new();
    }

    let mut raw_candidates = Vec::new();
    collect_line_variants(&cleaned, &mut raw_candidates);

    // Genshin displays a small diamond continue prompt below dialogue text
    // that OCR frequently reads as an isolated trailing line like "0", "O", or "v".
    // Also tolerate up to two short trailing noise lines or trailing noise glued
    // right after sentence-ending punctuation (e.g. "公的刺客吗。 0").
    if cleaned.len() >= 2 {
        let last = cleaned[cleaned.len() - 1];
        let last_norm = text_normalizer::normalize(last);
        let last_scalars = text_normalizer::scalar_count(&last_norm);
        if last_scalars <= 2 && !contains_sentence_terminator(last) {
            let without_last = &cleaned[..cleaned.len() - 1];
            collect_line_variants(without_last, &mut raw_candidates);
        }
    }

    // For every generated candidate, also emit a variant that strips 1-2 stray
    // characters glued after the final sentence terminator (e.g. "。 0").
    let base_len = raw_candidates.len();
    for idx in 0..base_len {
        if let Some(trimmed) = strip_trailing_post_punctuation_noise(&raw_candidates[idx]) {
            raw_candidates.push(trimmed);
        }
    }

    let mut seen = HashSet::new();
    let mut result = Vec::with_capacity(raw_candidates.len());
    for raw in raw_candidates {
        let normalized = text_normalizer::normalize(&raw);
        if normalized.is_empty() || !seen.insert(normalized.clone()) {
            continue;
        }
        result.push(SubtitleCandidate {
            text: raw,
            normalized,
        });
    }

    result.sort_by(|left, right| {
        let left_len = text_normalizer::scalar_count(&left.normalized);
        let right_len = text_normalizer::scalar_count(&right.normalized);
        right_len
            .cmp(&left_len)
            .then_with(|| left.text.cmp(&right.text))
    });

    result
}

fn collect_line_variants(lines: &[&str], out: &mut Vec<String>) {
    if lines.is_empty() {
        return;
    }
    out.push(lines.join("\n"));

    if let Some(&first) = lines.first() {
        if let Some(delim_idx) = first.find(SPEAKER_DELIMITERS) {
            let prefix = first[..delim_idx].trim();
            let delim_char = first[delim_idx..].chars().next().unwrap();
            let body = first[delim_idx + delim_char.len_utf8()..].trim();
            let prefix_scalars = text_normalizer::scalar_count(prefix);
            let prefix_looks_like_speaker =
                !prefix.is_empty() && prefix_scalars <= 24 && !contains_sentence_terminator(prefix);
            if prefix_looks_like_speaker {
                let mut stripped_body = body;
                if let Some(rep_idx) = stripped_body.find(SPEAKER_DELIMITERS) {
                    let rep_prefix = stripped_body[..rep_idx].trim();
                    if rep_prefix == prefix {
                        let rep_char = stripped_body[rep_idx..].chars().next().unwrap();
                        stripped_body = stripped_body[rep_idx + rep_char.len_utf8()..].trim();
                    }
                }
                let mut pieces: Vec<&str> = Vec::new();
                if !stripped_body.is_empty() {
                    pieces.push(stripped_body);
                }
                pieces.extend_from_slice(&lines[1..]);
                if !pieces.is_empty() {
                    out.push(pieces.join("\n"));
                }
            }
        }
    }

    if lines.len() >= 2 {
        let first = lines[0];
        let first_normalized = text_normalizer::normalize(first);
        let rest = lines[1..].join("\n");
        let rest_normalized = text_normalizer::normalize(&rest);
        let first_scalars = text_normalizer::scalar_count(&first_normalized);
        let separate_speaker = !first_normalized.is_empty()
            && first_scalars <= 16
            && !rest_normalized.is_empty()
            && !contains_sentence_terminator(first);
        if separate_speaker {
            out.push(rest);
        }
    }

    // Genshin NPCs often have a 2-line header: speaker name + title
    // (e.g. "莎别夏" / "「熔炉石窖」老板" / dialogue body).
    if lines.len() >= 3 {
        let l0_norm = text_normalizer::normalize(lines[0]);
        let l1_norm = text_normalizer::normalize(lines[1]);
        let rest = lines[2..].join("\n");
        let rest_norm = text_normalizer::normalize(&rest);
        let header_looks_like_speaker_and_title = !l0_norm.is_empty()
            && !l1_norm.is_empty()
            && text_normalizer::scalar_count(&l0_norm) <= 16
            && text_normalizer::scalar_count(&l1_norm) <= 18
            && !contains_sentence_terminator(lines[0])
            && !contains_sentence_terminator(lines[1])
            && !rest_norm.is_empty();
        if header_looks_like_speaker_and_title {
            out.push(rest);
        }
    }
}

fn contains_sentence_terminator(text: &str) -> bool {
    text.contains(SENTENCE_TERMINATORS)
}

fn strip_trailing_post_punctuation_noise(text: &str) -> Option<String> {
    let last_term_idx = text.rfind(SENTENCE_TERMINATORS)?;
    let term_char = text[last_term_idx..].chars().next()?;
    let after = &text[last_term_idx + term_char.len_utf8()..];
    let after_norm = text_normalizer::normalize(after);
    let after_len = text_normalizer::scalar_count(&after_norm);
    if after_len >= 1 && after_len <= 2 {
        let before = text[..last_term_idx + term_char.len_utf8()].trim();
        if !text_normalizer::normalize(before).is_empty() {
            return Some(before.to_string());
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleMatchKind {
    Exact,
    Fuzzy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleMatch {
    pub entry_id: String,
    #[allow(dead_code)]
    pub matched_text: String,
    pub kind: SubtitleMatchKind,
    /// Normalized scalar length of the winning candidate.
    pub normalized_length: usize,
    /// True when the match came from local-window proximity disambiguation or
    /// local-window relaxed thresholds.
    pub used_local_window: bool,
}

impl SubtitleMatch {
    /// Clean unambiguous exact matches on >= 6 scalars have negligible
    /// false-positive risk and can trigger playback on the very first frame.
    /// Short lines, fuzzy matches, and cursor-disambiguated ties wait 2 frames.
    pub fn required_confirm_frames(&self) -> usize {
        if self.kind == SubtitleMatchKind::Exact
            && !self.used_local_window
            && self.normalized_length >= 6
        {
            1
        } else {
            2
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubtitleResolution {
    Matched(SubtitleMatch),
    NoMatch,
    Ambiguous(BTreeSet<String>),
}

pub fn resolve_subtitle(lines: &[String], pack: &VoicePack) -> SubtitleResolution {
    resolve_subtitle_with_cursor(lines, pack, None)
}

/// Three-stage matcher combining global exact authority, local sequence-window
/// relaxed tolerance, and global strict fallback:
///   1. Global exact match (ties disambiguated by cursor window [-10, +50]).
///   2. Local window [-5, +25] relaxed fuzzy (1-diff >=5, 2-diff >=10, 4-gram >=0.40).
///   3. Global strict fuzzy fallback (1-diff >=7/8, 2-diff >=14, 4-gram >=0.52),
///      with ties disambiguated by cursor window [-10, +50].
pub fn resolve_subtitle_with_cursor(
    lines: &[String],
    pack: &VoicePack,
    cursor: Option<u32>,
) -> SubtitleResolution {
    let candidates = candidates_from_lines(lines);
    if candidates.is_empty() {
        return SubtitleResolution::NoMatch;
    }

    let disambig_window = cursor.map(|anchor| OrderWindow {
        anchor,
        back: 10,
        forward: 50,
    });

    // Stage 1: Global Exact digest match (highest authority).
    if let Some(res) = evaluate_tier(
        &candidates,
        pack,
        SubtitleMatchKind::Exact,
        disambig_window,
        false,
        |c| pack.matcher.exact_resolution(&c.normalized),
    ) {
        return res;
    }

    // Stage 2: Local sequence window relaxed fuzzy (only when cursor is anchored).
    if let Some(anchor) = cursor {
        let local = OrderWindow {
            anchor,
            back: 5,
            forward: 25,
        };
        if let Some(res) = evaluate_tier(
            &candidates,
            pack,
            SubtitleMatchKind::Fuzzy,
            Some(local),
            true,
            |c| pack.matcher.fuzzy_resolution_in_window(&c.normalized, Some(local)),
        ) {
            return res;
        }
        if let Some(res) = evaluate_tier(
            &candidates,
            pack,
            SubtitleMatchKind::Fuzzy,
            Some(local),
            true,
            |c| {
                pack.matcher
                    .fuzzy_resolution_tier2_in_window(&c.normalized, Some(local))
            },
        ) {
            return res;
        }
        if let Some(res) = evaluate_tier(
            &candidates,
            pack,
            SubtitleMatchKind::Fuzzy,
            Some(local),
            true,
            |c| {
                pack.matcher
                    .ngram_resolution_in_window(&c.normalized, Some(local))
            },
        ) {
            return res;
        }
    }

    // Stage 3: Global strict fuzzy fallback (initial anchor or large branch jump).
    if let Some(res) = evaluate_tier(
        &candidates,
        pack,
        SubtitleMatchKind::Fuzzy,
        disambig_window,
        false,
        |c| pack.matcher.fuzzy_resolution(&c.normalized),
    ) {
        return res;
    }
    if let Some(res) = evaluate_tier(
        &candidates,
        pack,
        SubtitleMatchKind::Fuzzy,
        disambig_window,
        false,
        |c| pack.matcher.fuzzy_resolution_tier2_in_window(&c.normalized, None),
    ) {
        return res;
    }
    if let Some(res) = evaluate_tier(
        &candidates,
        pack,
        SubtitleMatchKind::Fuzzy,
        disambig_window,
        false,
        |c| pack.matcher.ngram_resolution_in_window(&c.normalized, None),
    ) {
        return res;
    }

    SubtitleResolution::NoMatch
}

fn evaluate_tier(
    candidates: &[SubtitleCandidate],
    pack: &VoicePack,
    kind: SubtitleMatchKind,
    disambig_window: Option<OrderWindow>,
    in_local_window: bool,
    mut lookup: impl FnMut(&SubtitleCandidate) -> MatchResolution,
) -> Option<SubtitleResolution> {
    let mut identities = BTreeSet::new();
    let mut meta_by_id: HashMap<String, (String, usize)> = HashMap::new();

    for candidate in candidates {
        let len = text_normalizer::scalar_count(&candidate.normalized);
        match lookup(candidate) {
            MatchResolution::Unique(id) => {
                meta_by_id
                    .entry(id.clone())
                    .or_insert_with(|| (candidate.text.clone(), len));
                identities.insert(id);
            }
            MatchResolution::Ambiguous(ids) => {
                for id in ids {
                    meta_by_id
                        .entry(id.clone())
                        .or_insert_with(|| (candidate.text.clone(), len));
                    identities.insert(id);
                }
            }
            MatchResolution::None => {}
        }
    }

    if identities.len() == 1 {
        let id = identities.iter().next().unwrap();
        if let Some(entry) = pack.entry(id) {
            let (matched_text, normalized_length) = meta_by_id.remove(id).unwrap_or_else(|| {
                (
                    candidates[0].text.clone(),
                    text_normalizer::scalar_count(&candidates[0].normalized),
                )
            });
            return Some(SubtitleResolution::Matched(SubtitleMatch {
                entry_id: entry.id.clone(),
                matched_text,
                kind,
                normalized_length,
                used_local_window: in_local_window,
            }));
        }
    }
    if identities.len() > 1 {
        if let Some(window) = disambig_window {
            if let Some(winner_id) = pack.matcher.disambiguate_by_window(&identities, window) {
                if let Some(entry) = pack.entry(&winner_id) {
                    let (matched_text, normalized_length) =
                        meta_by_id.remove(&winner_id).unwrap_or_else(|| {
                            (
                                candidates[0].text.clone(),
                                text_normalizer::scalar_count(&candidates[0].normalized),
                            )
                        });
                    return Some(SubtitleResolution::Matched(SubtitleMatch {
                        entry_id: entry.id.clone(),
                        matched_text,
                        kind,
                        normalized_length,
                        used_local_window: true,
                    }));
                }
            }
        }
        return Some(SubtitleResolution::Ambiguous(identities));
    }
    None
}
