use std::collections::{BTreeSet, HashMap, HashSet};

use crate::core::pack_model::{MatchResolution, VoicePack};
use crate::core::text_normalizer;

const SPEAKER_DELIMITERS: [char; 5] = ['：', ':', '﹕', ';', '；'];
const SENTENCE_TERMINATORS: [char; 6] = ['。', '！', '？', '!', '?', '…'];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleCandidate {
    pub text: String,
    pub normalized: String,
}

pub fn candidates_from_lines(lines: &[String]) -> Vec<SubtitleCandidate> {
    let cleaned: Vec<&str> = lines
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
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
}

impl SubtitleMatch {
    /// Clean exact matches on >= 6 scalars have negligible false-positive risk
    /// and can trigger playback on the very first frame instead of waiting a
    /// full extra poll cycle.
    pub fn required_confirm_frames(&self) -> usize {
        if self.kind == SubtitleMatchKind::Exact && self.normalized_length >= 6 {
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
    let candidates = candidates_from_lines(lines);
    if candidates.is_empty() {
        return SubtitleResolution::NoMatch;
    }

    // Tier 0: Exact digest match
    if let Some(res) = evaluate_tier(&candidates, pack, SubtitleMatchKind::Exact, |c| {
        pack.matcher.exact_resolution(&c.normalized)
    }) {
        return res;
    }

    // Tier 1: 1-diff fuzzy match
    if let Some(res) = evaluate_tier(&candidates, pack, SubtitleMatchKind::Fuzzy, |c| {
        pack.matcher.fuzzy_resolution(&c.normalized)
    }) {
        return res;
    }

    // Tier 2: 2-diff fuzzy match for long candidates (>= 14 scalars)
    if let Some(res) = evaluate_tier(&candidates, pack, SubtitleMatchKind::Fuzzy, |c| {
        pack.matcher.fuzzy_resolution_tier2(&c.normalized)
    }) {
        return res;
    }

    // Tier 3: 4-gram shingle overlap match (for v2 / ngram-enabled packs)
    if let Some(res) = evaluate_tier(&candidates, pack, SubtitleMatchKind::Fuzzy, |c| {
        pack.matcher.ngram_resolution(&c.normalized)
    }) {
        return res;
    }

    SubtitleResolution::NoMatch
}

fn evaluate_tier(
    candidates: &[SubtitleCandidate],
    pack: &VoicePack,
    kind: SubtitleMatchKind,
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
            let (matched_text, normalized_length) = meta_by_id
                .remove(id)
                .unwrap_or_else(|| {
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
            }));
        }
    }
    if identities.len() > 1 {
        return Some(SubtitleResolution::Ambiguous(identities));
    }
    None
}
