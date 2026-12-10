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
    raw_candidates.push(cleaned.join("\n"));

    if let Some(&first) = cleaned.first() {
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
                pieces.extend_from_slice(&cleaned[1..]);
                if !pieces.is_empty() {
                    raw_candidates.push(pieces.join("\n"));
                }
            }
        }
    }

    if cleaned.len() >= 2 {
        let first = cleaned[0];
        let first_normalized = text_normalizer::normalize(first);
        let rest = cleaned[1..].join("\n");
        let rest_normalized = text_normalizer::normalize(&rest);
        let first_scalars = text_normalizer::scalar_count(&first_normalized);
        let separate_speaker = !first_normalized.is_empty()
            && first_scalars <= 16
            && !rest_normalized.is_empty()
            && !contains_sentence_terminator(first);
        if separate_speaker {
            raw_candidates.push(rest);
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

fn contains_sentence_terminator(text: &str) -> bool {
    text.contains(SENTENCE_TERMINATORS)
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

    let mut exact_identities = BTreeSet::new();
    let mut exact_text_by_id: HashMap<String, String> = HashMap::new();
    for candidate in &candidates {
        match pack.matcher.exact_resolution(&candidate.normalized) {
            MatchResolution::Unique(id) => {
                exact_text_by_id
                    .entry(id.clone())
                    .or_insert_with(|| candidate.text.clone());
                exact_identities.insert(id);
            }
            MatchResolution::Ambiguous(ids) => {
                for id in ids {
                    exact_text_by_id
                        .entry(id.clone())
                        .or_insert_with(|| candidate.text.clone());
                    exact_identities.insert(id);
                }
            }
            MatchResolution::None => {}
        }
    }

    if exact_identities.len() == 1 {
        let id = exact_identities.iter().next().unwrap();
        if let Some(entry) = pack.entry(id) {
            return SubtitleResolution::Matched(SubtitleMatch {
                entry_id: entry.id.clone(),
                matched_text: exact_text_by_id
                    .remove(id)
                    .unwrap_or_else(|| candidates[0].text.clone()),
                kind: SubtitleMatchKind::Exact,
            });
        }
    }
    if exact_identities.len() > 1 {
        return SubtitleResolution::Ambiguous(exact_identities);
    }

    let mut fuzzy_identities = BTreeSet::new();
    let mut fuzzy_text_by_id: HashMap<String, String> = HashMap::new();
    for candidate in &candidates {
        match pack.matcher.fuzzy_resolution(&candidate.normalized) {
            MatchResolution::Unique(id) => {
                fuzzy_text_by_id
                    .entry(id.clone())
                    .or_insert_with(|| candidate.text.clone());
                fuzzy_identities.insert(id);
            }
            MatchResolution::Ambiguous(ids) => {
                for id in ids {
                    fuzzy_text_by_id
                        .entry(id.clone())
                        .or_insert_with(|| candidate.text.clone());
                    fuzzy_identities.insert(id);
                }
            }
            MatchResolution::None => {}
        }
    }

    if fuzzy_identities.len() == 1 {
        let id = fuzzy_identities.iter().next().unwrap();
        if let Some(entry) = pack.entry(id) {
            return SubtitleResolution::Matched(SubtitleMatch {
                entry_id: entry.id.clone(),
                matched_text: fuzzy_text_by_id
                    .remove(id)
                    .unwrap_or_else(|| candidates[0].text.clone()),
                kind: SubtitleMatchKind::Fuzzy,
            });
        }
    }
    if fuzzy_identities.len() > 1 {
        return SubtitleResolution::Ambiguous(fuzzy_identities);
    }

    SubtitleResolution::NoMatch
}
