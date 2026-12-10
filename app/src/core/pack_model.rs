use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::core::text_normalizer;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoiceSignature {
    pub digest: String,
    pub length: usize,
    pub deletions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ngrams: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerIndex {
    pub version: i32,
    pub entries: Vec<VoiceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceEntry {
    pub id: String,
    pub file: String,
    pub signatures: Vec<VoiceSignature>,
}

#[derive(Debug, Clone)]
pub struct LoadedVoiceEntry {
    pub id: String,
    pub file: String,
    pub path: PathBuf,
    pub signatures: Vec<VoiceSignature>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchResolution {
    None,
    Unique(String),
    Ambiguous(BTreeSet<String>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct IndexKey {
    digest: String,
    length: usize,
}

#[derive(Debug, Clone)]
struct NgramSignatureMeta {
    entry_id: String,
    ngram_count: usize,
}

/// Pure lookup logic. Never touches the filesystem and never picks a winner
/// when more than one identity is possible.
#[derive(Debug, Clone)]
pub struct VoiceMatcher {
    exact_by_digest: HashMap<String, BTreeSet<String>>,
    exact_by_digest_length: HashMap<IndexKey, BTreeSet<String>>,
    deletion_by_result: HashMap<IndexKey, BTreeSet<String>>,
    ngram_posting: HashMap<u64, Vec<usize>>,
    ngram_sigs: Vec<NgramSignatureMeta>,
    max_signature_len: usize,
}

impl VoiceMatcher {
    pub fn new(entries: &[LoadedVoiceEntry]) -> Self {
        let mut exact_by_digest: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut exact_by_digest_length: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
        let mut deletion_by_result: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
        let mut ngram_posting: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut ngram_sigs: Vec<NgramSignatureMeta> = Vec::new();
        let mut max_signature_len = 0usize;

        for entry in entries {
            for sig in &entry.signatures {
                max_signature_len = max_signature_len.max(sig.length);
                exact_by_digest
                    .entry(sig.digest.clone())
                    .or_default()
                    .insert(entry.id.clone());
                exact_by_digest_length
                    .entry(IndexKey {
                        digest: sig.digest.clone(),
                        length: sig.length,
                    })
                    .or_default()
                    .insert(entry.id.clone());
                if let Some(result_length) = sig.length.checked_sub(1) {
                    for deletion in &sig.deletions {
                        deletion_by_result
                            .entry(IndexKey {
                                digest: deletion.clone(),
                                length: result_length,
                            })
                            .or_default()
                            .insert(entry.id.clone());
                    }
                }
                if !sig.ngrams.is_empty() {
                    let sig_idx = ngram_sigs.len();
                    let mut parsed_count = 0usize;
                    for hex in &sig.ngrams {
                        if let Some(val) = text_normalizer::parse_hex16_u64(hex) {
                            ngram_posting.entry(val).or_default().push(sig_idx);
                            parsed_count += 1;
                        }
                    }
                    ngram_sigs.push(NgramSignatureMeta {
                        entry_id: entry.id.clone(),
                        ngram_count: parsed_count,
                    });
                }
            }
        }

        Self {
            exact_by_digest,
            exact_by_digest_length,
            deletion_by_result,
            ngram_posting,
            ngram_sigs,
            max_signature_len,
        }
    }

    pub fn exact_resolution(&self, normalized: &str) -> MatchResolution {
        if normalized.is_empty() {
            return MatchResolution::None;
        }
        let digest = text_normalizer::digest_normalized(normalized);
        match self.exact_by_digest.get(&digest) {
            Some(ids) => resolution_for(ids),
            None => MatchResolution::None,
        }
    }

    /// Tier-1 fuzzy lookup via 1-scalar deletion hashes:
    /// - For length == 7: checks only missing-1-scalar against length-8 references.
    /// - For length >= 8: covers one extra, one missing, one substituted scalar,
    ///   or one deletion + one insertion of equal length.
    pub fn fuzzy_resolution(&self, normalized: &str) -> MatchResolution {
        if normalized.is_empty() {
            return MatchResolution::None;
        }
        let chars: Vec<char> = normalized.chars().collect();
        let length = chars.len();
        if length < 7 || length > self.max_signature_len + 1 {
            return MatchResolution::None;
        }

        let full_digest = text_normalizer::digest_normalized(normalized);
        let mut identities = BTreeSet::new();

        // Candidate is missing one scalar: a longer reference (len >= 8) loses one scalar
        // and becomes the candidate full text.
        if let Some(ids) = self.deletion_by_result.get(&IndexKey {
            digest: full_digest,
            length,
        }) {
            identities.extend(ids.iter().cloned());
        }

        if length >= 8 {
            let mut candidate_deletions = HashSet::with_capacity(length);
            let mut buf = String::with_capacity(normalized.len());
            for skip in 0..length {
                buf.clear();
                for (idx, &ch) in chars.iter().enumerate() {
                    if idx != skip {
                        buf.push(ch);
                    }
                }
                candidate_deletions.insert(text_normalizer::digest_normalized(&buf));
            }

            for deletion_digest in candidate_deletions {
                let key = IndexKey {
                    digest: deletion_digest,
                    length: length - 1,
                };
                if let Some(ids) = self.exact_by_digest_length.get(&key) {
                    identities.extend(ids.iter().cloned());
                }
                if let Some(ids) = self.deletion_by_result.get(&key) {
                    identities.extend(ids.iter().cloned());
                }
            }
        }

        resolution_for(&identities)
    }

    /// Tier-2 fuzzy lookup for long OCR candidates (length >= 14):
    /// deletes two scalars from the candidate to recover from 2 extra noise
    /// characters (matching exact ref) or 1 extra + 1 substituted character
    /// (matching ref 1-deletion). Still requires a unique identity.
    pub fn fuzzy_resolution_tier2(&self, normalized: &str) -> MatchResolution {
        if normalized.is_empty() {
            return MatchResolution::None;
        }
        let chars: Vec<char> = normalized.chars().collect();
        let length = chars.len();
        if length < 14 || length > self.max_signature_len + 2 {
            return MatchResolution::None;
        }

        let target_len = length - 2;
        let mut seen = HashSet::with_capacity(length * (length - 1) / 2);
        let mut identities = BTreeSet::new();
        let mut buf = String::with_capacity(normalized.len());

        for skip_a in 0..length {
            for skip_b in (skip_a + 1)..length {
                buf.clear();
                for (idx, &ch) in chars.iter().enumerate() {
                    if idx != skip_a && idx != skip_b {
                        buf.push(ch);
                    }
                }
                let digest = text_normalizer::digest_normalized(&buf);
                if !seen.insert(digest.clone()) {
                    continue;
                }
                let key = IndexKey {
                    digest,
                    length: target_len,
                };
                if let Some(ids) = self.exact_by_digest_length.get(&key) {
                    identities.extend(ids.iter().cloned());
                }
                if let Some(ids) = self.deletion_by_result.get(&key) {
                    identities.extend(ids.iter().cloned());
                }
            }
        }

        resolution_for(&identities)
    }

    /// Tier-3 4-gram shingle overlap lookup for packs that include `ngrams`.
    /// Tolerates multiple missing, extra, or substituted OCR characters (e.g.
    /// dropped leading characters on bright backgrounds + trailing noise),
    /// while requiring a high Dice/overlap score and a clear margin over the
    /// runner-up to prevent false triggers.
    pub fn ngram_resolution(&self, normalized: &str) -> MatchResolution {
        if self.ngram_posting.is_empty() {
            return MatchResolution::None;
        }
        let query_grams = text_normalizer::ngram4_hashes_u64(normalized);
        let q_len = query_grams.len();
        if q_len < 4 {
            return MatchResolution::None;
        }

        let mut hit_counts: HashMap<usize, usize> = HashMap::new();
        for gram in &query_grams {
            if let Some(postings) = self.ngram_posting.get(gram) {
                for &sig_idx in postings {
                    *hit_counts.entry(sig_idx).or_insert(0) += 1;
                }
            }
        }
        if hit_counts.is_empty() {
            return MatchResolution::None;
        }

        // Aggregate best (dice_score, hits) per distinct entry_id.
        let mut best_by_entry: HashMap<&str, (f64, usize)> = HashMap::new();
        for (sig_idx, hits) in hit_counts {
            let meta = &self.ngram_sigs[sig_idx];
            if meta.ngram_count == 0 {
                continue;
            }
            let min_hits = if meta.ngram_count <= 6 || q_len <= 6 {
                3
            } else {
                4
            };
            if hits < min_hits {
                continue;
            }
            let dice = (2.0 * hits as f64) / ((q_len + meta.ngram_count) as f64);
            let precision = hits as f64 / q_len as f64;
            let recall = hits as f64 / meta.ngram_count as f64;
            let strong_enough =
                dice >= 0.52 || (precision.max(recall) >= 0.72 && dice >= 0.44);
            if !strong_enough {
                continue;
            }
            let entry = best_by_entry
                .entry(meta.entry_id.as_str())
                .or_insert((0.0, 0));
            if dice > entry.0 || (dice == entry.0 && hits > entry.1) {
                *entry = (dice, hits);
            }
        }

        if best_by_entry.is_empty() {
            return MatchResolution::None;
        }

        let mut ranked: Vec<(&str, f64, usize)> = best_by_entry
            .into_iter()
            .map(|(id, (dice, hits))| (id, dice, hits))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

        if ranked.len() == 1 {
            return MatchResolution::Unique(ranked[0].0.to_string());
        }

        let (top_id, top_dice, top_hits) = ranked[0];
        let (_, second_dice, second_hits) = ranked[1];
        if top_dice >= second_dice + 0.14 && top_hits >= second_hits + 2 {
            MatchResolution::Unique(top_id.to_string())
        } else {
            let conflicted: BTreeSet<String> = ranked
                .into_iter()
                .take(4)
                .map(|(id, _, _)| id.to_string())
                .collect();
            MatchResolution::Ambiguous(conflicted)
        }
    }

    #[allow(dead_code)]
    pub fn resolve(&self, normalized: &str) -> MatchResolution {
        let exact = self.exact_resolution(normalized);
        if exact != MatchResolution::None {
            return exact;
        }
        self.fuzzy_resolution(normalized)
    }
}

fn resolution_for(identities: &BTreeSet<String>) -> MatchResolution {
    match identities.len() {
        0 => MatchResolution::None,
        1 => MatchResolution::Unique(identities.iter().next().unwrap().clone()),
        _ => MatchResolution::Ambiguous(identities.clone()),
    }
}

#[derive(Debug, Clone)]
pub struct VoicePack {
    #[allow(dead_code)]
    pub root_path: PathBuf,
    pub entries: Vec<LoadedVoiceEntry>,
    pub matcher: VoiceMatcher,
    entry_by_id: HashMap<String, usize>,
}

impl VoicePack {
    pub fn new(root_path: PathBuf, entries: Vec<LoadedVoiceEntry>) -> Self {
        let matcher = VoiceMatcher::new(&entries);
        let mut entry_by_id = HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            entry_by_id.entry(entry.id.clone()).or_insert(idx);
        }
        Self {
            root_path,
            entries,
            matcher,
            entry_by_id,
        }
    }

    pub fn signature_count(&self) -> usize {
        self.entries.iter().map(|e| e.signatures.len()).sum()
    }

    pub fn entry(&self, id: &str) -> Option<&LoadedVoiceEntry> {
        self.entry_by_id.get(id).map(|&idx| &self.entries[idx])
    }
}
