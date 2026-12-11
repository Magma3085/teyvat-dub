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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_time_sec: Option<f64>,
    pub signatures: Vec<VoiceSignature>,
}

#[derive(Debug, Clone)]
pub struct LoadedVoiceEntry {
    pub id: String,
    pub file: String,
    pub path: PathBuf,
    pub order: Option<u32>,
    pub video_time_sec: Option<f64>,
    pub signatures: Vec<VoiceSignature>,
}

/// Asymmetric progression window centered around the last played entry order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderWindow {
    pub anchor: u32,
    pub back: u32,
    pub forward: u32,
}

impl OrderWindow {
    pub fn contains(self, order: u32) -> bool {
        let min_order = self.anchor.saturating_sub(self.back);
        let max_order = self.anchor.saturating_add(self.forward);
        order >= min_order && order <= max_order
    }

    /// Weighted distance preferring forward progression over backward jumps.
    pub fn weighted_distance(self, order: u32) -> u32 {
        if order >= self.anchor {
            order - self.anchor
        } else {
            (self.anchor - order).saturating_mul(2)
        }
    }
}

/// Infers a sequential playback order from a pack-relative audio filename,
/// e.g. `Genshin/packs/BV1UDyCzAEY8/audio/0279.mp3` -> Some(279)
/// or `audio/0012_ab34cd56.mp3` -> Some(12).
pub fn infer_order_from_file(relative_path: &str) -> Option<u32> {
    let file_name = relative_path.rsplit('/').next()?;
    let stem = file_name
        .strip_suffix(".mp3")
        .or_else(|| file_name.strip_suffix(".MP3"))
        .unwrap_or(file_name);
    let leading_digits: String = stem.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !leading_digits.is_empty() {
        return leading_digits.parse::<u32>().ok();
    }
    let trailing_digits: String = stem
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if !trailing_digits.is_empty() {
        return trailing_digits.parse::<u32>().ok();
    }
    None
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
    order: Option<u32>,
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
    order_by_id: HashMap<String, u32>,
    max_signature_len: usize,
}

impl VoiceMatcher {
    pub fn new(entries: &[LoadedVoiceEntry]) -> Self {
        let mut exact_by_digest: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut exact_by_digest_length: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
        let mut deletion_by_result: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
        let mut ngram_posting: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut ngram_sigs: Vec<NgramSignatureMeta> = Vec::new();
        let mut order_by_id: HashMap<String, u32> = HashMap::new();
        let mut max_signature_len = 0usize;

        for entry in entries {
            if let Some(order) = entry.order {
                order_by_id.insert(entry.id.clone(), order);
            }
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
                        order: entry.order,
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
            order_by_id,
            max_signature_len,
        }
    }

    /// Resolves a multi-identity tie using proximity to the active sequence
    /// cursor. Returns a unique winner only when at least one candidate lies
    /// inside `window` and the closest candidate strictly beats the runner-up.
    pub fn disambiguate_by_window(
        &self,
        identities: &BTreeSet<String>,
        window: OrderWindow,
    ) -> Option<String> {
        let mut in_window: Vec<(&str, u32)> = identities
            .iter()
            .filter_map(|id| {
                let order = *self.order_by_id.get(id)?;
                if window.contains(order) {
                    Some((id.as_str(), window.weighted_distance(order)))
                } else {
                    None
                }
            })
            .collect();
        if in_window.is_empty() {
            return None;
        }
        in_window.sort_by_key(|&(_, dist)| dist);
        if in_window.len() == 1 || in_window[0].1 < in_window[1].1 {
            Some(in_window[0].0.to_string())
        } else {
            None
        }
    }

    fn entry_in_window(&self, id: &str, window: Option<OrderWindow>) -> bool {
        match window {
            None => true,
            Some(w) => self
                .order_by_id
                .get(id)
                .map(|&order| w.contains(order))
                .unwrap_or(false),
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

    /// Tier-1 fuzzy lookup via 1-scalar deletion hashes.
    /// When `window` is `Some`, restricts hits to nearby entries and safely
    /// lowers the minimum candidate length from 7/8 down to 5 scalars.
    pub fn fuzzy_resolution_in_window(
        &self,
        normalized: &str,
        window: Option<OrderWindow>,
    ) -> MatchResolution {
        if normalized.is_empty() {
            return MatchResolution::None;
        }
        let chars: Vec<char> = normalized.chars().collect();
        let length = chars.len();
        let min_len = if window.is_some() { 5 } else { 7 };
        if length < min_len || length > self.max_signature_len + 1 {
            return MatchResolution::None;
        }

        let full_digest = text_normalizer::digest_normalized(normalized);
        let mut identities = BTreeSet::new();

        if let Some(ids) = self.deletion_by_result.get(&IndexKey {
            digest: full_digest,
            length,
        }) {
            for id in ids {
                if self.entry_in_window(id, window) {
                    identities.insert(id.clone());
                }
            }
        }

        let min_del_len = if window.is_some() { 5 } else { 8 };
        if length >= min_del_len {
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
                    for id in ids {
                        if self.entry_in_window(id, window) {
                            identities.insert(id.clone());
                        }
                    }
                }
                if let Some(ids) = self.deletion_by_result.get(&key) {
                    for id in ids {
                        if self.entry_in_window(id, window) {
                            identities.insert(id.clone());
                        }
                    }
                }
            }
        }

        resolution_for(&identities)
    }

    pub fn fuzzy_resolution(&self, normalized: &str) -> MatchResolution {
        self.fuzzy_resolution_in_window(normalized, None)
    }

    /// Tier-2 fuzzy lookup via 2-scalar deletions.
    /// In local window mode, starts at length >= 10; globally starts at >= 14.
    pub fn fuzzy_resolution_tier2_in_window(
        &self,
        normalized: &str,
        window: Option<OrderWindow>,
    ) -> MatchResolution {
        if normalized.is_empty() {
            return MatchResolution::None;
        }
        let chars: Vec<char> = normalized.chars().collect();
        let length = chars.len();
        let min_len = if window.is_some() { 10 } else { 14 };
        if length < min_len || length > self.max_signature_len + 2 {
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
                    for id in ids {
                        if self.entry_in_window(id, window) {
                            identities.insert(id.clone());
                        }
                    }
                }
                if let Some(ids) = self.deletion_by_result.get(&key) {
                    for id in ids {
                        if self.entry_in_window(id, window) {
                            identities.insert(id.clone());
                        }
                    }
                }
            }
        }

        resolution_for(&identities)
    }

    #[allow(dead_code)]
    pub fn fuzzy_resolution_tier2(&self, normalized: &str) -> MatchResolution {
        self.fuzzy_resolution_tier2_in_window(normalized, None)
    }

    /// Tier-3 4-gram shingle overlap lookup for packs that include `ngrams`.
    /// When `window` is `Some`, restricts search to nearby entries and uses a
    /// slightly more forgiving similarity threshold (still guarded by a clear
    /// minimum floor and runner-up margin to avoid mis-triggers on unindexed lines).
    pub fn ngram_resolution_in_window(
        &self,
        normalized: &str,
        window: Option<OrderWindow>,
    ) -> MatchResolution {
        if self.ngram_posting.is_empty() {
            return MatchResolution::None;
        }
        let query_grams = text_normalizer::ngram4_hashes_u64(normalized);
        let q_len = query_grams.len();
        let min_q_len = if window.is_some() { 3 } else { 4 };
        if q_len < min_q_len {
            return MatchResolution::None;
        }

        let mut hit_counts: HashMap<usize, usize> = HashMap::new();
        for gram in &query_grams {
            if let Some(postings) = self.ngram_posting.get(gram) {
                for &sig_idx in postings {
                    if let Some(w) = window {
                        let in_win = self.ngram_sigs[sig_idx]
                            .order
                            .map(|o| w.contains(o))
                            .unwrap_or(false);
                        if !in_win {
                            continue;
                        }
                    }
                    *hit_counts.entry(sig_idx).or_insert(0) += 1;
                }
            }
        }
        if hit_counts.is_empty() {
            return MatchResolution::None;
        }

        let is_local = window.is_some();
        let mut best_by_entry: HashMap<&str, (f64, usize)> = HashMap::new();
        for (sig_idx, hits) in hit_counts {
            let meta = &self.ngram_sigs[sig_idx];
            if meta.ngram_count == 0 {
                continue;
            }
            let min_hits = if is_local {
                3
            } else if meta.ngram_count <= 6 || q_len <= 6 {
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
            let strong_enough = if is_local {
                dice >= 0.40 || (precision.max(recall) >= 0.62 && dice >= 0.34)
            } else {
                dice >= 0.52 || (precision.max(recall) >= 0.72 && dice >= 0.44)
            };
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
        let min_dice_gap = if is_local { 0.10 } else { 0.14 };
        let min_hits_gap = if is_local { 1 } else { 2 };
        if top_dice >= second_dice + min_dice_gap && top_hits >= second_hits + min_hits_gap {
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
    pub fn ngram_resolution(&self, normalized: &str) -> MatchResolution {
        self.ngram_resolution_in_window(normalized, None)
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

    /// Returns a new `VoicePack` containing all existing entries plus `extra`
    /// (deduplicated by `id`, sorted by `order` / `video_time_sec`). Used by
    /// live Bilibili streaming parsing to hot-update the playback index.
    pub fn with_merged_entries(&self, extra: Vec<LoadedVoiceEntry>) -> Self {
        let mut by_id: HashMap<String, LoadedVoiceEntry> =
            HashMap::with_capacity(self.entries.len() + extra.len());
        for e in &self.entries {
            by_id.insert(e.id.clone(), e.clone());
        }
        for e in extra {
            by_id.insert(e.id.clone(), e);
        }
        let mut merged: Vec<LoadedVoiceEntry> = by_id.into_values().collect();
        merged.sort_by(|a, b| {
            let ta = a.video_time_sec.unwrap_or(f64::INFINITY);
            let tb = b.video_time_sec.unwrap_or(f64::INFINITY);
            ta.total_cmp(&tb)
                .then_with(|| a.order.cmp(&b.order))
                .then_with(|| a.id.cmp(&b.id))
        });
        Self::new(self.root_path.clone(), merged)
    }

    /// Exports current entries into a standard `PlayerIndex` (v2) suitable for
    /// persisting as `player-index.json`.
    pub fn to_player_index(&self) -> PlayerIndex {
        PlayerIndex {
            version: 2,
            entries: self
                .entries
                .iter()
                .map(|e| VoiceEntry {
                    id: e.id.clone(),
                    file: e.file.clone(),
                    order: e.order,
                    video_time_sec: e.video_time_sec,
                    signatures: e.signatures.clone(),
                })
                .collect(),
        }
    }
}
