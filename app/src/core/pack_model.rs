use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::core::text_normalizer;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoiceSignature {
    pub digest: String,
    pub length: usize,
    pub deletions: Vec<String>,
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

/// Pure lookup logic. Never touches the filesystem and never picks a winner
/// when more than one identity is possible.
#[derive(Debug, Clone)]
pub struct VoiceMatcher {
    exact_by_digest: HashMap<String, BTreeSet<String>>,
    exact_by_digest_length: HashMap<IndexKey, BTreeSet<String>>,
    deletion_by_result: HashMap<IndexKey, BTreeSet<String>>,
    max_signature_len: usize,
}

impl VoiceMatcher {
    pub fn new(entries: &[LoadedVoiceEntry]) -> Self {
        let mut exact_by_digest: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut exact_by_digest_length: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
        let mut deletion_by_result: HashMap<IndexKey, BTreeSet<String>> = HashMap::new();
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
            }
        }

        Self {
            exact_by_digest,
            exact_by_digest_length,
            deletion_by_result,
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
