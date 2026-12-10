#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceGateAction {
    None,
    Started(String),
    Interrupted(String),
    StoppedAfterMisses,
}

/// Pure playback gate:
/// - Two consecutive frames with the same match are required before starting.
/// - The same held line never restarts while visible.
/// - A stable different line interrupts current playback.
/// - Three consecutive misses stop and reset; single-frame unconfirmed noise
///   never resets the miss counter for a disappearing held line.
#[derive(Debug, Clone)]
pub struct VoiceGate {
    held_entry_id: Option<String>,
    candidate_entry_id: Option<String>,
    candidate_frames: usize,
    missed_frames: usize,
    miss_limit: usize,
}

impl Default for VoiceGate {
    fn default() -> Self {
        Self::with_miss_limit(Self::MISS_LIMIT)
    }
}

impl VoiceGate {
    pub const REQUIRED_FRAMES: usize = 2;
    pub const MISS_LIMIT: usize = 3;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_miss_limit(miss_limit: usize) -> Self {
        Self {
            held_entry_id: None,
            candidate_entry_id: None,
            candidate_frames: 0,
            missed_frames: 0,
            miss_limit: miss_limit.max(1),
        }
    }

    pub fn held_entry_id(&self) -> Option<&str> {
        self.held_entry_id.as_deref()
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.held_entry_id = None;
        self.candidate_entry_id = None;
        self.candidate_frames = 0;
        self.missed_frames = 0;
    }

    pub fn consume(&mut self, entry_id: Option<&str>) -> VoiceGateAction {
        self.consume_with_confirm(entry_id, Self::REQUIRED_FRAMES)
    }

    pub fn consume_with_confirm(
        &mut self,
        entry_id: Option<&str>,
        required_frames: usize,
    ) -> VoiceGateAction {
        let required = required_frames.max(1);
        if let Some(id) = entry_id {
            if self.held_entry_id.as_deref() == Some(id) {
                self.missed_frames = 0;
                self.candidate_entry_id = None;
                self.candidate_frames = 0;
                return VoiceGateAction::None;
            }

            if self.candidate_entry_id.as_deref() == Some(id) {
                self.candidate_frames += 1;
            } else {
                self.candidate_entry_id = Some(id.to_string());
                self.candidate_frames = 1;
            }

            if self.candidate_frames >= required {
                let had_held = self.held_entry_id.is_some();
                self.held_entry_id = Some(id.to_string());
                self.candidate_entry_id = None;
                self.candidate_frames = 0;
                self.missed_frames = 0;
                return if had_held {
                    VoiceGateAction::Interrupted(id.to_string())
                } else {
                    VoiceGateAction::Started(id.to_string())
                };
            }

            if self.held_entry_id.is_some() {
                self.missed_frames += 1;
                if self.missed_frames >= self.miss_limit {
                    self.held_entry_id = None;
                    self.missed_frames = 0;
                    return VoiceGateAction::StoppedAfterMisses;
                }
            }
            return VoiceGateAction::None;
        }

        self.candidate_entry_id = None;
        self.candidate_frames = 0;

        if self.held_entry_id.is_none() {
            self.missed_frames = 0;
            return VoiceGateAction::None;
        }

        self.missed_frames += 1;
        if self.missed_frames >= self.miss_limit {
            self.held_entry_id = None;
            self.missed_frames = 0;
            return VoiceGateAction::StoppedAfterMisses;
        }
        VoiceGateAction::None
    }
}
