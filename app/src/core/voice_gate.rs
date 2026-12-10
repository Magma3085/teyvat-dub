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
#[derive(Debug, Clone, Default)]
pub struct VoiceGate {
    held_entry_id: Option<String>,
    candidate_entry_id: Option<String>,
    candidate_frames: usize,
    missed_frames: usize,
}

impl VoiceGate {
    pub const REQUIRED_FRAMES: usize = 2;
    pub const MISS_LIMIT: usize = 3;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn held_entry_id(&self) -> Option<&str> {
        self.held_entry_id.as_deref()
    }

    pub fn reset(&mut self) {
        self.held_entry_id = None;
        self.candidate_entry_id = None;
        self.candidate_frames = 0;
        self.missed_frames = 0;
    }

    pub fn consume(&mut self, entry_id: Option<&str>) -> VoiceGateAction {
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

            if self.candidate_frames >= Self::REQUIRED_FRAMES {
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
                if self.missed_frames >= Self::MISS_LIMIT {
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
        if self.missed_frames >= Self::MISS_LIMIT {
            self.held_entry_id = None;
            self.missed_frames = 0;
            return VoiceGateAction::StoppedAfterMisses;
        }
        VoiceGateAction::None
    }
}
