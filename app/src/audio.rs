use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink};

pub struct VoiceAudioPlayer {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    sink: Option<Sink>,
    current_file: Option<String>,
    last_played: Option<(PathBuf, String)>,
    volume: f32,
}

impl VoiceAudioPlayer {
    pub fn new() -> Self {
        Self {
            _stream: None,
            handle: None,
            sink: None,
            current_file: None,
            last_played: None,
            volume: 1.0,
        }
    }

    pub fn set_volume(&mut self, volume: f32) {
        let clamped = volume.clamp(0.0, 2.0);
        self.volume = clamped;
        if let Some(sink) = self.sink.as_ref() {
            sink.set_volume(clamped);
        }
    }

    fn ensure_output(&mut self) -> Result<&OutputStreamHandle, String> {
        if self.handle.is_none() {
            let (stream, handle) = OutputStream::try_default()
                .map_err(|e| format!("无法初始化音频输出设备：{e}"))?;
            self._stream = Some(stream);
            self.handle = Some(handle);
        }
        Ok(self.handle.as_ref().unwrap())
    }

    pub fn play(&mut self, path: &Path, relative_path: &str) -> Result<(), String> {
        self.stop();

        let file = File::open(path)
            .map_err(|e| format!("无法打开本地 MP3（{relative_path}）：{e}"))?;
        let source = Decoder::new(BufReader::new(file))
            .map_err(|e| format!("无法解码本地 MP3（{relative_path}）：{e}"))?;

        let handle = self.ensure_output()?;
        let sink = Sink::try_new(handle)
            .map_err(|e| format!("无法创建音频播放通道（{relative_path}）：{e}"))?;
        sink.set_volume(self.volume);
        sink.append(source);
        sink.play();

        self.sink = Some(sink);
        self.current_file = Some(relative_path.to_string());
        self.last_played = Some((path.to_path_buf(), relative_path.to_string()));
        Ok(())
    }

    pub fn replay_last(&mut self) -> Result<Option<String>, String> {
        let Some((path, rel)) = self.last_played.clone() else {
            return Ok(None);
        };
        self.play(&path, &rel)?;
        Ok(Some(rel))
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
        self.current_file = None;
    }

    pub fn is_playing(&self) -> bool {
        self.sink.as_ref().map(|s| !s.empty()).unwrap_or(false)
    }

    /// Returns `true` exactly once when the active voice clip finishes playing
    /// naturally (not stopped or interrupted). Consumes the finished sink.
    pub fn take_finished(&mut self) -> bool {
        if let Some(sink) = self.sink.as_ref() {
            if sink.empty() {
                self.sink = None;
                self.current_file = None;
                return true;
            }
        }
        false
    }

    #[allow(dead_code)]
    pub fn current_file(&self) -> Option<&str> {
        self.current_file.as_deref()
    }
}

impl Default for VoiceAudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VoiceAudioPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}
