//! Real-time WebSocket meeting transcription worker.
//!
//! Opens one WebSocket connection per active audio track (`System` = Them,
//! `Microphone` = You), streams live PCM16 audio frames, applies echo
//! suppression and speaker naming, and writes `transcript.rolling.ndjson`
//! incrementally so live captions appear with low latency.

use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use color_eyre::eyre::{Result, eyre};
use tungstenite::Message;

use crate::app_settings::{MeetingCloudTranscriptionSettings, StreamingProtocol};
use crate::dictation::StreamingResampler;
use crate::net::ws::{self, WsStream};
use crate::transcription::models::TranscriptionSelection;
use crate::transcription::remote::secrets::{CustomSecrets, load_meeting_secret, redact_secrets};

use super::super::echo::EchoEnvelope;
use super::super::entry::WordTiming;
use super::super::speakers::{LiveCarryover, LiveNames};
use super::super::{AudioPacket, MeetingSource, TranscriptEntry, set_owner_only};
use super::remote::MeetingChunkModel;
use super::streaming_protocol::{
    CommitDetector, INPUT_RATE, ServerEvent, build_headers, build_ws_url, commit_message,
    deepgram_close, deepgram_keepalive, encode_audio_json, f32_to_pcm16_le, parse_server_message,
    session_init_message,
};
use super::{
    ERROR_FILE, ROLLING_FILE, RollingCoverage, RollingLine, RollingOutcome, TrackTranscript,
    join_timed_entries, samples_ms, source_index,
};

const READ_TIMEOUT: Duration = Duration::from_millis(20);
const FRAME_SAMPLES: usize = INPUT_RATE / 10; // 100 ms chunks
const SNAPSHOT_THROTTLE: Duration = Duration::from_millis(250);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(8);
const SESSION_ROTATE_AGE: Duration = Duration::from_secs(55 * 60);
const MAX_RECONNECTS: usize = 3;

struct StreamTrack {
    source: MeetingSource,
    origin_ms: u64,
    session_audio_origin_ms: u64,
    resampler: StreamingResampler,
    sample_rate: u32,
    fed_samples: usize,
    utterance_start_ms: Option<u64>,
    pending_pcm: Vec<f32>,
    socket: Option<WsStream>,
    session_started: Option<Instant>,
    session_ready: bool,
    awaiting_commit: bool,
    commit_sent_at: Option<Instant>,
    reconnects: usize,
    failed: bool,
    last_sent: Instant,
    commit_detector: CommitDetector,
    partial_text: String,
    transcript: TrackTranscript,
}

impl StreamTrack {
    fn new(source: MeetingSource, origin_ms: u64, sample_rate: u32) -> Result<Self> {
        let resampler = StreamingResampler::new(sample_rate).map_err(|error| eyre!(error))?;
        Ok(Self {
            source,
            origin_ms,
            session_audio_origin_ms: origin_ms,
            resampler,
            sample_rate,
            fed_samples: 0,
            utterance_start_ms: None,
            pending_pcm: Vec::new(),
            socket: None,
            session_started: None,
            session_ready: false,
            awaiting_commit: false,
            commit_sent_at: None,
            reconnects: 0,
            failed: false,
            last_sent: Instant::now(),
            commit_detector: CommitDetector::default(),
            partial_text: String::new(),
            transcript: TrackTranscript::new(source, origin_ms),
        })
    }

    fn current_ms(&self) -> u64 {
        self.origin_ms + samples_ms(self.fed_samples)
    }

    fn ensure_connected(
        &mut self,
        url: &str,
        protocol: StreamingProtocol,
        model: &str,
        language: &str,
        headers: &[(String, String)],
        secrets: &CustomSecrets,
    ) -> Result<()> {
        if self.socket.is_some() {
            return Ok(());
        }
        let mut socket = ws::connect(url, headers, READ_TIMEOUT)
            .map_err(|error| eyre!(redact_secrets(&error, secrets)))?;
        if let Some(init) = session_init_message(protocol, model, language) {
            socket
                .send(Message::Text(init.into()))
                .map_err(|error| eyre!(redact_secrets(&error.to_string(), secrets)))?;
            self.session_ready = false;
        } else {
            self.session_ready = true;
        }
        self.socket = Some(socket);
        self.session_started = Some(Instant::now());
        self.session_audio_origin_ms = self.current_ms();
        self.awaiting_commit = false;
        self.commit_sent_at = None;
        self.last_sent = Instant::now();
        Ok(())
    }

    fn flush_partial(&mut self) {
        let trimmed = self.partial_text.trim().to_owned();
        if !trimmed.is_empty() {
            let end_ms = self.current_ms().max(self.origin_ms + 1);
            let start_ms = self
                .utterance_start_ms
                .take()
                .unwrap_or(end_ms.saturating_sub(500));
            let final_end = end_ms.max(start_ms + 1);
            self.transcript.entries.push(TranscriptEntry::new(
                self.source,
                start_ms,
                final_end,
                trimmed,
            ));
            self.transcript.entry_words.push(Vec::new());
            self.transcript.settled_ms = self.transcript.settled_ms.max(final_end);
        }
        self.partial_text.clear();
        self.utterance_start_ms = None;
    }

    fn disconnect(&mut self) {
        self.flush_partial();
        if let Some(mut socket) = self.socket.take() {
            let _ = socket.close(None);
        }
        self.session_started = None;
        self.session_ready = false;
        self.utterance_start_ms = None;
        self.awaiting_commit = false;
        self.commit_sent_at = None;
    }

    fn flush_audio(
        &mut self,
        protocol: StreamingProtocol,
        secrets: &CustomSecrets,
    ) -> Result<bool> {
        let mut dirty = false;
        while self.pending_pcm.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending_pcm.drain(..FRAME_SAMPLES).collect();
            if self.send_frame(protocol, &frame, secrets)? {
                dirty = true;
            }
        }
        Ok(dirty)
    }

    fn send_frame(
        &mut self,
        protocol: StreamingProtocol,
        frame: &[f32],
        secrets: &CustomSecrets,
    ) -> Result<bool> {
        let Some(socket) = self.socket.as_mut() else {
            return Ok(false);
        };
        let msg = match protocol {
            StreamingProtocol::DeepgramLive => Message::Binary(f32_to_pcm16_le(frame).into()),
            StreamingProtocol::AzureMaiRealtime | StreamingProtocol::OpenaiRealtime => {
                Message::Text(encode_audio_json(protocol, frame).into())
            }
        };
        socket
            .send(msg)
            .map_err(|error| eyre!(redact_secrets(&error.to_string(), secrets)))?;
        self.last_sent = Instant::now();

        if protocol == StreamingProtocol::AzureMaiRealtime {
            let commit_now = self.commit_detector.push(frame);
            if commit_now {
                socket
                    .send(Message::Text(commit_message().into()))
                    .map_err(|error| eyre!(redact_secrets(&error.to_string(), secrets)))?;
                self.awaiting_commit = true;
                self.commit_sent_at = Some(Instant::now());
            } else if self
                .session_started
                .is_some_and(|start| start.elapsed() >= SESSION_ROTATE_AGE)
                && !self.commit_detector.has_pending_speech()
                && (!self.awaiting_commit
                    || self
                        .commit_sent_at
                        .is_some_and(|at| at.elapsed() >= Duration::from_secs(5)))
            {
                // Rotate proactively before Azure's 1-hour session limit.
                self.disconnect();
            }
        }
        Ok(false)
    }

    fn poll_events(&mut self, protocol: StreamingProtocol) -> Result<bool> {
        let mut dirty = false;
        while let Some(socket) = self.socket.as_mut() {
            match socket.read() {
                Ok(Message::Text(text)) => {
                    match self.handle_event(parse_server_message(protocol, &text)) {
                        Ok(true) => dirty = true,
                        Ok(false) => {}
                        Err(error) => {
                            self.disconnect();
                            return Err(error);
                        }
                    }
                }
                Ok(Message::Close(_)) => {
                    self.disconnect();
                    return Err(eyre!("streaming server closed the connection"));
                }
                Ok(_) => {}
                Err(error) if ws::is_timeout(&error) => break,
                Err(error) => {
                    self.disconnect();
                    return Err(eyre!("streaming connection error: {error}"));
                }
            }
        }
        Ok(dirty)
    }

    fn handle_event(&mut self, event: ServerEvent) -> Result<bool> {
        match event {
            ServerEvent::SessionReady => {
                self.session_ready = true;
                Ok(false)
            }
            ServerEvent::Delta(delta) => {
                if self.utterance_start_ms.is_none() {
                    self.utterance_start_ms = Some(self.current_ms());
                }
                self.partial_text.push_str(&delta);
                Ok(true)
            }
            ServerEvent::Interim(text) => {
                if self.utterance_start_ms.is_none() {
                    self.utterance_start_ms = Some(self.current_ms());
                }
                self.partial_text = text;
                Ok(true)
            }
            ServerEvent::Final { text, words } => {
                self.awaiting_commit = false;
                self.commit_sent_at = None;
                let end_ms = self.current_ms().max(self.origin_ms + 1);
                let start_ms = self
                    .utterance_start_ms
                    .take()
                    .unwrap_or_else(|| end_ms.saturating_sub(1_000))
                    .min(end_ms.saturating_sub(1));
                let word_origin = self.session_audio_origin_ms;
                let entry_words: Vec<WordTiming> = words
                    .into_iter()
                    .map(|word| {
                        let w_start = word_origin + word.start_ms.max(0) as u64;
                        let w_end = (word_origin + word.end_ms.max(0) as u64).max(w_start);
                        WordTiming {
                            start_ms: w_start,
                            end_ms: w_end,
                            text: word.text,
                        }
                    })
                    .collect();
                let final_start = entry_words.first().map_or(start_ms, |w| w.start_ms);
                let final_end = entry_words
                    .last()
                    .map_or(end_ms, |w| w.end_ms.max(final_start + 1));
                self.transcript.entries.push(TranscriptEntry::new(
                    self.source,
                    final_start,
                    final_end,
                    text,
                ));
                self.transcript.entry_words.push(entry_words);
                self.transcript.settled_ms = self.transcript.settled_ms.max(final_end);
                self.partial_text.clear();
                Ok(true)
            }
            ServerEvent::Error(message) => Err(eyre!("{message}")),
            ServerEvent::Ignore => Ok(false),
        }
    }

    fn finish_stream(&mut self, protocol: StreamingProtocol, secrets: &CustomSecrets) {
        if !self.pending_pcm.is_empty() {
            let tail = std::mem::take(&mut self.pending_pcm);
            let _ = self.send_frame(protocol, &tail, secrets);
        }
        if let Some(socket) = self.socket.as_mut() {
            match protocol {
                StreamingProtocol::AzureMaiRealtime | StreamingProtocol::OpenaiRealtime => {
                    let _ = socket.send(Message::Text(commit_message().into()));
                }
                StreamingProtocol::DeepgramLive => {
                    let _ = socket.send(Message::Text(deepgram_close().into()));
                }
            }
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && self.socket.is_some() {
            if self.poll_events(protocol).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        self.flush_partial();
        self.disconnect();
    }
}

/// Runs real-time WebSocket streaming transcription for a meeting recording.
pub(super) fn run_streaming(
    directory: &Path,
    selection: &TranscriptionSelection,
    settings: MeetingCloudTranscriptionSettings,
    secrets: Option<CustomSecrets>,
    receiver: Receiver<AudioPacket>,
    names: LiveNames,
) -> (RollingOutcome, LiveCarryover) {
    let secrets = match secrets {
        Some(secrets) => secrets,
        None => match load_meeting_secret(&settings.streaming_protocol.secret_slot()) {
            Ok(secrets) => secrets,
            Err(error) => {
                persist_stream_error(directory, &error);
                return empty_outcome(selection, names, error);
            }
        },
    };
    let url = match build_ws_url(&settings) {
        Ok(url) => url,
        Err(error) => {
            persist_stream_error(directory, &error);
            return empty_outcome(selection, names, error);
        }
    };
    let protocol = settings.streaming_protocol;
    let model = settings.effective_streaming_model();
    let language = settings.streaming_language.clone();
    let headers = build_headers(protocol, &secrets);

    let mut tracks: [Option<StreamTrack>; 2] = [None, None];
    let mut envelope = EchoEnvelope::default();
    let mut names = names;
    let mut dirty = false;
    let mut last_snapshot = Instant::now() - SNAPSHOT_THROTTLE;
    let mut last_error: Option<String> = None;

    let handle_packet = |packet: AudioPacket,
                         tracks: &mut [Option<StreamTrack>; 2],
                         envelope: &mut EchoEnvelope| {
        let index = source_index(packet.source);
        let track = match tracks[index].as_mut() {
            Some(track) => track,
            None => {
                match StreamTrack::new(packet.source, packet.arrival_us / 1_000, packet.sample_rate)
                {
                    Ok(created) => tracks[index].insert(created),
                    Err(error) => {
                        persist_stream_error(directory, &format!("{error:#}"));
                        return;
                    }
                }
            }
        };
        if track.failed || track.sample_rate != packet.sample_rate {
            return;
        }
        let samples = track.resampler.push(&packet.samples);
        envelope.push(
            packet.source,
            track.origin_ms + samples_ms(track.fed_samples),
            &samples,
            INPUT_RATE as u32,
        );
        track.fed_samples += samples.len();
        track.pending_pcm.extend_from_slice(&samples);
    };

    loop {
        let mut disconnected = false;
        loop {
            match receiver.try_recv() {
                Ok(packet) => handle_packet(packet, &mut tracks, &mut envelope),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        for track in tracks.iter_mut().flatten() {
            if track.failed {
                continue;
            }
            if track.socket.is_none() {
                match track.ensure_connected(&url, protocol, &model, &language, &headers, &secrets)
                {
                    Ok(()) => track.reconnects = 0,
                    Err(error) => {
                        track.reconnects += 1;
                        let detail = redact_secrets(&format!("{error:#}"), &secrets);
                        tracing::warn!(source = ?track.source, error = %detail, "streaming connect failed");
                        if track.reconnects > MAX_RECONNECTS {
                            track.failed = true;
                            last_error = Some(detail.clone());
                            persist_stream_error(directory, &detail);
                        } else {
                            thread::sleep(Duration::from_secs(1 << (track.reconnects - 1)));
                        }
                        continue;
                    }
                }
            }
            if let Err(error) = track.flush_audio(protocol, &secrets) {
                let detail = redact_secrets(&format!("{error:#}"), &secrets);
                tracing::warn!(source = ?track.source, error = %detail, "streaming send failed");
                track.disconnect();
                track.reconnects += 1;
                if track.reconnects > MAX_RECONNECTS {
                    track.failed = true;
                    last_error = Some(detail.clone());
                    persist_stream_error(directory, &detail);
                }
                continue;
            }
            if protocol == StreamingProtocol::DeepgramLive
                && track.last_sent.elapsed() >= KEEPALIVE_INTERVAL
                && let Some(socket) = track.socket.as_mut()
            {
                let _ = socket.send(Message::Text(deepgram_keepalive().into()));
                track.last_sent = Instant::now();
            }
            match track.poll_events(protocol) {
                Ok(true) => dirty = true,
                Ok(false) => {}
                Err(error) => {
                    let detail = redact_secrets(&format!("{error:#}"), &secrets);
                    tracing::warn!(source = ?track.source, error = %detail, "streaming read failed");
                    track.reconnects += 1;
                    if track.reconnects > MAX_RECONNECTS {
                        track.failed = true;
                        last_error = Some(detail.clone());
                        persist_stream_error(directory, &detail);
                    }
                }
            }
        }
        if dirty && last_snapshot.elapsed() >= SNAPSHOT_THROTTLE {
            write_streaming_snapshot(directory, &tracks, &envelope, &mut names);
            dirty = false;
            last_snapshot = Instant::now();
        }
        if disconnected || crate::desktop::process_exit::quitting() {
            break;
        }
        match receiver.recv_timeout(Duration::from_millis(50)) {
            Ok(packet) => handle_packet(packet, &mut tracks, &mut envelope),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }

    for track in tracks.iter_mut().flatten() {
        track.finish_stream(protocol, &secrets);
    }
    write_streaming_snapshot(directory, &tracks, &envelope, &mut names);
    let any_succeeded = tracks
        .iter()
        .flatten()
        .any(|t| !t.failed || !t.transcript.entries.is_empty());
    let origin_ms = tracks
        .iter()
        .flatten()
        .map(|t| t.origin_ms)
        .min()
        .unwrap_or(0);
    let [system, microphone] = tracks;
    let outcome_tracks = if any_succeeded {
        [
            Some(
                system
                    .map(|t| t.transcript)
                    .unwrap_or_else(|| TrackTranscript::new(MeetingSource::System, origin_ms)),
            ),
            Some(
                microphone
                    .map(|t| t.transcript)
                    .unwrap_or_else(|| TrackTranscript::new(MeetingSource::Microphone, origin_ms)),
            ),
        ]
    } else {
        [None, None]
    };
    let outcome = RollingOutcome {
        tracks: outcome_tracks,
        envelope,
        model: MeetingChunkModel::Unavailable(last_error.unwrap_or_else(|| {
            if any_succeeded {
                "streaming session completed".into()
            } else {
                "real-time streaming transcription failed".into()
            }
        })),
    };
    let _ = selection;
    (outcome, names.finish())
}

fn empty_outcome(
    _selection: &TranscriptionSelection,
    names: LiveNames,
    reason: String,
) -> (RollingOutcome, LiveCarryover) {
    (
        RollingOutcome {
            tracks: [None, None],
            envelope: EchoEnvelope::default(),
            model: MeetingChunkModel::Unavailable(reason),
        },
        names.finish(),
    )
}

fn write_streaming_snapshot(
    directory: &Path,
    tracks: &[Option<StreamTrack>; 2],
    envelope: &EchoEnvelope,
    names: &mut LiveNames,
) {
    let origin_ms = tracks
        .iter()
        .flatten()
        .map(|track| track.origin_ms)
        .min()
        .unwrap_or(0);
    let mut pairs = Vec::new();
    for track in tracks.iter().flatten() {
        for (idx, entry) in track.transcript.entries.iter().enumerate() {
            let words = track
                .transcript
                .entry_words
                .get(idx)
                .cloned()
                .unwrap_or_default();
            pairs.push((entry.clone(), words));
        }
        let partial = track.partial_text.trim();
        if !partial.is_empty() {
            let end_ms = track.current_ms().max(track.origin_ms + 1);
            let start_ms = track
                .utterance_start_ms
                .unwrap_or_else(|| end_ms.saturating_sub(500))
                .min(end_ms.saturating_sub(1));
            pairs.push((
                TranscriptEntry::new(track.source, start_ms, end_ms, partial.to_owned()),
                Vec::new(),
            ));
        }
    }
    let (entries, words, _) = join_timed_entries(pairs, origin_ms, envelope);
    let named = names.name_timed(directory, entries, &words);
    let covered_ms = RollingCoverage {
        system: tracks[0].as_ref().map(|t| t.current_ms()),
        microphone: tracks[1].as_ref().map(|t| t.current_ms()),
    };
    let rolling_path = directory.join(ROLLING_FILE);
    let temporary = directory.join(format!("{ROLLING_FILE}.tmp"));
    let written = (|| -> Result<()> {
        let mut file = BufWriter::new(File::create(&temporary)?);
        set_owner_only(&temporary, false)?;
        serde_json::to_writer(&mut file, &RollingLine::Coverage { covered_ms })?;
        file.write_all(b"\n")?;
        for entry in &named {
            serde_json::to_writer(&mut file, entry)?;
            file.write_all(b"\n")?;
        }
        file.flush()?;
        Ok(())
    })();
    if let Err(error) = written
        .and_then(|()| crate::durable::rename_atomic(&temporary, &rolling_path).map_err(Into::into))
    {
        let _ = fs::remove_file(&temporary);
        tracing::warn!(%error, "could not write streaming meeting transcript");
    }
}

fn persist_stream_error(directory: &Path, message: &str) {
    let path = directory.join(ERROR_FILE);
    if fs::write(&path, format!("{message}\n")).is_ok() {
        let _ = set_owner_only(&path, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;

    #[test]
    fn streams_azure_mai_realtime_into_rolling_snapshot() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            ws.send(Message::Text(r#"{"type":"session.created"}"#.into()))
                .unwrap();
            let update = ws.read().unwrap().into_text().unwrap();
            assert!(update.contains(r#""turn_detection":null"#), "{update}");
            let mut saw_append = false;
            let mut saw_commit = false;
            for _ in 0..20 {
                match ws.read() {
                    Ok(Message::Text(msg)) => {
                        if msg.contains("input_audio_buffer.append") {
                            saw_append = true;
                        }
                        if msg.contains("input_audio_buffer.commit") {
                            saw_commit = true;
                            ws.send(Message::Text(
                                r#"{"type":"conversation.item.input_audio_transcription.delta","delta":"Testing"}"#.into(),
                            ))
                            .unwrap();
                            ws.send(Message::Text(
                                r#"{"type":"conversation.item.input_audio_transcription.completed","transcript":"Testing real-time Azure."}"#.into(),
                            ))
                            .unwrap();
                            break;
                        }
                    }
                    _ => break,
                }
            }
            assert!(saw_append, "client must append PCM16 audio");
            assert!(saw_commit, "client must commit audio on stop");
            let _ = ws.close(None);
        });

        let dir = std::env::temp_dir().join(format!(
            "hex-stream-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let settings = MeetingCloudTranscriptionSettings {
            streaming_protocol: StreamingProtocol::AzureMaiRealtime,
            streaming_url: format!("ws://{addr}/mai/v1/realtime"),
            streaming_model: "mai-2-streaming".into(),
            ..Default::default()
        };
        let secrets = CustomSecrets::with_api_key("az-stream-secret");
        let (tx, rx) = mpsc::sync_channel(8);
        tx.send(AudioPacket {
            source: MeetingSource::System,
            pts_us: Some(0),
            arrival_us: 0,
            position: 0,
            sample_rate: 16_000,
            samples: vec![0.2_f32; 3_200],
            resumed: false,
        })
        .unwrap();
        drop(tx);

        let (outcome, _) = run_streaming(
            &dir,
            &TranscriptionSelection::default(),
            settings,
            Some(secrets),
            rx,
            LiveNames::default(),
        );
        server.join().unwrap();
        let system = outcome.tracks[0].as_ref().expect("system track must exist");
        assert_eq!(system.entries.len(), 1);
        assert_eq!(system.entries[0].text, "Testing real-time Azure.");
        let snapshot = fs::read_to_string(dir.join(ROLLING_FILE)).unwrap();
        assert!(snapshot.contains("Testing real-time Azure."), "{snapshot}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn streams_openai_realtime_24k_and_concatenates_short_deltas() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept_hdr(
                stream,
                |req: &tungstenite::handshake::server::Request, resp| {
                    assert_eq!(
                        req.headers()
                            .get("openai-beta")
                            .and_then(|v| v.to_str().ok()),
                        Some("realtime=v1")
                    );
                    Ok(resp)
                },
            )
            .unwrap();
            let update = ws.read().unwrap().into_text().unwrap();
            assert!(update.contains("transcription_session.update"), "{update}");
            let mut saw_24k = false;
            for _ in 0..20 {
                match ws.read() {
                    Ok(Message::Text(msg)) => {
                        if msg.contains("input_audio_buffer.append") {
                            let val: serde_json::Value = serde_json::from_str(&msg).unwrap();
                            let b64 = val["audio"].as_str().unwrap();
                            // 100 ms @ 24 kHz = 2400 samples = 4800 bytes => 6400 base64 chars
                            if b64.len() == 6400 {
                                saw_24k = true;
                            }
                        }
                        if msg.contains("input_audio_buffer.commit") {
                            ws.send(Message::Text(
                                r#"{"type":"conversation.item.input_audio_transcription.delta","delta":"Hello"}"#.into(),
                            ))
                            .unwrap();
                            ws.send(Message::Text(
                                r#"{"type":"conversation.item.input_audio_transcription.delta","delta":" world"}"#.into(),
                            ))
                            .unwrap();
                            break;
                        }
                    }
                    _ => break,
                }
            }
            assert!(saw_24k, "OpenAI Realtime must resample 16k -> 24k PCM16");
            thread::sleep(Duration::from_millis(80));
            let _ = ws.close(None);
        });

        let dir = std::env::temp_dir().join(format!(
            "hex-openai-stream-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let settings = MeetingCloudTranscriptionSettings {
            streaming_protocol: StreamingProtocol::OpenaiRealtime,
            streaming_url: format!("ws://{addr}/v1/realtime"),
            streaming_model: "gpt-4o-mini-transcribe".into(),
            ..Default::default()
        };
        let secrets = CustomSecrets::with_api_key("sk-test");
        let (tx, rx) = mpsc::sync_channel(8);
        tx.send(AudioPacket {
            source: MeetingSource::Microphone,
            pts_us: Some(0),
            arrival_us: 0,
            position: 0,
            sample_rate: 16_000,
            samples: vec![0.1_f32; 1_600],
            resumed: false,
        })
        .unwrap();
        drop(tx);
        let (outcome, _) = run_streaming(
            &dir,
            &TranscriptionSelection::default(),
            settings,
            Some(secrets),
            rx,
            LiveNames::default(),
        );
        server.join().unwrap();
        let mic = outcome.tracks[1].as_ref().expect("mic track must exist");
        assert_eq!(mic.entries.len(), 1);
        assert_eq!(mic.entries[0].text, "Hello world");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn streams_deepgram_live_binary_interim_and_final_words() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept_hdr(
                stream,
                |req: &tungstenite::handshake::server::Request, resp| {
                    assert_eq!(
                        req.headers()
                            .get("authorization")
                            .and_then(|v| v.to_str().ok()),
                        Some("Token dg-secret")
                    );
                    Ok(resp)
                },
            )
            .unwrap();
            let mut saw_binary = false;
            let mut saw_close_stream = false;
            for _ in 0..20 {
                match ws.read() {
                    Ok(Message::Binary(bytes)) if !bytes.is_empty() => {
                        saw_binary = true;
                        ws.send(Message::Text(
                            r#"{"type":"Results","is_final":false,"channel":{"alternatives":[{"transcript":"Hel"}]}}"#.into(),
                        ))
                        .unwrap();
                    }
                    Ok(Message::Text(msg)) if msg.contains("CloseStream") => {
                        saw_close_stream = true;
                        ws.send(Message::Text(
                            r#"{"type":"Results","is_final":true,"channel":{"alternatives":[{"transcript":"Hello Deepgram.","words":[{"word":"hello","punctuated_word":"Hello","start":0.1,"end":0.4},{"word":"deepgram","punctuated_word":"Deepgram.","start":0.45,"end":0.9}]}]}}"#.into(),
                        ))
                        .unwrap();
                        break;
                    }
                    _ => break,
                }
            }
            assert!(saw_binary, "Deepgram must receive binary PCM16 frames");
            assert!(
                saw_close_stream,
                "Deepgram must receive CloseStream on stop"
            );
            let _ = ws.close(None);
        });

        let dir = std::env::temp_dir().join(format!(
            "hex-deepgram-stream-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let settings = MeetingCloudTranscriptionSettings {
            streaming_protocol: StreamingProtocol::DeepgramLive,
            streaming_url: format!("ws://{addr}/v1/listen"),
            streaming_model: "nova-3".into(),
            ..Default::default()
        };
        let secrets = CustomSecrets::with_api_key("dg-secret");
        let (tx, rx) = mpsc::sync_channel(8);
        tx.send(AudioPacket {
            source: MeetingSource::System,
            pts_us: Some(0),
            arrival_us: 0,
            position: 0,
            sample_rate: 16_000,
            samples: vec![0.1_f32; 1_600],
            resumed: false,
        })
        .unwrap();
        drop(tx);
        let (outcome, _) = run_streaming(
            &dir,
            &TranscriptionSelection::default(),
            settings,
            Some(secrets),
            rx,
            LiveNames::default(),
        );
        server.join().unwrap();
        let system = outcome.tracks[0].as_ref().expect("system track must exist");
        assert_eq!(system.entries.len(), 1);
        assert_eq!(system.entries[0].text, "Hello Deepgram.");
        assert_eq!(system.entry_words[0].len(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn server_error_disconnects_socket_and_preserves_sibling_track() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for idx in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                let mut ws = tungstenite::accept(stream).unwrap();
                if idx == 0 {
                    // System track receives an error immediately.
                    ws.send(Message::Text(
                        r#"{"type":"error","error":{"message":"boom"}}"#.into(),
                    ))
                    .unwrap();
                    let _ = ws.close(None);
                } else {
                    // Microphone track completes normally.
                    for _ in 0..20 {
                        match ws.read() {
                            Ok(Message::Text(msg)) if msg.contains("input_audio_buffer.commit") => {
                                ws.send(Message::Text(
                                    r#"{"type":"conversation.item.input_audio_transcription.completed","transcript":"Mic survived."}"#.into(),
                                ))
                                .unwrap();
                                break;
                            }
                            Ok(_) => {}
                            Err(_) => break,
                        }
                    }
                    let _ = ws.close(None);
                }
            }
            // Extra accepts in case the failing track reconnects.
            let _ = listener.set_nonblocking(true);
            for _ in 0..10 {
                if let Ok((stream, _)) = listener.accept() {
                    let mut ws = tungstenite::accept(stream).unwrap();
                    let _ = ws.send(Message::Text(
                        r#"{"type":"error","error":{"message":"boom"}}"#.into(),
                    ));
                    let _ = ws.close(None);
                }
                thread::sleep(Duration::from_millis(20));
            }
        });

        let dir = std::env::temp_dir().join(format!(
            "hex-stream-sibling-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let settings = MeetingCloudTranscriptionSettings {
            streaming_protocol: StreamingProtocol::AzureMaiRealtime,
            streaming_url: format!("ws://{addr}/mai/v1/realtime"),
            streaming_model: "MAI-Transcribe-2-Streaming".into(),
            ..Default::default()
        };
        let secrets = CustomSecrets::with_api_key("azure-key");
        let (tx, rx) = mpsc::sync_channel(8);
        tx.send(AudioPacket {
            source: MeetingSource::System,
            pts_us: Some(0),
            arrival_us: 0,
            position: 0,
            sample_rate: 16_000,
            samples: vec![0.1_f32; 1_600],
            resumed: false,
        })
        .unwrap();
        tx.send(AudioPacket {
            source: MeetingSource::Microphone,
            pts_us: Some(0),
            arrival_us: 100_000,
            position: 0,
            sample_rate: 16_000,
            samples: vec![0.1_f32; 1_600],
            resumed: false,
        })
        .unwrap();
        drop(tx);
        let (outcome, _) = run_streaming(
            &dir,
            &TranscriptionSelection::default(),
            settings,
            Some(secrets),
            rx,
            LiveNames::default(),
        );
        let _ = server.join();
        assert!(outcome.tracks[0].is_some(), "system slot should stay Some");
        let mic = outcome.tracks[1].as_ref().expect("mic track must survive");
        assert_eq!(mic.entries.len(), 1);
        assert_eq!(mic.entries[0].text, "Mic survived.");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn word_timings_use_reconnect_session_audio_origin() {
        let mut track = StreamTrack::new(MeetingSource::System, 1_000, 16_000).unwrap();
        // Simulate 30 seconds of audio already fed before a reconnect.
        track.fed_samples = 30 * INPUT_RATE;
        track.session_audio_origin_ms = track.current_ms();
        assert_eq!(track.session_audio_origin_ms, 31_000);

        let dirty = track
            .handle_event(ServerEvent::Final {
                text: "After reconnect".into(),
                words: vec![crate::transcription::transcript::TranscriptSegment {
                    text: "After".into(),
                    start_ms: 200,
                    end_ms: 500,
                }],
            })
            .unwrap();
        assert!(dirty);
        assert_eq!(track.transcript.entry_words[0][0].start_ms, 31_200);
        assert_eq!(track.transcript.entry_words[0][0].end_ms, 31_500);
    }
}
