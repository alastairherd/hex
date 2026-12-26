//! Pure WebSocket protocol codecs, URL builders, PCM16 conversion, and
//! client-side pause detection for real-time meeting transcription:
//! - Azure `MAI-Transcribe-2-Streaming` (`/mai/v1/realtime?intent=transcription`)
//! - OpenAI Realtime Transcription (`wss://api.openai.com/v1/realtime?intent=transcription`)
//! - Deepgram Live (`wss://api.deepgram.com/v1/listen`)

use serde_json::{Value, json};

use crate::app_settings::{MeetingCloudTranscriptionSettings, StreamingProtocol};
use crate::transcription::remote::base64;
use crate::transcription::remote::secrets::CustomSecrets;
use crate::transcription::transcript::TranscriptSegment;

pub(super) const INPUT_RATE: usize = 16_000;
const OPENAI_RATE: usize = 24_000;
const PAUSE_RMS_THRESHOLD: f32 = 0.012;
const PAUSE_COMMIT_SAMPLES: usize = INPUT_RATE * 7 / 10;
const MAX_UTTERANCE_SAMPLES: usize = INPUT_RATE * 10;
const MIN_SPEECH_SAMPLES: usize = INPUT_RATE / 5;

/// Parsed event produced by a real-time transcription server frame.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ServerEvent {
    SessionReady,
    /// Incremental token/fragment appended to the active utterance (Azure/OpenAI Realtime).
    Delta(String),
    /// Cumulative interim text replacing the active utterance (Deepgram Live).
    Interim(String),
    Final {
        text: String,
        words: Vec<TranscriptSegment>,
    },
    Error(String),
    Ignore,
}

/// Builds the normalized WebSocket URL for the chosen streaming protocol.
pub(super) fn build_ws_url(settings: &MeetingCloudTranscriptionSettings) -> Result<String, String> {
    let raw = settings.effective_streaming_url();
    if raw.is_empty() {
        return Err(format!(
            "enter a WebSocket endpoint URL for {} in Meetings › Settings › Cloud transcription",
            settings.streaming_protocol.label()
        ));
    }
    let mut parsed = url::Url::parse(&raw)
        .map_err(|_| "streaming endpoint URL must be a valid ws:// or wss:// URL".to_string())?;
    if !matches!(parsed.scheme(), "ws" | "wss") || parsed.host_str().is_none() {
        return Err("streaming endpoint URL must use ws:// or wss://".into());
    }
    let model = settings.effective_streaming_model();
    let language = settings.streaming_language.trim();
    match settings.streaming_protocol {
        StreamingProtocol::AzureMaiRealtime | StreamingProtocol::OpenaiRealtime => {
            if !parsed.query_pairs().any(|(k, _)| k == "intent") {
                parsed
                    .query_pairs_mut()
                    .append_pair("intent", "transcription");
            }
        }
        StreamingProtocol::DeepgramLive => {
            let existing: std::collections::BTreeSet<String> =
                parsed.query_pairs().map(|(k, _)| k.into_owned()).collect();
            let mut pairs = parsed.query_pairs_mut();
            for (key, value) in [
                ("model", model.as_str()),
                ("encoding", "linear16"),
                ("sample_rate", "16000"),
                ("channels", "1"),
                ("interim_results", "true"),
                ("punctuate", "true"),
                ("smart_format", "true"),
            ] {
                if !existing.contains(key) {
                    pairs.append_pair(key, value);
                }
            }
            if !language.is_empty()
                && !language.eq_ignore_ascii_case("auto")
                && !existing.contains("language")
            {
                pairs.append_pair("language", language);
            }
        }
    }
    Ok(parsed.into())
}

/// Builds handshake authentication and custom headers for a streaming socket.
pub(super) fn build_headers(
    protocol: StreamingProtocol,
    secrets: &CustomSecrets,
) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    let key = secrets.api_key.trim();
    match protocol {
        StreamingProtocol::AzureMaiRealtime => {
            if !key.is_empty() {
                if key.starts_with("Bearer ") || key.starts_with("bearer ") {
                    headers.push(("authorization".into(), key.to_owned()));
                } else {
                    headers.push(("api-key".into(), key.to_owned()));
                }
            }
        }
        StreamingProtocol::OpenaiRealtime => {
            if !key.is_empty() {
                let auth = if key.starts_with("Bearer ") || key.starts_with("bearer ") {
                    key.to_owned()
                } else {
                    format!("Bearer {key}")
                };
                headers.push(("authorization".into(), auth));
            }
            headers.push(("OpenAI-Beta".into(), "realtime=v1".into()));
        }
        StreamingProtocol::DeepgramLive => {
            if !key.is_empty() {
                let auth = if key.starts_with("Token ") || key.starts_with("Bearer ") {
                    key.to_owned()
                } else {
                    format!("Token {key}")
                };
                headers.push(("authorization".into(), auth));
            }
        }
    }
    for (name, value) in &secrets.headers {
        headers.push((name.clone(), value.clone()));
    }
    headers
}

/// Builds the session configuration JSON frame sent after connecting (none for
/// Deepgram, which configures via query parameters).
pub(super) fn session_init_message(
    protocol: StreamingProtocol,
    model: &str,
    language: &str,
) -> Option<String> {
    let lang = language.trim();
    let lang_value = if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
        Value::Null
    } else {
        Value::String(lang.to_owned())
    };
    match protocol {
        StreamingProtocol::AzureMaiRealtime => {
            // Microsoft Foundry MAI-Transcribe-2-Streaming requires
            // `turn_detection: null` (client sends explicit commit events).
            Some(
                json!({
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": { "type": "audio/pcm", "rate": INPUT_RATE },
                                "transcription": {
                                    "model": model,
                                    "language": lang_value
                                },
                                "turn_detection": Value::Null,
                                "noise_reduction": Value::Null
                            }
                        }
                    }
                })
                .to_string(),
            )
        }
        StreamingProtocol::OpenaiRealtime => {
            let mut transcription = serde_json::Map::new();
            transcription.insert("model".into(), Value::String(model.to_owned()));
            if !lang_value.is_null() {
                transcription.insert("language".into(), lang_value);
            }
            Some(
                json!({
                    "type": "transcription_session.update",
                    "session": {
                        "input_audio_format": "pcm16",
                        "input_audio_transcription": Value::Object(transcription),
                        "turn_detection": { "type": "server_vad" }
                    }
                })
                .to_string(),
            )
        }
        StreamingProtocol::DeepgramLive => None,
    }
}

/// Encodes a 16 kHz mono `f32` frame as a base64 JSON `input_audio_buffer.append`
/// message (resampling to 24 kHz for OpenAI Realtime).
pub(super) fn encode_audio_json(protocol: StreamingProtocol, samples_16k: &[f32]) -> String {
    let pcm = match protocol {
        StreamingProtocol::OpenaiRealtime => {
            let resampled = resample_16k_to_24k(samples_16k);
            f32_to_pcm16_le(&resampled)
        }
        _ => f32_to_pcm16_le(samples_16k),
    };
    json!({
        "type": "input_audio_buffer.append",
        "audio": base64(&pcm),
    })
    .to_string()
}

/// Encodes raw signed little-endian PCM16 mono bytes at 16 kHz.
pub(super) fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * i16::MAX as f32) as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Linear 2:3 upsampler from 16 kHz mono to 24 kHz mono (OpenAI Realtime PCM16).
pub(super) fn resample_16k_to_24k(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let out_len = (samples.len() * OPENAI_RATE) / INPUT_RATE;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * (INPUT_RATE as f64) / (OPENAI_RATE as f64);
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let a = samples[idx.min(samples.len() - 1)];
        let b = samples[(idx + 1).min(samples.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

pub(super) fn commit_message() -> &'static str {
    r#"{"type":"input_audio_buffer.commit"}"#
}

pub(super) fn deepgram_keepalive() -> &'static str {
    r#"{"type":"KeepAlive"}"#
}

pub(super) fn deepgram_close() -> &'static str {
    r#"{"type":"CloseStream"}"#
}

/// Parses one incoming text JSON frame from any supported streaming protocol.
pub(super) fn parse_server_message(protocol: StreamingProtocol, text: &str) -> ServerEvent {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return ServerEvent::Ignore;
    };
    match protocol {
        StreamingProtocol::AzureMaiRealtime | StreamingProtocol::OpenaiRealtime => {
            parse_realtime_event(&value)
        }
        StreamingProtocol::DeepgramLive => parse_deepgram_event(&value),
    }
}

fn parse_realtime_event(value: &Value) -> ServerEvent {
    match value.get("type").and_then(Value::as_str).unwrap_or("") {
        "session.created" | "transcription_session.created" => ServerEvent::SessionReady,
        "conversation.item.input_audio_transcription.delta" => {
            let delta = value
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if delta.is_empty() {
                ServerEvent::Ignore
            } else {
                ServerEvent::Delta(delta.to_owned())
            }
        }
        "conversation.item.input_audio_transcription.completed" => {
            let transcript = value
                .get("transcript")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            if transcript.is_empty() {
                ServerEvent::Ignore
            } else {
                ServerEvent::Final {
                    text: transcript.to_owned(),
                    words: Vec::new(),
                }
            }
        }
        "error" => {
            let message = value
                .pointer("/error/message")
                .or_else(|| value.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("streaming transcription failed");
            ServerEvent::Error(message.to_owned())
        }
        _ => ServerEvent::Ignore,
    }
}

fn parse_deepgram_event(value: &Value) -> ServerEvent {
    let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "Error" {
        let msg = value
            .get("description")
            .or_else(|| value.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("Deepgram streaming error");
        return ServerEvent::Error(msg.to_owned());
    }
    if kind != "Results" {
        return ServerEvent::Ignore;
    }
    let alt = match value.pointer("/channel/alternatives/0") {
        Some(alt) => alt,
        None => return ServerEvent::Ignore,
    };
    let text = alt
        .get("transcript")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    if text.is_empty() {
        return ServerEvent::Ignore;
    }
    let is_final = value
        .get("is_final")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !is_final {
        return ServerEvent::Interim(text.to_owned());
    }
    let words = alt
        .get("words")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|word| {
                    let w = word
                        .get("punctuated_word")
                        .or_else(|| word.get("word"))
                        .and_then(Value::as_str)?
                        .trim();
                    if w.is_empty() {
                        return None;
                    }
                    let start_ms = (word.get("start").and_then(Value::as_f64).unwrap_or(0.0)
                        * 1000.0)
                        .round() as i64;
                    let end_ms = (word.get("end").and_then(Value::as_f64).unwrap_or(0.0) * 1000.0)
                        .round() as i64;
                    Some(TranscriptSegment {
                        start_ms: start_ms.max(0),
                        end_ms: end_ms.max(start_ms),
                        text: w.to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    ServerEvent::Final {
        text: text.to_owned(),
        words,
    }
}

/// Client-side pause detector for Azure MAI-Transcribe-2-Streaming (which
/// disables server VAD and requires explicit `input_audio_buffer.commit`
/// frames).
#[derive(Default)]
pub(super) struct CommitDetector {
    speech_samples: usize,
    trailing_silence: usize,
    utterance_samples: usize,
}

impl CommitDetector {
    /// Returns `true` when the client should send `input_audio_buffer.commit`.
    pub(super) fn push(&mut self, samples_16k: &[f32]) -> bool {
        if samples_16k.is_empty() {
            return false;
        }
        let rms =
            (samples_16k.iter().map(|s| s * s).sum::<f32>() / samples_16k.len() as f32).sqrt();
        if rms >= PAUSE_RMS_THRESHOLD {
            self.speech_samples += samples_16k.len();
            self.trailing_silence = 0;
            self.utterance_samples += samples_16k.len();
        } else if self.speech_samples > 0 {
            self.trailing_silence += samples_16k.len();
            self.utterance_samples += samples_16k.len();
        }

        let pause_ready = self.speech_samples >= MIN_SPEECH_SAMPLES
            && self.trailing_silence >= PAUSE_COMMIT_SAMPLES;
        let max_ready = self.utterance_samples >= MAX_UTTERANCE_SAMPLES;
        if pause_ready || max_ready {
            self.reset();
            return true;
        }
        false
    }

    pub(super) fn has_pending_speech(&self) -> bool {
        self.speech_samples >= MIN_SPEECH_SAMPLES
    }

    pub(super) fn reset(&mut self) {
        self.speech_samples = 0;
        self.trailing_silence = 0;
        self.utterance_samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_protocol_urls_and_headers() {
        let mut settings = MeetingCloudTranscriptionSettings {
            streaming_protocol: StreamingProtocol::AzureMaiRealtime,
            streaming_url: "wss://myres.services.ai.azure.com/mai/v1/realtime".into(),
            streaming_model: "mai-deploy".into(),
            streaming_language: "en-US".into(),
            ..Default::default()
        };
        let url = build_ws_url(&settings).unwrap();
        assert_eq!(
            url,
            "wss://myres.services.ai.azure.com/mai/v1/realtime?intent=transcription"
        );
        let secrets = CustomSecrets::with_api_key("az-key");
        assert_eq!(
            build_headers(StreamingProtocol::AzureMaiRealtime, &secrets),
            vec![("api-key".into(), "az-key".into())]
        );

        settings.streaming_protocol = StreamingProtocol::DeepgramLive;
        settings.streaming_url = String::new();
        settings.streaming_model = "nova-3".into();
        let dg_url = build_ws_url(&settings).unwrap();
        assert!(
            dg_url.starts_with("wss://api.deepgram.com/v1/listen?"),
            "{dg_url}"
        );
        assert!(dg_url.contains("model=nova-3"), "{dg_url}");
        assert!(dg_url.contains("encoding=linear16"), "{dg_url}");
        assert!(dg_url.contains("language=en-US"), "{dg_url}");
        assert_eq!(
            build_headers(StreamingProtocol::DeepgramLive, &secrets),
            vec![("authorization".into(), "Token az-key".into())]
        );
    }

    #[test]
    fn azure_session_update_disables_turn_detection_and_noise_reduction() {
        let msg =
            session_init_message(StreamingProtocol::AzureMaiRealtime, "mai-2", "en-US").unwrap();
        let v: Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(v["type"], "session.update");
        assert_eq!(v["session"]["type"], "transcription");
        assert!(v["session"]["audio"]["input"]["turn_detection"].is_null());
        assert!(v["session"]["audio"]["input"]["noise_reduction"].is_null());
        assert_eq!(v["session"]["audio"]["input"]["format"]["rate"], 16000);
        assert_eq!(
            v["session"]["audio"]["input"]["transcription"]["model"],
            "mai-2"
        );
    }

    #[test]
    fn openai_session_update_and_24k_resampler() {
        let msg = session_init_message(
            StreamingProtocol::OpenaiRealtime,
            "gpt-4o-mini-transcribe",
            "",
        )
        .unwrap();
        let v: Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(v["type"], "transcription_session.update");
        assert_eq!(v["session"]["input_audio_format"], "pcm16");
        let out = resample_16k_to_24k(&vec![0.5_f32; 1600]);
        assert_eq!(out.len(), 2400);
    }

    #[test]
    fn parses_realtime_and_deepgram_events() {
        assert_eq!(
            parse_server_message(
                StreamingProtocol::AzureMaiRealtime,
                r#"{"type":"conversation.item.input_audio_transcription.delta","delta":"hel"}"#
            ),
            ServerEvent::Delta("hel".into())
        );
        assert_eq!(
            parse_server_message(
                StreamingProtocol::AzureMaiRealtime,
                r#"{"type":"conversation.item.input_audio_transcription.completed","transcript":"hello there"}"#
            ),
            ServerEvent::Final {
                text: "hello there".into(),
                words: vec![],
            }
        );
        let dg = r#"{"type":"Results","is_final":true,"channel":{"alternatives":[{"transcript":"Hi world.","words":[{"word":"hi","punctuated_word":"Hi","start":0.1,"end":0.4},{"word":"world","punctuated_word":"world.","start":0.45,"end":0.9}]}]}}"#;
        assert_eq!(
            parse_server_message(StreamingProtocol::DeepgramLive, dg),
            ServerEvent::Final {
                text: "Hi world.".into(),
                words: vec![
                    TranscriptSegment {
                        start_ms: 100,
                        end_ms: 400,
                        text: "Hi".into(),
                    },
                    TranscriptSegment {
                        start_ms: 450,
                        end_ms: 900,
                        text: "world.".into(),
                    },
                ],
            }
        );
    }

    #[test]
    fn commit_detector_fires_on_pause_and_max_length() {
        let mut detector = CommitDetector::default();
        let speech = vec![0.2_f32; 1600]; // 100ms
        let silence = vec![0.0_f32; 1600];
        for _ in 0..4 {
            assert!(!detector.push(&speech));
        }
        assert!(detector.has_pending_speech());
        for _ in 0..6 {
            assert!(!detector.push(&silence));
        }
        assert!(detector.push(&silence)); // 700ms pause
        assert!(!detector.has_pending_speech());

        let mut forced = false;
        for _ in 0..105 {
            if detector.push(&speech) {
                forced = true;
                break;
            }
        }
        assert!(forced, "10s continuous speech must force commit");
    }
}
