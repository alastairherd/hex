//! Microsoft Azure AI Speech Fast Transcription REST API client, supporting
//! `MAI-Transcribe-2.5` (and other Azure Speech enhanced models).
//!
//! Endpoint:
//! `POST {base_url}/speechtotext/transcriptions:transcribe?api-version=2025-10-15`
//! Multipart body carries `audio` (`audio/wav`) and `definition`
//! (`application/json`).

use std::io::Read as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::random_hex_id;
use super::response::parse_http_error;
use super::secrets::{CustomSecrets, redact_secrets};
use crate::transcription::transcript::{Transcript, TranscriptSegment};

pub const DEFAULT_BASE_URL: &str = "https://eastus.api.cognitive.microsoft.com";
pub const DEFAULT_MODEL: &str = "MAI-Transcribe-2.5";
const DEFAULT_API_VERSION: &str = "2025-10-15";
const TRANSCRIBE_PATH: &str = "/speechtotext/transcriptions:transcribe";
const RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
const CANCELLED: &str = "remote transcription was cancelled";

/// Request parameters for one Azure Speech Fast Transcription exchange.
pub struct AzureFastRequest<'a> {
    pub base_url: &'a str,
    pub model_id: &'a str,
    pub wav: &'a [u8],
    pub language: Option<&'a str>,
    pub diarization: bool,
    pub phrases: &'a [String],
    pub extra_body: &'a Map<String, Value>,
}

/// Parsed response including word/phrase timing and optional speaker IDs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AzureFastResult {
    pub transcript: Transcript,
    pub phrase_speakers: Vec<Option<u32>>,
}

#[derive(Deserialize)]
struct FastResponse {
    #[serde(default, rename = "combinedPhrases")]
    combined_phrases: Vec<CombinedPhrase>,
    #[serde(default)]
    phrases: Vec<FastPhrase>,
}

#[derive(Deserialize)]
struct CombinedPhrase {
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct FastPhrase {
    #[serde(default)]
    text: String,
    #[serde(default, rename = "offsetMilliseconds")]
    offset_ms: Option<i64>,
    #[serde(default, rename = "durationMilliseconds")]
    duration_ms: Option<i64>,
    #[serde(default)]
    speaker: Option<u32>,
    #[serde(default)]
    words: Vec<FastWord>,
}

#[derive(Deserialize)]
struct FastWord {
    #[serde(default)]
    text: String,
    #[serde(default, rename = "offsetMilliseconds")]
    offset_ms: Option<i64>,
    #[serde(default, rename = "durationMilliseconds")]
    duration_ms: Option<i64>,
}

/// Builds the full Azure Fast Transcription endpoint URL.
///
/// Accepts either a resource origin (`https://eastus.api.cognitive.microsoft.com`),
/// a custom subdomain (`https://myres.cognitiveservices.azure.com`), or a full
/// path already ending in `/speechtotext/transcriptions:transcribe`.
pub fn build_endpoint_url(base_url: &str) -> Result<String, String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let effective = if trimmed.is_empty() {
        DEFAULT_BASE_URL
    } else {
        trimmed
    };
    let mut parsed = url::Url::parse(effective)
        .map_err(|_| "Azure Speech base URL must be a valid http:// or https:// URL".to_string())?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err("Azure Speech base URL must use http:// or https://".into());
    }
    let path = parsed.path().trim_end_matches('/').to_owned();
    if !path.ends_with(TRANSCRIBE_PATH) {
        let joined = if path.is_empty() {
            TRANSCRIBE_PATH.to_owned()
        } else {
            format!("{path}{TRANSCRIBE_PATH}")
        };
        parsed.set_path(&joined);
    }
    let has_api_version = parsed.query_pairs().any(|(key, _)| key == "api-version");
    if !has_api_version {
        parsed
            .query_pairs_mut()
            .append_pair("api-version", DEFAULT_API_VERSION);
    }
    Ok(parsed.into())
}

/// Builds the JSON `definition` object sent alongside the WAV upload.
pub fn build_definition(request: &AzureFastRequest<'_>) -> Value {
    let model = request.model_id.trim();
    let model = if model.is_empty() {
        DEFAULT_MODEL
    } else {
        model
    };
    let mut def = Map::new();
    def.insert(
        "enhancedMode".into(),
        json!({
            "enabled": true,
            "model": model,
        }),
    );
    if let Some(lang) = request
        .language
        .map(str::trim)
        .filter(|lang| !lang.is_empty() && !lang.eq_ignore_ascii_case("auto"))
    {
        def.insert("locales".into(), json!([lang]));
    }
    if request.diarization {
        def.insert("diarization".into(), json!({ "enabled": true }));
    }
    if !request.phrases.is_empty() {
        def.insert("phraseList".into(), json!({ "phrases": request.phrases }));
    }
    for (key, value) in request.extra_body {
        def.insert(key.clone(), value.clone());
    }
    Value::Object(def)
}

/// Parses an Azure Fast Transcription response JSON payload into Hex's
/// `Transcript` (preserving word and phrase timestamps when present) and
/// optional speaker IDs per phrase.
pub fn parse_response(body: &[u8]) -> Result<AzureFastResult, String> {
    let response: FastResponse = serde_json::from_slice(body)
        .map_err(|_| "Azure Speech returned an invalid transcription response".to_string())?;
    let mut segments = Vec::new();
    let mut words = Vec::new();
    let mut phrase_speakers = Vec::new();
    let mut phrase_texts = Vec::new();

    for phrase in response.phrases {
        let trimmed = phrase.text.trim();
        let start_ms = phrase.offset_ms.unwrap_or(0).max(0);
        let dur_ms = phrase.duration_ms.unwrap_or(0).max(0);
        let end_ms = start_ms + dur_ms;
        if !trimmed.is_empty() {
            phrase_texts.push(trimmed.to_owned());
            segments.push(TranscriptSegment {
                start_ms,
                end_ms,
                text: trimmed.to_owned(),
            });
            phrase_speakers.push(phrase.speaker);
        }
        for word in phrase.words {
            let word_text = word.text.trim();
            if word_text.is_empty() {
                continue;
            }
            let w_start = word.offset_ms.unwrap_or(start_ms).max(0);
            let w_dur = word.duration_ms.unwrap_or(0).max(0);
            words.push(TranscriptSegment {
                start_ms: w_start,
                end_ms: w_start + w_dur,
                text: word_text.to_owned(),
            });
        }
    }

    let combined_text = response
        .combined_phrases
        .into_iter()
        .map(|p| p.text.trim().to_owned())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ");

    let text = if !combined_text.is_empty() {
        combined_text
    } else {
        phrase_texts.join(" ")
    };

    Ok(AzureFastResult {
        transcript: Transcript {
            text,
            segments,
            words,
        },
        phrase_speakers,
    })
}

/// Sends a synchronous Azure Speech Fast Transcription request via `crate::net`.
pub fn transcribe(
    request: &AzureFastRequest<'_>,
    secrets: &CustomSecrets,
    cancel: &AtomicBool,
) -> Result<AzureFastResult, String> {
    if cancel.load(Ordering::Acquire) {
        return Err(CANCELLED.into());
    }
    if request.wav.len() > MAX_UPLOAD_BYTES {
        return Err("the recording is too large to upload (limit 25 MiB)".into());
    }
    let url = build_endpoint_url(request.base_url)?;
    let definition_json = serde_json::to_vec(&build_definition(request))
        .map_err(|_| "could not encode Azure Speech definition".to_string())?;
    let (boundary, body) = encode_multipart(request.wav, &definition_json)?;

    let agent = crate::net::agent(&url, |config| {
        config
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(120)))
    });
    let mut http_req = agent.post(&url).header(
        "content-type",
        &format!("multipart/form-data; boundary={boundary}"),
    );

    let trimmed_key = secrets.api_key.trim();
    if !trimmed_key.is_empty() {
        if trimmed_key.starts_with("Bearer ") || trimmed_key.starts_with("bearer ") {
            http_req = http_req.header("authorization", trimmed_key);
        } else {
            http_req = http_req.header("Ocp-Apim-Subscription-Key", trimmed_key);
        }
    }
    for (name, value) in &secrets.headers {
        http_req = http_req.header(name.as_str(), value.as_str());
    }

    let mut response = http_req.send(body.as_slice()).map_err(|error| {
        if cancel.load(Ordering::Acquire) {
            return CANCELLED.to_owned();
        }
        redact_secrets(&crate::net::unreachable(&url, &error), secrets)
    })?;
    if cancel.load(Ordering::Acquire) {
        return Err(CANCELLED.into());
    }
    let status = response.status().as_u16();
    let mut bytes = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(RESPONSE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            redact_secrets(
                &format!("failed reading Azure Speech response: {error}"),
                secrets,
            )
        })?;
    if bytes.len() > RESPONSE_BYTES {
        return Err("Azure Speech response exceeded the 64 MiB limit".into());
    }
    if !(200..300).contains(&status) {
        let detail = parse_http_error(&bytes).map(|d| redact_secrets(&d, secrets));
        return Err(match detail {
            Some(detail) => format!("Azure Speech request failed with HTTP {status}: {detail}"),
            None => format!("Azure Speech request failed with HTTP {status}"),
        });
    }
    parse_response(&bytes)
}

/// Splits a comma- or newline-separated hotwords string into Azure phraseList items.
pub fn split_phrases(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    raw.split([',', '\n'])
        .map(str::trim)
        .filter(|term| !term.is_empty())
        .take(10_000)
        .map(str::to_owned)
        .collect()
}

fn encode_multipart(wav: &[u8], definition_json: &[u8]) -> Result<(String, Vec<u8>), String> {
    loop {
        let boundary = random_hex_id()?;
        let mut body = Vec::with_capacity(wav.len() + definition_json.len() + 512);
        body.extend_from_slice(b"--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(
            b"\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        body.extend_from_slice(wav);
        body.extend_from_slice(b"\r\n--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(
            b"\r\nContent-Disposition: form-data; name=\"definition\"\r\nContent-Type: application/json\r\n\r\n",
        );
        body.extend_from_slice(definition_json);
        body.extend_from_slice(b"\r\n--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(b"--\r\n");

        let count = body
            .windows(boundary.len())
            .filter(|window| *window == boundary.as_bytes())
            .count();
        if count <= 3 {
            return Ok((boundary, body));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use std::net::TcpListener;

    #[test]
    fn builds_endpoint_urls_cleanly() {
        assert_eq!(
            build_endpoint_url("").unwrap(),
            "https://eastus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15"
        );
        assert_eq!(
            build_endpoint_url("https://westeurope.api.cognitive.microsoft.com/").unwrap(),
            "https://westeurope.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15"
        );
        assert_eq!(
            build_endpoint_url(
                "https://myres.cognitiveservices.azure.com/speechtotext/transcriptions:transcribe?api-version=2025-05-01"
            )
            .unwrap(),
            "https://myres.cognitiveservices.azure.com/speechtotext/transcriptions:transcribe?api-version=2025-05-01"
        );
        assert!(build_endpoint_url("ftp://example.com").is_err());
    }

    #[test]
    fn builds_definition_with_model_locale_diarization_phrases_and_extra() {
        let phrases = split_phrases(Some("Hex, MAI-Transcribe\nOpenRouter"));
        let extra: Map<String, Value> =
            serde_json::from_value(json!({"profanityFilterMode": "None"})).unwrap();
        let req = AzureFastRequest {
            base_url: DEFAULT_BASE_URL,
            model_id: "MAI-Transcribe-2.5",
            wav: b"wav",
            language: Some("en-US"),
            diarization: true,
            phrases: &phrases,
            extra_body: &extra,
        };
        let def = build_definition(&req);
        assert_eq!(def["enhancedMode"]["enabled"], true);
        assert_eq!(def["enhancedMode"]["model"], "MAI-Transcribe-2.5");
        assert_eq!(def["locales"], json!(["en-US"]));
        assert_eq!(def["diarization"]["enabled"], true);
        assert_eq!(
            def["phraseList"]["phrases"],
            json!(["Hex", "MAI-Transcribe", "OpenRouter"])
        );
        assert_eq!(def["profanityFilterMode"], "None");
    }

    #[test]
    fn parses_phrases_words_speakers_and_combined_fallback() {
        let body = br#"{
            "combinedPhrases": [{"text": "Hello world."}],
            "phrases": [{
                "speaker": 2,
                "offsetMilliseconds": 100,
                "durationMilliseconds": 900,
                "text": "Hello world.",
                "words": [
                    {"text": "Hello", "offsetMilliseconds": 100, "durationMilliseconds": 350},
                    {"text": "world.", "offsetMilliseconds": 500, "durationMilliseconds": 500}
                ]
            }]
        }"#;
        let parsed = parse_response(body).unwrap();
        assert_eq!(parsed.transcript.text, "Hello world.");
        assert_eq!(parsed.phrase_speakers, vec![Some(2)]);
        assert_eq!(parsed.transcript.segments.len(), 1);
        assert_eq!(parsed.transcript.segments[0].start_ms, 100);
        assert_eq!(parsed.transcript.segments[0].end_ms, 1000);
        assert_eq!(parsed.transcript.words.len(), 2);
        assert_eq!(parsed.transcript.words[1].text, "world.");
        assert_eq!(parsed.transcript.words[1].start_ms, 500);
        assert_eq!(parsed.transcript.words[1].end_ms, 1000);

        let fallback =
            parse_response(br#"{"combinedPhrases":[{"text":"Fallback only."}]}"#).unwrap();
        assert_eq!(fallback.transcript.text, "Fallback only.");
        assert!(fallback.transcript.segments.is_empty());
    }

    #[test]
    fn loopback_request_sends_subscription_key_and_redacts_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let raw = read_http_request(&mut stream);
            assert!(raw.starts_with(
                "POST /speechtotext/transcriptions:transcribe?api-version=2025-10-15 "
            ));
            assert!(
                raw.to_ascii_lowercase()
                    .contains("ocp-apim-subscription-key: az-secret-key-99")
            );
            assert!(raw.contains("MAI-Transcribe-2.5"));
            assert!(raw.contains("name=\"audio\""));
            assert!(raw.contains("name=\"definition\""));
            let resp_body = r#"{"combinedPhrases":[{"text":"Testing Azure."}],"phrases":[{"text":"Testing Azure.","offsetMilliseconds":0,"durationMilliseconds":800,"speaker":1,"words":[]}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let secrets = CustomSecrets::with_api_key("az-secret-key-99");
        let extra = Map::new();
        let req = AzureFastRequest {
            base_url: &format!("http://{addr}"),
            model_id: "MAI-Transcribe-2.5",
            wav: b"RIFF0000WAVE",
            language: Some("en-US"),
            diarization: true,
            phrases: &[],
            extra_body: &extra,
        };
        let result = transcribe(&req, &secrets, &AtomicBool::new(false)).unwrap();
        assert_eq!(result.transcript.text, "Testing Azure.");
        assert_eq!(result.phrase_speakers, vec![Some(1)]);
        server.join().unwrap();

        // Error redaction check.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let server2 = std::thread::spawn(move || {
            let (mut stream, _) = listener2.accept().unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = stream.read(&mut buf);
            let err_body =
                r#"{"error":{"code":"Unauthorized","message":"Bad key az-secret-key-99"}}"#;
            let resp = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_body}",
                err_body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let req2 = AzureFastRequest {
            base_url: &format!("http://{addr2}"),
            ..req
        };
        let err = transcribe(&req2, &secrets, &AtomicBool::new(false)).unwrap_err();
        assert!(err.contains("HTTP 401"), "{err}");
        assert!(!err.contains("az-secret-key-99"), "{err}");
        assert!(err.contains("<redacted>"), "{err}");
        server2.join().unwrap();
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut header_end = None;
        let mut content_length = 0usize;
        loop {
            let n = stream.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            data.extend_from_slice(&buf[..n]);
            if header_end.is_none()
                && let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let end = pos + 4;
                header_end = Some(end);
                let headers = String::from_utf8_lossy(&data[..pos]);
                for line in headers.lines() {
                    if let Some((name, val)) = line.split_once(':')
                        && name.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_length = val.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && data.len() >= end + content_length
            {
                break;
            }
        }
        String::from_utf8_lossy(&data).into_owned()
    }
}
