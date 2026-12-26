//! Direct multi-provider LLM HTTP client for meeting summaries, titles, live
//! chapters, and live/on-demand AI transcript analysis.
//!
//! Supports:
//! - OpenAI-compatible Chat Completions (OpenAI, OpenRouter, Azure OpenAI,
//!   Ollama, or any custom base URL)
//! - Anthropic Messages API (`claude-*`)
//! - Google Gemini `generateContent` API
//!
//! API keys and custom headers are read exclusively from owner-only
//! `remote-secrets.json` (`meeting:ai:<provider>`) and redacted from all
//! error messages.

use std::io::Read as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::app_settings::{MeetingAiProvider, MeetingAiSettings};
use crate::transcription::remote::secrets::{CustomSecrets, load_meeting_secret, redact_secrets};

const RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const CANCELLED: &str = "AI analysis was cancelled";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 2048;

/// Returns the active direct LLM settings and credentials if ready to call.
pub(crate) fn configured() -> Result<(MeetingAiSettings, CustomSecrets), String> {
    let settings = crate::app_settings::meeting_ai();
    let secrets = load_meeting_secret(&settings.provider.secret_slot())?;
    validate(&settings, &secrets)?;
    Ok((settings, secrets))
}

/// Validates that `settings` and `secrets` can make an outbound LLM call.
/// Loopback endpoints (such as local Ollama / LM Studio) may omit an API key.
pub(crate) fn validate(
    settings: &MeetingAiSettings,
    secrets: &CustomSecrets,
) -> Result<(), String> {
    let base_url = settings.effective_base_url();
    if !crate::app_settings::valid_http_endpoint_url(&base_url) {
        return Err("AI API base URL must use http:// or https:// without a fragment".into());
    }
    if settings.effective_model().trim().is_empty() {
        return Err("enter an AI model name in Meetings › Settings › AI analysis".into());
    }
    if !is_loopback_url(&base_url) && secrets.api_key.trim().is_empty() {
        return Err(format!(
            "add an API key for {} in Meetings › Settings › AI analysis",
            settings.provider.label()
        ));
    }
    Ok(())
}

/// Sends a text completion request using the active configured provider.
pub(crate) fn complete_text(
    system: &str,
    user: &str,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<(String, String), String> {
    let (settings, secrets) = configured()?;
    let model = settings.effective_model();
    let text = complete_with(&settings, &secrets, system, user, timeout, cancel)?;
    Ok((text, model))
}

/// Sends a JSON-shaped completion request and parses the returned JSON object
/// (tolerating markdown code fences or surrounding prose).
pub(crate) fn complete_json<T: DeserializeOwned>(
    instructions: &str,
    prompt: &str,
    shape: &str,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<(T, String), String> {
    let system = format!(
        "{instructions}\n\nRespond with ONLY a valid JSON object shaped like {shape}, \
         without code fences or extra commentary."
    );
    let (text, model) = complete_text(&system, prompt, timeout, cancel)?;
    let parsed = parse_json_object(&text)?;
    Ok((parsed, model))
}

/// Executes a single completion against an explicit `settings` + `secrets`.
pub(crate) fn complete_with(
    settings: &MeetingAiSettings,
    secrets: &CustomSecrets,
    system: &str,
    user: &str,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<String, String> {
    validate(settings, secrets)?;
    if cancel.load(Ordering::Acquire) {
        return Err(CANCELLED.into());
    }
    let model = settings.effective_model();
    let base_url = settings.effective_base_url();
    let (url, headers, body) =
        build_request(settings.provider, &base_url, &model, secrets, system, user)?;
    let encoded =
        serde_json::to_vec(&body).map_err(|_| "could not encode AI API request".to_string())?;

    let agent = crate::net::agent(&url, |config| {
        config
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(timeout))
    });
    let mut request = agent.post(&url).header("content-type", "application/json");
    for (name, value) in &headers {
        request = request.header(name.as_str(), value.as_str());
    }
    for (name, value) in &secrets.headers {
        request = request.header(name.as_str(), value.as_str());
    }

    let mut response = request.send(encoded.as_slice()).map_err(|error| {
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
            redact_secrets(&format!("failed reading AI response: {error}"), secrets)
        })?;
    if bytes.len() > RESPONSE_BYTES {
        return Err("AI API response exceeded the 16 MiB limit".into());
    }
    if !(200..300).contains(&status) {
        let detail = parse_error_detail(&bytes).map(|d| redact_secrets(&d, secrets));
        return Err(match detail {
            Some(detail) => format!("AI API request failed with HTTP {status}: {detail}"),
            None => format!("AI API request failed with HTTP {status}"),
        });
    }
    parse_response_text(settings.provider, &bytes)
}

/// Built URL, HTTP headers, and JSON body for one LLM request.
pub(crate) type BuiltRequest = (String, Vec<(String, String)>, Value);

/// Builds the provider URL, auth/version headers, and JSON body.
pub(crate) fn build_request(
    provider: MeetingAiProvider,
    base_url: &str,
    model: &str,
    secrets: &CustomSecrets,
    system: &str,
    user: &str,
) -> Result<BuiltRequest, String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let key = secrets.api_key.trim();
    match provider {
        MeetingAiProvider::OpenaiCompatible => {
            let url = openai_endpoint_url(trimmed)?;
            let mut headers = Vec::new();
            if !key.is_empty() {
                if is_azure_host(&url) && !key.starts_with("Bearer ") && !key.starts_with("bearer ")
                {
                    headers.push(("api-key".into(), key.to_owned()));
                } else {
                    let auth = if key.starts_with("Bearer ") || key.starts_with("bearer ") {
                        key.to_owned()
                    } else {
                        format!("Bearer {key}")
                    };
                    headers.push(("authorization".into(), auth));
                }
            }
            let body = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ]
            });
            Ok((url, headers, body))
        }
        MeetingAiProvider::Anthropic => {
            let url = if trimmed.ends_with("/v1/messages") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}/v1/messages")
            };
            let mut headers = vec![("anthropic-version".into(), ANTHROPIC_VERSION.to_owned())];
            if !key.is_empty() {
                headers.push(("x-api-key".into(), key.to_owned()));
            }
            let body = json!({
                "model": model,
                "max_tokens": DEFAULT_MAX_TOKENS,
                "system": system,
                "messages": [
                    { "role": "user", "content": user }
                ]
            });
            Ok((url, headers, body))
        }
        MeetingAiProvider::GoogleGemini => {
            let url = if trimmed.ends_with(":generateContent") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}/models/{model}:generateContent")
            };
            let mut headers = Vec::new();
            if !key.is_empty() {
                headers.push(("x-goog-api-key".into(), key.to_owned()));
            }
            let body = json!({
                "systemInstruction": { "parts": [{ "text": system }] },
                "contents": [{ "role": "user", "parts": [{ "text": user }] }]
            });
            Ok((url, headers, body))
        }
    }
}

fn openai_endpoint_url(base_url: &str) -> Result<String, String> {
    if base_url.ends_with("/chat/completions") {
        return Ok(base_url.to_owned());
    }
    if let Ok(mut parsed) = url::Url::parse(base_url)
        && parsed.query().is_some()
    {
        let path = parsed.path().trim_end_matches('/').to_owned();
        if !path.ends_with("/chat/completions") {
            parsed.set_path(&format!("{path}/chat/completions"));
        }
        return Ok(parsed.into());
    }
    Ok(format!("{base_url}/chat/completions"))
}

fn is_azure_host(url: &str) -> bool {
    url::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(|h| h.to_ascii_lowercase()))
        .is_some_and(|host| {
            host.ends_with(".azure.com")
                || host.ends_with(".cognitiveservices.azure.com")
                || host.ends_with(".openai.azure.com")
        })
}

fn is_loopback_url(url: &str) -> bool {
    url::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(str::to_owned))
        .is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost")
                || host
                    .trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        })
}

pub(crate) fn parse_response_text(
    provider: MeetingAiProvider,
    body: &[u8],
) -> Result<String, String> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| "AI API returned invalid JSON".to_string())?;
    let text = match provider {
        MeetingAiProvider::OpenaiCompatible => {
            let content = value.pointer("/choices/0/message/content");
            match content {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join(""),
                _ => return Err("AI API response contained no text".into()),
            }
        }
        MeetingAiProvider::Anthropic => value
            .get("content")
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Anthropic response contained no text".to_string())?,
        MeetingAiProvider::GoogleGemini => value
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Gemini response contained no text".to_string())?,
    };
    Ok(text.trim().to_owned())
}

fn parse_error_detail(body: &[u8]) -> Option<String> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let msg = value
        .pointer("/error/message")
        .or_else(|| value.get("error").filter(|v| v.is_string()))
        .or_else(|| value.get("message"))
        .and_then(Value::as_str)?;
    let trimmed = msg.trim();
    (!trimmed.is_empty()).then(|| trimmed.chars().take(400).collect())
}

fn parse_json_object<T: DeserializeOwned>(text: &str) -> Result<T, String> {
    let start = text.find('{');
    let end = text.rfind('}');
    let object = match (start, end) {
        (Some(start), Some(end)) if start < end => &text[start..=end],
        _ => return Err("AI API answered without JSON".into()),
    };
    serde_json::from_str(object).map_err(|error| format!("AI API answered invalid JSON: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use std::net::TcpListener;

    fn secret(key: &str) -> CustomSecrets {
        CustomSecrets::with_api_key(key)
    }

    #[test]
    fn builds_requests_for_openai_azure_anthropic_and_gemini() {
        let (url, headers, body) = build_request(
            MeetingAiProvider::OpenaiCompatible,
            "https://openrouter.ai/api/v1",
            "openai/gpt-4o-mini",
            &secret("or-key"),
            "sys",
            "usr",
        )
        .unwrap();
        assert_eq!(url, "https://openrouter.ai/api/v1/chat/completions");
        assert_eq!(headers[0], ("authorization".into(), "Bearer or-key".into()));
        assert_eq!(body["model"], "openai/gpt-4o-mini");

        let (_, az_headers, _) = build_request(
            MeetingAiProvider::OpenaiCompatible,
            "https://myres.openai.azure.com/openai/deployments/gpt4o?api-version=2025-01-01-preview",
            "gpt4o",
            &secret("az-key"),
            "sys",
            "usr",
        )
        .unwrap();
        assert_eq!(az_headers[0], ("api-key".into(), "az-key".into()));

        let (a_url, a_headers, a_body) = build_request(
            MeetingAiProvider::Anthropic,
            "https://api.anthropic.com",
            "claude-sonnet-4-20250514",
            &secret("ant-key"),
            "sys",
            "usr",
        )
        .unwrap();
        assert_eq!(a_url, "https://api.anthropic.com/v1/messages");
        assert!(a_headers.contains(&("x-api-key".into(), "ant-key".into())));
        assert_eq!(a_body["system"], "sys");

        let (g_url, g_headers, g_body) = build_request(
            MeetingAiProvider::GoogleGemini,
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-2.5-flash",
            &secret("gem-key"),
            "sys",
            "usr",
        )
        .unwrap();
        assert_eq!(
            g_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        );
        assert_eq!(g_headers[0], ("x-goog-api-key".into(), "gem-key".into()));
        assert_eq!(g_body["contents"][0]["parts"][0]["text"], "usr");
    }

    #[test]
    fn parses_all_provider_response_shapes() {
        assert_eq!(
            parse_response_text(
                MeetingAiProvider::OpenaiCompatible,
                br#"{"choices":[{"message":{"content":"Hi from OpenAI"}}]}"#
            )
            .unwrap(),
            "Hi from OpenAI"
        );
        assert_eq!(
            parse_response_text(
                MeetingAiProvider::Anthropic,
                br#"{"content":[{"type":"text","text":"Hi from Claude"}]}"#
            )
            .unwrap(),
            "Hi from Claude"
        );
        assert_eq!(
            parse_response_text(
                MeetingAiProvider::GoogleGemini,
                br#"{"candidates":[{"content":{"parts":[{"text":"Hi from Gemini"}]}}]}"#
            )
            .unwrap(),
            "Hi from Gemini"
        );
    }

    #[test]
    fn loopback_completion_works_without_api_key_and_redacts_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = stream.read(&mut buf).unwrap();
            let body = r#"{"choices":[{"message":{"content":"{\"title\":\"Sync\",\"summary\":\"All good.\"}"}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let settings = MeetingAiSettings {
            provider: MeetingAiProvider::OpenaiCompatible,
            base_url: format!("http://{addr}/v1"),
            model: "local-llm".into(),
            ..Default::default()
        };
        let text = complete_with(
            &settings,
            &CustomSecrets::default(),
            "system",
            "user",
            Duration::from_secs(5),
            &AtomicBool::new(false),
        )
        .unwrap();
        let obj: serde_json::Value = parse_json_object(&text).unwrap();
        assert_eq!(obj["title"], "Sync");
        server.join().unwrap();

        let err_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let err_addr = err_listener.local_addr().unwrap();
        let err_server = std::thread::spawn(move || {
            let (mut stream, _) = err_listener.accept().unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = stream.read(&mut buf);
            let body = r#"{"error":{"message":"Invalid key sk-top-secret-999"}}"#;
            let resp = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let err_settings = MeetingAiSettings {
            base_url: format!("http://{err_addr}/v1"),
            ..settings
        };
        let err = complete_with(
            &err_settings,
            &secret("sk-top-secret-999"),
            "s",
            "u",
            Duration::from_secs(5),
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(!err.contains("sk-top-secret-999"), "{err}");
        assert!(err.contains("<redacted>"), "{err}");
        err_server.join().unwrap();
    }

    #[test]
    fn validate_accepts_azure_query_params_and_rejects_fragments() {
        let azure = MeetingAiSettings {
            provider: MeetingAiProvider::OpenaiCompatible,
            base_url:
                "https://myres.openai.azure.com/openai/deployments/gpt-4o?api-version=2024-10-21"
                    .into(),
            model: "gpt-4o".into(),
            ..Default::default()
        };
        assert!(validate(&azure, &secret("azure-key")).is_ok());

        let with_fragment = MeetingAiSettings {
            base_url: "https://api.openai.com/v1#section".into(),
            ..azure
        };
        assert!(validate(&with_fragment, &secret("azure-key")).is_err());
    }
}
