//! Cloud meeting transcription and direct LLM analysis settings.
//!
//! API keys and custom headers are deliberately NOT stored here; they live
//! exclusively in owner-only `0600` `remote-secrets.json` under dedicated
//! meeting slot keys (`meeting:chunked:*`, `meeting:streaming:*`,
//! `meeting:ai:*`).

use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

use crate::transcription::remote::custom::CustomProtocol;

pub const DEFAULT_AZURE_FAST_MODEL: &str = "MAI-Transcribe-2.5";
pub const DEFAULT_AZURE_STREAMING_MODEL: &str = "MAI-Transcribe-2-Streaming";
pub const DEFAULT_OPENAI_STREAMING_MODEL: &str = "gpt-4o-mini-transcribe";
pub const DEFAULT_DEEPGRAM_STREAMING_MODEL: &str = "nova-3";
pub const DEFAULT_AI_OPENAI_MODEL: &str = "gpt-4o-mini";
pub const DEFAULT_AI_ANTHROPIC_MODEL: &str = "claude-sonnet-4-20250514";
pub const DEFAULT_AI_GEMINI_MODEL: &str = "gemini-2.5-flash";
pub const DEFAULT_LIVE_INTERVAL_SECS: u64 = 60;
pub const MIN_LIVE_INTERVAL_SECS: u64 = 15;
pub const MAX_LIVE_INTERVAL_SECS: u64 = 600;

/// How live and final meeting audio is transcribed.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MeetingTranscriptionMode {
    #[default]
    Local,
    RemoteChunked,
    RemoteStreaming,
}

impl MeetingTranscriptionMode {
    pub const ALL: [Self; 3] = [Self::Local, Self::RemoteChunked, Self::RemoteStreaming];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Local => "Local (on device)",
            Self::RemoteChunked => "Online API (chunked)",
            Self::RemoteStreaming => "Real-time WebSocket",
        }
    }
}

/// Real-time WebSocket transcription services supported for meetings.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StreamingProtocol {
    #[default]
    AzureMaiRealtime,
    OpenaiRealtime,
    DeepgramLive,
}

impl StreamingProtocol {
    pub const ALL: [Self; 3] = [
        Self::AzureMaiRealtime,
        Self::OpenaiRealtime,
        Self::DeepgramLive,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AzureMaiRealtime => "azure-mai-realtime",
            Self::OpenaiRealtime => "openai-realtime",
            Self::DeepgramLive => "deepgram-live",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::AzureMaiRealtime => "Azure MAI-Transcribe-2-Streaming",
            Self::OpenaiRealtime => "OpenAI Realtime Transcription",
            Self::DeepgramLive => "Deepgram Live",
        }
    }

    pub const fn default_url(self) -> &'static str {
        match self {
            Self::AzureMaiRealtime => "",
            Self::OpenaiRealtime => "wss://api.openai.com/v1/realtime?intent=transcription",
            Self::DeepgramLive => "wss://api.deepgram.com/v1/listen",
        }
    }

    pub const fn default_model(self) -> &'static str {
        match self {
            Self::AzureMaiRealtime => DEFAULT_AZURE_STREAMING_MODEL,
            Self::OpenaiRealtime => DEFAULT_OPENAI_STREAMING_MODEL,
            Self::DeepgramLive => DEFAULT_DEEPGRAM_STREAMING_MODEL,
        }
    }

    pub fn secret_slot(self) -> String {
        format!("meeting:streaming:{}", self.as_str())
    }
}

/// Direct LLM API providers for meeting summaries, live chapters, and analysis.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MeetingAiProvider {
    #[default]
    OpenaiCompatible,
    Anthropic,
    GoogleGemini,
}

impl MeetingAiProvider {
    pub const ALL: [Self; 3] = [Self::OpenaiCompatible, Self::Anthropic, Self::GoogleGemini];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenaiCompatible => "openai-compatible",
            Self::Anthropic => "anthropic",
            Self::GoogleGemini => "google-gemini",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenaiCompatible => "OpenAI-compatible",
            Self::Anthropic => "Anthropic (Claude)",
            Self::GoogleGemini => "Google Gemini",
        }
    }

    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenaiCompatible => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::GoogleGemini => "https://generativelanguage.googleapis.com/v1beta",
        }
    }

    pub const fn default_model(self) -> &'static str {
        match self {
            Self::OpenaiCompatible => DEFAULT_AI_OPENAI_MODEL,
            Self::Anthropic => DEFAULT_AI_ANTHROPIC_MODEL,
            Self::GoogleGemini => DEFAULT_AI_GEMINI_MODEL,
        }
    }

    pub fn secret_slot(self) -> String {
        format!("meeting:ai:{}", self.as_str())
    }
}

/// Non-secret settings for cloud and real-time meeting transcription.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default)]
pub struct MeetingCloudTranscriptionSettings {
    pub mode: MeetingTranscriptionMode,
    pub chunked_protocol: CustomProtocol,
    pub chunked_base_url: String,
    pub chunked_model: String,
    pub chunked_language: String,
    pub chunked_diarization: bool,
    pub chunked_extra_body: String,
    pub streaming_protocol: StreamingProtocol,
    pub streaming_url: String,
    pub streaming_model: String,
    pub streaming_language: String,
}

impl Default for MeetingCloudTranscriptionSettings {
    fn default() -> Self {
        Self {
            mode: MeetingTranscriptionMode::Local,
            chunked_protocol: CustomProtocol::AzureSpeechFast,
            chunked_base_url: String::new(),
            chunked_model: DEFAULT_AZURE_FAST_MODEL.into(),
            chunked_language: String::new(),
            chunked_diarization: true,
            chunked_extra_body: String::new(),
            streaming_protocol: StreamingProtocol::AzureMaiRealtime,
            streaming_url: String::new(),
            streaming_model: DEFAULT_AZURE_STREAMING_MODEL.into(),
            streaming_language: String::new(),
        }
    }
}

impl MeetingCloudTranscriptionSettings {
    /// Secret slot in `remote-secrets.json` for the currently selected
    /// chunked protocol.
    pub fn chunked_secret_slot(&self) -> String {
        format!("meeting:chunked:{}", self.chunked_protocol.as_str())
    }

    /// Effective chunked base URL (falling back to the protocol default).
    pub fn effective_chunked_base_url(&self) -> String {
        let trimmed = self.chunked_base_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            self.chunked_protocol.default_base_url().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Effective streaming WebSocket URL (falling back to the protocol default).
    pub fn effective_streaming_url(&self) -> String {
        let trimmed = self.streaming_url.trim();
        if trimmed.is_empty() {
            self.streaming_protocol.default_url().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Effective streaming model / deployment name.
    pub fn effective_streaming_model(&self) -> String {
        let trimmed = self.streaming_model.trim();
        if trimmed.is_empty() {
            self.streaming_protocol.default_model().to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

/// Non-secret settings for direct LLM meeting analysis, summaries, and chapters.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default)]
pub struct MeetingAiSettings {
    pub provider: MeetingAiProvider,
    pub base_url: String,
    pub model: String,
    pub live_auto_analyze: bool,
    pub live_interval_secs: u64,
    pub live_preset: String,
    pub live_custom_prompt: String,
}

impl Default for MeetingAiSettings {
    fn default() -> Self {
        Self {
            provider: MeetingAiProvider::OpenaiCompatible,
            base_url: String::new(),
            model: DEFAULT_AI_OPENAI_MODEL.into(),
            live_auto_analyze: false,
            live_interval_secs: DEFAULT_LIVE_INTERVAL_SECS,
            live_preset: "summary".into(),
            live_custom_prompt: String::new(),
        }
    }
}

impl MeetingAiSettings {
    /// Effective provider base URL (falling back to the provider default).
    pub fn effective_base_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            self.provider.default_base_url().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Effective model identifier (falling back to the provider default).
    pub fn effective_model(&self) -> String {
        let trimmed = self.model.trim();
        if trimmed.is_empty() {
            self.provider.default_model().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Live auto-analysis refresh interval clamped to safe bounds.
    pub fn clamped_interval_secs(&self) -> u64 {
        self.live_interval_secs
            .clamp(MIN_LIVE_INTERVAL_SECS, MAX_LIVE_INTERVAL_SECS)
    }
}

static CLOUD_TRANSCRIPTION: OnceLock<RwLock<MeetingCloudTranscriptionSettings>> = OnceLock::new();
static MEETING_AI: OnceLock<RwLock<MeetingAiSettings>> = OnceLock::new();

pub(crate) fn apply_meeting_cloud_runtime(
    cloud: &MeetingCloudTranscriptionSettings,
    ai: &MeetingAiSettings,
) {
    *CLOUD_TRANSCRIPTION
        .get_or_init(Default::default)
        .write()
        .unwrap_or_else(|error| error.into_inner()) = cloud.clone();
    *MEETING_AI
        .get_or_init(Default::default)
        .write()
        .unwrap_or_else(|error| error.into_inner()) = ai.clone();
}

/// Active cloud/streaming transcription settings for meetings.
pub fn meeting_cloud_transcription() -> MeetingCloudTranscriptionSettings {
    CLOUD_TRANSCRIPTION
        .get_or_init(Default::default)
        .read()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
}

/// Active direct LLM settings for meeting analysis, summaries, and chapters.
pub fn meeting_ai() -> MeetingAiSettings {
    MEETING_AI
        .get_or_init(Default::default)
        .read()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
}

/// Whether `raw` is an http(s) endpoint URL with a host and no fragment or
/// embedded whitespace/control characters (query parameters such as
/// `?api-version=...` are allowed for Azure endpoints).
pub fn valid_http_endpoint_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return false;
    }
    let Ok(parsed) = url::Url::parse(trimmed) else {
        return false;
    };
    matches!(parsed.scheme(), "http" | "https")
        && parsed.has_host()
        && parsed.host_str().is_some_and(|host| !host.is_empty())
        && parsed.fragment().is_none()
}
