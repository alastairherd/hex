//! Live and on-demand AI transcript analysis for meetings.
//!
//! Reads the live rolling transcript (while recording) or the finalized
//! transcript, sends it with a preset or custom prompt to the direct LLM API
//! configured in `meetings.ai` (`meeting::llm`), and persists results in
//! `<meeting_dir>/analyses.json` (owner-only `0600`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use color_eyre::eyre::Result;
use serde::{Deserialize, Serialize};

use super::{
    MeetingManifest, TranscriptEntry, coalesce_transcript, format_duration, read_manifest,
    set_owner_only,
};
use crate::desktop::events::now_ms;

pub const ANALYSES_FILE: &str = "analyses.json";
const MAX_ANALYSES_PER_MEETING: usize = 50;
const MAX_PROMPT_TRANSCRIPT_CHARS: usize = 120_000;
const ANALYSIS_TIMEOUT: Duration = Duration::from_secs(60);
const LIVE_POLL_INTERVAL: Duration = Duration::from_secs(5);
const MIN_NEW_WORDS_LIVE: usize = 25;

static RUNNING: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
static LAST_ERRORS: LazyLock<Mutex<std::collections::HashMap<String, String>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// Built-in or custom analysis instructions applied to a meeting transcript.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisPreset {
    #[default]
    Summary,
    Actions,
    Questions,
    Custom,
}

impl AnalysisPreset {
    pub const ALL: [Self; 4] = [Self::Summary, Self::Actions, Self::Questions, Self::Custom];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Actions => "actions",
            Self::Questions => "questions",
            Self::Custom => "custom",
        }
    }

    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "actions" | "action_items" | "action-items" => Self::Actions,
            "questions" | "insights" => Self::Questions,
            "custom" => Self::Custom,
            _ => Self::Summary,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Summary => "Live summary",
            Self::Actions => "Action items",
            Self::Questions => "Questions & insights",
            Self::Custom => "Custom",
        }
    }

    pub const fn prompt(self) -> &'static str {
        match self {
            Self::Summary => {
                "Provide a concise, well-structured summary of the meeting so far: main topics covered, key takeaways, and the current thread of discussion. Use bullet points."
            }
            Self::Actions => {
                "List all decisions reached and concrete action items mentioned in the transcript. Include owners and deadlines where stated. Keep it crisp and actionable."
            }
            Self::Questions => {
                "Identify open questions, unresolved disagreements, blind spots or risks, and suggest 3-5 useful follow-up questions to ask right now."
            }
            Self::Custom => "",
        }
    }
}

/// One persisted AI analysis result for a meeting.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct MeetingAnalysisEntry {
    pub id: String,
    pub preset: String,
    pub prompt: String,
    pub response: String,
    pub model: String,
    pub created_at_ms: u64,
    pub elapsed_ms: u64,
    pub transcript_words: usize,
    #[serde(default)]
    pub live: bool,
}

/// Whether an analysis call is currently running for meeting `id`.
pub fn analysis_in_progress(id: &str) -> bool {
    RUNNING
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .contains(id)
}

/// The most recent analysis error recorded for meeting `id`, if any.
pub fn last_error(id: &str) -> Option<String> {
    LAST_ERRORS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(id)
        .cloned()
}

pub(crate) fn record_error(id: &str, error: String) {
    LAST_ERRORS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(id.to_owned(), error);
}

fn clear_error(id: &str) {
    LAST_ERRORS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .remove(id);
}

fn mark_running(id: &str) -> Option<RunningGuard> {
    let mut set = RUNNING.lock().unwrap_or_else(|error| error.into_inner());
    set.insert(id.to_owned())
        .then(|| RunningGuard(id.to_owned()))
}

struct RunningGuard(String);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        RUNNING
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(&self.0);
    }
}

/// Reads persisted analyses for `directory` (returns empty on missing/invalid file).
pub fn read_analyses(directory: &Path) -> Vec<MeetingAnalysisEntry> {
    let path = directory.join(ANALYSES_FILE);
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

/// Appends `entry` atomically to `<directory>/analyses.json` (owner-only).
pub fn append_analysis(directory: &Path, entry: &MeetingAnalysisEntry) -> Result<()> {
    let mut entries = read_analyses(directory);
    entries.push(entry.clone());
    if entries.len() > MAX_ANALYSES_PER_MEETING {
        let drop_count = entries.len() - MAX_ANALYSES_PER_MEETING;
        entries.drain(..drop_count);
    }
    let bytes = serde_json::to_vec_pretty(&entries)?;
    let path = directory.join(ANALYSES_FILE);
    crate::durable::write_private(&path, &bytes)?;
    let _ = set_owner_only(&path, false);
    Ok(())
}

/// Formats transcript entries for the LLM prompt, keeping the opening context
/// plus the full recent tail if longer than `max_chars`.
pub(super) fn format_transcript_for_ai(
    entries: &[TranscriptEntry],
    manifest: Option<&MeetingManifest>,
    max_chars: usize,
) -> (String, usize) {
    let default_speakers = super::Speakers::default();
    let labels = manifest
        .map(MeetingManifest::labels)
        .unwrap_or_else(|| super::Labels::by_track(&default_speakers));
    let mut lines = Vec::new();
    let mut word_count = 0_usize;
    for turn in coalesce_transcript(entries.iter().cloned()) {
        word_count += turn.text.split_whitespace().count();
        lines.push(format!(
            "[{}] {}: {}",
            format_duration(turn.start_ms),
            labels.of(&turn),
            turn.text.trim()
        ));
    }
    let joined = lines.join("\n");
    if joined.len() <= max_chars {
        return (joined, word_count);
    }
    let head_budget = max_chars / 5;
    let tail_budget = max_chars.saturating_sub(head_budget + 32);
    let head_end = joined.floor_char_boundary(head_budget);
    let tail_start = joined.ceil_char_boundary(joined.len().saturating_sub(tail_budget));
    let excerpt = format!(
        "{}\n\n[…earlier lines skipped…]\n\n{}",
        &joined[..head_end],
        &joined[tail_start..]
    );
    (excerpt, word_count)
}

/// Reads the current transcript (final `transcript.ndjson` or live
/// `transcript.rolling.ndjson`) from `directory`.
fn current_transcript(directory: &Path) -> (Vec<TranscriptEntry>, usize) {
    let final_path = directory.join("transcript.ndjson");
    let rolling_path = directory.join(super::transcript::ROLLING_FILE);
    let raw = fs::read_to_string(&final_path)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| fs::read_to_string(&rolling_path).ok())
        .unwrap_or_default();
    let entries: Vec<TranscriptEntry> = raw
        .lines()
        .filter_map(|line| serde_json::from_str::<TranscriptEntry>(line).ok())
        .collect();
    let words = entries
        .iter()
        .map(|entry| entry.text.split_whitespace().count())
        .sum();
    (entries, words)
}

/// Runs one AI analysis against `directory` and persists the result.
pub fn analyze_meeting(
    id: &str,
    directory: &Path,
    preset: AnalysisPreset,
    custom_prompt: &str,
    live: bool,
    cancel: &AtomicBool,
) -> Result<MeetingAnalysisEntry, String> {
    let (settings, secrets) = super::llm::configured()?;
    analyze_meeting_with(
        id,
        directory,
        preset,
        custom_prompt,
        live,
        &settings,
        &secrets,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_meeting_with(
    id: &str,
    directory: &Path,
    preset: AnalysisPreset,
    custom_prompt: &str,
    live: bool,
    settings: &crate::app_settings::MeetingAiSettings,
    secrets: &crate::transcription::remote::secrets::CustomSecrets,
    cancel: &AtomicBool,
) -> Result<MeetingAnalysisEntry, String> {
    let _guard = mark_running(id).ok_or_else(|| "an analysis is already running".to_string())?;
    clear_error(id);
    let (entries, _) = current_transcript(directory);
    if entries.is_empty() {
        return Err("there is no transcript to analyze yet".into());
    }
    let prompt_text = match preset {
        AnalysisPreset::Custom => {
            let trimmed = custom_prompt.trim();
            if trimmed.is_empty() {
                return Err("enter a prompt or pick a preset to analyze this meeting".into());
            }
            trimmed.to_owned()
        }
        other => other.prompt().to_owned(),
    };
    let manifest = read_manifest(directory).ok();
    let (transcript_text, transcript_words) =
        format_transcript_for_ai(&entries, manifest.as_ref(), MAX_PROMPT_TRANSCRIPT_CHARS);
    let system = "You are an expert meeting analyst assisting a participant. \
Each transcript line begins with [mm:ss] and a speaker label (`You` is the local user, \
`Them` or a named speaker is another participant). Ground every statement strictly in the \
transcript; do not invent facts, names, or numbers. Be concise and clear.";
    let user = format!("Task: {prompt_text}\n\nTranscript:\n{transcript_text}");

    let started = Instant::now();
    let response =
        super::llm::complete_with(settings, secrets, system, &user, ANALYSIS_TIMEOUT, cancel)?;
    let entry = MeetingAnalysisEntry {
        id: format!("a-{}", now_ms()),
        preset: preset.as_str().to_owned(),
        prompt: if preset == AnalysisPreset::Custom {
            prompt_text
        } else {
            preset.label().to_owned()
        },
        response,
        model: settings.effective_model(),
        created_at_ms: now_ms(),
        elapsed_ms: started.elapsed().as_millis() as u64,
        transcript_words,
        live,
    };
    append_analysis(directory, &entry)
        .map_err(|error| format!("could not save analysis: {error}"))?;
    Ok(entry)
}

/// Spawns a background on-demand analysis for meeting `id`.
pub fn spawn_analysis(
    id: String,
    preset: AnalysisPreset,
    custom_prompt: String,
    done: impl FnOnce(Result<MeetingAnalysisEntry, String>) + Send + 'static,
) -> bool {
    let Ok(dir) = super::root().map(|root| root.join(&id)) else {
        let error = "meeting folder was not found".to_owned();
        record_error(&id, error.clone());
        done(Err(error));
        return false;
    };
    let cancel = AtomicBool::new(false);
    thread::Builder::new()
        .name("hex-meeting-analysis".into())
        .spawn(move || {
            let result = analyze_meeting(&id, &dir, preset, &custom_prompt, false, &cancel);
            if let Err(ref error) = result {
                record_error(&id, error.clone());
            }
            done(result);
        })
        .is_ok()
}

/// Background worker running periodic live AI analysis while a meeting records.
pub(super) struct LiveAnalyzer {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LiveAnalyzer {
    pub(super) fn start(id: String, directory: PathBuf) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name("hex-live-analysis".into())
            .spawn(move || run_live_loop(id, directory, worker_stop))
            .ok();
        Self { stop, worker }
    }
}

impl Drop for LiveAnalyzer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn should_run_live_pass(
    enabled: bool,
    configured: bool,
    elapsed: Duration,
    interval: Duration,
    current_words: usize,
    last_words: usize,
) -> bool {
    enabled
        && configured
        && elapsed >= interval
        && current_words >= last_words.saturating_add(MIN_NEW_WORDS_LIVE)
}

fn run_live_loop(id: String, directory: PathBuf, stop: Arc<AtomicBool>) {
    let mut last_run = Instant::now() - Duration::from_secs(MAX_ANALYSES_PER_MEETING as u64);
    let mut last_words = 0_usize;
    while !stop.load(Ordering::Acquire) {
        let ai = crate::app_settings::meeting_ai();
        let interval = Duration::from_secs(ai.clamped_interval_secs());
        if ai.live_auto_analyze {
            let (_, words) = current_transcript(&directory);
            let ready = super::llm::configured().is_ok();
            if should_run_live_pass(
                ai.live_auto_analyze,
                ready,
                last_run.elapsed(),
                interval,
                words,
                last_words,
            ) {
                let preset = AnalysisPreset::from_str_lossy(&ai.live_preset);
                if let Ok(entry) =
                    analyze_meeting(&id, &directory, preset, &ai.live_custom_prompt, true, &stop)
                {
                    last_words = entry.transcript_words;
                }
                last_run = Instant::now();
            }
        }
        for _ in 0..50 {
            if stop.load(Ordering::Acquire) {
                return;
            }
            thread::sleep(LIVE_POLL_INTERVAL / 50);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_settings::{MeetingAiProvider, MeetingAiSettings};
    use crate::meeting::MeetingSource;
    use crate::transcription::remote::secrets::CustomSecrets;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    #[test]
    fn live_pass_gates_on_enabled_configured_interval_and_word_growth() {
        assert!(!should_run_live_pass(
            false,
            true,
            Duration::from_secs(90),
            Duration::from_secs(60),
            100,
            0
        ));
        assert!(!should_run_live_pass(
            true,
            false,
            Duration::from_secs(90),
            Duration::from_secs(60),
            100,
            0
        ));
        assert!(!should_run_live_pass(
            true,
            true,
            Duration::from_secs(30),
            Duration::from_secs(60),
            100,
            0
        ));
        assert!(!should_run_live_pass(
            true,
            true,
            Duration::from_secs(90),
            Duration::from_secs(60),
            40,
            20
        ));
        assert!(should_run_live_pass(
            true,
            true,
            Duration::from_secs(90),
            Duration::from_secs(60),
            45,
            20
        ));
    }

    #[test]
    fn analyzes_rolling_transcript_and_persists_owner_only_json() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let req = read_http_request(&mut stream);
            assert!(req.contains("Ship the fork on Friday"), "{req}");
            let body = r#"{"choices":[{"message":{"content":"- Decision: ship Friday."}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let dir = std::env::temp_dir().join(format!(
            "hex-analysis-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let entry = TranscriptEntry::new(
            MeetingSource::Microphone,
            0,
            2_000,
            "Ship the fork on Friday.",
        );
        fs::write(
            dir.join(super::super::transcript::ROLLING_FILE),
            format!("{}\n", serde_json::to_string(&entry).unwrap()),
        )
        .unwrap();

        let settings = MeetingAiSettings {
            provider: MeetingAiProvider::OpenaiCompatible,
            base_url: format!("http://{addr}/v1"),
            model: "test-model".into(),
            ..Default::default()
        };
        let saved = analyze_meeting_with(
            "m-test",
            &dir,
            AnalysisPreset::Actions,
            "",
            true,
            &settings,
            &CustomSecrets::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(saved.response, "- Decision: ship Friday.");
        assert!(saved.live);
        assert_eq!(read_analyses(&dir).len(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join(ANALYSES_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        fs::remove_dir_all(dir).unwrap();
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
