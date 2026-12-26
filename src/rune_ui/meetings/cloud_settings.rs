//! Meetings › Settings cards for online/real-time meeting transcription
//! (`Azure MAI-Transcribe-2.5`, OpenRouter, OpenAI, Deepgram, etc.) and direct
//! LLM API analysis/summaries (OpenAI-compatible, Anthropic, Google Gemini).
//!
//! API keys are saved directly into owner-only `0600` `remote-secrets.json`
//! under `meeting:chunked:*`, `meeting:streaming:*`, and `meeting:ai:*` slots,
//! never inside `settings.json`.

use std::collections::BTreeMap;

use rune::{El, TextEdit, row, text};
use rune_kit::TextInput;

use super::super::controls::{
    ButtonKind, CardRow, DESCRIPTION, Paint, button, icon_row, icon_toggle_row, section,
};
use super::super::general::pick_select;
use super::super::{Ui, icons};
use crate::app_settings::{
    CustomProtocol, MeetingAiProvider, MeetingTranscriptionMode, StreamingProtocol,
};
use crate::desktop::i18n::tr;
use crate::meeting::analysis::AnalysisPreset;
use crate::transcription::remote::secrets::{has_meeting_secret, save_meeting_secret};

const INPUT_W: f32 = 240.0;
const INTERVAL_CHOICES: [u64; 4] = [30, 60, 120, 300];
const INTERVAL_LABELS: [&str; 4] = ["30 sec", "1 min", "2 min", "5 min"];

/// Transient text-edit state for the Cloud Transcription & AI Analysis cards.
#[derive(Default)]
pub(in crate::rune_ui) struct CloudDraft {
    pub(super) synced: bool,
    pub(super) chunked_base_url: TextEdit,
    pub(super) chunked_model: TextEdit,
    pub(super) chunked_language: TextEdit,
    pub(super) chunked_api_key: TextEdit,
    pub(super) streaming_url: TextEdit,
    pub(super) streaming_model: TextEdit,
    pub(super) streaming_language: TextEdit,
    pub(super) streaming_api_key: TextEdit,
    pub(super) ai_base_url: TextEdit,
    pub(super) ai_model: TextEdit,
    pub(super) ai_api_key: TextEdit,
    pub(super) ai_custom_prompt: TextEdit,
    pub(super) chunked_notice: Option<(String, bool)>,
    pub(super) streaming_notice: Option<(String, bool)>,
    pub(super) ai_notice: Option<(String, bool)>,
}

impl CloudDraft {
    /// Seeds draft text fields from the current saved settings once (or on
    /// explicit refresh).
    pub(in crate::rune_ui) fn ensure_synced(
        &mut self,
        settings: &crate::app_settings::AppSettings,
    ) {
        if self.synced {
            return;
        }
        self.sync(settings);
    }

    pub(in crate::rune_ui) fn sync(&mut self, settings: &crate::app_settings::AppSettings) {
        let cloud = &settings.meetings.cloud_transcription;
        let ai = &settings.meetings.ai;
        self.chunked_base_url = TextEdit::new(&cloud.chunked_base_url);
        self.chunked_model = TextEdit::new(&cloud.chunked_model);
        self.chunked_language = TextEdit::new(&cloud.chunked_language);
        self.streaming_url = TextEdit::new(&cloud.streaming_url);
        self.streaming_model = TextEdit::new(&cloud.streaming_model);
        self.streaming_language = TextEdit::new(&cloud.streaming_language);
        self.ai_base_url = TextEdit::new(&ai.base_url);
        self.ai_model = TextEdit::new(&ai.model);
        self.ai_custom_prompt = TextEdit::new(&ai.live_custom_prompt);
        self.synced = true;
    }
}

/// Meetings › Settings › Cloud transcription section.
pub(in crate::rune_ui) fn cloud_transcription_section(
    ui: &Ui,
    p: Paint,
    layer: &mut Vec<El>,
) -> El {
    let cloud = &ui.settings.meetings.cloud_transcription;
    let draft = &ui.meetings.cloud;
    let mode_idx = MeetingTranscriptionMode::ALL
        .iter()
        .position(|m| *m == cloud.mode)
        .unwrap_or(0);
    let mut rows: Vec<CardRow> = vec![
        icon_row(
            p,
            "meeting-transcription-mode-row",
            &icons::WAVE,
            tr("Transcription engine"),
            Some(match cloud.mode {
                MeetingTranscriptionMode::Local => {
                    tr("Transcribes on this device using your local speech model")
                }
                MeetingTranscriptionMode::RemoteChunked => tr(
                    "Sends rolling audio chunks to Azure MAI-Transcribe-2.5, OpenRouter, or another API",
                ),
                MeetingTranscriptionMode::RemoteStreaming => {
                    tr("Streams live PCM16 audio over WebSocket for low-latency captions")
                }
            }),
            pick_select(
                ui,
                p,
                "meeting-transcription-mode",
                tr("Transcription engine"),
                MeetingTranscriptionMode::ALL
                    .iter()
                    .map(|m| tr(m.label()))
                    .collect(),
                mode_idx,
                |ui, idx| {
                    let next = MeetingTranscriptionMode::ALL[idx];
                    ui.update(|settings| {
                        settings.meetings.cloud_transcription.mode = next;
                    });
                },
                layer,
            ),
        )
        .into(),
    ];

    match cloud.mode {
        MeetingTranscriptionMode::Local => {
            rows.push(
                icon_row(
                    p,
                    "meeting-local-model-row",
                    &icons::WAVE,
                    tr("Local speech model"),
                    Some(tr(
                        "Choose or download the on-device speech model used in local mode",
                    )),
                    button(
                        p,
                        "meeting-local-model-picker",
                        tr("Choose model…"),
                        ButtonKind::Secondary,
                        |ui: &mut Ui, _| super::super::picker::open(ui),
                    ),
                )
                .into(),
            );
        }
        MeetingTranscriptionMode::RemoteChunked => {
            rows.extend(chunked_rows(ui, p, draft, layer));
        }
        MeetingTranscriptionMode::RemoteStreaming => {
            rows.extend(streaming_rows(ui, p, draft, layer));
        }
    }

    section(
        p,
        "meeting-cloud-transcription",
        tr("Cloud transcription"),
        rows,
    )
}

fn chunked_rows(ui: &Ui, p: Paint, draft: &CloudDraft, layer: &mut Vec<El>) -> Vec<CardRow> {
    let cloud = &ui.settings.meetings.cloud_transcription;
    let protocol_idx = CustomProtocol::ALL
        .iter()
        .position(|pr| *pr == cloud.chunked_protocol)
        .unwrap_or(0);
    let slot = cloud.chunked_secret_slot();
    let key_saved = has_meeting_secret(&slot);

    let mut rows: Vec<CardRow> = vec![
        icon_row(
            p,
            "meeting-chunked-protocol-row",
            &rune_theme_opencode::icons::SETTINGS_GEAR,
            tr("Provider protocol"),
            None,
            pick_select(
                ui,
                p,
                "meeting-chunked-protocol",
                tr("Provider protocol"),
                CustomProtocol::ALL.iter().map(|pr| pr.label()).collect(),
                protocol_idx,
                |ui, idx| {
                    let next = CustomProtocol::ALL[idx];
                    ui.update(|settings| {
                        let c = &mut settings.meetings.cloud_transcription;
                        c.chunked_protocol = next;
                        c.chunked_base_url.clear();
                        if next == CustomProtocol::AzureSpeechFast {
                            c.chunked_model = crate::app_settings::DEFAULT_AZURE_FAST_MODEL.into();
                        }
                    });
                    ui.meetings.cloud.chunked_base_url = TextEdit::new("");
                    ui.meetings.cloud.chunked_model =
                        TextEdit::new(if next == CustomProtocol::AzureSpeechFast {
                            crate::app_settings::DEFAULT_AZURE_FAST_MODEL
                        } else {
                            ""
                        });
                    ui.meetings.cloud.chunked_api_key = TextEdit::new("");
                    ui.meetings.cloud.chunked_notice = None;
                },
                layer,
            ),
        )
        .into(),
        text_field_row(
            p,
            "meeting-chunked-base-url",
            tr("Base URL"),
            Some(tr("Leave blank to use the protocol default")),
            &draft.chunked_base_url,
            cloud.chunked_protocol.default_base_url(),
            |ui| &mut ui.meetings.cloud.chunked_base_url,
            save_chunked_fields,
        )
        .into(),
        text_field_row(
            p,
            "meeting-chunked-model",
            tr("Model"),
            Some(tr(
                "e.g. MAI-Transcribe-2.5 or microsoft/mai-transcribe-2.5",
            )),
            &draft.chunked_model,
            crate::app_settings::DEFAULT_AZURE_FAST_MODEL,
            |ui| &mut ui.meetings.cloud.chunked_model,
            save_chunked_fields,
        )
        .into(),
        text_field_row(
            p,
            "meeting-chunked-language",
            tr("Language"),
            Some(tr("Optional BCP-47 locale (e.g. en-US). Blank = auto")),
            &draft.chunked_language,
            "auto",
            |ui| &mut ui.meetings.cloud.chunked_language,
            save_chunked_fields,
        )
        .into(),
        api_key_row(
            p,
            "meeting-chunked-api-key",
            tr("API key"),
            key_saved,
            &draft.chunked_api_key,
            |ui| &mut ui.meetings.cloud.chunked_api_key,
            |ui| {
                let slot = ui
                    .settings
                    .meetings
                    .cloud_transcription
                    .chunked_secret_slot();
                let key = ui.meetings.cloud.chunked_api_key.text.trim().to_owned();
                if key.is_empty() {
                    ui.meetings.cloud.chunked_notice = Some((
                        "Enter an API key to save, or click Clear to remove the saved key".into(),
                        true,
                    ));
                    return;
                }
                let notice = match save_meeting_secret(&slot, key, BTreeMap::new()) {
                    Ok(()) => {
                        ui.meetings.cloud.chunked_api_key = TextEdit::new("");
                        ("Saved securely in remote-secrets.json".into(), false)
                    }
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.chunked_notice = Some(notice);
            },
            |ui| {
                let slot = ui
                    .settings
                    .meetings
                    .cloud_transcription
                    .chunked_secret_slot();
                let notice = match save_meeting_secret(&slot, String::new(), BTreeMap::new()) {
                    Ok(()) => ("Cleared saved API key".into(), false),
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.chunked_notice = Some(notice);
            },
        )
        .into(),
    ];

    if cloud.chunked_protocol == CustomProtocol::AzureSpeechFast {
        rows.push(
            icon_toggle_row(
                p,
                "meeting-chunked-diarization",
                &icons::TAG,
                tr("Speaker diarization"),
                tr("Request speaker separation labels from Azure MAI-Transcribe-2.5"),
                cloud.chunked_diarization,
                |ui: &mut Ui| {
                    let next = !ui.settings.meetings.cloud_transcription.chunked_diarization;
                    ui.update(|settings| {
                        settings.meetings.cloud_transcription.chunked_diarization = next;
                    });
                },
            )
            .into(),
        );
    }

    rows.push(
        save_action_row(
            p,
            "meeting-chunked-save",
            draft.chunked_notice.as_ref(),
            save_chunked_fields,
        )
        .into(),
    );
    rows
}

fn streaming_rows(ui: &Ui, p: Paint, draft: &CloudDraft, layer: &mut Vec<El>) -> Vec<CardRow> {
    let cloud = &ui.settings.meetings.cloud_transcription;
    let protocol_idx = StreamingProtocol::ALL
        .iter()
        .position(|pr| *pr == cloud.streaming_protocol)
        .unwrap_or(0);
    let slot = cloud.streaming_protocol.secret_slot();
    let key_saved = has_meeting_secret(&slot);
    let placeholder_url = if cloud.streaming_protocol == StreamingProtocol::AzureMaiRealtime {
        "wss://<resource>.services.ai.azure.com/mai/v1/realtime"
    } else {
        cloud.streaming_protocol.default_url()
    };

    vec![
        icon_row(
            p,
            "meeting-streaming-protocol-row",
            &rune_theme_opencode::icons::SETTINGS_GEAR,
            tr("Streaming service"),
            None,
            pick_select(
                ui,
                p,
                "meeting-streaming-protocol",
                tr("Streaming service"),
                StreamingProtocol::ALL.iter().map(|pr| pr.label()).collect(),
                protocol_idx,
                |ui, idx| {
                    let next = StreamingProtocol::ALL[idx];
                    ui.update(|settings| {
                        let c = &mut settings.meetings.cloud_transcription;
                        c.streaming_protocol = next;
                        c.streaming_url.clear();
                        c.streaming_model = next.default_model().to_owned();
                    });
                    ui.meetings.cloud.streaming_url = TextEdit::new("");
                    ui.meetings.cloud.streaming_model = TextEdit::new(next.default_model());
                    ui.meetings.cloud.streaming_api_key = TextEdit::new("");
                    ui.meetings.cloud.streaming_notice = None;
                },
                layer,
            ),
        )
        .into(),
        text_field_row(
            p,
            "meeting-streaming-url",
            tr("Endpoint URL"),
            Some(tr("WebSocket wss:// endpoint for live transcription")),
            &draft.streaming_url,
            placeholder_url,
            |ui| &mut ui.meetings.cloud.streaming_url,
            save_streaming_fields,
        )
        .into(),
        text_field_row(
            p,
            "meeting-streaming-model",
            tr("Model / deployment"),
            None,
            &draft.streaming_model,
            cloud.streaming_protocol.default_model(),
            |ui| &mut ui.meetings.cloud.streaming_model,
            save_streaming_fields,
        )
        .into(),
        text_field_row(
            p,
            "meeting-streaming-language",
            tr("Language"),
            Some(tr("Optional BCP-47 locale (e.g. en-US). Blank = auto")),
            &draft.streaming_language,
            "auto",
            |ui| &mut ui.meetings.cloud.streaming_language,
            save_streaming_fields,
        )
        .into(),
        api_key_row(
            p,
            "meeting-streaming-api-key",
            tr("API key"),
            key_saved,
            &draft.streaming_api_key,
            |ui| &mut ui.meetings.cloud.streaming_api_key,
            |ui| {
                let slot = ui
                    .settings
                    .meetings
                    .cloud_transcription
                    .streaming_protocol
                    .secret_slot();
                let key = ui.meetings.cloud.streaming_api_key.text.trim().to_owned();
                if key.is_empty() {
                    ui.meetings.cloud.streaming_notice = Some((
                        "Enter an API key to save, or click Clear to remove the saved key".into(),
                        true,
                    ));
                    return;
                }
                let notice = match save_meeting_secret(&slot, key, BTreeMap::new()) {
                    Ok(()) => {
                        ui.meetings.cloud.streaming_api_key = TextEdit::new("");
                        ("Saved securely in remote-secrets.json".into(), false)
                    }
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.streaming_notice = Some(notice);
            },
            |ui| {
                let slot = ui
                    .settings
                    .meetings
                    .cloud_transcription
                    .streaming_protocol
                    .secret_slot();
                let notice = match save_meeting_secret(&slot, String::new(), BTreeMap::new()) {
                    Ok(()) => ("Cleared saved API key".into(), false),
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.streaming_notice = Some(notice);
            },
        )
        .into(),
        save_action_row(
            p,
            "meeting-streaming-save",
            draft.streaming_notice.as_ref(),
            save_streaming_fields,
        )
        .into(),
    ]
}

/// Meetings › Settings › AI analysis section.
pub(in crate::rune_ui) fn ai_analysis_section(ui: &Ui, p: Paint, layer: &mut Vec<El>) -> El {
    let ai = &ui.settings.meetings.ai;
    let draft = &ui.meetings.cloud;
    let provider_idx = MeetingAiProvider::ALL
        .iter()
        .position(|pr| *pr == ai.provider)
        .unwrap_or(0);
    let slot = ai.provider.secret_slot();
    let key_saved = has_meeting_secret(&slot);
    let interval_idx = INTERVAL_CHOICES
        .iter()
        .position(|secs| *secs == ai.live_interval_secs)
        .unwrap_or(1);
    let preset_val = AnalysisPreset::from_str_lossy(&ai.live_preset);
    let preset_idx = AnalysisPreset::ALL
        .iter()
        .position(|pr| *pr == preset_val)
        .unwrap_or(0);

    let mut rows: Vec<CardRow> = vec![
        icon_row(
            p,
            "meeting-ai-provider-row",
            &icons::SPARKLES,
            tr("AI provider"),
            Some(tr(
                "Used for live transcript analysis, and for Summaries when set to AI API",
            )),
            pick_select(
                ui,
                p,
                "meeting-ai-provider",
                tr("AI provider"),
                MeetingAiProvider::ALL.iter().map(|pr| pr.label()).collect(),
                provider_idx,
                |ui, idx| {
                    let next = MeetingAiProvider::ALL[idx];
                    ui.update(|settings| {
                        settings.meetings.ai.provider = next;
                        settings.meetings.ai.base_url.clear();
                        settings.meetings.ai.model = next.default_model().to_owned();
                    });
                    ui.meetings.cloud.ai_base_url = TextEdit::new("");
                    ui.meetings.cloud.ai_model = TextEdit::new(next.default_model());
                    ui.meetings.cloud.ai_api_key = TextEdit::new("");
                    ui.meetings.cloud.ai_notice = None;
                },
                layer,
            ),
        )
        .into(),
        text_field_row(
            p,
            "meeting-ai-base-url",
            tr("Base URL"),
            Some(tr(
                "Leave blank for the provider default (works with OpenRouter / Azure / Ollama)",
            )),
            &draft.ai_base_url,
            ai.provider.default_base_url(),
            |ui| &mut ui.meetings.cloud.ai_base_url,
            save_ai_fields,
        )
        .into(),
        text_field_row(
            p,
            "meeting-ai-model",
            tr("Model"),
            None,
            &draft.ai_model,
            ai.provider.default_model(),
            |ui| &mut ui.meetings.cloud.ai_model,
            save_ai_fields,
        )
        .into(),
        api_key_row(
            p,
            "meeting-ai-api-key",
            tr("API key"),
            key_saved,
            &draft.ai_api_key,
            |ui| &mut ui.meetings.cloud.ai_api_key,
            |ui| {
                let slot = ui.settings.meetings.ai.provider.secret_slot();
                let key = ui.meetings.cloud.ai_api_key.text.trim().to_owned();
                if key.is_empty() {
                    ui.meetings.cloud.ai_notice = Some((
                        "Enter an API key to save, or click Clear to remove the saved key".into(),
                        true,
                    ));
                    return;
                }
                let notice = match save_meeting_secret(&slot, key, BTreeMap::new()) {
                    Ok(()) => {
                        ui.meetings.cloud.ai_api_key = TextEdit::new("");
                        ("Saved securely in remote-secrets.json".into(), false)
                    }
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.ai_notice = Some(notice);
            },
            |ui| {
                let slot = ui.settings.meetings.ai.provider.secret_slot();
                let notice = match save_meeting_secret(&slot, String::new(), BTreeMap::new()) {
                    Ok(()) => ("Cleared saved API key".into(), false),
                    Err(error) => (error, true),
                };
                ui.meetings.cloud.ai_notice = Some(notice);
            },
        )
        .into(),
        icon_toggle_row(
            p,
            "meeting-ai-live-auto",
            &icons::CLOCK,
            tr("Auto-analyze live meetings"),
            tr("Periodically passes the live transcript to your AI model during a recording"),
            ai.live_auto_analyze,
            |ui: &mut Ui| {
                let next = !ui.settings.meetings.ai.live_auto_analyze;
                ui.update(|settings| settings.meetings.ai.live_auto_analyze = next);
            },
        )
        .into(),
        icon_row(
            p,
            "meeting-ai-interval-row",
            &icons::CLOCK,
            tr("Live refresh interval"),
            None,
            pick_select(
                ui,
                p,
                "meeting-ai-interval",
                tr("Live refresh interval"),
                INTERVAL_LABELS.iter().map(|l| tr(l)).collect(),
                interval_idx,
                |ui, idx| {
                    let secs = INTERVAL_CHOICES[idx];
                    ui.update(|settings| settings.meetings.ai.live_interval_secs = secs);
                },
                layer,
            ),
        )
        .into(),
        icon_row(
            p,
            "meeting-ai-preset-row",
            &icons::LIST,
            tr("Default live prompt"),
            None,
            pick_select(
                ui,
                p,
                "meeting-ai-preset",
                tr("Default live prompt"),
                AnalysisPreset::ALL
                    .iter()
                    .map(|pr| tr(pr.label()))
                    .collect(),
                preset_idx,
                |ui, idx| {
                    let preset = AnalysisPreset::ALL[idx].as_str().to_owned();
                    ui.update(|settings| settings.meetings.ai.live_preset = preset);
                },
                layer,
            ),
        )
        .into(),
    ];

    if preset_val == AnalysisPreset::Custom {
        rows.push(
            text_field_row(
                p,
                "meeting-ai-custom-prompt",
                tr("Custom live prompt"),
                None,
                &draft.ai_custom_prompt,
                "Track decisions, risks, and open commitments",
                |ui| &mut ui.meetings.cloud.ai_custom_prompt,
                save_ai_fields,
            )
            .into(),
        );
    }

    rows.push(
        save_action_row(
            p,
            "meeting-ai-save",
            draft.ai_notice.as_ref(),
            save_ai_fields,
        )
        .into(),
    );
    section(p, "meeting-ai-analysis", tr("AI analysis"), rows)
}

fn save_chunked_fields(ui: &mut Ui) {
    let base_url = ui.meetings.cloud.chunked_base_url.text.trim().to_owned();
    let model = ui.meetings.cloud.chunked_model.text.trim().to_owned();
    let language = ui.meetings.cloud.chunked_language.text.trim().to_owned();
    let pending_key = ui.meetings.cloud.chunked_api_key.text.trim().to_owned();
    ui.update(|settings| {
        let c = &mut settings.meetings.cloud_transcription;
        c.chunked_base_url = base_url;
        c.chunked_model = model;
        c.chunked_language = language;
    });
    if !pending_key.is_empty() {
        let slot = ui
            .settings
            .meetings
            .cloud_transcription
            .chunked_secret_slot();
        if let Err(error) = save_meeting_secret(&slot, pending_key, BTreeMap::new()) {
            ui.meetings.cloud.chunked_notice = Some((error, true));
            return;
        }
        ui.meetings.cloud.chunked_api_key = TextEdit::new("");
    }
    ui.meetings.cloud.chunked_notice = Some(("Saved cloud transcription settings".into(), false));
}

fn save_streaming_fields(ui: &mut Ui) {
    let url = ui.meetings.cloud.streaming_url.text.trim().to_owned();
    let model = ui.meetings.cloud.streaming_model.text.trim().to_owned();
    let language = ui.meetings.cloud.streaming_language.text.trim().to_owned();
    let pending_key = ui.meetings.cloud.streaming_api_key.text.trim().to_owned();
    ui.update(|settings| {
        let c = &mut settings.meetings.cloud_transcription;
        c.streaming_url = url;
        c.streaming_model = model;
        c.streaming_language = language;
    });
    if !pending_key.is_empty() {
        let slot = ui
            .settings
            .meetings
            .cloud_transcription
            .streaming_protocol
            .secret_slot();
        if let Err(error) = save_meeting_secret(&slot, pending_key, BTreeMap::new()) {
            ui.meetings.cloud.streaming_notice = Some((error, true));
            return;
        }
        ui.meetings.cloud.streaming_api_key = TextEdit::new("");
    }
    ui.meetings.cloud.streaming_notice = Some(("Saved streaming settings".into(), false));
}

fn save_ai_fields(ui: &mut Ui) {
    let base_url = ui.meetings.cloud.ai_base_url.text.trim().to_owned();
    let model = ui.meetings.cloud.ai_model.text.trim().to_owned();
    let custom_prompt = ui.meetings.cloud.ai_custom_prompt.text.trim().to_owned();
    let pending_key = ui.meetings.cloud.ai_api_key.text.trim().to_owned();
    ui.update(|settings| {
        let ai = &mut settings.meetings.ai;
        ai.base_url = base_url;
        ai.model = model;
        ai.live_custom_prompt = custom_prompt;
    });
    if !pending_key.is_empty() {
        let slot = ui.settings.meetings.ai.provider.secret_slot();
        if let Err(error) = save_meeting_secret(&slot, pending_key, BTreeMap::new()) {
            ui.meetings.cloud.ai_notice = Some((error, true));
            return;
        }
        ui.meetings.cloud.ai_api_key = TextEdit::new("");
    }
    ui.meetings.cloud.ai_notice = Some(("Saved AI analysis settings".into(), false));
}

#[allow(clippy::too_many_arguments)]
fn text_field_row(
    p: Paint,
    key: &'static str,
    title: &'static str,
    description: Option<&'static str>,
    edit: &TextEdit,
    placeholder: &str,
    accessor: fn(&mut Ui) -> &mut TextEdit,
    on_submit: fn(&mut Ui),
) -> El {
    let input = TextInput::new(edit)
        .label(title)
        .placeholder(placeholder)
        .width(Some(INPUT_W))
        .on_edit(accessor)
        .on_submit(move |ui: &mut Ui, _| on_submit(ui))
        .build(p.k)
        .key(key);
    icon_row(
        p,
        &format!("{key}-row"),
        &icons::PEN,
        title,
        description,
        input,
    )
}

#[allow(clippy::too_many_arguments)]
fn api_key_row(
    p: Paint,
    key: &'static str,
    title: &'static str,
    saved: bool,
    edit: &TextEdit,
    accessor: fn(&mut Ui) -> &mut TextEdit,
    on_save: fn(&mut Ui),
    on_clear: fn(&mut Ui),
) -> El {
    let placeholder = if saved {
        tr("Key saved — enter to replace")
    } else {
        tr("Enter API key")
    };
    let description = if saved {
        tr("Stored in owner-only remote-secrets.json")
    } else {
        tr("Stored locally in remote-secrets.json, never in settings.json")
    };
    let input = TextInput::new(edit)
        .secure()
        .label(title)
        .placeholder(placeholder)
        .width(Some(190.0))
        .on_edit(accessor)
        .on_submit(move |ui: &mut Ui, _| on_save(ui))
        .build(p.k)
        .key(key);
    let mut controls = row().gap(6.0).center_y().child(input).child(button(
        p,
        &format!("{key}-save"),
        tr("Save key"),
        ButtonKind::Secondary,
        move |ui: &mut Ui, _| on_save(ui),
    ));
    if saved {
        controls = controls.child(button(
            p,
            &format!("{key}-clear"),
            tr("Clear"),
            ButtonKind::Secondary,
            move |ui: &mut Ui, _| on_clear(ui),
        ));
    }
    icon_row(
        p,
        &format!("{key}-row"),
        &icons::TAG,
        title,
        Some(description),
        controls,
    )
}

fn save_action_row(
    p: Paint,
    key: &'static str,
    notice: Option<&(String, bool)>,
    on_save: fn(&mut Ui),
) -> El {
    let note = match notice {
        Some((msg, is_error)) => text(msg.clone())
            .font(DESCRIPTION)
            .color(if *is_error { p.danger() } else { p.muted() })
            .wrap(),
        None => text(tr("Save changes to apply to new meetings"))
            .font(DESCRIPTION)
            .color(p.muted())
            .wrap(),
    };
    row()
        .key(key)
        .px(super::super::controls::METRICS.row_px)
        .py(8.0)
        .justify_between()
        .center_y()
        .gap(12.0)
        .child(note)
        .child(button(
            p,
            &format!("{key}-button"),
            tr("Save"),
            ButtonKind::Secondary,
            move |ui: &mut Ui, _| on_save(ui),
        ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_settings::AppSettings;
    use crate::rune_ui::onboarding::Tour;
    use crate::rune_ui::sidebar::Pane;
    use crate::rune_ui::{Service, offscreen, view};
    use rune::Env;
    use rune::text::TextSystem;

    #[test]
    fn defaults_are_meetings_focused_with_no_onboarding_or_capture() {
        let settings = AppSettings::default();
        assert!(settings.meetings.enabled);
        assert!(!settings.enable_on_launch);
        #[cfg(hex_capture)]
        assert!(!settings.capture.enabled);

        let ui = Ui::with(settings.clone(), Service::Fixture(Vec::new()));
        assert!(Tour::start(&settings, &ui.platform).is_none());
        assert_eq!(ui.pane, Pane::Meetings);
        assert_eq!(ui.meetings.view, super::super::View::Recordings);
    }

    #[test]
    fn sidebar_only_shows_meetings_and_settings_and_opens_cloud_cards() {
        let ui = Ui::with(AppSettings::default(), Service::Fixture(Vec::new()));
        let text = TextSystem::new(rune_theme_opencode::FONTS, rune_theme_opencode::FAMILIES);
        let mut rt = offscreen::runtime(ui, view, (980.0, 1720.0), Env::new(true, 2.0), text);
        rt.settle_all();
        rt.frame(0.0);

        assert!(rt.find("nav-meetings").is_some());
        assert!(rt.find("nav-meeting-settings").is_some());
        for hidden in [
            "nav-general",
            "nav-output",
            "nav-history",
            "nav-labs",
            "nav-annotate",
            "nav-capture",
            "meetings-view",
        ] {
            assert!(rt.find(hidden).is_none(), "{hidden} should be hidden");
        }

        let (x, y) = rt.find("nav-meeting-settings").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.settle_all();
        rt.frame(0.0);

        assert_eq!(rt.state.meetings.view, super::super::View::Settings);
        assert!(rt.find("meeting-cloud-transcription").is_some());
        assert!(
            rt.find("meeting-transcription-mode-control-trigger")
                .is_some()
        );
        assert!(rt.find("meeting-ai-analysis").is_some());
        assert!(rt.find("meeting-ai-provider-control-trigger").is_some());
        assert!(rt.find("meeting-audio").is_some());
    }
}
