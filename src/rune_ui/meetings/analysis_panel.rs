//! In-meeting AI Analysis / Ask AI panel for the Meetings detail view.
//!
//! Lets users pass the live rolling transcript or completed transcript to the
//! configured direct LLM API with one-click presets or a custom prompt, toggle
//! periodic live auto-analysis during active calls, copy results, and browse
//! prior analyses persisted in `analyses.json`.

use rune::{El, TextEdit, Tx, col, row, text};
use rune_kit::{Loader, TextInput};

use super::super::Ui;
use super::super::controls::{ButtonKind, DESCRIPTION, Paint, button, card_surface, toggle_row};
use super::super::lists::{Tone, error_panel};
use super::{Meeting, View, ask, copy};
use crate::desktop::i18n::tr;
use crate::meeting::analysis::AnalysisPreset;
use crate::rune_ui::platform::MeetingRequest;

/// Renders the AI Analysis panel when opened, running, or containing saved
/// analyses for `meeting`.
pub(super) fn panel(ui: &Ui, p: Paint, meeting: &Meeting) -> Option<El> {
    let active = meeting.status.is_active();
    let show = ui.meetings.analysis_open
        || meeting.analysis_running
        || meeting.analysis_error.is_some()
        || !meeting.analyses.is_empty();
    if !show {
        return None;
    }

    let configured = crate::meeting::llm::configured().is_ok();
    let id = meeting.id.clone();

    let mut content = col()
        .key("analysis-panel")
        .gap(12.0)
        .px(14.0)
        .py(14.0)
        .child(
            row()
                .key("analysis-header")
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(super::detail::body_heading(
                    p,
                    "analysis-label",
                    tr("AI analysis"),
                ))
                .children((!meeting.analysis_running && configured).then(|| {
                    row()
                        .key("analysis-presets")
                        .gap(6.0)
                        .child(preset_btn(p, &id, AnalysisPreset::Summary))
                        .child(preset_btn(p, &id, AnalysisPreset::Actions))
                        .child(preset_btn(p, &id, AnalysisPreset::Questions))
                })),
        );

    if !configured {
        content = content.child(
            row()
                .key("analysis-unconfigured")
                .justify_between()
                .center_y()
                .gap(12.0)
                .child(
                    text(tr(
                        "Add an AI API key in Meetings › Settings to analyze live transcripts.",
                    ))
                    .font(DESCRIPTION)
                    .color(p.muted())
                    .wrap(),
                )
                .child(button(
                    p,
                    "analysis-open-settings",
                    tr("Open AI settings"),
                    ButtonKind::Secondary,
                    |ui: &mut Ui, tx: &mut Tx| {
                        ui.meetings.cloud.ensure_synced(&ui.settings);
                        super::select_view(ui, View::Settings, tx);
                    },
                )),
        );
    } else {
        if active {
            content = content.child(toggle_row(
                p,
                "analysis-live-auto",
                tr("Auto-analyze live"),
                Some(tr("Refresh automatically as new speech is transcribed")),
                ui.settings.meetings.ai.live_auto_analyze,
                |ui: &mut Ui| {
                    let next = !ui.settings.meetings.ai.live_auto_analyze;
                    ui.update(|settings| settings.meetings.ai.live_auto_analyze = next);
                },
            ));
        }

        let prompt_id = id.clone();
        let prompt_input = TextInput::new(&ui.meetings.analysis_prompt)
            .label(tr("Ask about this transcript"))
            .placeholder(tr("Ask AI a question about this meeting…"))
            .width(Some(320.0))
            .on_edit(|ui: &mut Ui| &mut ui.meetings.analysis_prompt)
            .on_submit(move |ui: &mut Ui, _| run_custom(ui, prompt_id.clone()))
            .build(p.k)
            .key("analysis-prompt");

        let run_id = id.clone();
        let prompt_row = row()
            .key("analysis-prompt-row")
            .gap(8.0)
            .center_y()
            .child(prompt_input)
            .child(button(
                p,
                "analysis-run",
                if meeting.analysis_running {
                    tr("Analyzing…")
                } else {
                    tr("Run")
                },
                ButtonKind::Secondary,
                move |ui: &mut Ui, _| run_custom(ui, run_id.clone()),
            ));
        content = content.child(prompt_row);
    }

    if let Some(error) = meeting.analysis_error.as_deref()
        && !meeting.analysis_running
    {
        content = content.child(error_panel(
            p,
            "analysis-error",
            tr("Analysis failed."),
            error,
            Tone::Danger,
        ));
    }

    if meeting.analysis_running {
        content = content.child(
            row()
                .key("analysis-running")
                .gap(8.0)
                .center_y()
                .child(Loader::new().build(p.k))
                .child(
                    text(tr("Analyzing transcript…"))
                        .font(DESCRIPTION)
                        .color(p.muted()),
                ),
        );
    }

    if let Some(latest) = meeting.analyses.last() {
        content = content.child(analysis_entry_card(ui, p, &id, latest, 0, true));
        if meeting.analyses.len() > 1 {
            let earlier = meeting.analyses.iter().rev().skip(1).take(4);
            let mut history = col().key("analysis-history").gap(8.0).child(
                text(tr("Earlier analyses"))
                    .font(DESCRIPTION)
                    .color(p.muted()),
            );
            for (idx, entry) in earlier.enumerate() {
                history = history.child(analysis_entry_card(ui, p, &id, entry, idx + 1, false));
            }
            content = content.child(history);
        }
    }

    Some(card_surface(p, "meeting-analysis-card").child(content))
}

fn preset_btn(p: Paint, meeting_id: &str, preset: AnalysisPreset) -> El {
    let id = meeting_id.to_owned();
    button(
        p,
        &format!("analysis-preset-{}", preset.as_str()),
        tr(preset.label()),
        ButtonKind::Secondary,
        move |ui: &mut Ui, _| {
            ask(
                ui,
                MeetingRequest::Analyze {
                    id: id.clone(),
                    preset,
                    prompt: String::new(),
                },
            );
        },
    )
}

fn run_custom(ui: &mut Ui, id: String) {
    let prompt = ui.meetings.analysis_prompt.text.trim().to_owned();
    let preset = if prompt.is_empty() {
        AnalysisPreset::Summary
    } else {
        AnalysisPreset::Custom
    };
    ask(ui, MeetingRequest::Analyze { id, preset, prompt });
    ui.meetings.analysis_prompt = TextEdit::new("");
}

fn analysis_entry_card(
    ui: &Ui,
    p: Paint,
    meeting_id: &str,
    entry: &crate::meeting::analysis::MeetingAnalysisEntry,
    idx: usize,
    is_latest: bool,
) -> El {
    let what = format!("analysis-{idx}");
    let copied = ui.meetings.copied(meeting_id, &what);
    let id = meeting_id.to_owned();
    let body_text = entry.response.clone();
    let meta = if entry.live {
        format!("{} · {} · Live", entry.prompt, entry.model)
    } else {
        format!("{} · {}", entry.prompt, entry.model)
    };
    col()
        .key(format!("analysis-entry-{idx}"))
        .gap(6.0)
        .child(
            row()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(text(meta).font(DESCRIPTION).color(p.muted()).wrap())
                .child(button(
                    p,
                    &format!("analysis-copy-{idx}"),
                    if copied { tr("Copied") } else { tr("Copy") },
                    ButtonKind::Secondary,
                    move |ui: &mut Ui, tx: &mut Tx| {
                        copy(ui, tx, id.clone(), what.clone(), body_text.clone());
                    },
                )),
        )
        .child(
            text(entry.response.trim())
                .font(if is_latest { p.k.ty.body } else { DESCRIPTION })
                .color(if is_latest { p.text() } else { p.muted() })
                .wrap(),
        )
}
