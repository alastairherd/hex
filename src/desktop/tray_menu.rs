//! What the tray menu offers: the downloaded models the macOS menu bar and
//! the Linux and Windows trays list, and the tray menu those two share
//! (status, Show Hex, Paste last dictation, the meeting items, the model
//! picker, the update, Enable / Disable Hex, Quit Hex). Each tray maps a picked [`TrayCommand`]
//! onto its own runtime.

use crate::app_settings::{
    AppSettings, RemoteReadiness, RemoteTranscriptionBackend, remote_dictation_available,
    remote_readiness, remote_transcription_enabled,
};
use crate::desktop::i18n::tr;
use crate::transcription::models::{
    ModelDefinition, TranscriptionModelId, all_models, language_name,
};

/// One downloaded model in a menu's model picker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ModelMenuEntry {
    pub(crate) model: TranscriptionModelId,
    pub(crate) title: String,
    pub(crate) selected: bool,
    pub(crate) enabled: bool,
}

/// The tray's Remote dictation row: a remote backend has no
/// `TranscriptionModelId`, so the menu names its backend, model, and
/// readiness on its own.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RemoteMenuEntry {
    pub(crate) title: String,
    pub(crate) selected: bool,
    pub(crate) enabled: bool,
}

/// The Remote dictation row for `settings` and its current readiness. Checked
/// while remote dictation is active; clicking opens the Remote dictation
/// dialog without switching the backend.
pub(crate) fn remote_menu_entry(
    settings: &AppSettings,
    readiness: RemoteReadiness,
) -> RemoteMenuEntry {
    let remote = &settings.remote_transcription;
    let backend = match remote.backend {
        RemoteTranscriptionBackend::Console => tr("Console"),
        RemoteTranscriptionBackend::Custom => tr("Custom API"),
        RemoteTranscriptionBackend::Opencode => tr("OpenCode"),
        RemoteTranscriptionBackend::OpencodeRemote => tr("Remote OpenCode"),
    };
    let title = match remote.model_label() {
        Some(model) => format!(
            "{} · {model} ({backend}, {})",
            tr("Remote dictation"),
            tr(readiness.summary())
        ),
        None => format!(
            "{} · {backend} ({})",
            tr("Remote dictation"),
            tr(readiness.summary())
        ),
    };
    RemoteMenuEntry {
        title,
        selected: remote_transcription_enabled(settings),
        enabled: true,
    }
}

/// The Remote dictation row when Labs › Remote dictation is enabled,
/// reading the saved session without network work.
pub(crate) fn remote_menu_entry_for(settings: &AppSettings) -> Option<RemoteMenuEntry> {
    remote_dictation_available(settings)
        .then(|| remote_menu_entry(settings, remote_readiness(settings)))
}

/// The available models `installed` reports downloaded, each with its
/// remembered language. None can be picked while one is `preparing`; while
/// remote dictation runs, no local model is checked.
pub(crate) fn model_menu_entries(
    settings: &AppSettings,
    preparing: bool,
    installed: impl Fn(&ModelDefinition, &str) -> bool,
) -> Vec<ModelMenuEntry> {
    let remote = remote_transcription_enabled(settings);
    all_models()
        .into_iter()
        .filter(|model| model.available())
        .filter_map(|model| {
            let selection = settings.transcription_for_model(model.id);
            installed(&model, &selection.language).then(|| {
                let saved = model.id == settings.transcription.model;
                let selected = saved && !remote;
                let enabled = !preparing && (!saved || remote);
                ModelMenuEntry {
                    model: model.id,
                    title: format!("{} · {}", model.name, language_name(&selection.language)),
                    selected,
                    enabled,
                }
            })
        })
        .collect()
}

#[cfg(not(target_os = "macos"))]
pub(crate) use tray::*;

#[cfg(not(target_os = "macos"))]
mod tray {
    use super::{ModelMenuEntry, RemoteMenuEntry};
    use crate::desktop::events::VoiceState;
    use crate::desktop::host::DesktopUpdateStatus;
    use crate::desktop::i18n::tr;
    use crate::transcription::models::TranscriptionModelId;

    /// What a tray menu item asks for.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum TrayCommand {
        Show,
        PasteLast,
        /// Labs › Copy dictation audio: the newest kept recording as a file
        /// on the clipboard.
        CopyLastDictationAudio,
        UseModel(TranscriptionModelId),
        /// The Remote dictation row: opens the Remote dictation dialog, never
        /// switches the backend on its own.
        OpenRemoteDictation,
        /// The update item: restart into it, download it, or switch channel.
        Update,
        ToggleListening,
        Quit,
        RecordMeeting,
        /// Stop & transcribe the recording meeting.
        StopMeeting,
        CopyLastMeeting,
        /// Labs › Screen recording: start a standalone recording clip.
        RecordScreen,
        /// Labs › Screen recording: stop the recording clip.
        StopScreenRecording,
        /// Open the folder screenshots and screen recordings are saved to.
        OpenRecordingsFolder,
    }

    impl TrayCommand {
        /// The command behind a menu item's id.
        pub(crate) fn from_id(id: &str) -> Option<Self> {
            Some(match id {
                "show" => Self::Show,
                "paste-last" => Self::PasteLast,
                "copy-last-dictation-audio" => Self::CopyLastDictationAudio,
                "update" => Self::Update,
                "toggle" => Self::ToggleListening,
                "quit" => Self::Quit,
                "meeting-record" => Self::RecordMeeting,
                "meeting-stop" => Self::StopMeeting,
                "meeting-copy-last" => Self::CopyLastMeeting,
                "screen-recording-record" => Self::RecordScreen,
                "screen-recording-stop" => Self::StopScreenRecording,
                "screen-recording-folder" => Self::OpenRecordingsFolder,
                "remote-dictation" => Self::OpenRemoteDictation,
                _ => Self::UseModel(id.strip_prefix("model:")?.parse().ok()?),
            })
        }
    }

    /// The meeting recorder, as the tray shows it.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum MeetingTray {
        Idle,
        Starting,
        Recording,
        /// Stop was requested; the recorder finishes this meeting before it
        /// takes another, so Record stays disabled.
        Stopping,
        Transcribing,
    }

    /// The standalone screen recording, as the tray shows it.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum ScreenRecordingTray {
        Idle,
        Recording,
    }

    /// Everything the tray shows.
    #[derive(Clone, Debug, Default, Eq, PartialEq)]
    pub(crate) struct TrayView {
        pub(crate) listening: bool,
        pub(crate) state: Option<VoiceState>,
        pub(crate) update: Option<crate::updater::UpdateOffer>,
        pub(crate) models: Vec<ModelMenuEntry>,
        /// The Remote dictation row while Labs › Remote dictation is available.
        pub(crate) remote: Option<RemoteMenuEntry>,
        /// `None` while Meetings is off.
        pub(crate) meetings: Option<MeetingTray>,
        /// Labs › Copy dictation audio: `None` hides its item, `Some`
        /// lists it, enabled while a kept recording can be copied.
        pub(crate) dictation_audio: Option<bool>,
        /// Labs › Screen recording: `None` while the Lab is off and no clip
        /// is recording.
        pub(crate) screen_recording: Option<ScreenRecordingTray>,
    }

    impl TrayView {
        pub(crate) fn new(
            listening: bool,
            state: Option<VoiceState>,
            update: &DesktopUpdateStatus,
            models: Vec<ModelMenuEntry>,
        ) -> Self {
            Self {
                listening,
                state: state.filter(|_| listening),
                update: crate::updater::offer(update),
                models,
                remote: None,
                meetings: None,
                dictation_audio: None,
                screen_recording: None,
            }
        }

        pub(crate) fn tooltip(&self) -> &'static str {
            match self.meetings {
                Some(MeetingTray::Starting | MeetingTray::Recording) => {
                    tr("Hex Meetings: recording")
                }
                Some(MeetingTray::Stopping) => tr("Hex Meetings: stopping"),
                Some(MeetingTray::Transcribing) => tr("Hex Meetings: transcribing"),
                _ => tr("Hex Meetings"),
            }
        }

        pub(crate) fn menu(&self) -> Vec<rune::TrayItem> {
            use rune::TrayItem;
            let mut menu = Vec::new();
            menu.push(TrayItem::action("show", tr("Show Hex Meetings")));
            if let Some(meetings) = self.meetings {
                menu.push(TrayItem::Separator);
                // Distinct ids per disabled state so tray hosts (e.g. GNOME
                // AppIndicators) don't keep an item stuck disabled (#1287).
                menu.push(match meetings {
                    MeetingTray::Idle => TrayItem::action("meeting-record", tr("Record meeting")),
                    MeetingTray::Starting => {
                        TrayItem::action("meeting-starting", tr("Starting…")).enabled(false)
                    }
                    MeetingTray::Recording => {
                        TrayItem::action("meeting-stop", tr("Stop & transcribe"))
                    }
                    MeetingTray::Stopping => {
                        TrayItem::action("meeting-stopping", tr("Stopping…")).enabled(false)
                    }
                    MeetingTray::Transcribing => {
                        TrayItem::action("meeting-transcribing", tr("Transcribing…")).enabled(false)
                    }
                });
                menu.push(TrayItem::action(
                    "meeting-copy-last",
                    tr("Copy last meeting transcript"),
                ));
            }
            menu.push(TrayItem::Separator);
            menu.push(TrayItem::action("quit", tr("Quit Hex Meetings")));
            menu
        }
    }

    /// What the update item does for `status`, if it shows.
    pub(crate) fn update_action(
        status: &DesktopUpdateStatus,
    ) -> Option<crate::desktop::host::DesktopAction> {
        crate::updater::offer(status).map(|offer| offer.action)
    }

    /// Creates the configured recordings folder when missing, then opens it
    /// in the OS file manager.
    pub(crate) fn open_recordings_folder() {
        let folder = crate::app_settings::screenshot_settings().folder();
        if let Err(error) = std::fs::create_dir_all(&folder) {
            tracing::warn!(%error, "could not create the recordings folder");
        }
        crate::meeting::open_folder(&folder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcription::models::TranscriptionSelection;

    #[test]
    fn model_menu_only_lists_downloaded_models_with_their_remembered_language() {
        let mut settings = AppSettings::default();
        settings.remember_transcription(TranscriptionSelection {
            model: TranscriptionModelId::WhisperLargeV3Turbo,
            language: "fr".into(),
        });
        settings.remember_transcription(TranscriptionSelection::default());
        let installed = |model: &ModelDefinition, _: &str| {
            matches!(
                model.id,
                TranscriptionModelId::ParakeetUnifiedEnglish
                    | TranscriptionModelId::WhisperLargeV3Turbo
            )
        };
        let entries = model_menu_entries(&settings, false, installed);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].title, "Parakeet Unified English · English");
        assert!(entries[0].selected);
        assert!(!entries[0].enabled);
        assert_eq!(entries[1].title, "Whisper large-v3-turbo · French");
        assert!(!entries[1].selected);
        assert!(entries[1].enabled);
        let preparing = model_menu_entries(&settings, true, installed);
        assert!(preparing.iter().all(|entry| !entry.enabled));
        assert!(
            preparing[0].selected,
            "preparing must not mark the candidate selected"
        );
        assert!(model_menu_entries(&settings, false, |_, _| false).is_empty());
    }

    #[test]
    fn a_local_model_stays_clickable_while_remote_dictates() {
        let mut settings = AppSettings::default();
        settings.remember_transcription(TranscriptionSelection::default());
        let installed = |model: &ModelDefinition, _: &str| {
            matches!(
                model.id,
                TranscriptionModelId::ParakeetUnifiedEnglish
                    | TranscriptionModelId::WhisperLargeV3Turbo
            )
        };
        let local = model_menu_entries(&settings, false, installed);
        let saved = local
            .iter()
            .find(|entry| entry.model == settings.transcription.model)
            .expect("the saved local model is installed");
        assert!(saved.selected, "Local checks the saved local model");
        assert!(!saved.enabled, "the saved local model is already in use");

        settings.labs.remote_dictation = true;
        settings.remote_transcription.backend =
            crate::app_settings::RemoteTranscriptionBackend::Console;
        settings.remote_transcription.use_for.dictation = true;
        let console = model_menu_entries(&settings, false, installed);
        let saved = console
            .iter()
            .find(|entry| entry.model == settings.transcription.model)
            .expect("the saved local model is installed");
        assert!(
            console.iter().all(|entry| !entry.selected),
            "remote dictation must not leave a local model checked"
        );
        assert!(saved.enabled, "the retained local model stays clickable");
        assert!(
            model_menu_entries(&settings, true, installed)
                .iter()
                .all(|entry| !entry.enabled),
            "a preparation still disables every local row"
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn tray_menu_is_meetings_focused_and_preserves_distinct_ids() {
        use crate::desktop::host::DesktopUpdateStatus;
        let view = TrayView::new(false, None, &DesktopUpdateStatus::Current, Vec::new());
        let action_ids = |view: &TrayView| -> Vec<String> {
            view.menu()
                .into_iter()
                .filter_map(|item| match item {
                    rune::TrayItem::Action { id, .. } => Some(id),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(view.tooltip(), "Hex Meetings");
        assert_eq!(action_ids(&view), ["show", "quit"]);

        let recording = TrayView {
            meetings: Some(MeetingTray::Recording),
            ..view.clone()
        };
        assert_eq!(recording.tooltip(), "Hex Meetings: recording");
        assert_eq!(
            action_ids(&recording),
            ["show", "meeting-stop", "meeting-copy-last", "quit"]
        );
        assert_eq!(
            TrayCommand::from_id("meeting-stop"),
            Some(TrayCommand::StopMeeting)
        );
        assert!(
            recording
                .menu()
                .into_iter()
                .all(|item| !matches!(item, rune::TrayItem::Submenu { .. }))
        );

        let meeting_id = |state| {
            TrayView {
                meetings: Some(state),
                ..view.clone()
            }
            .menu()
            .into_iter()
            .find_map(|item| match item {
                rune::TrayItem::Action { id, .. } if id.starts_with("meeting-") => Some(id),
                _ => None,
            })
            .unwrap()
        };
        let enabled = [
            meeting_id(MeetingTray::Idle),
            meeting_id(MeetingTray::Recording),
        ];
        for disabled in [
            MeetingTray::Starting,
            MeetingTray::Stopping,
            MeetingTray::Transcribing,
        ] {
            assert!(!enabled.contains(&meeting_id(disabled)));
        }
    }
}
