//! Meetings' header under refined navigation: the drill-in Settings title
//! and back button, Escape back to Recordings, and the trailing Settings
//! button.

use super::super::Pane;
use super::*;

/// The pane header's title: `Meeting settings` while the refined Settings
/// subpage shows, otherwise `Meetings`.
pub(in crate::rune_ui) fn header_title(ui: &Ui, _p: Paint) -> &'static str {
    if available(ui) && ui.meetings.view == View::Settings {
        tr("Settings")
    } else {
        tr("Meetings")
    }
}

/// The drill-in back button is unused since Meetings and Settings live in the sidebar.
pub(in crate::rune_ui) fn header_back(_ui: &Ui, _p: Paint) -> Option<El> {
    None
}

/// Escape on the refined Settings subpage returns to Recordings. Inline
/// renames, tag edits, and modals keep Escape to cancel themselves first.
pub(in crate::rune_ui) fn handle_escape(ui: &mut Ui, tx: &mut Tx) -> bool {
    if crate::labs::refined_navigation(&ui.settings.labs)
        && ui.pane == Pane::Meetings
        && !ui.labs_open
        && ui.modal.is_none()
        && available(ui)
        && ui.meetings.view == View::Settings
        && ui.meetings.renaming.is_none()
        && ui.meetings.tagging.is_none()
    {
        select_view(ui, View::Recordings, tx);
        return true;
    }
    false
}
