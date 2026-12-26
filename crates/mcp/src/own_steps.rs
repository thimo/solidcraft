//! Whether anyone else changed the design while a `batch` or a `run_script` ran its steps.
//!
//! Both go back by restoring a checkpoint of the whole design, its undo history included. In a
//! running app a person can edit the design meanwhile, and the restore would take that edit back
//! too, with nothing left to redo it from. So the app says with each command's reply which
//! revision the design had right before and right after it ran (`revisions`,
//! `docs/control-protocol.md`). A step that did not start from the revision the step before it
//! left comes after somebody else's change, and then the design is left as it is and the reply
//! says so.

use serde_json::{Value, json};

use crate::backend::{Backend, DesignState, Revisions};

/// Why a rollback was refused, for the reply's `rollback_refused`.
const REFUSED: &str = "the design also changed outside these steps while they ran (someone else edited it, or the app finished rebuilding \
     a design saved by another version), and going back would have removed that change: the steps that ran are still in the design. \
     Inspect it, and undo or delete what they made";

/// The design as the call's own steps leave it.
#[derive(Default)]
pub(crate) struct OwnSteps {
    /// The design's revision after the last own step. `None`: not known, and then nothing is
    /// compared: the commands run in this process (which has no second editor), the app does not
    /// say, or a step may still be running.
    left: Option<u64>,
    /// Somebody else changed the design between two own steps.
    others: bool,
}

impl OwnSteps {
    /// Right after the call's checkpoint was taken: the design the checkpoint holds.
    pub(crate) fn begin(b: &dyn Backend) -> OwnSteps {
        OwnSteps { left: if let Revisions::Said { after, .. } = b.last_revisions() { Some(after) } else { None }, others: false }
    }

    /// Right after step `id` was answered, `ok` or not: a command can change the design before its
    /// error.
    pub(crate) fn ran(&mut self, b: &mut dyn Backend, id: &str, ok: bool) {
        match b.last_revisions() {
            Revisions::Said { before, after } => {
                self.others |= self.left.zip(before).is_some_and(|(left, before)| left != before);
                self.left = Some(after);
            }
            // The app answers a few commands elsewhere (a file loaded, a plugin run), without the
            // revisions. A refused one applied nothing.
            Revisions::Unsaid if ok && self.left.is_some() && !crate::code_mode::is_pure_read(id) => {
                let now = b.call("document.revision", json!({})).ok();
                self.left = now.and_then(|v| DesignState::from_revision_reply(&v)).map(|s| s.revision);
            }
            Revisions::Unsaid => {}
            // It may still change the design, and that is no one else.
            Revisions::NoReply => self.left = None,
        }
    }

    /// Restore checkpoint `id`, unless that takes back somebody else's change.
    ///
    /// # Errors
    /// Why the design did not go back: [`refused`] tells another's change from a failed restore.
    pub(crate) fn go_back(&self, b: &mut dyn Backend, id: u64) -> Result<(), String> {
        let back = if self.others {
            Err(REFUSED.to_owned())
        } else {
            // The app compares once more in the restore itself, so no edit fits in between.
            crate::tools::restore(b, id, self.left)
                .map(|_: Value| ())
                .map_err(|e| if e.contains("external edit detected") { REFUSED.to_owned() } else { e })
        };
        if back.as_ref().is_err_and(|e| refused(e)) {
            crate::tools::forget_checkpoint(b, Some(id));
        }
        back
    }
}

/// Whether [`OwnSteps::go_back`] gave this error because somebody else changed the design.
pub(crate) fn refused(error: &str) -> bool {
    error == REFUSED
}
