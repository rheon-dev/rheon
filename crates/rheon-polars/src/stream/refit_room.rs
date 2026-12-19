//! The one-time notice an adaptive refit raises when its buffer reaches the
//! room `max_state_bytes` gives it before its replay passes: the one-pass
//! fit run since its last try was more than a quarter of a standard error
//! from the batch fit of the same rows (`rheon_core::Glm::take_room_notice`,
//! docs/PLAN.md task 815).

use super::*;

/// The words: which target, what the refit does now, and the three settings
/// that change it.
pub(super) fn refit_room_notice(spec: &Spec, target: usize) -> String {
    let name = spec.targets.get(target).map_or("", String::as_str);
    format!(
        "target {name:?}'s refit of its first rows filled the room max_state_bytes gives it \
         while the fit made one row at a time still differed from the batch fit of the same \
         rows by more than a quarter of a standard error, as it does when the order of the rows \
         tells of their targets (a label known later for one outcome than another). It keeps \
         the room and freezes its oldest rows at the batch fit of their time until the two \
         agree; the column refit_at_room of ModelBank.summary() counts such targets. A larger \
         max_state_bytes lets the refit hold more rows, a refit_span sets the clock span it \
         fits instead, and a half_life makes the target a fit that forgets, which the one-pass \
         fit follows."
    )
}
