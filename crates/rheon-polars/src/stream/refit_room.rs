//! The one-time notice an adaptive refit raises when its buffer reaches the
//! room `max_state_bytes` gives it before its replay passes: the one-pass
//! fit run since its last try was more than a quarter of a standard error
//! from the batch fit of the same rows (`rheon_core::Glm::take_room_notice`
//! and its like in each model with an adaptive refit, docs/PLAN.md task
//! 815).

use super::*;

/// Raise the notice of the first target whose adaptive refit reached its
/// room in the run just ended, where the model has one to give.
#[inline(never)]
pub(super) fn drain_room_notice(spec: &Spec, model: &mut AnyModel, notified: &mut Notified) {
    let (j, slides) = match model {
        AnyModel::Glm(m) => (m.take_room_notice(), m.refit_slides()),
        AnyModel::Expectile(m) => (m.take_room_notice(), true),
        AnyModel::Multinomial(m) => {
            if m.take_room_notice().is_some() {
                notified.raise(multinomial_room_notice(spec));
            }
            return;
        }
        AnyModel::Tobit(m) => (m.take_room_notice(), true),
        AnyModel::Ordinal(m) => {
            if m.take_room_notice().is_some() {
                notified.raise(ordinal_room_notice(spec));
            }
            if let Some(c) = m.take_class_notice() {
                notified.raise(ordinal_class_notice(spec, c));
            }
            return;
        }
        _ => return,
    };
    if let Some(j) = j {
        notified.raise(refit_room_notice(spec, j, slides));
    }
}

/// The words: which target, what the refit does now (`slides`: freezes its
/// oldest rows and goes on; otherwise it commits), and the three settings
/// that change it.
pub(super) fn refit_room_notice(spec: &Spec, target: usize, slides: bool) -> String {
    let name = spec.targets.get(target).map_or("", String::as_str);
    let now = if slides {
        "It keeps the room and freezes its oldest rows at the batch fit of their time until the \
         two agree, or, under a half_life, until the rows of its last try have faded to 7.5% of \
         their weight"
    } else {
        "Under this link it cannot freeze rows, so it ends the refit there and goes on one row \
         at a time from the batch fit of the rows it holds"
    };
    // `tobit`'s start has no span of its own to fit instead.
    let span = if matches!(spec.model, ModelKind::Tobit(_)) {
        ""
    } else {
        " a refit_span sets the clock span it fits instead,"
    };
    format!(
        "target {name:?}'s refit of its first rows filled the room max_state_bytes gives it \
         while the fit made one row at a time still differed from the batch fit of the same \
         rows by more than a quarter of a standard error: as where the order of the rows tells of \
         their targets (a label known later for one outcome than another), or where the room \
         holds few rows for each coefficient. {now}; the \
         column refit_at_room of ModelBank.summary() counts such targets. A larger \
         max_state_bytes lets the refit hold more rows,{span} and a half_life makes the target \
         a fit that forgets, which the one-pass fit follows."
    )
}

/// `multinomial`'s words: its start's buffer filled its room while the
/// fit made one row at a time still differed from the batch fit of the
/// same rows, and what it does from there.
pub(super) fn multinomial_room_notice(spec: &Spec) -> String {
    let name = spec.targets.first().map_or("", String::as_str);
    format!(
        "the label {name:?}'s fit of its first rows filled the room max_state_bytes gives it \
         while the fit made one row at a time still differed from the batch fit of the same \
         rows by more than a quarter of a standard error: as where the order of the rows tells \
         of their classes, or where the room holds few rows for each coefficient. It keeps the \
         room and freezes its oldest rows at the batch fit of their time until the two agree, \
         or, under a half_life, until the rows of its last try have faded to 7.5% of their \
         weight; where the room cannot hold the frozen rows' sums, it ends the wait there and \
         goes on one row at a time from the batch fit of the rows it holds. The column \
         refit_at_room of ModelBank.summary() counts it."
    )
}

/// `ordinal`'s words: its start filled the room before its one-pass fit
/// agreed with the batch fit of the same rows, what it does now, and what
/// changes that.
pub(super) fn ordinal_room_notice(spec: &Spec) -> String {
    let name = spec.targets.first().map_or("", String::as_str);
    format!(
        "the label {name:?}'s fit of its first rows filled the room max_state_bytes gives it \
         while the fit made one row at a time still differed from the batch fit of the same \
         rows by more than a quarter of a standard error: as where the order of the rows tells \
         of their labels, or where the room holds few rows for each slope and threshold. It \
         keeps the room and freezes its oldest rows at the batch fit of their time until the \
         two agree, or, under a half_life, until the rows of its last try have faded to 7.5% \
         of their weight; the column refit_at_room of ModelBank.summary() counts it. A larger \
         max_state_bytes lets it hold more rows, and a half_life makes it a fit that forgets, \
         which the one-pass fit follows."
    )
}

/// `ordinal`'s words where its start ended with a class no row has taken:
/// its probability is the prior's and the coefficients are withheld while
/// none does, and the remedy.
pub(super) fn ordinal_class_notice(spec: &Spec, class: usize) -> String {
    let name = spec.targets.first().map_or("", String::as_str);
    let label = match &spec.model {
        ModelKind::Ordinal(o) => o.classes.get(class).map_or("", String::as_str),
        _ => "",
    };
    format!(
        "the label {name:?} has taken no row of the class {label:?} by the time its other \
         classes and its slopes are fitted: until rows of it arrive its probability is the \
         prior's alone, small and not learned, and coef is null. If the label never takes it, drop \
         {label:?} from classes."
    )
}

#[cfg(test)]
#[path = "refit_room/cd_tests.rs"]
mod cd_tests;
