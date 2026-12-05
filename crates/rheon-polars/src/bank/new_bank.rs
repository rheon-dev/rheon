//! What a new bank refuses and a loaded state is spared (tasks 625 (1),
//! (3) and (4); review 2026-12-05, IMP-01, IMP-02 and THY-01). Each is a
//! combination 2.1.0 took and ran, giving a prediction that read the row's
//! own target, a test that counted nothing, or a prior of another
//! quantity. A state saved with one must still load and re-save (rule 5,
//! tier (a)), so [`super::Bank::new`] refuses it and a load is told by a
//! notice, as [`crate::spec::Spec::refit_budget_runs_nothing`]'s refusal is.

use super::SpecDerived;
use crate::span::Span;
use crate::spec::{SessionGapSpec, Spec};

/// Every refusal of these specs, in spec order: a spec's own first, then
/// those of the specs it reads.
pub(super) fn refusals(specs: &[Spec], derived: &[SpecDerived]) -> Vec<String> {
    let mut out = Vec::new();
    for (si, spec) in specs.iter().enumerate() {
        out.extend(column_prior_beside_a_delay(spec));
        if let (Some((a, b)), Some(cmp)) = (derived[si].compare, spec.model.compares()) {
            out.extend(side_with_a_formula_target(spec, "a", cmp.a, &specs[a]));
            out.extend(side_with_a_formula_target(spec, "b", cmp.b, &specs[b]));
        }
        if let Some(pi) = derived[si].prior_parent {
            out.extend(windowed_targets_resolved_apart(spec, &specs[pi]));
        }
    }
    out
}

/// A delay as the spec gives it, for a message: the parameter and its
/// value, as Python writes it.
fn span_set(key: &str, s: &Span) -> String {
    if s.is_duration() {
        format!("{key}={:?}", s.label())
    } else {
        format!("{key}={s}")
    }
}

/// A column `coef_prior` beside a delay (task 625 (1)). The column's value on
/// a row is a prior after that row: it may already hold the row's target,
/// as an upstream spec's `coef` does, so the stream applies it only once the
/// row is scored. Under an `embargo`, a `label_clock` or a formula target a
/// row is learned when a later row releases it, and the stream learns the
/// released rows with the releasing row's value before it scores that row:
/// its own target reached its prediction (`pred_y[5]` went from 0 to 999.998
/// under `embargo=5` when only that row's column changed).
fn column_prior_beside_a_delay(spec: &Spec) -> Option<String> {
    let col = spec.model.coef_prior_column()?;
    let (delay, remedy) = if let Some(e) = &spec.embargo {
        (span_set("embargo", e), "leave out embargo".to_string())
    } else if let Some(l) = &spec.label_clock {
        (
            format!("label_clock={:?}", l.column()),
            "leave out label_clock".to_string(),
        )
    } else {
        let t = spec.targets.defs().iter().find(|t| t.is_formula())?;
        (
            format!("the formula target {:?}", t.name),
            "give the target as a column".to_string(),
        )
    };
    Some(format!(
        "spec {:?}: coef_prior as a column ({col:?}) cannot be used beside {delay}. The column's \
         value on a row may already hold that row's target, as an upstream spec's coef does, so \
         it is applied only after the row is scored; but under a delay the rows a row releases \
         are learned with its value before it is scored, and its target would reach its own \
         prediction. Shrink toward an upstream spec of the same bank with prior_from, which \
         holds the two delays apart, or {remedy}.",
        spec.name
    ))
}

/// A `seqtest` side whose compared target is a formula (task 625 (3)). A
/// formula target is known only once its window closes, so the side writes
/// no residual on the row it scores, and the test, which reads the row's
/// residuals, counted nothing on any row, with no warning.
fn side_with_a_formula_target(test: &Spec, role: &str, name: &str, side: &Spec) -> Option<String> {
    let formula = test.targets.iter().find(|t| {
        side.targets
            .defs()
            .iter()
            .any(|d| d.is_formula() && &d.name == *t)
    })?;
    Some(format!(
        "spec {:?}: seqtest {role} = {name:?} has the formula target {formula:?}, which is known \
         only once its window closes, so {name:?} writes no residual on the row it scores and \
         the test would count nothing on any row. Compare sides whose target is a column: write \
         the formula's values out first, with rheon.polars.stream.with_windows, and give both \
         sides that column as their target.",
        test.name
    ))
}

/// A setting as a message shows it: none, or a name or a word in quotes.
fn shown(v: &Option<String>) -> String {
    v.as_ref()
        .map_or_else(|| "none".to_string(), |v| format!("{v:?}"))
}

/// A clock amount as a message shows it: none, a number as a field name
/// renders it, or a duration in quotes, as Python writes it.
fn shown_span(v: Option<&Span>) -> String {
    match v {
        None => "none".to_string(),
        Some(s) if s.is_duration() => format!("{:?}", s.label()),
        Some(s) => s.label(),
    }
}

/// `session_gap` as a message shows it: a clock amount or a word.
fn shown_gap(v: &Option<SessionGapSpec>) -> String {
    match v {
        Some(SessionGapSpec::Gap(s)) => shown_span(Some(s)),
        Some(SessionGapSpec::Word(w)) => format!("{w:?}"),
        None => "none".to_string(),
    }
}

/// A `prior_from` pair with formula targets over window operators, resolved
/// under two clock policies (task 625 (4)). Each spec resolves its formula
/// targets over its own groups on its own clock, so one formula text was two
/// quantities: a per-symbol markout in a grouped child, and a difference
/// across symbols in a pooled parent. The two specs' targets are the same
/// formulas ([`super::prior::resolve_dag`]), so one side having one is both.
/// A formula with no window operator reads the row alone, and is exempt.
fn windowed_targets_resolved_apart(child: &Spec, parent: &Spec) -> Option<String> {
    let windowed = child.targets.defs().iter().find(|t| {
        t.formula
            .as_ref()
            .is_some_and(crate::formula::Node::has_window_operator)
    })?;
    let differ: Vec<String> = [
        ("group", shown(&parent.group), shown(&child.group)),
        ("clock", shown(&parent.clock), shown(&child.clock)),
        (
            "gap_cap",
            shown_span(parent.gap_cap.as_ref()),
            shown_span(child.gap_cap.as_ref()),
        ),
        ("session", shown(&parent.session), shown(&child.session)),
        (
            "session_gap",
            shown_gap(&parent.session_gap),
            shown_gap(&child.session_gap),
        ),
        (
            "restart_after_step_back",
            shown_span(parent.restart_after_step_back.as_ref()),
            shown_span(child.restart_after_step_back.as_ref()),
        ),
        (
            "on_step_back",
            shown(&parent.on_step_back),
            shown(&child.on_step_back),
        ),
    ]
    .into_iter()
    .filter(|(_, p, c)| p != c)
    .map(|(key, p, c)| {
        format!(
            "{key} is {p} on {:?} and {c} on {:?}",
            parent.name, child.name
        )
    })
    .collect();
    if differ.is_empty() {
        return None;
    }
    Some(format!(
        "spec {:?}: prior_from={:?} shares the formula target {:?}, over a window operator, but \
         each spec resolves its formula targets over its own groups on its own clock, and the two \
         differ: {}. The same formula would be two different quantities, and the child would \
         shrink toward a fit of the other. Give {:?} the same group, clock, gap_cap, session, \
         session_gap, restart_after_step_back and on_step_back as {:?}.",
        child.name,
        parent.name,
        windowed.name,
        differ.join("; "),
        parent.name,
        child.name
    ))
}
