//! What a new bank refuses and a loaded state is spared (tasks 625 (3)
//! and (4); review 2026-12-05, IMP-02 and THY-01). Each is a combination
//! 2.1.0 took and ran, giving a test that counted nothing, a prior of
//! another quantity, or (review 2026-12-11, GAP-03) a prior or a trial
//! whose embargo passed on another delay clock than its reader's. (625 (1), a column `coef_prior` beside a delay, was
//! refused here until task 626 kept each held row's own prior.) A state
//! saved with one must still load and re-save (rule 5, tier (a)), so
//! [`super::Bank::new`] refuses it and a load is told by a notice, as
//! [`crate::spec::Spec::refit_budget_runs_nothing`]'s refusal is.

use super::SpecDerived;
use super::prior::{parent_counts_another_delay_clock, test_counts_another_delay_clock};
use crate::span::Span;
use crate::spec::{ModelKind, SessionGapSpec, Spec};

/// Every refusal of these specs, in spec order: a spec's own first, then
/// those of the specs it reads.
pub(super) fn refusals(specs: &[Spec], derived: &[SpecDerived]) -> Vec<String> {
    let mut out = Vec::new();
    for (si, spec) in specs.iter().enumerate() {
        out.extend(negative_ukf_beta(spec));
        out.extend(unusable_settings(spec));
        out.extend(spec.window_origin_past_cap());
        if let (Some((a, b)), Some(cmp)) = (derived[si].compare, spec.model.compares()) {
            out.extend(side_with_a_formula_target(spec, "a", cmp.a, &specs[a]));
            out.extend(side_with_a_formula_target(spec, "b", cmp.b, &specs[b]));
            out.extend(test_counts_another_delay_clock(spec, "a", cmp.a, &specs[a]));
            out.extend(test_counts_another_delay_clock(spec, "b", cmp.b, &specs[b]));
        }
        if let Some(pi) = derived[si].prior_parent {
            out.extend(windowed_targets_resolved_apart(spec, &specs[pi]));
            out.extend(parent_counts_another_delay_clock(spec, &specs[pi]));
        }
    }
    out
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

/// A `kalman` spec with `ukf_beta` below 0 (task 634; review 2026-12-05,
/// THY-06). Merwe's sigma points weigh the centre's covariance by `1 − k/c +
/// 1 − α² + β`, and the update's posterior `P − C Cᵀ / s` stays positive
/// definite at every `α` while `κ ≥ 0` and `β ≥ 0`: `s` exceeds `c δᵀδ` by at
/// least `β (μ₀ − ζ̄)²`. Below 0 that margin can go negative, and each such
/// row reads the extended filter instead (half the rows of a random stream
/// at `β = −1`), so the setting buys nothing a filter can use.
fn negative_ukf_beta(spec: &Spec) -> Option<String> {
    let ModelKind::Kalman {
        ukf_beta: Some(beta),
        ..
    } = &spec.model
    else {
        return None;
    };
    (*beta < 0.0).then(|| {
        format!(
            "spec {:?}: ukf_beta is {beta}, below 0. The Merwe sigma points weigh the centre's \
             covariance by 2 - k/c - ukf_alpha**2 + ukf_beta, and with ukf_beta below 0 the \
             update's posterior covariance can lose its positive-definiteness, on which rows \
             the filter reads the extended filter's update instead. Set ukf_beta to 0 or \
             above, such as the default 2 (the value for a Gaussian prior).",
            spec.name
        )
    })
}

/// A spec's own settings that an earlier release took and no stream can
/// use, every problem in one message. `Spec::check` and a model's own `new`
/// do not make these checks, since a load of a bank runs both.
fn unusable_settings(spec: &Spec) -> Option<String> {
    let mut no = rheon_core::Refusals::new();
    no.take(spec.check_window_outlasts_embargo());
    spec.check_constant_variance(&mut no);
    spec.check_independence_on_clock(&mut no);
    no.take(unusable_by_its_model(spec));
    crate::spec::render_refusal(&spec.name, spec.model.kind_name(), &no).err()
}

/// The refusals a model's configuration makes of its own settings, where a
/// model is new. The specs are checked, so a configuration that cannot be
/// built is not met here.
fn unusable_by_its_model(spec: &Spec) -> Result<(), String> {
    match &spec.model {
        ModelKind::Bocpd { .. } => crate::stream::bocpd_cfg(spec)?.refuse_unusable(),
        ModelKind::CorrChange { .. } => crate::stream::corrchange_cfg(spec)?.refuse_unusable(),
        // The levels are read at no decay.
        ModelKind::DistFit { .. } => {
            crate::stream::dist_fit_cfg(spec, rheon_core::Decay::Lam(1.0))?.refuse_unusable()
        }
        // 2.2.0 took an indefinite prior, and `loglik` was null on every row
        // but the first.
        ModelKind::Hmm { .. } => {
            let cfg = crate::stream::hmm_cfg(spec)?;
            let mut no = rheon_core::Refusals::new();
            no.take(cfg.refuse_warm_rows());
            no.take(cfg.refuse_indefinite_prior());
            no.finish()
        }
        ModelKind::Rcov { .. } => crate::stream::rcov_cfg(spec)?.refuse_unusable(),
        _ => Ok(()),
    }
}

/// A setting as a message shows it: none, or a name or a word in quotes.
pub(super) fn shown(v: &Option<String>) -> String {
    v.as_ref()
        .map_or_else(|| "none".to_string(), |v| format!("{v:?}"))
}

/// A clock amount as a message shows it: none, a number as a field name
/// renders it, or a duration in quotes, as Python writes it.
pub(super) fn shown_span(v: Option<&Span>) -> String {
    match v {
        None => "none".to_string(),
        Some(s) if s.is_duration() => format!("{:?}", s.label()),
        Some(s) => s.label(),
    }
}

/// `session_gap` as a message shows it: a clock amount or a word.
pub(super) fn shown_gap(v: &Option<SessionGapSpec>) -> String {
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

#[cfg(test)]
mod shown_tests {
    use super::*;
    use crate::span::Duration;

    /// A clock amount shows as none, as the number a field name renders, or
    /// as a duration in quotes, the way Python writes it.
    #[test]
    fn a_clock_amount_is_shown_in_the_form_python_writes_it() {
        assert_eq!(shown_span(None), "none");
        assert_eq!(shown_span(Some(&Span::Units(300.0))), "300");
        let hour = Span::Duration(Duration::parse("1h").unwrap());
        assert_eq!(shown_span(Some(&hour)), "\"1h\"");
        assert_eq!(shown_gap(&Some(SessionGapSpec::Gap(hour))), "\"1h\"");
        assert_eq!(
            shown_gap(&Some(SessionGapSpec::Word("reset".to_string()))),
            "\"reset\""
        );
        assert_eq!(shown_gap(&None), "none");
    }
}
