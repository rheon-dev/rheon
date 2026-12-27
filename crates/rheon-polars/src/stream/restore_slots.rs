//! Trim pre-schema-76 per-slot diagnostic state for specs with trailing
//! forecast or factor slots (`holt` / `kalman` with `forecast_spans`,
//! `dynamic_factor`). Prior builds sized diagnostic vectors to `n_slots =
//! n_preds + forecast_slots` instead of `n_preds`; trimming on load preserves
//! primary-slot state (`0..n_preds`) and keeps released `v61..v75` files
//! loadable without relaxing Rule 5.
//!
//! And restart what those builds learned from another target's value
//! ([`restart_later_targets`]; rule 5's hundred-and-seventeenth exception).

use super::*;

fn trim_slots<T>(saved: &mut [Vec<T>], fresh: &[Vec<T>], fcast: usize) {
    if saved.len() == fresh.len() {
        for (s, l) in saved.iter_mut().zip(fresh) {
            if s.len() == l.len() + fcast {
                s.truncate(l.len());
            }
        }
    }
}

fn trim_vec<T>(v: &mut Vec<T>, target: usize, fcast: usize) {
    if target != 0 && v.len() == target + fcast {
        v.truncate(target);
    }
}

/// Trim trailing forecast-slot entries from pre-76 persisted diagnostic state.
pub(super) fn trim_pre76_forecast_slots(
    p: &mut Persisted,
    fresh: &Persisted,
    n_slots: usize,
    fcast: usize,
) {
    trim_slots(&mut p.resid_var, &fresh.resid_var, fcast);
    trim_slots(&mut p.resid_w, &fresh.resid_w, fcast);
    trim_slots(&mut p.drift, &fresh.drift, fcast);
    trim_slots(&mut p.resid_q, &fresh.resid_q, fcast);
    trim_slots(&mut p.autocorr, &fresh.autocorr, fcast);
    trim_slots(&mut p.metrics, &fresh.metrics, fcast);
    trim_slots(&mut p.scores, &fresh.scores, fcast);
    trim_slots(&mut p.interval_scores, &fresh.interval_scores, fcast);
    trim_slots(&mut p.conformal, &fresh.conformal, fcast);
    trim_slots(&mut p.conformal_multi, &fresh.conformal_multi, fcast);
    trim_slots(&mut p.conformal_p, &fresh.conformal_p, fcast);
    if let (Some(saved_sel), Some(fresh_sel)) =
        (p.selection.as_deref_mut(), fresh.selection.as_deref())
    {
        trim_slots(saved_sel, fresh_sel, fcast);
    }
    if p.checks.len() == fresh.checks.len() {
        for (s, l) in p.checks.iter_mut().zip(&fresh.checks) {
            trim_vec(&mut s.calibration, l.calibration.len(), fcast);
            trim_vec(&mut s.coverage, l.coverage.len(), fcast);
            trim_vec(&mut s.breaks, l.breaks.len(), fcast);
            trim_vec(&mut s.sandwich, l.sandwich.len(), fcast);
            trim_vec(&mut s.specification, l.specification.len(), fcast);
            trim_vec(&mut s.tails, l.tails.len(), fcast);
            trim_vec(&mut s.influence, l.influence.len(), fcast);
            trim_vec(&mut s.arch_lm, l.arch_lm.len(), fcast);
            trim_vec(&mut s.white, l.white.len(), fcast);
            trim_vec(&mut s.spiegelhalter, l.spiegelhalter.len(), fcast);
            trim_vec(&mut s.influence_w, l.influence_w.len(), fcast);
        }
    }
    let n_preds = n_slots.saturating_sub(fcast);
    let multi = p
        .conformal_multi
        .first()
        .and_then(|v| v.first())
        .map_or(0, |c| 2 * c.len());
    for q in &mut p.score_pred {
        let mut recs = q.take_records();
        for rec in &mut recs {
            if rec.len() >= (1 + multi) * n_slots && rec.len().is_multiple_of(n_slots) {
                let mut out = Vec::new();
                out.extend_from_slice(&rec[..n_preds]);
                out.extend_from_slice(&rec[n_slots..n_slots + multi * n_preds]);
                for chunk in rec[(1 + multi) * n_slots..].chunks_exact(n_slots) {
                    out.extend_from_slice(&chunk[..n_preds]);
                }
                *rec = out;
            }
        }
        *q = HeldPreds::from(recs);
    }
    if let Some(last) = p.last_row.as_mut() {
        for v in last.dfbetas.iter_mut().flatten() {
            if v.len().is_multiple_of(n_slots) {
                v.truncate((v.len() / n_slots) * n_preds);
            }
        }
    }
}

/// Start over what a `holt` or `kalman` with `forecast_spans` saved before
/// schema 76 learned from the residuals of its targets after the first.
///
/// Those builds read slot `s`'s target as `s / (n_slots / m)`, with the
/// forecasts counted in `n_slots`. The `m` predictions come first, so every
/// slot of them after 0 read a target before its own: its residual was
/// `y0 - pred1`, not `y1 - pred1`. Slot 0 read its own.
///
/// Restarted, a slot each: the spread and its weight, the drift detector, the
/// quantiles, the autocorrelation, the metrics and scores, the conformal
/// trackers and p-value rings, the selection score, and each of the checks
/// read from a residual or a target by slot. The spread, radius and offsets a
/// held row was shown are what a fresh stream writes, NaN: the released row
/// is no trial of an interval read from the old spread. The last row's
/// residual-read values are null, as its `resid` is not its target's.
///
/// Kept: the fits and all that is read from them (a held row's prediction,
/// inflation and deflator among them, which are the slot's own), the checks'
/// `twin` fits, which read `ys[t]` by target, and the features' health, which
/// reads no target.
///
/// Nothing for one target, or a `dynamic_factor`, which no release carried.
/// Called on trimmed state; one of another shape is refused past here.
pub(super) fn restart_later_targets(
    p: &mut Persisted,
    fresh: &Persisted,
    spec: &Spec,
    n_slots: usize,
) {
    let m = spec.m();
    if spec.forecast_labels().is_empty() || m < 2 {
        return;
    }
    fn later<T: Clone>(saved: &mut [T], fresh: &[T]) {
        for (s, f) in saved.iter_mut().zip(fresh).skip(1) {
            s.clone_from(f);
        }
    }
    fn each<T: Clone>(saved: &mut [Vec<T>], fresh: &[Vec<T>]) {
        for (s, f) in saved.iter_mut().zip(fresh) {
            later(s, f);
        }
    }
    each(&mut p.resid_var, &fresh.resid_var);
    each(&mut p.resid_w, &fresh.resid_w);
    each(&mut p.drift, &fresh.drift);
    each(&mut p.resid_q, &fresh.resid_q);
    each(&mut p.autocorr, &fresh.autocorr);
    each(&mut p.metrics, &fresh.metrics);
    each(&mut p.scores, &fresh.scores);
    each(&mut p.interval_scores, &fresh.interval_scores);
    each(&mut p.conformal, &fresh.conformal);
    each(&mut p.conformal_multi, &fresh.conformal_multi);
    each(&mut p.conformal_p, &fresh.conformal_p);
    if let (Some(s), Some(f)) = (p.selection.as_deref_mut(), fresh.selection.as_deref()) {
        each(s, f);
    }
    for (s, f) in p.checks.iter_mut().zip(&fresh.checks) {
        // Every field named, so a new one is placed on one side or the other.
        // `coverage`, `sandwich` and `spiegelhalter` neither model takes.
        let Checks {
            calibration,
            coverage: _,
            breaks,
            twin: _,
            sandwich: _,
            specification,
            tails,
            influence,
            health: _,
            arch_lm,
            white,
            spiegelhalter: _,
            influence_w,
            health_ks: _,
        } = s;
        later(calibration, &f.calibration);
        later(breaks, &f.breaks);
        later(specification, &f.specification);
        later(tails, &f.tails);
        later(influence, &f.influence);
        later(arch_lm, &f.arch_lm);
        later(white, &f.white);
        later(influence_w, &f.influence_w);
    }
    // A held row's record: the predictions, then what it was shown
    // (`score_rows::pack_score_pred`), a slot's values together.
    let shown = [
        usize::from(!p.conformal.is_empty()),
        p.conformal_multi
            .first()
            .and_then(|v| v.first())
            .map_or(0, |c| 2 * c.len()),
        usize::from(!p.conformal_p.is_empty()),
    ];
    let shown_end = m * (1 + shown.iter().sum::<usize>());
    for q in &mut p.score_pred {
        let mut recs = q.take_records();
        // A record of another length is read as no prediction at all.
        for rec in recs.iter_mut().filter(|r| r.len() >= shown_end) {
            let mut at = m;
            for per in shown {
                rec[at + per..at + per * m].fill(f64::NAN);
                at += per * m;
            }
        }
        *q = HeldPreds::from(recs);
    }
    if let Some(last) = p.last_row.as_mut() {
        // The slot is the innermost index of every one of them.
        for v in [
            &mut last.resid,
            &mut last.sigma,
            &mut last.zscore,
            &mut last.autocorr,
            &mut last.metrics,
            &mut last.scores,
            &mut last.interval_scores,
            &mut last.conformal,
            &mut last.conformal_p,
            &mut last.checks,
            &mut last.resid_q,
        ] {
            for row in v.chunks_mut(n_slots) {
                row.iter_mut().skip(1).for_each(|x| *x = f64::NAN);
            }
        }
        for row in last.drift.chunks_mut(n_slots) {
            row.iter_mut().skip(1).for_each(|x| *x = false);
        }
        for v in last.dfbetas.iter_mut().flatten() {
            let first = v.len() / m;
            v.iter_mut().skip(first).for_each(|x| *x = f64::NAN);
        }
    }
}
