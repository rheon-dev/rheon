//! Trim pre-schema-76 per-slot diagnostic state for specs with trailing
//! forecast or factor slots (`holt` / `kalman` with `forecast_spans`,
//! `dynamic_factor`). Prior builds sized diagnostic vectors to `n_slots =
//! n_preds + forecast_slots` instead of `n_preds`; trimming on load preserves
//! primary-slot state (`0..n_preds`) and keeps released `v61..v75` files
//! loadable without relaxing Rule 5.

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
