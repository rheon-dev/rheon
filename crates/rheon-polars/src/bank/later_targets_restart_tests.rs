//! Rule 5's hundred-and-seventeenth exception: a `holt` or `kalman` with
//! `forecast_spans` and two or more targets, saved before schema 76, took the
//! residuals of its targets after the first against the first target's value.
//! Loaded, those targets' diagnostics start over; the first target's, the
//! fits and every other state go on to the bit.
//!
//! The states are this build's, put back in 2.2.0's shape: a diagnostic a
//! slot of the forecasts too, and in every slot after the first what the
//! first one learned. `tests/test_released_state.py` holds the same on files
//! the 2.2.0 wheel wrote.

use super::*;
use crate::checks::Checks;
use crate::stream::StreamState;

const AT: i64 = 120;

/// Every diagnostic `holt` takes.
const HOLT: &str = r#""emit_sigma": true, "emit_zscore": true, "emit_drift": true,
    "drift_threshold": 1.0, "resid_quantiles": [0.5, 0.9], "emit_autocorr": true,
    "emit_metrics": ["ic", "r2", "hit_rate", "mae", "pinball", "width", "winkler"],
    "metric_quantiles": [0.1, 0.9], "emit_conformal_p": true, "conformal_p_window_rows": 30,
    "emit_calibration": true, "emit_breaks": true, "emit_specification": true,
    "emit_tails": true, "half_life": [8.0, 15.0],
    "emit_selected": true, "emit_averaged": true, "min_weight": 3.0"#;
/// And those `kalman` takes beside them.
const KALMAN: &str = r#", "emit_influence": true,
    "emit_cooks_distance": true, "emit_dfbetas": true, "emit_feature_health": true"#;

/// The fields of a target whose diagnostics start over. `pred` is the
/// selected and averaged predictions, which rank the instances by them, and
/// `break_wald` parts under an `embargo`, where it reads the residuals.
const RESTARTED: &[&str] = &[
    "abs_resid_q0.5",
    "abs_resid_q0.9",
    "arch_lm",
    "autocorr",
    "break_wald",
    "breusch_pagan",
    "calibration_intercept",
    "calibration_slope",
    "calibration_wald",
    "conformal_p",
    "cooks_distance",
    "coverage",
    "coverage_c0.5",
    "coverage_c0.8",
    "cusum",
    "cusum_sq",
    "drift",
    "hi",
    "hi_c0.5",
    "hi_c0.8",
    "hit_rate",
    "ic",
    "influence",
    "jarque_bera",
    "kurtosis",
    "ljung_box",
    "lo",
    "lo_c0.5",
    "lo_c0.8",
    "mae",
    "pinball_q0.1",
    "pinball_q0.9",
    "pred",
    "r2",
    "ramsey_reset",
    "selected",
    "sigma",
    "skew",
    "studentized",
    "white",
    "width",
    "width_c0.5",
    "width_c0.8",
    "winkler",
    "winkler_c0.5",
    "winkler_c0.8",
    "zscore",
];

/// `kind` on `targets`, with a conformal interval of `levels`.
fn spec(kind: &str, targets: &[&str], spans: bool, levels: &str, embargo: bool) -> Spec {
    let spans = if spans {
        r#", "forecast_spans": [3.0, 9.0]"#
    } else {
        ""
    };
    let (model, features, more) = match kind {
        "holt" => (r#""type": "holt", "trend_half_life": 15.0"#, "[]", ""),
        _ => (
            r#""type": "kalman", "coef_half_life": 15.0"#,
            r#"["x"]"#,
            KALMAN,
        ),
    };
    // The two tests of independence take no target that looks ahead.
    let embargo = match (embargo, kind) {
        (true, _) => r#", "embargo": 7.0"#,
        (false, "holt") => r#", "emit_arch_lm": true"#,
        (false, _) => r#", "emit_arch_lm": true, "emit_white": true"#,
    };
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{{model}{spans}}}, "targets": {targets:?},
            "features": {features}, "clock": "t", "gap_cap": 50.0,
            "conformal": {levels}, {HOLT}{more}{embargo}}}"#
    ))
    .unwrap()
}

/// Three targets of different levels and scales on a clock of uneven steps.
fn rows() -> DataFrame {
    let u = |i: u32, k: f64| (f64::from(i) * k).fract() - 0.5;
    let n = 0..240u32;
    let level = |i: u32| (f64::from(i) * 0.05).sin();
    df!(
        "t" => n.clone().map(|i| f64::from(i + i / 3)).collect::<Vec<_>>(),
        "x" => n.clone().map(|i| u(i, 0.618_033_988_75)).collect::<Vec<_>>(),
        "y0" => n.clone().map(|i| level(i) + u(i, 0.618_033_988_75) + u(i, 0.754_877_666_25))
            .collect::<Vec<_>>(),
        "y1" => n.clone().map(|i| 1.0 - 2.0 * level(i) + 3.0 * u(i, 0.569_840_290_998))
            .collect::<Vec<_>>(),
        "y2" => n.map(|i| -0.3 + level(i) + 0.2 * u(i, 0.819_172_513_4)).collect::<Vec<_>>(),
    )
    .unwrap()
}

fn state(bank: &Bank) -> StreamState {
    bank.states[0].values().next().unwrap().save()
}

/// The rows after the cut, fed to `spec` going on from `st`; with the state
/// as loaded.
fn go_on(spec: &Spec, st: &StreamState) -> (DataFrame, StreamState) {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    bank.fit_predict(&rows().slice(0, 1)).unwrap();
    let stream = Stream::restore(spec, st).unwrap();
    let loaded = stream.save();
    *bank.states[0].values_mut().next().unwrap() = stream;
    let out = bank.fit_predict(&rows().slice(AT, 240)).unwrap();
    (out[0].struct_().unwrap().clone().unnest(), loaded)
}

/// Each instance's vector as 2.2.0 saved it: `n_slots` long, every slot the
/// first one's.
fn widen<T: Clone>(v: &mut [Vec<T>], n_slots: usize) {
    for v in v.iter_mut().filter(|v| !v.is_empty()) {
        *v = vec![v[0].clone(); n_slots];
    }
}

/// How many values a held row was shown a slot: its radius, its offsets a
/// level, its `sigma`.
fn shown(p: &crate::stream::Persisted) -> usize {
    usize::from(!p.conformal.is_empty())
        + p.conformal_multi.first().map_or(0, |v| 2 * v[0].len())
        + usize::from(!p.conformal_p.is_empty())
}

/// `st` as 2.2.0 saved it, a slot a forecast and the first slot's values in
/// every other.
fn as_2_2_0(st: &StreamState, m: usize, n_slots: usize) -> StreamState {
    let mut st = st.clone();
    st.models.iter_mut().for_each(|s| s.schema_version = 75);
    let p = &mut st.persisted;
    let per = shown(p);
    let multi = p.conformal_multi.first().map_or(0, |v| 2 * v[0].len());
    widen(&mut p.resid_var, n_slots);
    widen(&mut p.resid_w, n_slots);
    widen(&mut p.drift, n_slots);
    widen(&mut p.resid_q, n_slots);
    widen(&mut p.autocorr, n_slots);
    widen(&mut p.metrics, n_slots);
    widen(&mut p.scores, n_slots);
    widen(&mut p.interval_scores, n_slots);
    widen(&mut p.conformal, n_slots);
    widen(&mut p.conformal_multi, n_slots);
    widen(&mut p.conformal_p, n_slots);
    if let Some(s) = p.selection.as_deref_mut() {
        widen(s, n_slots);
    }
    for c in &mut p.checks {
        widen(std::slice::from_mut(&mut c.calibration), n_slots);
        widen(std::slice::from_mut(&mut c.breaks), n_slots);
        widen(std::slice::from_mut(&mut c.specification), n_slots);
        widen(std::slice::from_mut(&mut c.tails), n_slots);
        widen(std::slice::from_mut(&mut c.influence), n_slots);
        widen(std::slice::from_mut(&mut c.arch_lm), n_slots);
        widen(std::slice::from_mut(&mut c.white), n_slots);
        widen(std::slice::from_mut(&mut c.influence_w), n_slots);
    }
    for q in &mut p.score_pred {
        let mut recs = q.take_records();
        for rec in &mut recs {
            let mut wide = Vec::new();
            let mut at = 0;
            // The predictions, then what was shown, then the rest by slot.
            let shown = if multi > 0 {
                vec![multi, 1]
            } else {
                vec![1, 1]
            };
            assert_eq!(shown.iter().sum::<usize>(), per);
            let rest = rec.len() / m - 1 - per;
            for (i, w) in std::iter::once(1)
                .chain(shown)
                .chain(vec![1; rest])
                .enumerate()
            {
                let part = &rec[at..at + w * m];
                if (1..=2).contains(&i) {
                    (0..n_slots).for_each(|_| wide.extend_from_slice(&part[..w]));
                } else {
                    wide.extend_from_slice(part);
                    wide.extend(vec![f64::NAN; w * (n_slots - m)]);
                }
                at += w * m;
            }
            *rec = wide;
        }
        *q = recs.into();
    }
    let last = p.last_row.as_mut().unwrap();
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
            row.fill(row[0]);
        }
    }
    last.drift.fill(true);
    for v in last.dfbetas.iter_mut().flatten() {
        let k = v.len() / m;
        *v = v[..k].repeat(n_slots);
    }
    st
}

/// `st` with every diagnostic a fresh stream's, but for the checks' twin fits
/// and the features' health, which read no residual. What a held row was
/// shown is what a fresh stream writes on the first row it holds.
fn started_over(spec: &Spec, st: &StreamState, m: usize) -> StreamState {
    let mut one = Bank::new(vec![spec.clone()]).unwrap();
    let new = state(&{
        one.fit_predict(&rows().slice(0, 0)).unwrap();
        one.fit_predict(&rows().slice(0, 1)).unwrap();
        one
    });
    let fresh = Stream::new(spec).unwrap().save().persisted;
    let mut st = st.clone();
    let p = &mut st.persisted;
    let per = shown(p);
    p.resid_var = fresh.resid_var;
    p.resid_w = fresh.resid_w;
    p.drift = fresh.drift;
    p.resid_q = fresh.resid_q;
    p.autocorr = fresh.autocorr;
    p.metrics = fresh.metrics;
    p.scores = fresh.scores;
    p.interval_scores = fresh.interval_scores;
    p.conformal = fresh.conformal;
    p.conformal_multi = fresh.conformal_multi;
    p.conformal_p = fresh.conformal_p;
    p.selection = fresh.selection;
    for (c, f) in p.checks.iter_mut().zip(fresh.checks) {
        *c = Checks {
            twin: c.twin.clone(),
            health: c.health.clone(),
            ..f
        };
    }
    for (q, f) in p.score_pred.iter_mut().zip(new.persisted.score_pred) {
        let Some(first) = f.front().cloned() else {
            continue;
        };
        let mut recs = q.take_records();
        for rec in &mut recs {
            rec[m..m * (1 + per)].copy_from_slice(&first[m..m * (1 + per)]);
        }
        *q = recs.into();
    }
    st
}

/// A list column's row, the values of the first target and of the rest.
fn by_target(c: &Column, i: usize, m: usize) -> Option<(Vec<u64>, Vec<u64>)> {
    let s = c.list().unwrap().get_as_series(i)?;
    let v: Vec<u64> = s
        .f64()
        .unwrap()
        .iter()
        .map(|x| x.map_or(u64::MAX, f64::to_bits))
        .collect();
    let (a, b) = v.split_at(v.len() / m);
    Some((a.to_vec(), b.to_vec()))
}

/// Of `got`, the columns of the first target, of the fits and of no target
/// are `on`'s and those of each target after it `over`'s, to the bit.
/// The columns of a later target that the two part on.
fn part_by_target(
    got: &DataFrame,
    on: &DataFrame,
    over: &DataFrame,
    targets: &[&str],
) -> Vec<String> {
    let mut moved = Vec::new();
    for c in got.columns() {
        let name = c.name().as_str();
        let (a, b) = (on.column(name).unwrap(), over.column(name).unwrap());
        if name.starts_with("dfbetas") {
            for i in 0..got.height() {
                let split = |c| by_target(c, i, targets.len());
                let (g, a, b) = (split(c), split(a), split(b));
                // No list where no target has one: the first has.
                assert_eq!(g.as_ref().map(|g| &g.0), a.as_ref().map(|a| &a.0), "{i}");
                if let (Some(g), Some(b)) = (g, b) {
                    assert_eq!(g.1, b.1, "{name} {i}");
                }
            }
            continue;
        }
        // `sigma_y1@h8`, `pred_y1__selected`.
        let base = name.split('@').next().unwrap();
        let base = base.split("__").next().unwrap();
        let later = targets[1..]
            .iter()
            .any(|t| base.ends_with(&format!("_{t}")));
        let want = if later { b } else { a };
        assert!(c.equals_missing(want), "{name} {later}: {c:?} {want:?}");
        if later && !a.equals_missing(b) {
            moved.push(base[..base.rfind('_').unwrap()].to_string());
        }
    }
    moved
}

#[test]
fn a_state_of_2_2_0_starts_its_later_targets_diagnostics_over() {
    let mut fields = std::collections::BTreeSet::new();
    for (kind, targets) in [
        ("holt", &["y0", "y1", "y2"][..]),
        ("holt", &["y0", "y1"]),
        ("kalman", &["y0", "y1"]),
    ] {
        for levels in ["0.8", "[0.5, 0.8]"] {
            for embargo in [false, true] {
                let what = format!("{kind} {targets:?} {levels} {embargo}");
                let m = targets.len();
                let s = spec(kind, targets, true, levels, embargo);
                let mut bank = Bank::new(vec![s.clone()]).unwrap();
                bank.fit_predict(&rows().slice(0, AT as usize)).unwrap();
                let kept = state(&bank);
                let n_slots = bank.states[0].values().next().unwrap().n_slots();
                assert_eq!(kept.persisted.pending.is_empty(), !embargo, "{what}");
                let old = as_2_2_0(&kept, m, n_slots);
                let (got, loaded) = go_on(&s, &old);
                // A fit of an older schema takes its own steps on load.
                let mut kept = kept;
                kept.models.clone_from(&loaded.models);
                let (on, _) = go_on(&s, &kept);
                let (over, _) = go_on(&s, &started_over(&s, &kept, m));
                fields.extend(part_by_target(&got, &on, &over, targets));
                assert_eq!(loaded.persisted.pending, kept.persisted.pending, "{what}");
                // The last row keeps what the fit served, and of the later
                // targets nothing read from a residual.
                let (l, k) = (
                    loaded.persisted.last_row.clone().unwrap(),
                    kept.persisted.last_row.clone().unwrap(),
                );
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&l.pred), bits(&k.pred), "{what}");
                assert_eq!(bits(&l.inflation), bits(&k.inflation), "{what}");
                for (a, b) in [
                    (&l.resid, &k.resid),
                    (&l.sigma, &k.sigma),
                    (&l.zscore, &k.zscore),
                    (&l.autocorr, &k.autocorr),
                    (&l.metrics, &k.metrics),
                    (&l.scores, &k.scores),
                    (&l.interval_scores, &k.interval_scores),
                    (&l.conformal, &k.conformal),
                    (&l.conformal_p, &k.conformal_p),
                    (&l.checks, &k.checks),
                    (&l.resid_q, &k.resid_q),
                ] {
                    assert!(!a.is_empty() && a.len() == b.len(), "{what}");
                    for (i, (a, b)) in a.iter().zip(b).enumerate() {
                        if i % n_slots == 0 {
                            assert_eq!(a.to_bits(), b.to_bits(), "{what} {i}");
                        } else {
                            assert!(a.is_nan(), "{what} {i}");
                        }
                    }
                }
                let flags: Vec<bool> = (0..l.drift.len()).map(|i| i % n_slots == 0).collect();
                assert_eq!(l.drift, flags, "{what}");
                for (a, b) in l.dfbetas.iter().flatten().zip(k.dfbetas.iter().flatten()) {
                    let own = b.len() / m;
                    assert_eq!(bits(&a[..own]), bits(&b[..own]), "{what}");
                    assert!(a.len() == b.len() && a[own..].iter().all(|x| x.is_nan()));
                }
                // Saved again it is this build's, which starts nothing over.
                let again = Stream::restore(&s, &loaded_at_76(&s, &old)).unwrap().save();
                assert_eq!(
                    rmp_serde::to_vec_named(&again).unwrap(),
                    rmp_serde::to_vec_named(&loaded).unwrap(),
                    "{what}"
                );
            }
        }
    }
    // Every field read from what was restarted parts somewhere, so none was
    // held to a value it has either way.
    let fields: Vec<&str> = fields.iter().map(String::as_str).collect();
    assert_eq!(fields, RESTARTED);
}

/// `old` loaded and saved: at this build's schema.
fn loaded_at_76(s: &Spec, old: &StreamState) -> StreamState {
    let st = Stream::restore(s, old).unwrap().save();
    assert!(
        st.models
            .iter()
            .all(|m| m.schema_version == rheon_core::SCHEMA_VERSION)
    );
    st
}

/// On the other side of each condition nothing starts over: one target, no
/// `forecast_spans`, and this build's own schema.
#[test]
fn a_state_whose_residuals_were_right_goes_on() {
    for kind in ["holt", "kalman"] {
        for (targets, spans, schema) in [
            (&["y1"][..], true, 75),
            (&["y0", "y1"], false, 75),
            (&["y0", "y1"], true, rheon_core::SCHEMA_VERSION),
        ] {
            let s = spec(kind, targets, spans, "0.8", true);
            let mut bank = Bank::new(vec![s.clone()]).unwrap();
            bank.fit_predict(&rows().slice(0, AT as usize)).unwrap();
            let kept = state(&bank);
            let mut old = kept.clone();
            old.models
                .iter_mut()
                .for_each(|m| m.schema_version = schema);
            let (got, loaded) = go_on(&s, &old);
            let mut kept = kept;
            kept.models.clone_from(&loaded.models);
            let (want, _) = go_on(&s, &kept);
            assert!(got.equals_missing(&want), "{kind} {targets:?} {spans}");
            assert_eq!(
                rmp_serde::to_vec_named(&loaded).unwrap(),
                rmp_serde::to_vec_named(&kept).unwrap(),
                "{kind} {targets:?} {spans}"
            );
        }
    }
}

/// A held row's record of another length, which is read as no prediction, is
/// left as it is: one a value short of what a row was shown, and one of the
/// predictions alone.
#[test]
fn a_record_of_another_length_is_left_as_it_is() {
    let (targets, m) = (&["y0", "y1"], 2);
    let s = spec("holt", targets, true, "0.8", true);
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&rows().slice(0, AT as usize)).unwrap();
    let kept = state(&bank);
    let n_slots = bank.states[0].values().next().unwrap().n_slots();
    let shown_end = m * (1 + shown(&kept.persisted));
    let mut old = as_2_2_0(&kept, m, n_slots);
    for q in &mut old.persisted.score_pred {
        let mut recs = q.take_records();
        assert!(recs.len() > 2);
        recs[0] = (0..shown_end - 1).map(|i| i as f64).collect();
        recs[1] = vec![1.0, 2.0];
        *q = recs.into();
    }
    let mut loaded = Stream::restore(&s, &old).unwrap().save().persisted;
    for q in &mut loaded.score_pred {
        let recs = q.take_records();
        let short: Vec<f64> = (0..shown_end - 1).map(|i| i as f64).collect();
        assert_eq!((&recs[0], &recs[1]), (&short, &vec![1.0, 2.0]));
        // The next one has its length, and the second target starts over.
        assert!(recs[2][m].is_finite() && recs[2][m + 1].is_nan());
    }
}

/// Of a held row's record, what the second target was shown starts over and
/// nothing else: the radius, or two offsets a level for one, two and three
/// levels, and the spread of the p-value.
#[test]
fn a_record_starts_over_what_the_later_target_was_shown() {
    let (targets, m) = (&["y0", "y1"], 2);
    for levels in ["0.8", "[0.8]", "[0.5, 0.8]", "[0.5, 0.8, 0.9]"] {
        let s = spec("holt", targets, true, levels, true);
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        bank.fit_predict(&rows().slice(0, AT as usize)).unwrap();
        let kept = state(&bank);
        let n_slots = bank.states[0].values().next().unwrap().n_slots();
        let per = shown(&kept.persisted);
        let old = as_2_2_0(&kept, m, n_slots);
        let mut loaded = Stream::restore(&s, &old).unwrap().save().persisted;
        let mut want = kept.persisted;
        // The offsets or the radius, a target's together, then the spread.
        let first = m * per - m;
        for (l, w) in loaded.score_pred.iter_mut().zip(&mut want.score_pred) {
            let (l, w) = (l.take_records(), w.take_records());
            assert!(!l.is_empty() && l.len() == w.len(), "{levels}");
            for (l, w) in l.iter().zip(&w) {
                assert_eq!(l.len(), w.len(), "{levels}");
                for (i, (l, w)) in l.iter().zip(w).enumerate() {
                    let later = (m + first / m..m + first).contains(&i) || i == m + first + 1;
                    if later {
                        assert!(l.is_nan() && w.is_finite(), "{levels} {i}: {l} {w}");
                    } else {
                        assert_eq!(l.to_bits(), w.to_bits(), "{levels} {i}");
                    }
                }
            }
        }
    }
}

/// A `dynamic_factor`'s factors are slots after its predictions too, but its
/// residuals were each its own target's: nothing of it starts over.
#[test]
fn a_dynamic_factors_diagnostics_go_on() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "dynamic_factor", "n_factors": 1,
            "params": [0.8, -0.5, 0.1, 0.2, 0.3, 0.4, 0.6]},
            "targets": ["y0", "y1"], "features": [], "clock": "t", "gap_cap": 50.0,
            "min_weight": 3.0, "emit_sigma": true}"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&rows().slice(0, AT as usize)).unwrap();
    let kept = state(&bank);
    assert!(kept.persisted.resid_var[0][1] > 0.0);
    let mut old = kept.clone();
    old.models.iter_mut().for_each(|m| m.schema_version = 75);
    let loaded = Stream::restore(&s, &old).unwrap().save();
    assert_eq!(
        rmp_serde::to_vec_named(&loaded.persisted).unwrap(),
        rmp_serde::to_vec_named(&kept.persisted).unwrap()
    );
}
