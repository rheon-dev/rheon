//! The warm-up under [`crate::InflationForm::Bound`] (`warmup.rs`): the
//! noise statistic of a row the fit has not seen, the first solve at Kish's
//! size, and `sig2` folded over each row's deflator; each held to its
//! definition, computed here from the rows, and against the in-sample form
//! a state written before it keeps. The Python side is
//! `tests/test_second_opinion_warmup_gate.py`.

use super::*;
use crate::InflationForm;

/// A seeded generator in `[-1, 1)`.
fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

const K: usize = 2;
/// The coefficients: the features and the intercept.
const P: f64 = (K + 1) as f64;

fn cfg(half_life: f64) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: K,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        ridge: vec![1e-12],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn bound(c: EwRidgeCfg) -> EwRidge {
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(InflationForm::Bound);
    m
}

struct Row {
    x: [f64; K],
    y: f64,
    w: f64,
}

/// `n` rows, `y = 0.5 + x·(1, −2) + noise`, weights in `[0.25, 1.75)`
/// times `scale`, the first of them `first` times heavier.
fn rows(n: usize, scale: f64, first: f64) -> Vec<Row> {
    let mut s = 1211u64;
    (0..n)
        .map(|i| {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 0.5 + x[0] - 2.0 * x[1] + 0.3 * lcg(&mut s);
            let w = scale * (1.0 + 0.75 * lcg(&mut s)) * if i == 0 { first } else { 1.0 };
            Row { x, y, w }
        })
        .collect()
}

/// Kish's size of the rows before each, decayed by `lam` a row.
fn kish_before(rows: &[Row], lam: f64) -> Vec<f64> {
    let (mut w, mut q) = (0.0, 0.0);
    rows.iter()
        .map(|r| {
            let n = if q > 0.0 { w * w / q } else { f64::NAN };
            w = lam * w + r.w;
            q = lam * lam * q + r.w * r.w;
            n
        })
        .collect()
}

/// The deflator by its definition: `sqrt(1 + p / (n − p − 1))`, infinite
/// where the denominator is not positive.
fn eps(p: f64, n: f64) -> f64 {
    let d = n - p - 1.0;
    if d > 0.0 {
        (1.0 + p / d).sqrt()
    } else {
        f64::INFINITY
    }
}

fn step(m: &mut EwRidge, r: &Row) -> f64 {
    m.step(&r.x, &[Some(r.y)], 1.0, r.w).pred[0]
}

/// The statistic is a fresh row's: `sqrt(1 + edf / (n − edf − 1))` at
/// Kish's size, `edf` a hair under `p` at a ridge of `1e-12`, past any limit
/// on the row the fit passes through every row it has seen. In-sample, as a
/// state written before it keeps, `sqrt(1 + edf / n)`.
#[test]
fn the_gate_reads_a_fresh_rows_variance() {
    for form in [InflationForm::Bound, InflationForm::InSample] {
        let rs = rows(30, 1.0, 1.0);
        let kish = kish_before(&rs, 1.0);
        let mut m = EwRidge::new(cfg(f64::INFINITY)).unwrap();
        m.set_inflation_form(form);
        let mut out = Vec::new();
        let mut checked = 0;
        for (t, r) in rs.iter().enumerate() {
            m.inflation_with_prior_into(None, &mut out, f64::INFINITY);
            let n = kish[t];
            if t as f64 > P {
                let want = match form {
                    InflationForm::Bound => eps(P, n),
                    InflationForm::InSample => (1.0 + P / n).sqrt(),
                };
                if want.is_finite() {
                    assert!(
                        (out[0] - want).abs() <= 1e-6 * want,
                        "{form:?} {t}: {}",
                        out[0]
                    );
                    checked += 1;
                } else {
                    assert!(out[0] > 1e3, "{form:?} {t}: {}", out[0]);
                }
            }
            step(&mut m, r);
        }
        assert!(checked > 20, "{checked}");
    }
}

/// Under the bound `min_weight` does not decide the statistic: a weight
/// below it reads the ratio, where the in-sample form read infinite.
#[test]
fn min_weight_does_not_write_the_bound_statistic() {
    let rs = rows(20, 1.0, 1.0);
    for (form, finite) in [
        (InflationForm::Bound, true),
        (InflationForm::InSample, false),
    ] {
        let mut c = cfg(f64::INFINITY);
        c.min_weight = 1e6;
        let mut m = EwRidge::new(c).unwrap();
        m.set_min_weight_output_only(true);
        m.set_inflation_form(form);
        for r in &rs {
            step(&mut m, r);
        }
        let mut out = Vec::new();
        m.inflation_with_prior_into(None, &mut out, f64::INFINITY);
        assert_eq!(out[0].is_finite(), finite, "{form:?}: {}", out[0]);
    }
}

/// On the default cadence the first solve falls on the row Kish's size
/// reaches a row per coefficient, whatever the weights' scale or the first
/// row's weight; in-sample it fell where the weight did, so a stream of
/// weights `1e-3` never solved.
#[test]
fn the_first_solve_waits_for_kish_not_weight() {
    let default_cadence = || {
        let mut c = cfg(f64::INFINITY);
        c.max_rows_between_solves = u32::MAX;
        c
    };
    for (scale, first) in [(1e-3, 1.0), (1.0, 1.0), (1e3, 1.0), (1.0, 40.0)] {
        let rs = rows(40, scale, first);
        let kish = kish_before(&rs, 1.0);
        let mut m = bound(default_cadence());
        for (t, r) in rs.iter().enumerate() {
            let p = step(&mut m, r);
            // The row reads the fit of the rows before it: one exists once
            // their Kish size reached `P`.
            let solved = kish[t] >= P;
            assert_eq!(
                p.is_finite(),
                solved,
                "{scale} {first} {t}: {} {p}",
                kish[t]
            );
        }
    }
    let mut c = default_cadence();
    c.min_weight = P;
    let mut m = EwRidge::new(c).unwrap();
    let rs = rows(40, 1e-3, 1.0);
    assert!(
        rs.iter().all(|r| step(&mut m, r).is_nan()),
        "in-sample at 1e-3"
    );
}

/// The floor counts the unknowns a solve determines: a feature set of one
/// column of the Gram's two (as `vector_ar`'s Gram holds its targets beside
/// the regressors it solves on) solves first at Kish's size 2, not at the
/// Gram's 3 columns; and a grid of sets at the widest set's count.
#[test]
fn the_first_solve_counts_the_sets_unknowns() {
    let rs = rows(20, 1.0, 1.0);
    let kish = kish_before(&rs, 1.0);
    for (sets, unknowns) in [
        (vec![("one".to_string(), vec![0])], 2.0),
        (
            vec![
                ("one".to_string(), vec![0]),
                ("both".to_string(), vec![0, 1]),
            ],
            3.0,
        ),
    ] {
        let mut c = cfg(f64::INFINITY);
        c.max_rows_between_solves = u32::MAX;
        c.feature_sets = sets;
        let mut m = bound(c);
        for (t, r) in rs.iter().enumerate() {
            let p = step(&mut m, r);
            assert_eq!(
                p.is_finite(),
                kish[t] >= unknowns,
                "{unknowns} {t}: {} {p}",
                kish[t]
            );
        }
    }
}

/// A weights' scale moves no prediction, nor `sig2`, under the bound.
#[test]
fn a_weights_scale_moves_nothing() {
    let run = |scale: f64| {
        let mut m = bound(cfg(25.0));
        let preds: Vec<f64> = rows(80, scale, 1.0)
            .iter()
            .map(|r| step(&mut m, r))
            .collect();
        (preds, m.sigma2()[0])
    };
    let (base, s2) = run(1.0);
    for scale in [1e-3, 1e-2, 100.0] {
        let (preds, s) = run(scale);
        for (t, (a, b)) in preds.iter().zip(&base).enumerate() {
            assert_eq!(a.is_nan(), b.is_nan(), "{scale} {t}");
            if a.is_finite() {
                assert!(
                    (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                    "{scale} {t}: {a} {b}"
                );
            }
        }
        assert!((s - s2).abs() <= 1e-9 * s2, "{scale}: {s} {s2}");
    }
}

/// `sig2` is the EW mean of `e² / eps²` over the rows whose `eps` is finite,
/// each `eps` read at Kish's size before its row, the row's prediction the
/// one it reports; in-sample, of `e²` from the first prediction.
#[test]
fn sig2_folds_each_residual_over_its_deflator() {
    let lam = 0.5f64.powf(1.0 / 30.0);
    for form in [InflationForm::Bound, InflationForm::InSample] {
        let rs = rows(60, 1.0, 1.0);
        let kish = kish_before(&rs, lam);
        let mut m = EwRidge::new(cfg(30.0)).unwrap();
        m.set_inflation_form(form);
        let (mut num, mut den) = (0.0, 0.0);
        for (t, r) in rs.iter().enumerate() {
            let p = step(&mut m, r);
            let e = match form {
                InflationForm::Bound => eps(P, kish[t]),
                InflationForm::InSample => 1.0,
            };
            num *= lam;
            den *= lam;
            if p.is_finite() && e.is_finite() {
                let d = (r.y - p) / e;
                num += r.w * d * d;
                den += r.w;
            }
        }
        let want = num / den;
        assert!((m.sigma2()[0] - want).abs() <= 1e-12 * want, "{form:?}");
    }
}

/// Each slot's deflator counts the coefficients its solve determines: its
/// set's features and the intercept, less a fixed sum's one; none off the
/// bound or under a hierarchical prior.
#[test]
fn the_spread_deflator_counts_each_slots_coefficients() {
    let mut c = cfg(f64::INFINITY);
    c.ridge = vec![1e-6, 1.0];
    c.feature_sets = vec![("one".into(), vec![0]), ("both".into(), vec![0, 1])];
    let rs = rows(30, 1.0, 1.0);
    let n = kish_before(&rs, 1.0)[29] + 0.0;
    let mut m = bound(c.clone());
    for r in &rs[..29] {
        step(&mut m, r);
    }
    let mut out = Vec::new();
    assert!(m.spread_eps_into(&mut out));
    // Combos: set-major, then the ridge grid.
    let want = [eps(2.0, n), eps(2.0, n), eps(3.0, n), eps(3.0, n)];
    assert_eq!(out.len(), want.len());
    for (got, want) in out.iter().zip(want) {
        assert!((got - want).abs() <= 1e-12 * want, "{got} {want}");
    }
    let mut summed = cfg(f64::INFINITY);
    summed.constraint = Some(crate::constraint::Constraint {
        lo: vec![f64::NEG_INFINITY; K],
        hi: vec![f64::INFINITY; K],
        sum: Some(1.0),
    });
    let mut s = bound(summed);
    for r in &rs[..29] {
        step(&mut s, r);
    }
    assert!(s.spread_eps_into(&mut out));
    assert!(
        (out[0] - eps(P - 1.0, n)).abs() <= 1e-12 * out[0],
        "{}",
        out[0]
    );
    let mut plain = EwRidge::new(c).unwrap();
    for r in &rs[..29] {
        step(&mut plain, r);
    }
    assert!(!plain.spread_eps_into(&mut out), "in-sample");
}

/// The form is state: written where it is the bound, and read back; a state
/// that does not name it is in-sample.
#[test]
fn the_form_is_saved_with_the_model() {
    let rs = rows(10, 1.0, 1.0);
    for form in [InflationForm::Bound, InflationForm::InSample] {
        let mut m = EwRidge::new(cfg(f64::INFINITY)).unwrap();
        m.set_inflation_form(form);
        for r in &rs {
            step(&mut m, r);
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let named = bytes.windows(14).any(|w| w == b"inflation_form");
        assert_eq!(named, form.is_bound(), "{form:?}");
        let back: EwRidge = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.inflation_form(), form);
    }
}

/// `n` rows through a bound-form model solved on every row: its last solve's
/// shares wait untaken, and Kish's size is short of the `2p + 2` the `edf`
/// bound needs, so the gate's read must take them.
fn awaiting_shares(n: usize) -> EwRidge {
    let mut m = bound(cfg(f64::INFINITY));
    for r in &rows(n, 1.0, 1.0) {
        step(&mut m, r);
    }
    m
}

/// The gate's read gives up (`false`, as a model with no gate answers) at the
/// one point it would take a solve's shares while every target is below its
/// floor, and nowhere else: past a floor, or with the shares taken, it reads
/// as ever, to the bit.
#[test]
fn the_gate_gives_up_only_where_it_would_take_shares_below_the_floor() {
    let limit = 2f64.sqrt();
    let x = [0.0; K];
    let (mut out, mut want) = (Vec::new(), Vec::new());
    // Below the floor, shares untaken: given up, and none taken.
    let m = awaiting_shares(6);
    assert!(m.ready.edf_untaken(0));
    assert!(!m.gate_unless_moot(&x, &mut out, limit, &[1e9]));
    assert!(m.ready.edf_untaken(0), "the shares were taken");
    // At or above the floor: read, the same as the plain read.
    for floor in [0.0, 1.0] {
        let m = awaiting_shares(6);
        assert!(m.gate_unless_moot(&x, &mut out, limit, &[floor]));
        let plain = awaiting_shares(6);
        assert!(plain.inflation_with_prior_into(None, &mut want, limit));
        let bits = |v: &[f64]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&out), bits(&want), "floor {floor}");
        assert!(out[0].is_finite(), "{}", out[0]);
    }
    // Shares taken: nothing to save, so read.
    let m = awaiting_shares(6);
    assert!(m.inflation_with_prior_into(None, &mut want, limit));
    assert!(!m.ready.edf_untaken(0));
    assert!(m.gate_unless_moot(&x, &mut out, limit, &[1e9]));
    assert_eq!(out[0].to_bits(), want[0].to_bits());
    // The weights are the model's own: no floor for a target is no skip.
    assert!(m.all_targets_below(&[1e9]));
    assert!(!m.all_targets_below(&[]));
    assert!(!m.all_targets_below(&[0.0]));
}
