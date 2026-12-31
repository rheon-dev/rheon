//! The identification rule's numbers against their definition from the raw
//! rows: `sqrt(1 + (1 + z' (C + ρI)⁻¹ z) / n_kish)`, `z = x − m`, the screen
//! `|z|² tr((C + ρI)⁻¹)` where the limit lets it decide, and what each caller
//! does with the ratios.

use super::*;
use crate::Reason;
use crate::oracle;

const RHO: f64 = 0.25;

fn cfg(window: Option<f64>) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![RHO],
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
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// Rows of two features and a weight, the second following the first closely,
/// so the direction across them is nearly open.
fn rows() -> Vec<([f64; 2], f64)> {
    (0..24)
        .map(|i| {
            let a = ((i * 7) % 11) as f64 * 0.5 - 2.0;
            let b = 0.8 * a + ((i * 3) % 5) as f64 * 0.05 + 1.0;
            ([a, b], 0.5 + (i % 4) as f64 * 0.5)
        })
        .collect()
}

fn model(cfg: EwRidgeCfg, limit: Option<f64>) -> EwRidge {
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_identify_limit(limit);
    for (i, (x, w)) in rows().iter().enumerate() {
        m.step(x, &[Some(x[0] - x[1] + (i % 3) as f64)], 1.0, *w);
    }
    m
}

/// `(exact, screened)`: the ratio with the exact form, and with the screen's
/// `|z|² tr((C + ρI)⁻¹)` widened by `1 + 1e-9`, for the row `x`.
fn ratios(x: &[f64; 2]) -> (f64, f64) {
    let data = rows();
    let total: f64 = data.iter().map(|r| r.1).sum();
    let n = total * total / data.iter().map(|r| r.1 * r.1).sum::<f64>();
    let m: Vec<f64> = (0..2)
        .map(|j| data.iter().map(|r| r.1 * r.0[j]).sum::<f64>() / total)
        .collect();
    let a: Vec<f64> = (0..4)
        .map(|ij| {
            let (i, j) = (ij / 2, ij % 2);
            data.iter()
                .map(|r| r.1 * (r.0[i] - m[i]) * (r.0[j] - m[j]))
                .sum::<f64>()
                / total
                + if i == j { RHO } else { 0.0 }
        })
        .collect();
    let z = [x[0] - m[0], x[1] - m[1]];
    let inv = oracle::inverse(&a);
    let exact = oracle::quad_form(&a, &z);
    let bound = (z[0] * z[0] + z[1] * z[1]) * (inv[0] + inv[3]) * (1.0 + 1e-9);
    let ratio = |q: f64| (1.0 + (q + 1.0) / n).sqrt();
    (ratio(exact), ratio(bound))
}

fn read(m: &EwRidge, x: &[f64; 2], limit: f64) -> f64 {
    let mut out = Vec::new();
    assert!(m.row_identification_into(x, &mut out, limit));
    assert_eq!(out.len(), 1);
    out[0]
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * want.abs(),
        "{what}: {got} vs {want}"
    );
}

/// The ratio is exact where the limit cannot be cleared by the screen, and
/// with no finite limit; below a limit the screen's bound clears, it is that
/// bound.
#[test]
fn the_ratio_is_its_definition_and_the_screen_decides_below_the_limit() {
    let m = model(cfg(None), Some(std::f64::consts::SQRT_2));
    for x in [[0.0, 1.0], [2.0, 3.5], [-3.0, 4.0], [10.0, -7.0]] {
        let (exact, screened) = ratios(&x);
        assert!(screened > exact, "{x:?}");
        close(read(&m, &x, f64::NEG_INFINITY), exact, "exact");
        close(read(&m, &x, screened * 1.001), screened, "screened");
        // A limit at the screen's ratio is not above it: the exact read.
        let at = read(&m, &x, screened * 1.001);
        close(read(&m, &x, at), exact, "at the limit");
        close(read(&m, &x, exact * 0.999), exact, "past the limit");
    }
}

/// With the ridge on the sum scale the system is raw, `W M + ρ m̄ I` over
/// `z = (1, x)` with `M` the rows' second moments, the intercept penalized
/// too (`m̄` the rows' mean weight), and no `1` of its own for the mean:
/// `h = W z' (W M + ρ m̄ I)⁻¹ z / n`.
#[test]
fn under_ridge_scale_the_form_is_read_in_the_gram_s_units() {
    let mut c = cfg(None);
    c.ridge_scale = true;
    let m = model(c, Some(std::f64::consts::SQRT_2));
    let data = rows();
    let total: f64 = data.iter().map(|r| r.1).sum();
    let n = total * total / data.iter().map(|r| r.1 * r.1).sum::<f64>();
    // The ridge's unit: the rows' mean weight.
    let unit = total / data.len() as f64;
    let a: Vec<f64> = (0..9)
        .map(|ij| {
            let (i, j) = (ij / 3, ij % 3);
            let z = |r: &([f64; 2], f64)| [1.0, r.0[0], r.0[1]];
            data.iter().map(|r| r.1 * z(r)[i] * z(r)[j]).sum::<f64>()
                + if i == j { RHO * unit } else { 0.0 }
        })
        .collect();
    for x in [[0.0, 1.0], [-3.0, 4.0]] {
        let z = [1.0, x[0], x[1]];
        let want = (1.0 + total * oracle::quad_form(&a, &z) / n).sqrt();
        close(read(&m, &x, f64::NEG_INFINITY), want, "ridge_scale");
    }
}

/// Before a solve, or under `min_weight`, or with no finite weight in a
/// window, every ratio is infinite; a bounded fit reads none.
#[test]
fn without_a_fit_to_read_every_ratio_is_infinite() {
    let x = [0.0, 1.0];
    let fresh = EwRidge::new(cfg(None)).unwrap();
    assert_eq!(read(&fresh, &x, 2.0), f64::INFINITY);
    let mut c = cfg(None);
    c.min_weight = 1e9;
    assert_eq!(read(&model(c, Some(2.0)), &x, 2.0), f64::INFINITY);
    let total: f64 = rows().iter().map(|r| r.1).sum();
    for (min_weight, finite) in [(total, true), (total * (1.0 + 1e-12), false)] {
        let mut c = cfg(None);
        c.min_weight = min_weight;
        let r = read(&model(c, Some(2.0)), &x, f64::NEG_INFINITY);
        assert_eq!(r.is_finite(), finite, "min_weight {min_weight}");
    }
    // Under a window the weight read is the window's: 10 rows of 24.
    let windowed: f64 = rows()[14..].iter().map(|r| r.1).sum();
    for (min_weight, finite) in [(windowed * 0.99, true), (total * 0.99, false)] {
        let mut c = cfg(Some(10.0));
        c.min_weight = min_weight;
        let r = read(&model(c, Some(2.0)), &x, f64::NEG_INFINITY);
        assert_eq!(r.is_finite(), finite, "window, min_weight {min_weight}");
    }
    let mut c = cfg(None);
    c.constraint = Some(crate::Constraint {
        lo: vec![0.0; 2],
        hi: vec![f64::INFINITY; 2],
        sum: None,
    });
    let bounded = model(c, None);
    let mut out = vec![1.0];
    assert!(!bounded.row_identification_into(&x, &mut out, 2.0));
    assert!(out.is_empty());
}

/// The identification rule's limit reads back, and turns keeping the factor
/// on only where it is finite.
#[test]
fn the_limit_reads_back_and_keeps_factors_where_finite() {
    let mut m = EwRidge::new(cfg(None)).unwrap();
    assert_eq!(m.identify_limit(), None);
    m.set_identify_limit(Some(1.5));
    assert_eq!(m.identify_limit(), Some(1.5));
    assert!(m.keep_factor);
    let mut m = EwRidge::new(cfg(None)).unwrap();
    m.set_identify_limit(Some(f64::INFINITY));
    assert!(!m.keep_factor);
    m.set_identify_limit(None);
    assert_eq!(m.identify_limit(), None);
}

/// The row's own ratio folds into the average's only where the rule is on at
/// a finite limit, and only into a slot under it, keeping the larger.
#[test]
fn the_rows_ratio_folds_into_the_averages_below_the_limit() {
    let x = [-3.0, 4.0];
    let (exact, _) = ratios(&x);
    let m = model(cfg(None), Some(std::f64::consts::SQRT_2));
    let limit = exact * 0.999;
    let fold = |m: &EwRidge, o: f64, limit: f64| {
        let mut out = [o];
        m.fold_row_gate(&x, &mut out, limit);
        out[0]
    };
    close(fold(&m, 0.5, limit), exact, "below: the row's");
    let above = limit * 1.001;
    assert_eq!(fold(&m, above, limit), above, "past the limit: kept");
    assert_eq!(fold(&m, limit, limit), limit, "at the limit: kept");
    // The average's larger than the row's, under the limit: kept.
    let high = fold(&m, exact * 1.5, exact * 2.0);
    assert_eq!(high, exact * 1.5);
    assert_eq!(fold(&m, 0.5, f64::INFINITY), 0.5, "no finite limit");
    let off = model(cfg(None), None);
    assert_eq!(fold(&off, 0.5, limit), 0.5, "the rule off");
    let nan = fold(&m, f64::NAN, limit);
    assert!(nan.is_nan());
}

/// A state without the rule takes it from the spec's fresh model, unless it
/// has one, is bounded, or the fresh one has none; the fresh floor of weight
/// comes with it where neither floor only gates the output.
#[test]
fn a_state_takes_the_rule_from_a_fresh_model_only_where_it_has_none() {
    let fresh = |limit: Option<f64>, min_weight: f64| {
        let mut c = cfg(None);
        c.min_weight = min_weight;
        let mut m = EwRidge::new(c).unwrap();
        m.set_identify_limit(limit);
        m
    };
    let held = |output_only: bool| {
        let mut c = cfg(None);
        c.min_weight = 7.0;
        let mut m = EwRidge::new(c).unwrap();
        m.set_min_weight_output_only(output_only);
        m
    };
    let mut m = held(false);
    m.adopt_identification(&fresh(Some(1.5), 3.0));
    assert_eq!((m.identify_limit(), m.cfg.min_weight), (Some(1.5), 3.0));
    assert!(m.keep_factor);
    // Either floor gating the output alone keeps the state's own.
    let mut m = held(true);
    m.adopt_identification(&fresh(Some(1.5), 3.0));
    assert_eq!((m.identify_limit(), m.cfg.min_weight), (Some(1.5), 7.0));
    let mut m = held(false);
    let mut other = fresh(Some(1.5), 3.0);
    other.set_min_weight_output_only(true);
    m.adopt_identification(&other);
    assert_eq!((m.identify_limit(), m.cfg.min_weight), (Some(1.5), 7.0));
    // No rule to take, a rule already held, a bounded fit.
    let mut m = held(false);
    m.adopt_identification(&fresh(None, 3.0));
    assert_eq!((m.identify_limit(), m.cfg.min_weight), (None, 7.0));
    let mut m = held(false);
    m.set_identify_limit(Some(2.0));
    m.adopt_identification(&fresh(Some(1.5), 3.0));
    assert_eq!((m.identify_limit(), m.cfg.min_weight), (Some(2.0), 7.0));
    let mut c = cfg(None);
    c.constraint = Some(crate::Constraint {
        lo: vec![0.0; 2],
        hi: vec![f64::INFINITY; 2],
        sum: None,
    });
    let mut m = EwRidge::new(c).unwrap();
    m.adopt_identification(&fresh(Some(1.5), 3.0));
    assert_eq!(m.identify_limit(), None);
}

/// A prediction is withheld as `not_identified` exactly where its ratio
/// reaches the limit.
#[test]
fn a_prediction_is_withheld_from_the_limit_on() {
    let x = [-3.0, 4.0];
    let (exact, _) = ratios(&x);
    let m = model(cfg(None), Some(std::f64::consts::SQRT_2));
    // The exact read under a finite limit, the one the withholding makes.
    let at = read(&m, &x, exact * 0.5);
    close(at, exact, "exact");
    for (limit, withheld) in [(at * 1.001, false), (at, true), (at * 0.999, true)] {
        let mut step = Step {
            pred: vec![1.0],
            ..Step::default()
        };
        m.withhold_unidentified(&x, limit, 0.0, &mut step);
        assert_eq!(step.pred[0].is_nan(), withheld, "{limit} {at}");
        assert_eq!(step.withheld == Reason::NotIdentified, withheld, "{limit}");
    }
    let mut step = Step {
        pred: vec![f64::NAN],
        ..Step::default()
    };
    m.withhold_unidentified(&x, at * 0.5, 0.0, &mut step);
    assert_eq!(step.withheld, Reason::None, "already withheld");
}

/// Below the weight its read asks for, a row has no ratio and is withheld;
/// from that weight on it is judged, whatever `min_weight` the model has.
#[test]
fn the_weight_a_row_is_judged_from_is_the_reads_own() {
    let x = [-3.0, 4.0];
    for min_weight in [0.0, 1e9] {
        let mut c = cfg(None);
        c.min_weight = min_weight;
        let m = model(c, Some(std::f64::consts::SQRT_2));
        let held = m.n_eff();
        for (floor, withheld) in [(0.0, false), (held, false), (held.next_up(), true)] {
            let mut step = Step {
                pred: vec![1.0],
                ..Step::default()
            };
            m.withhold_unidentified(&x, 1e3, floor, &mut step);
            assert_eq!(step.pred[0].is_nan(), withheld, "{min_weight} {floor}");
        }
    }
}

/// A column the standardizer dropped as constant is a direction no ridge
/// reaches: a row off its value has no finite ratio, one on it has.
#[test]
fn a_row_off_a_dropped_column_is_not_identified() {
    let mut c = cfg(None);
    c.standardize = true;
    let mut m = EwRidge::new(c).unwrap();
    m.set_identify_limit(Some(2.0));
    for (i, (x, w)) in rows().iter().enumerate() {
        m.step(&[x[0], 3.0], &[Some(x[0] + (i % 3) as f64)], 1.0, *w);
    }
    let on = read(&m, &[0.5, 3.0], f64::NEG_INFINITY);
    assert!(on.is_finite(), "{on}");
    assert_eq!(
        read(&m, &[0.5, 3.0 + 1e-12], f64::NEG_INFINITY),
        f64::INFINITY
    );
    let sys = m.kept_system(0).expect("kept").0;
    assert!(!m.off_flat(sys, &[0.5, 3.0]));
    assert!(m.off_flat(sys, &[0.5, 2.5]));
}

/// One ratio per target and ridge, infinite where there is no fit to read,
/// whatever systems are kept.
#[test]
fn there_is_a_ratio_per_slot_and_none_without_a_fit() {
    let x = [0.0, 1.0];
    let mut c = cfg(None);
    c.ridge = vec![RHO, 1.0];
    c.n_targets = 3;
    let fresh = EwRidge::new(c).unwrap();
    let mut out = Vec::new();
    assert!(fresh.row_identification_into(&x, &mut out, 2.0));
    assert_eq!(out, vec![f64::INFINITY; 6]);

    let mut c = cfg(None);
    c.ridge = vec![RHO, 1.0];
    let mut m = model(c, Some(std::f64::consts::SQRT_2));
    assert!(m.row_identification_into(&x, &mut out, f64::NEG_INFINITY));
    assert_eq!(out.len(), 2);
    close(out[0], ratios(&x).0, "the first ridge");
    assert!(out[1].is_finite() && out[1] < out[0], "{out:?}");
    m.beta = None;
    assert!(m.row_identification_into(&x, &mut out, f64::NEG_INFINITY));
    assert_eq!(out, vec![f64::INFINITY; 2]);
}

/// The raw system's form at a finite limit, in the Gram's units: the screen's
/// `W |z|² tr(A⁻¹)` where it clears the limit, the exact `W z' A⁻¹ z` where
/// it does not; under a linear equality `c'β = r`, the form less its part
/// along `c`, whatever the limit.
#[test]
fn under_ridge_scale_a_finite_limit_reads_the_form_in_the_gram_s_units() {
    let data = rows();
    let total: f64 = data.iter().map(|r| r.1).sum();
    let n = total * total / data.iter().map(|r| r.1 * r.1).sum::<f64>();
    let unit = total / data.len() as f64;
    let a: Vec<f64> = (0..9)
        .map(|ij| {
            let (i, j) = (ij / 3, ij % 3);
            let z = |r: &([f64; 2], f64)| [1.0, r.0[0], r.0[1]];
            data.iter().map(|r| r.1 * z(r)[i] * z(r)[j]).sum::<f64>()
                + if i == j { RHO * unit } else { 0.0 }
        })
        .collect();
    let inv = oracle::inverse(&a);
    let trace = inv[0] + inv[4] + inv[8];
    let ratio = |q: f64| (1.0 + total * q / n).sqrt();
    let mut c = cfg(None);
    c.ridge_scale = true;
    let m = model(c.clone(), Some(std::f64::consts::SQRT_2));
    // c'β = r on the slopes: (0, 1, 1).
    let row = [0.0, 1.0, 1.0];
    c.constraints = Some(crate::LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    });
    let held = model(c, Some(std::f64::consts::SQRT_2));
    let solve = |v: &[f64]| -> Vec<f64> {
        (0..3)
            .map(|i| (0..3).map(|j| inv[i * 3 + j] * v[j]).sum())
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for x in [[0.0, 1.0], [-3.0, 4.0]] {
        let z = [1.0, x[0], x[1]];
        let exact = ratio(oracle::quad_form(&a, &z));
        let screened = ratio(dot(&z, &z) * trace * (1.0 + 1e-9));
        assert!(screened > exact, "{x:?}");
        close(read(&m, &x, screened * 1.001), screened, "screened");
        close(read(&m, &x, exact * 0.999), exact, "exact");
        let along = dot(&row, &solve(&z));
        let projected = ratio(oracle::quad_form(&a, &z) - along * along / dot(&row, &solve(&row)));
        close(read(&held, &x, screened * 1.001), projected, "held, finite");
        close(read(&held, &x, f64::NEG_INFINITY), projected, "held");
    }
}
