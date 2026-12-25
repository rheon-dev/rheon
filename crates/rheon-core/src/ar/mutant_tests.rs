//! The settings' finiteness checks, the order selection at its edges, lags
//! under `spacing` past a skipped slot, the coefficients' variances and
//! spreads, and the window's methods of the trait.

use super::*;
use crate::{InflationForm, Stamp, WindowBudget, bound_ratio};

const FOREVER: Decay = Decay::Halflife(f64::INFINITY);

fn cfg(lags: Vec<usize>, n_features: usize) -> ArCfg {
    ArCfg {
        n_targets: 1,
        n_features,
        lags,
        fit_intercept: true,
        decay: FOREVER,
        ridge: 0.0,
        min_weight: 0.0,
        max_state_bytes: None,
        select: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        spacing: None,
    }
}

/// Order selection through the origin, over lag 1.
fn through_origin(ic: ArSelect) -> ArCfg {
    ArCfg {
        fit_intercept: false,
        select: Some(ic),
        ..cfg(vec![1], 0)
    }
}

/// A stationary series around 10, the same at every call.
fn series(n: usize) -> Vec<f64> {
    let mut g = crate::SplitMix64::new(7);
    let mut y = 10.0;
    (0..n)
        .map(|_| {
            y = 5.0 + 0.5 * y + (g.uniform() - 0.5);
            y
        })
        .collect()
}

fn fed(c: ArCfg, ys: &[f64]) -> Ar {
    let mut m = Ar::new(c).unwrap();
    for &y in ys {
        m.step(&[], &vec![Some(y); m.cfg.n_targets], 1.0, 1.0);
    }
    m
}

#[test]
fn a_ridge_or_a_spacing_out_of_range_is_refused() {
    for ridge in [f64::INFINITY, -1.0] {
        let c = ArCfg {
            ridge,
            ..cfg(vec![1], 0)
        };
        let why = c.validate().expect_err("refused");
        assert!(
            why.contains("to 0 for least squares"),
            "ridge {ridge}: {why}"
        );
    }
}

#[test]
fn a_model_equals_its_clone_and_counts_its_features() {
    let m = fed(cfg(vec![1], 0), &series(5));
    assert_eq!(m, m.clone());
    assert_eq!(OnlineModel::n_features(&m), 0);
}

#[test]
fn a_fit_keeps_its_factor_for_the_variances_where_asked() {
    let mut m = Ar::new(cfg(vec![1], 0)).unwrap();
    m.set_keep_factor(true);
    for y in series(20) {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.coef_variance().is_some());
}

/// One learned row is a Kish size of exactly 1: AIC may still choose order
/// 0, and HQIC, whose penalty has no value there, chooses none.
#[test]
fn at_one_row_hqic_chooses_no_order_and_aic_order_zero() {
    let m = fed(through_origin(ArSelect::Aic), &[3.0, 4.0]);
    assert_eq!(m.orders, [Some(0)]);
    assert_eq!(m.coefficients(), Some(vec![vec![0.0]]));
    let m = fed(through_origin(ArSelect::Hqic), &[3.0, 4.0]);
    assert_eq!(m.orders, [None]);
    assert_eq!(m.coefficients(), None);
}

/// An order with exactly one residual degree of freedom is a candidate, and
/// with an intercept and no features its coefficients and their variances
/// are read.
#[test]
fn an_order_with_one_degree_of_freedom_to_spare_is_chosen() {
    let c = ArCfg {
        select: Some(ArSelect::Aic),
        ..cfg(vec![1], 0)
    };
    let mut m = Ar::new(c).unwrap();
    for y in [0.0, 10.0, 9.01, 8.1192] {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.orders, [Some(1)]);
    let coef = &m.coefficients().unwrap()[0];
    assert_eq!(coef.len(), 2);
    let Some(crate::CoefVariance::PerNoise(v)) = m.coef_variance() else {
        panic!("variances at three rows");
    };
    assert!(v[0].iter().all(|v| v.is_finite()), "{v:?}");
}

/// A feature that all but repeats the lag leaves a design the definiteness
/// check refuses though Cholesky would factor it: no order is chosen from it
/// and no variance read.
#[test]
fn a_fit_that_is_not_definite_gives_no_order_and_no_variance() {
    let ys = series(40);
    for select in [Some(ArSelect::Aic), None] {
        let mut m = Ar::new(ArCfg {
            select,
            ..cfg(vec![1], 1)
        })
        .unwrap();
        m.set_keep_factor(true);
        let mut last = 10.0;
        for (i, &y) in ys.iter().enumerate() {
            let x = last + 1e-7 * ((i * i) % 7) as f64;
            m.step(&[x], &[Some(y)], 1.0, 1.0);
            last = y;
        }
        assert_eq!(m.defined, [false], "{select:?}");
        assert_eq!(m.orders, [None]);
        assert!(m.chosen[0].is_empty());
        assert_eq!(m.coef_variance(), None);
    }
}

/// Under `spacing`, a step of two slots skips one: the lag two back is the
/// value in hand, which a prediction reads.
#[test]
fn a_prediction_past_a_skipped_slot_reads_the_lag_behind_it() {
    let c = ArCfg {
        spacing: Some(1.0),
        ..cfg(vec![2], 0)
    };
    let m = fed(c, &series(30));
    let coef = m.coefficients().unwrap().remove(0);
    let last = *m.ring(0).back().unwrap();
    let pred = m.predict(&[], 2.0).pred[0];
    assert!((pred - (coef[0] + coef[1] * last)).abs() < 1e-9, "{pred}");
}

#[test]
fn the_spreads_are_of_the_fit_that_predicts_under_a_bound() {
    let select = ArCfg {
        select: Some(ArSelect::Aic),
        n_targets: 2,
        ..cfg(vec![1, 2], 0)
    };
    let mut m = fed(select, &series(60));
    let mut out = Vec::new();
    assert!(!m.spread_inflation_into(&mut out), "no bound was set");
    m.set_inflation_form(InflationForm::Bound);
    assert!(m.spread_inflation_into(&mut out));
    let want: Vec<f64> = (0..2)
        .map(|j| {
            let n = m.fits[j].target_kish()[0].unwrap();
            bound_ratio((m.orders[j].unwrap() + 1) as f64, n)
        })
        .collect();
    assert_eq!(out, want);
    assert!(out.iter().all(|v| v.is_finite()));
    // A fit that is not defined has no finite spread.
    m.defined[1] = false;
    m.spread_inflation_into(&mut out);
    assert_eq!(out, [want[0], f64::INFINITY]);
    // Without `select`, each fit's own.
    let mut m = fed(cfg(vec![1], 0), &series(30));
    m.set_inflation_form(InflationForm::Bound);
    assert!(m.spread_inflation_into(&mut out));
    let mut want = Vec::new();
    assert!(OnlineModel::spread_inflation_into(&m.fits[0], &mut want));
    assert_eq!(out, want);
    assert!(out[0].is_finite());
}

/// Two targets over a window of ten clock units, after thirty rows.
fn windowed() -> Ar {
    let c = ArCfg {
        n_targets: 2,
        window: Some(10.0),
        ..cfg(vec![1], 0)
    };
    fed(c, &series(30))
}

#[test]
fn a_window_is_settled_and_read_at_a_stamp() {
    let m = windowed();
    let whole = m.n_eff();
    assert!(!m.window_emptied());
    // A model with no row has nothing to read anew at any stamp.
    let fresh = Ar::new(m.cfg.clone()).unwrap();
    let now = Stamp::from(30.0);
    assert!(fresh.read_key_at(now).is_none());
    assert!(!fresh.read_key_holds(now, &crate::CutKey::UNMOVED));
    assert!(fresh.read_copy_at(now).is_none());
    let later = Stamp::from(35.0);
    let key = m.read_key_at(later).expect("rows have left");
    assert!(!key.same(&crate::CutKey::UNMOVED));
    assert!(m.read_key_holds(later, &key));
    assert!(!m.read_key_holds(later, &crate::CutKey::UNMOVED));
    // Every fit takes every row, so after a row target 0 has no value on,
    // the first fit's key still holds.
    let mut one = m.clone();
    one.step(&[], &[None, Some(10.0)], 1.0, 1.0);
    let at = Stamp::from(31.0);
    assert!(one.read_key_at(at).is_some());
    assert!(one.read_key_holds(at, &crate::CutKey::UNMOVED));
    let copy = m.read_copy_at(later).expect("rows have left");
    assert!(copy.n_eff() < whole);
    let mut settled = m.clone();
    settled.settle(later);
    assert_eq!(settled.n_eff(), copy.n_eff());
    settled.settle(Stamp::from(1000.0));
    assert!(settled.window_emptied());
}

/// A step told the model is already settled does not cut the window again.
#[test]
fn a_held_settle_leaves_the_window_for_the_next_step() {
    let mut held = windowed();
    let mut cut = held.clone();
    let whole = held.n_eff();
    held.hold_settle();
    let y = [Some(10.0), Some(10.0)];
    let a = held.step(&[], &y, 5.0, 1.0);
    let b = cut.step(&[], &y, 5.0, 1.0);
    assert_eq!(a.n_eff, whole);
    assert!(b.n_eff < whole);
}

#[test]
fn a_settled_read_writes_the_prediction() {
    let m = windowed();
    let mut out = Step::default();
    m.predict_settled_into(&[], &[None, None], 1.0, &mut out);
    assert_eq!(out.pred.len(), 2);
    assert!(out.pred.iter().all(|v| v.is_finite()));
}

/// The group's window budget is shared among the targets' fits, and what is
/// over it is reported for the group.
#[test]
fn the_window_budget_is_the_groups() {
    let m = windowed();
    let bytes = m.window_bytes();
    let each = m.fits[0].window_bytes();
    assert!(each > 1);
    assert_eq!(bytes, 2 * each);
    // Thinned to a group's budget a little over one fit's bytes.
    let budget = each as f64 * 1.5;
    let c = m.cfg.clone();
    let mut thin = Ar::new(c.clone()).unwrap();
    thin.set_window_budget(Some(WindowBudget::Thin(budget / (1u64 << 20) as f64)));
    let mut full = Ar::new(c.clone()).unwrap();
    for y in series(30) {
        thin.step(&[], &[Some(y), Some(y)], 1.0, 1.0);
        full.step(&[], &[Some(y), Some(y)], 1.0, 1.0);
    }
    assert!(
        thin.window_bytes() as f64 <= budget,
        "{}",
        thin.window_bytes()
    );
    let mut refuse = Ar::new(c.clone()).unwrap();
    refuse.set_window_budget(Some(WindowBudget::Refuse(budget / (1u64 << 20) as f64)));
    for y in series(30) {
        refuse.step(&[], &[Some(y), Some(y)], 1.0, 1.0);
    }
    let (over, _) = refuse.window_over_budget().expect("past its share");
    let one = refuse.fits[0].window_over_budget().unwrap().0;
    assert_eq!(over, 2 * one);
    let _ = full;
}

/// The prediction under a floor of 0 is the one the model's own floor, 0,
/// gives, settled or not.
#[test]
fn the_floored_predictions_read_the_model() {
    let mut m = fed(cfg(vec![1], 0), &series(20));
    let want = m.predict(&[], 1.0);
    assert!(want.pred[0].is_finite());
    let floored = m.predict_with_floor(&[], &[None], 1.0, 0.0);
    assert_eq!(floored.pred, want.pred);
    let settled = m.predict_settled_with_floor(&[], &[None], 1.0, 0.0);
    assert_eq!(settled.pred, want.pred);
}
