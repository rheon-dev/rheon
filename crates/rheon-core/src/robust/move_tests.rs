//! A band row moves the kept band system's factor in place of building it
//! again: the factor it leaves solves the system the Gram gives. A row's
//! weight unit and its solve cadence besides.

use super::*;
use crate::OnlineModel;

fn quantile(standardize: bool, intercept: bool) -> Robust {
    let mut cfg = super::refit_tests::adaptive(RobustLoss::Quantile { tau: 0.5 })
        .cfg()
        .clone();
    cfg.n_features = 3;
    cfg.standardize = standardize;
    cfg.fit_intercept = intercept;
    cfg.decay = Decay::Lam(0.99);
    cfg.ridge = 0.0;
    cfg.refit_rows = 0;
    cfg.min_weight = 0.0;
    // Solves apart, so that the rows between them move the system.
    cfg.solve_every = 1000.0;
    cfg.quantile_eps = 2.0;
    Robust::new(cfg).unwrap()
}

#[test]
fn a_moved_factor_solves_the_system_its_gram_gives() {
    for (standardize, intercept) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut m = quantile(standardize, intercept);
        let mut moved = 0;
        for i in 0..200_u32 {
            let t = f64::from(i);
            let x = [
                1.0 + (t * 0.37).sin(),
                -2.0 + 2.0 * (t * 0.91).cos(),
                (t * 1.7).sin(),
            ];
            let y = x[0] - x[1] + 0.5 * x[2] + (t * 2.3).sin();
            if i % 40 == 20 {
                // A fresh system to move from.
                m.solve();
                let (a, keep, _) = m.band_system(0, 0);
                if let Some(sys) = m.systems.slot(1, 0).as_mut() {
                    sys.factor = SpdFactor::of(&a, keep.len());
                }
            }
            let before = m.wband[0];
            m.step(&x, &[Some(y)], 1.0, 1.0);
            if m.wband[0] <= before * 0.99 {
                continue;
            }
            let Some(sys) = m.systems.0.first().and_then(Option::as_ref) else {
                continue;
            };
            let Some(factor) = sys.factor.as_ref() else {
                continue;
            };
            let (a, keep, s) = m.band_system(0, 0);
            assert_eq!(keep, sys.keep);
            assert_eq!(s.len(), sys.s.len());
            let n = keep.len();
            let fresh = SpdFactor::of(&a, n).expect("a positive system");
            let rhs: Vec<f64> = (0..n).map(|k| 1.0 + k as f64).collect();
            let (got, want) = (factor.solve(&rhs, n, 1), fresh.solve(&rhs, n, 1));
            let size = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1e-7 * size,
                    "{standardize} {intercept} row {i}: {got:?} for {want:?}"
                );
            }
            moved += 1;
        }
        assert!(moved > 20, "{standardize} {intercept}: {moved} moves read");
    }
}

/// The sum-scale ridge's pseudo-row weighs the rows' mean weight, and 1 where
/// that is no positive number: before any row, and where the count or the sum
/// of the weights has underflowed to 0.
#[test]
fn a_rows_mean_weight_is_1_where_it_is_not_a_number() {
    let mut cfg = super::refit_tests::adaptive(RobustLoss::Huber { delta: 1.345 })
        .cfg()
        .clone();
    cfg.decay = Decay::Halflife(1.0);
    cfg.refit_rows = 0;
    let fresh = Robust::new(cfg).unwrap();
    assert_eq!(fresh.sum_unit(0), 1.0);
    for (weight, gaps) in [(1e100, vec![600.0, 600.0]), (1e-100, vec![900.0])] {
        let mut m = fresh.clone();
        m.step(&[1.0], &[Some(2.0)], 1.0, weight);
        assert!((m.sum_unit(0) / weight - 1.0).abs() < 1e-12);
        for d in gaps {
            m.step(&[1.0], &[None], d, 1.0);
        }
        assert_eq!(m.sum_unit(0), 1.0, "{weight}: {:?} {:?}", m.wobs, m.nobs);
    }
}

/// The Kish floor is a setting a caller turns on and reads back.
#[test]
fn the_kish_floor_reads_back_as_set() {
    let mut m = super::refit_tests::adaptive(RobustLoss::Huber { delta: 1.345 });
    assert!(!OnlineModel::min_weight_kish(&m));
    for on in [true, false, true] {
        OnlineModel::set_min_weight_kish(&mut m, on);
        assert_eq!(OnlineModel::min_weight_kish(&m), on);
    }
}

/// An explicit cadence's first period adds solves of its own and leaves the
/// cadence where it was: after it, the solves fall on every seventh row from
/// the model's start.
#[test]
fn a_first_period_leaves_the_cadence_in_place() {
    let mut cfg = super::refit_tests::adaptive(RobustLoss::Huber { delta: 1.345 })
        .cfg()
        .clone();
    cfg.refit_rows = 0;
    cfg.solve_every = 7.0;
    cfg.solve_share = None;
    let mut m = Robust::new(cfg).unwrap();
    m.set_first_period_by_share(true);
    let mut at = Vec::new();
    let mut last = Vec::new();
    for i in 1..=40_u32 {
        let t = f64::from(i);
        let x = (t * 0.37).sin();
        m.step(&[x], &[Some(x + (t * 2.3).sin())], 1.0, 1.0);
        let now: Vec<u64> = m
            .coefficients()
            .map_or_else(Vec::new, |b| b[0].iter().map(|v| v.to_bits()).collect());
        if now != last {
            at.push(i);
            last = now;
        }
    }
    let after: Vec<u32> = at.iter().copied().filter(|&i| i >= 7).collect();
    assert_eq!(after, [7, 14, 21, 28, 35], "{at:?}");
    assert!(
        at.len() > after.len() + 1,
        "the period's own solves: {at:?}"
    );
}

/// A prediction at another floor is the twin's built with that floor, and the
/// model is left as it was.
#[test]
fn a_prediction_at_another_floor_is_the_twins() {
    let cfg = super::refit_tests::adaptive(RobustLoss::Huber { delta: 1.345 })
        .cfg()
        .clone();
    let build = |floor: f64| {
        let mut c = cfg.clone();
        c.refit_rows = 0;
        c.min_weight = floor;
        let mut m = Robust::new(c).unwrap();
        for i in 0..20_u32 {
            let x = (f64::from(i) * 0.37).sin();
            m.step(&[x], &[Some(1.0 + x)], 1.0, 1.0);
        }
        m
    };
    let mut m = build(1000.0);
    let mut twin = build(0.0);
    OnlineModel::set_min_weight_kish(&mut m, true);
    assert!(m.predict_with(&[0.5], &[None], 1.0).pred[0].is_nan());
    let before = m.clone();
    let got = m.predict_with_floor(&[0.5], &[None], 1.0, 0.0);
    assert_eq!(got.pred, twin.predict_with(&[0.5], &[None], 1.0).pred);
    assert!(got.pred[0].is_finite());
    assert!(m == before && OnlineModel::min_weight_kish(&m));
}
