//! The regressor's accessors, settings, floor, explicit-stamp reads and the
//! byte-cap bookkeeping of a clock window.

use super::*;
use crate::Stamp;
use crate::knn::{RbfCfg, RbfKernel};

fn knn(window_rows: Option<usize>) -> KnnCfg {
    KnnCfg {
        n_features: 1,
        n_neighbors: 1,
        window_rows,
        window_clock: window_rows.is_none().then_some(1000.0),
        ..KnnCfg::default()
    }
}

fn cfg(knn: KnnCfg, n_targets: usize) -> KnnRegressorCfg {
    KnnRegressorCfg {
        knn,
        n_targets,
        aggregation: KnnAggregation::Mean,
    }
}

#[test]
fn a_model_of_no_target_is_refused() {
    assert!(cfg(knn(Some(4)), 1).validate().is_ok());
    assert!(cfg(knn(Some(4)), 0).validate().is_err());
}

/// The interpolant is radial in Euclidean distance and takes no distance
/// weighting.
#[test]
fn rbf_takes_neither_distance_weights_nor_another_metric() {
    let rbf = |knn: KnnCfg| KnnRegressorCfg {
        knn,
        n_targets: 1,
        aggregation: KnnAggregation::Rbf(RbfCfg {
            kernel: RbfKernel::Cubic,
            ..RbfCfg::default()
        }),
    };
    let base = KnnCfg {
        n_neighbors: 3,
        ..knn(Some(8))
    };
    assert!(rbf(base.clone()).validate().is_ok());
    let weighted = KnnCfg {
        weights: KnnWeights::Distance,
        ..base.clone()
    };
    assert!(rbf(weighted).validate().is_err());
    let taxi = KnnCfg {
        metric: KnnMetric::Manhattan,
        ..base
    };
    assert!(rbf(taxi).validate().is_err());
}

#[test]
fn the_accessors_report_the_settings_rows_weights_and_bytes() {
    let c = cfg(knn(Some(8)), 2);
    let mut m = KnnRegressor::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert_eq!(m.window_len(), 0);
    m.step(&[0.0], &[Some(1.0), None], 1.0, 1.0);
    m.step(&[1.0], &[Some(2.0), Some(3.0)], 1.0, 1.0);
    assert_eq!(m.window_len(), 2);
    assert_eq!(m.n_eff(), 2.0);
    assert_eq!((m.target_weight(0), m.target_weight(1)), (2.0, 1.0));
    assert_eq!(m.bytes(), c.knn.fixed_bytes(2));
    let t = cfg(knn(None), 1);
    let mut m = KnnRegressor::new(t.clone()).unwrap();
    assert_eq!(m.last_stamp(), None);
    for i in 0..2 {
        m.stamp_next(Stamp::from(5.0 + f64::from(i)));
        m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.last_stamp(), Some(Stamp::from(6.0)));
    assert_eq!(m.bytes(), t.knn.fixed_bytes(1) + 2 * t.knn.row_bytes(1));
}

/// Every target gets its own slot, past the eight kept on the stack as
/// within them.
#[test]
fn every_target_is_learned_on_its_own_however_many() {
    for n in [1usize, 8, 9, 12] {
        let mut m = KnnRegressor::new(cfg(knn(Some(4)), n)).unwrap();
        let y: Vec<Option<f64>> = (0..n).map(|j| Some(10.0 * j as f64 + 1.0)).collect();
        m.step(&[0.0], &y, 1.0, 1.0);
        let p = m.predict(&[0.0], 1.0);
        let want: Vec<f64> = (0..n).map(|j| 10.0 * j as f64 + 1.0).collect();
        assert_eq!(p.pred, want, "{n}");
    }
}

/// A floor is reached at equality and each target is held to its own weight.
#[test]
fn each_target_is_held_to_its_own_floor() {
    let mut c = cfg(knn(Some(8)), 2);
    c.knn.min_weight = 2.0;
    let mut m = KnnRegressor::new(c).unwrap();
    m.step(&[0.0], &[Some(1.0), Some(5.0)], 1.0, 1.0);
    m.step(&[1.0], &[Some(2.0), None], 1.0, 1.0);
    let p = m.predict(&[0.0], 1.0);
    assert_eq!(p.pred[0], 1.0, "floor met exactly");
    assert!(p.pred[1].is_nan(), "one row only");
    let free = m.predict_with_floor(&[0.0], &[None, None], 1.0, 0.0);
    assert_eq!(free.pred, vec![1.0, 5.0]);
    assert_eq!(m.cfg().knn.min_weight, 2.0);
}

/// A read at a stamp sees the window as it stands there.
#[test]
fn a_read_at_a_stamp_drops_what_has_left_by_then() {
    let mut c = cfg(knn(None), 1);
    c.knn.window_clock = Some(10.0);
    let mut m = KnnRegressor::new(c).unwrap();
    for (t, y) in [(1.0, 1.0), (2.0, 2.0)] {
        m.stamp_next(Stamp::from(t));
        m.step(&[t], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.predict_at(&[2.0], 1.0, Stamp::from(3.0)).pred, vec![2.0]);
    let later = m.predict_at(&[2.0], 1.0, Stamp::from(500.0));
    assert!(later.pred[0].is_nan() && later.pred.len() == 1);
    assert_eq!(later.n_eff, 0.0);
    let floored = m.predict_with_floor_at(&[2.0], 1.0, Stamp::from(3.0), 5.0);
    assert!(floored.pred[0].is_nan() && floored.pred.len() == 1);
    assert_eq!(floored.n_eff, 2.0);
    m.stamp_next(Stamp::from(500.0));
    assert_eq!(m.n_eff(), 0.0);
}

/// Half the cap warns once, naming the bytes held; a row that would pass the
/// cap is not learned and is remembered.
#[test]
fn a_clock_window_warns_at_half_the_cap_and_stops_at_it() {
    let base = cfg(knn(None), 1);
    let (fixed, row) = (base.knn.fixed_bytes(1), base.knn.row_bytes(1));
    let cap = fixed + 4 * row;
    let mut capped = base.clone();
    capped.knn.max_state_bytes = Some(cap);
    let mut m = KnnRegressor::new(capped.clone()).unwrap();
    assert!(!m.state_warned());
    assert_eq!(m.take_state_warning(), None);
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.state_row_bytes(), Some(row));
    assert_eq!(m.held_state(), Some((fixed, cap)));
    let mut warned = None;
    for i in 1..=6u32 {
        m.stamp_next(Stamp::from(f64::from(i)));
        m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
        if warned.is_none() && m.state_warned() {
            warned = Some(u64::from(i));
        }
    }
    let k = (1..).find(|k| 2 * (fixed + k * row) > cap).unwrap();
    assert_eq!(warned, Some(k));
    assert_eq!(m.take_state_warning(), Some((fixed + k * row, cap)));
    assert_eq!(m.take_state_warning(), None, "once");
    assert_eq!(m.window_len(), 4);
    assert_eq!(m.state_over_cap(), Some((fixed + 5 * row, cap)));
    assert_eq!(m.held_state(), Some((fixed + 4 * row, cap)));
    let mut said = KnnRegressor::new(capped).unwrap();
    said.mark_state_warned();
    assert!(said.state_warned());
    for i in 1..=4u32 {
        said.stamp_next(Stamp::from(f64::from(i)));
        said.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(said.take_state_warning(), None);
    m.set_state_cap(Some(cap + row));
    assert_eq!(m.state_over_cap(), Some((fixed + 5 * row, cap + row)));
    let r = KnnRegressor::new(cfg(knn(Some(8)), 1)).unwrap();
    assert_eq!(r.held_state(), None);
    assert_eq!(r.state_row_bytes(), None);
}

#[test]
fn a_model_counts_its_features_targets_and_outputs() {
    let mut c = cfg(knn(Some(8)), 2);
    c.knn.n_features = 3;
    let m = KnnRegressor::new(c).unwrap();
    assert_eq!(OnlineModel::n_targets(&m), 2);
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_outputs(&m), 2);
}

/// A given scale divides each feature's distance: features `s` times larger
/// under a scale of `s` give the same estimates, to the bit at a power of
/// two, down to a scale whose inverse is infinite (where the features are
/// divided by it). Both the mean and the interpolant.
#[test]
fn features_and_their_scale_can_be_stretched_together() {
    let predictions = |s: f64, t: f64, aggregation: KnnAggregation| {
        let c = KnnRegressorCfg {
            knn: KnnCfg {
                n_features: 2,
                n_neighbors: 4,
                scale: Some(vec![s, t]),
                window_rows: Some(12),
                ..KnnCfg::default()
            },
            n_targets: 1,
            aggregation,
        };
        let mut m = KnnRegressor::new(c).unwrap();
        (0..40u32)
            .map(|i| {
                // Whole numbers, so `k * s` is exact at any power of two.
                let x = [f64::from(i * 7 % 23) * s, f64::from(i * 11 % 17) * t];
                let y = f64::from(i * 5 % 13);
                m.step(&x, &[Some(y)], 1.0, 1.0).pred[0].to_bits()
            })
            .collect::<Vec<_>>()
    };
    let rbf = || {
        KnnAggregation::Rbf(RbfCfg {
            kernel: RbfKernel::Linear,
            ..RbfCfg::default()
        })
    };
    // 2^-1060, built from its bits: `powi` rounds it to 0.
    let subnormal = f64::from_bits(1 << 14);
    assert!((1.0 / subnormal).is_infinite());
    for aggregation in [KnnAggregation::Mean, rbf()] {
        let want = predictions(1.0, 1.0, aggregation.clone());
        let read = want.iter().filter(|v| f64::from_bits(**v).is_finite());
        assert!(read.count() > 30);
        // Both features stretched alike, and then each by its own, one with
        // a scale whose inverse is infinite beside one whose inverse is not.
        for (s, t) in [
            (8.0, 8.0),
            (0.25, 0.25),
            (subnormal, subnormal),
            (subnormal, 4.0),
        ] {
            assert_eq!(predictions(s, t, aggregation.clone()), want, "{s:e} {t:e}");
        }
    }
}

/// A clock window bounds the clock it holds, closed only under `both`; a
/// row window bounds none. Every row writes the weights it gated on, which
/// the accessor reads.
#[test]
fn the_window_says_what_clock_it_holds_and_what_weights_a_row_gates_on() {
    for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
        let mut c = cfg(knn(None), 1);
        c.knn.closed = closed;
        let m = KnnRegressor::new(c).unwrap();
        let b = m.state_clock_span().expect("a clock window");
        assert_eq!((b.span, b.span_ns, b.clears_on_gap), (1000.0, None, false));
        assert_eq!(b.inclusive, closed == crate::WindowClosed::Both);
    }
    let mut m = KnnRegressor::new(cfg(knn(Some(8)), 1)).unwrap();
    assert!(m.state_clock_span().is_none());
    assert!(m.row_writes_weights());
    m.step(&[0.0], &[Some(1.0)], 1.0, 2.0);
    let mut w = vec![9.0, 9.0];
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![2.0]);
}
