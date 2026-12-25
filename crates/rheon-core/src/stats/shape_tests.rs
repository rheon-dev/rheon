//! Which restored quantile sketches can be read and added to.

use super::*;

/// Both the first bucket's index and the last's must be indices a value can
/// have: two buckets may sit at either end of them, not one past it.
#[test]
fn buckets_past_either_end_of_the_indices_are_refused() {
    let (low, high) = (
        EwQuantile::index(f64::MIN_POSITIVE),
        EwQuantile::index(f64::MAX),
    );
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    q.add(1.0, 1.0);
    for (lo, fits) in [
        (low - 1, false),
        (low, true),
        (high - 1, true),
        (high, false),
    ] {
        let mut restored = q.clone();
        restored.lo = lo;
        restored.buckets = vec![1.0, 1.0];
        restored.at = vec![None];
        assert_eq!(restored.has_shape(), fits, "{lo}");
    }
}

/// A state saved before the pairs' own means were kept goes on with one mean
/// for both legs: the cross moment is the weighted mean of
/// `(x_t − m_t)(x_{t−lag} − m_{t−1})`, `m_t` the running mean after row `t`,
/// at the rows' decayed weights.
#[test]
fn a_tracker_without_pair_means_keeps_one_mean_for_both_legs() {
    let (lag, lam) = (2, 0.95_f64);
    let mut tracker = EwAutoCorr::new(lag).unwrap();
    tracker.pair_means = None;
    let xs: Vec<f64> = (0..60)
        .map(|i| (i as f64 * 0.7).sin() + 0.02 * i as f64)
        .collect();
    let ws: Vec<f64> = (0..60).map(|i| 0.5 + (i % 4) as f64).collect();
    let mean = |t: usize| {
        let v = |s: usize| ws[s] * lam.powi((t - s) as i32);
        (0..=t).map(|s| v(s) * xs[s]).sum::<f64>() / (0..=t).map(v).sum::<f64>()
    };
    for t in 0..xs.len() {
        tracker.update_weighted(xs[t], ws[t], lam);
        if t < lag {
            continue;
        }
        let v = |s: usize| ws[s] * lam.powi((t - s) as i32);
        let cross = (lag..=t)
            .map(|s| v(s) * (xs[s] - mean(s)) * (xs[s - lag] - mean(s - 1)))
            .sum::<f64>()
            / (lag..=t).map(v).sum::<f64>();
        assert!(
            (tracker.cross - cross).abs() < 1e-12,
            "row {t}: {} {cross}",
            tracker.cross
        );
    }
}

/// A row is scored while its weight times the square of twice each value is a
/// finite number, and aged without a score past that, on both sides of the
/// line in the value and in the weight.
#[test]
fn a_row_is_scored_while_its_weighted_square_is_finite() {
    let scored = |pred: f64, y: f64, w: f64| {
        let mut slot = SlotMetrics::new();
        slot.update(pred, y, 1.0, w, false);
        slot.n_eff() > 0.0
    };
    // (2 · 6e153)² = 1.44e308; (2 · 1e154)² is past the doubles.
    for (v, fits) in [(6e153, true), (1e154, false)] {
        assert_eq!(scored(v, 1.0, 1.0), fits, "pred {v}");
        assert_eq!(scored(1.0, v, 1.0), fits, "y {v}");
    }
    // At a weight of 1e10, (2 · 1e150)² · w is past them too.
    assert!(scored(1e140, 1.0, 1e10));
    assert!(!scored(1e150, 1.0, 1e10));
}
