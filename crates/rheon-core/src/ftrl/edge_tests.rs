//! What a row too large to learn leaves behind, when the target's spread
//! forgets its history, what a state may hold of it, and the floor's two
//! counts.

use super::*;

fn cfg(loss: FtrlLoss, standardize: bool, n_features: usize) -> FtrlCfg {
    FtrlCfg {
        n_features,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(1.0),
        alpha: 0.5,
        beta: 1.0,
        l1: 0.0,
        l2: 0.0,
        min_weight: 0.0,
        strict_binary: false,
        loss,
        standardize,
        max_step: None,
    }
}

/// A row whose squared gradient is past the doubles teaches nothing: every
/// sum and every coefficient stays, at widths with and without lanes.
#[test]
fn a_gradient_whose_square_overflows_is_not_learned() {
    for k in [3, 11] {
        let mut m = Ftrl::new(cfg(FtrlLoss::Squared, false, k)).unwrap();
        let x: Vec<f64> = (0..k).map(|i| 0.1 * (i + 1) as f64).collect();
        m.step(&x, &[Some(1.0)], 1.0, 1.0);
        let before = (m.coefficients(), m.n.clone(), m.zz.clone());
        let mut huge = x.clone();
        huge[k - 2] = 1e100;
        m.step(&huge, &[Some(1e100)], 1.0, 1.0);
        assert_eq!((m.coefficients(), m.n.clone(), m.zz.clone()), before, "{k}");
        assert_eq!(m.target_weights(), [0.5], "{k}");
    }
}

/// A history whose share of the target's spread is below the normal doubles
/// is forgotten: the spread starts again from the row. The share can be
/// that small with the history's own weight a normal double.
#[test]
fn a_spread_forgets_a_history_with_no_share_of_it() {
    for (gap, weight) in [(1050.0, 1.0), (997.0, 1e10)] {
        let mut m = Ftrl::new(cfg(FtrlLoss::Squared, true, 1)).unwrap();
        for (x, y) in [(1.0, 1.0), (-1.0, 4.0), (2.0, 2.0)] {
            m.step(&[x], &[Some(y)], 1.0, 1.0);
        }
        assert!(m.y_spread[0][1] > 0.0);
        m.step(&[0.5], &[Some(9.0)], gap, weight);
        assert_eq!(m.y_spread[0], [9.0, 0.0], "gap {gap}, weight {weight}");
    }
}

/// A saved target spread is one mean and one non-negative variance a target,
/// and only the squared loss under `standardize` keeps one.
#[test]
fn a_saved_spread_no_model_writes_is_refused() {
    let restored = |loss, standardize, spread: Vec<[f64; 2]>| {
        let mut m = Ftrl::new(cfg(loss, standardize, 1)).unwrap();
        m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
        m.y_spread = spread;
        Ftrl::restore(&m.state()).is_ok()
    };
    use FtrlLoss::{Logistic, Squared};
    assert!(restored(Squared, true, vec![[1.0, 2.0]]));
    for standardize in [false, true] {
        assert!(restored(Logistic, standardize, Vec::new()));
    }
    assert!(!restored(Squared, false, vec![[1.0, 2.0]]));
    assert!(!restored(Logistic, true, vec![[1.0, 2.0]]));
    assert!(!restored(Squared, true, vec![[1.0, 2.0]; 2]));
    assert!(!restored(Squared, true, vec![[1.0, -2.0]]));
    assert!(!restored(Squared, true, vec![[f64::NAN, 2.0]]));
}

/// Under the default floor the model keeps Kish's size of each target's
/// rows, `(Σλ^a w)² / Σ(λ^a w)²`.
#[test]
fn the_kish_count_is_of_the_rows_that_taught() {
    let mut m = Ftrl::new(cfg(FtrlLoss::Squared, false, 1)).unwrap();
    let mut counts = Vec::new();
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut counts));
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    m.step(&[1.0], &[Some(1.0)], 1.0, 3.0);
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert!(m.target_kish_into(&mut counts));
    // The first row has aged by half: (3/2 + 1)² / (9/4 + 1).
    assert_eq!(counts, [6.25 / 3.25]);
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
}

/// Whether the row taught: it applies the decay owed since the last that
/// did, which a row with no target leaves owed.
fn taught_after_a_wait(c: FtrlCfg, first: (f64, f64), row: (f64, f64, f64, f64)) -> bool {
    let k = c.n_features;
    let mut m = Ftrl::new(c).unwrap();
    m.step(&vec![first.0; k], &[Some(first.1)], 1.0, 1.0);
    m.step(&vec![first.0; k], &[None], 1.0, 1.0);
    assert!(m.pending[0] < 1.0);
    let (x, y, d_clock, weight) = row;
    m.step(&vec![x; k], &[Some(y)], d_clock, weight);
    m.pending[0] == 1.0
}

/// A row teaches wherever the square of its gradient, added to the sums it
/// will find, is a double: not by the size of a feature, an error or a sum
/// taken alone.
#[test]
fn a_row_is_skipped_only_where_its_sums_would_overflow() {
    let squared = cfg(FtrlLoss::Squared, false, 1);
    let logistic = cfg(FtrlLoss::Logistic, false, 1);
    let bare = FtrlCfg {
        fit_intercept: false,
        ..logistic.clone()
    };
    // A row of zero features has a gradient of zero.
    assert!(taught_after_a_wait(bare, (1.0, 1.0), (0.0, 1.0, 1.0, 1.0)));
    // A light row's large feature is a small gradient.
    let light = (1e100, 1.0, 1.0, 1e-100);
    assert!(taught_after_a_wait(logistic, (1.0, 1.0), light));
    let light = (1e90, 1e90, 1.0, 1e-100);
    assert!(taught_after_a_wait(squared.clone(), (1.0, 1.0), light));
    // Sums near the largest double, forgotten over a gap.
    let gap = (1e77, -1e76, 2000.0, 1.0);
    assert!(taught_after_a_wait(squared.clone(), (1e77, 1.26e77), gap));
    // Sums whose product with the row's square is past it, not their sum.
    let next = (1e50, -1e50, 1.0, 1.0);
    assert!(taught_after_a_wait(squared.clone(), (1e50, 1e50), next));
    // The rate is the root of the sums over `alpha`.
    let at = |alpha| {
        let c = FtrlCfg {
            alpha,
            ..squared.clone()
        };
        let mut m = Ftrl::new(c).unwrap();
        m.step(&[1e75], &[Some(1e75)], 1.0, 1.0);
        m.target_weights()[0]
    };
    assert_eq!(at(1e-200), 0.0);
    assert_eq!(at(1e200), 1.0);
}

/// The raw row the scaler learns leads with a 1, the intercept's column, on
/// the rows of the warm-up as on those after it.
#[test]
fn the_scalers_intercept_column_reads_one() {
    let mut m = Ftrl::new(cfg(FtrlLoss::Logistic, true, 2)).unwrap();
    for i in 0..20 {
        m.step(&[f64::from(i), 2.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(m.scaler.as_ref().unwrap().mean(0), 1.0, "row {i}");
    }
}

/// A gradient whose square underflows moves `zz` and leaves no rate: with no
/// prior that is no fit, a coefficient of 0, at every width and penalty.
#[test]
fn a_gradient_with_no_rate_is_no_fit() {
    for decay in [Decay::Halflife(1.0), Decay::Halflife(f64::INFINITY)] {
        for k in [3, 11] {
            for l1 in [0.0, 1e-200] {
                let c = FtrlCfg {
                    fit_intercept: false,
                    beta: 0.0,
                    decay,
                    l1,
                    ..cfg(FtrlLoss::Squared, false, k)
                };
                let mut m = Ftrl::new(c).unwrap();
                let x = vec![1e-170; k];
                m.step(&x, &[Some(1.0)], 1.0, 1.0);
                assert!(m.zz[0].iter().all(|&z| z != 0.0));
                let pred = m.step(&x, &[Some(1.0)], 1.0, 1.0).pred[0];
                assert_eq!(pred, 0.0, "{decay:?} {k} {l1}");
            }
        }
    }
}

/// Each step's kernels run across vector lanes, where the CPU has them, from
/// eight slopes and not below: the Fisher teach under the logistic loss with
/// a half-life, the capped one under a finite `max_step`, the plain one
/// otherwise, the maximum each teach reads (x86-64 alone has a kernel for
/// it), and the weights under a half-life.
#[test]
fn the_lane_kernels_run_for_wide_rows_alone() {
    #[cfg(target_arch = "x86_64")]
    let lanes = usize::from(crate::sgd::x86_v3().is_some());
    #[cfg(target_arch = "aarch64")]
    let lanes = usize::from(crate::shrink::aarch64_neon().is_some());
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let lanes = 0;
    let max = if cfg!(target_arch = "x86_64") {
        lanes
    } else {
        0
    };
    let fisher = cfg(FtrlLoss::Logistic, false, 1);
    let mut capped = cfg(FtrlLoss::Squared, false, 1);
    capped.decay = Decay::Lam(1.0);
    capped.max_step = Some(1.0);
    let mut plain = capped.clone();
    plain.max_step = None;
    // The calls of each kernel over one row, in `count_lanes`' order.
    for (c, want) in [
        (fisher, [lanes, 0, 0, max, lanes]),
        (capped, [0, lanes, 0, max, 0]),
        (plain, [0, 0, lanes, max, 0]),
    ] {
        for (slopes, want) in [(16, want), (3, [0; LANE_KERNELS])] {
            let mut c = c.clone();
            c.n_features = slopes;
            let mut m = Ftrl::new(c).unwrap();
            let x: Vec<f64> = (0..slopes).map(|i| 0.1 * (i + 1) as f64).collect();
            let before = LANE_CALLS.with(std::cell::Cell::get);
            m.step(&x, &[Some(1.0)], 1.0, 1.0);
            let after = LANE_CALLS.with(std::cell::Cell::get);
            let ran: [usize; LANE_KERNELS] = std::array::from_fn(|i| after[i] - before[i]);
            assert_eq!(ran, want, "{slopes} slopes");
        }
    }
}

/// An `alpha` near the smallest doubles is accepted, and there whether the
/// root of a row's squared gradient over it is a double decides whether the
/// row is learned: the Fisher information of the decayed logistic loss at a
/// prediction of 0.5 is `(z w)² / 4`, its root `z w / 2`.
#[test]
fn a_tiny_alpha_learns_a_row_whose_rate_is_a_double() {
    let mut c = cfg(FtrlLoss::Logistic, false, 1);
    // `0.5 / 4.5e-309` is `1.1e308`, a double; `1 / 4.5e-309` is not.
    c.alpha = 4.5e-309;
    let mut m = Ftrl::new(c.clone()).unwrap();
    m.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.n[0], [0.25, 0.0625]);
    assert_eq!(m.target_weights(), [1.0]);

    // `0.5e100 / 1e-210` is past the doubles, so the row is not learned.
    c.alpha = 1e-210;
    let mut m = Ftrl::new(c).unwrap();
    m.step(&[1e100], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.n[0], [0.0, 0.0]);
    assert_eq!(m.target_weights(), [0.0]);
}
