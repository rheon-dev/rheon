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
    for (gap, weight) in [(1050.0, 1.0), (997.0, 1e50)] {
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
