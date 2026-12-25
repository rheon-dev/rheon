//! What `resize_ridge` reads: the rows count it is judged on, the factor's
//! diagonal, and the prior `ridge × sized` it is held against.

use super::tests::lcg;
use super::*;
use crate::OnlineModel;
use crate::own_size::Resized;

fn cfg() -> KrlsCfg {
    KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: false,
        kernel: KernelKind::Rbf,
        gamma: Some(1.0),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 1.0,
        max_atoms: Some(8),
        ald_threshold: Some(1e-2),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    }
}

/// A row far lighter than the 40 before it, whose weight moves the mean by
/// `1/41` of itself: the ridge is re-sized to the new mean from the 41 rows
/// the fit holds, and they stay. Counting them by the light row instead
/// would hide them all, and start the fit again.
#[test]
fn a_light_row_after_many_re_sizes_the_ridge_and_keeps_the_fit() {
    let w = 1e-3;
    let mut s = 3;
    let mut m = Krls::new(cfg()).unwrap();
    for _ in 0..40 {
        let x = lcg(&mut s);
        m.step(&[x], &[Some((2.0 * x).sin())], 1.0, w);
    }
    let Mode::Ald(a) = &m.mode else {
        unreachable!()
    };
    assert_eq!((a.unit, a.sized), (w, w), "rows of one weight");
    let atoms = a.rhs.len();
    let x = lcg(&mut s);
    let before = m.predict(&[x], 0.0).pred[0];
    m.step(&[x], &[Some(before)], 1.0, 1e-20);
    assert!(!m.take_started_again());
    let Mode::Ald(a) = &m.mode else {
        unreachable!()
    };
    assert_eq!(a.rhs.len(), atoms);
    assert!(
        (a.unit / (w * 40.0 / 41.0) - 1.0).abs() < 1e-14,
        "{}",
        a.unit
    );
    assert_eq!(a.sized, a.unit, "re-sized to the mean");
    let after = m.predict(&[x], 0.0).pred[0];
    assert!((after - before).abs() < 0.01, "{before} {after}");
}

/// Two atoms whose factor is diagonal, its squares `pivots`, sized at 4 under
/// a ridge of 1 (a prior of 4 on each), the mean at `1e-20`: what moving the
/// ridge to the mean comes to, with `held` the weight of 10 rows.
fn resized(pivots: [f64; 2], held: f64) -> (Resized, Vec<f64>) {
    let cfg = cfg();
    let mut a = AldState::new(&cfg);
    a.mat = vec![pivots[0].sqrt(), 0.0, pivots[1].sqrt()];
    a.rhs = vec![0.0; 2];
    (a.unit, a.sized) = (1e-20, 4.0);
    let got = a.resize_ridge(&cfg, 2, held, 10.0, 1e-20, &mut Vec::new(), &mut Vec::new());
    (got, a.mat)
}

/// The rows are hidden, and the fit starts again, where their weight a row is
/// within the folds' rounding of the size the ridge was at and no diagonal
/// pivot's square passes twice the prior `ridge × sized = 4`. Else the prior
/// is taken out: each square less `4 − 1e-20`.
#[test]
fn the_rows_are_hidden_by_the_diagonals_squares_against_twice_the_prior() {
    let light = 1e-19;
    for pivots in [[6.0, 6.0], [8.0 - 1e-9, 5.0]] {
        assert_eq!(resized(pivots, light).0, Resized::StartAgain, "{pivots:?}");
    }
    for pivots in [[9.0, 9.0], [6.0, 16.0], [16.0, 6.0]] {
        let (got, mat) = resized(pivots, light);
        assert_eq!(got, Resized::Moved, "{pivots:?}");
        for (i, p) in [(0, pivots[0]), (2, pivots[1])] {
            assert!((mat[i] * mat[i] - (p - 4.0)).abs() < 1e-12, "{pivots:?}");
        }
    }
    // Rows that weigh enough are not hidden, however small the pivots.
    assert_eq!(resized([6.0, 6.0], 1e-10).0, Resized::Moved);
}
