//! The ridge in the factor of a `krls` without decay, taken down to the
//! rows' own size in a state saved before the size was kept.

use super::tests::lcg;
use super::*;
use crate::OnlineModel;

fn truth(x: f64) -> f64 {
    (2.0 * x).sin()
}

/// `rows` rows of weight `w` under a ridge worth one row of weight 1, with
/// no mean kept: a model whose ridge is worth `1 / w` of its own rows holds
/// the same factor, and is then given the state's own ridge.
fn saved(w: f64, rows: usize, fit_intercept: bool, s: &mut u64) -> Krls {
    let mut m = Krls::new(KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept,
        kernel: KernelKind::Rbf,
        gamma: Some(1.0),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 1.0 / w,
        max_atoms: Some(8),
        ald_threshold: Some(1e-2),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    })
    .unwrap();
    for _ in 0..rows {
        let x = lcg(s);
        m.step(&[x], &[Some(truth(x))], 1.0, w);
    }
    m.cfg.ridge = 1.0;
    let Mode::Ald(a) = &mut m.mode else {
        unreachable!()
    };
    (a.unit, a.sized) = (1.0, 1.0);
    m
}

fn worst(m: &Krls) -> f64 {
    (-10..=10)
        .map(|i| f64::from(i) / 10.0)
        .map(|x| (m.predict(&[x], 0.0).pred[0] - truth(x)).abs())
        .fold(0.0, f64::max)
}

/// Rows folded below the ridge's last digit leave a factor of rounding under
/// right-hand sides that were kept, and predictions far past any target
/// seen, or a ridge that never came down. They now stay by the targets'
/// range, and 400 rows on are the function.
#[test]
fn a_ridge_that_hid_its_rows_comes_down_to_a_fit() {
    for fit_intercept in [false, true] {
        for w in [1e-12, 3e-14, 1e-15, 1e-16, 1e-18, 1e-30] {
            for rows in [40, 1000] {
                let mut s = 3;
                let mut m = saved(w, rows, fit_intercept, &mut s);
                let what = format!("{fit_intercept} {w:e} {rows}");
                for i in 0..400 {
                    let x = lcg(&mut s);
                    let row = w * (1.0 + 0.5 * lcg(&mut s));
                    m.step(&[x], &[Some(truth(x))], 1.0, row);
                    let off = worst(&m);
                    assert!(off < 3.0, "{what} row {i}: {off}");
                }
                let off = worst(&m);
                assert!(off < 0.3, "{what}: {off} at the end");
            }
        }
    }
}

/// Both sides of the condition at the first row after the load, whose ridge
/// is worth the 41 rows the mean first counts.
#[test]
fn rows_the_factor_resolves_are_kept_and_the_rest_leave_the_ridge() {
    for (w, kept) in [(1e-10, true), (1e-12, true), (1e-17, false), (1e-40, false)] {
        let mut s = 3;
        let mut m = saved(w, 40, false, &mut s);
        assert!(worst(&m) > 0.95, "the ridge held the fit");
        let x = lcg(&mut s);
        m.step(&[x], &[Some(truth(x))], 1.0, w);
        let off = worst(&m);
        assert_eq!(off < 0.9, kept, "{w:e}: {off}");
        let Mode::Ald(a) = &m.mode else {
            unreachable!()
        };
        assert_eq!(a.unit, a.sized);
        assert_eq!(a.rhs.iter().all(|&u| u == 0.0), !kept, "{w:e}");
    }
}

/// Weights of 1 and of `1e-20` in turn, with the mean kept: no ridge hides a
/// row, and the rows learned stay in the factor.
#[test]
fn a_light_row_among_heavy_ones_leaves_them_in_the_factor() {
    let mut s = 3;
    let mut m = saved(1.0, 0, false, &mut s);
    for i in 0..200 {
        let x = lcg(&mut s);
        let w = if i % 2 == 0 { 1.0 } else { 1e-20 };
        m.step(&[x], &[Some(truth(x))], 1.0, w);
        let Mode::Ald(a) = &m.mode else {
            unreachable!()
        };
        assert!(a.rhs.iter().any(|&u| u != 0.0), "row {i}");
    }
    assert!(worst(&m) < 0.3);
}

/// What is taken out leaves a pivot past the line, within it, or was no
/// number.
#[test]
fn a_downdate_says_what_it_left() {
    let take = |lii: f64, v: f64, rows: f64| {
        let (mut l, mut v) = (vec![lii], [v]);
        let (mut u, mut y) = ([1.0], [0.0]);
        ald::hyperbolic_rank1_downdate(&mut l, 1, &mut v, &mut u, &mut y, 1, 0, rows)
    };
    use crate::own_size::TakenOut;
    let v = 2.0 - 16.0 * f64::EPSILON;
    assert_eq!(take(2.0, v, 7.0), TakenOut::Whole);
    assert_eq!(take(2.0, v, 9.0), TakenOut::Unresolved);
    assert_eq!(take(2.0, 2.0, 1.0), TakenOut::Unresolved);
    assert_eq!(take(2.0, f64::NAN, 1.0), TakenOut::Refused);
    assert_eq!(take(0.0, 1.0, 1.0), TakenOut::Refused);
    assert_eq!(take(f64::INFINITY, 1.0, 1.0), TakenOut::Refused);
}
