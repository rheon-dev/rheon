//! The ridge in the factor of a `krls` without decay, taken down to the
//! rows' own size in a state saved before the size was kept.

use super::tests::lcg;
use super::*;
use crate::OnlineModel;
use crate::own_size::Resized;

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
fn rows_the_factor_resolves_are_kept_and_the_rest_start_again() {
    for (w, kept) in [(1e-10, true), (1e-12, true), (1e-17, false), (1e-40, false)] {
        let mut s = 3;
        let mut m = saved(w, 40, false, &mut s);
        assert!(worst(&m) > 0.95, "the ridge held the fit");
        let x = lcg(&mut s);
        m.step(&[x], &[Some(truth(x))], 1.0, w);
        let off = worst(&m);
        assert!(!kept || off < 0.9, "{w:e}: {off}");
        let Mode::Ald(a) = &m.mode else {
            unreachable!()
        };
        assert_eq!(a.unit, a.sized);
        let atoms = a.rhs.len();
        assert_eq!(m.take_started_again(), !kept, "{w:e}");
        // The rows' weight goes on with them, or is the last one's alone.
        let held = if kept { 41.0 * w } else { w };
        assert!((m.n_eff() / held - 1.0).abs() < 1e-14, "{w:e}");
        assert_eq!(atoms > 1, kept, "{w:e}: the atoms its rows admitted");
    }
}

/// The restart is whole: from that row the model is a new one fed it first,
/// to the bit of its state and of what it reports, so `weight_sum` and the
/// floor count that row and the ones after it alone.
#[test]
fn a_fit_that_starts_again_is_a_new_model_from_that_row() {
    for fit_intercept in [false, true] {
        let w = 1e-17;
        let mut s = 3;
        let mut m = saved(w, 40, fit_intercept, &mut s);
        m.cfg.min_weight = 3.0 * w;
        let mut fresh = Krls::new(m.cfg.clone()).unwrap();
        for i in 0..60 {
            let x = lcg(&mut s);
            let got = m.step(&[x], &[Some(truth(x))], 1.0, w);
            let want = fresh.step(&[x], &[Some(truth(x))], 1.0, w);
            assert_eq!(m.take_started_again(), i == 0, "row {i}");
            assert!(!fresh.take_started_again());
            assert_eq!(m, fresh, "row {i}");
            if i == 0 {
                assert!((got.n_eff / (40.0 * w) - 1.0).abs() < 1e-14);
                assert!(got.pred[0].is_finite(), "served by the rows before");
                assert_eq!(m.n_eff(), w, "the row alone");
                continue;
            }
            assert_eq!(got.n_eff.to_bits(), want.n_eff.to_bits());
            assert_eq!(got.pred[0].is_nan(), i < 3, "row {i}: a floor of 3 rows");
            if i >= 3 {
                assert_eq!(got.pred[0].to_bits(), want.pred[0].to_bits());
            }
        }
    }
}

/// A scale the kernel measured on the features is a setting by the time it
/// is frozen, and stays: the fit starts again under it at once, where a new
/// model would first measure one.
#[test]
fn a_fit_that_starts_again_keeps_its_measured_scale() {
    let w = 1e-17;
    let mut s = 3;
    let mut m = saved(w, 0, false, &mut s);
    m.cfg.gamma = None;
    m.cfg.scale_precision = Some(0.5);
    m.cfg.ridge = 1.0 / w;
    m = Krls::new(m.cfg.clone()).unwrap();
    for _ in 0..200 {
        let x = lcg(&mut s);
        m.step(&[x], &[Some(truth(x))], 1.0, w);
    }
    assert!(m.scale_frozen() && m.n_atoms() > 1);
    m.cfg.ridge = 1.0;
    let Mode::Ald(a) = &mut m.mode else {
        unreachable!()
    };
    (a.unit, a.sized) = (1.0, 1.0);
    let sd = m.scale.as_deref().and_then(ScaleState::inv_sd).unwrap()[0];
    let x = lcg(&mut s);
    m.step(&[x], &[Some(truth(x))], 1.0, w);
    assert!(m.take_started_again());
    assert_eq!((m.n_atoms(), m.n_eff()), (1, w));
    assert_eq!(
        m.scale.as_deref().and_then(ScaleState::inv_sd).unwrap()[0],
        sd
    );
    for _ in 0..200 {
        let x = lcg(&mut s);
        m.step(&[x], &[Some(truth(x))], 1.0, w);
        assert!(!m.take_started_again());
    }
    assert!(worst(&m) < 0.3, "{}", worst(&m));
    // And its saved form loads.
    assert_eq!(Krls::restore(&m.state()).unwrap().n_eff(), m.n_eff());
}

/// Both sides of the line on features of size 1, of sizes four decades
/// apart, and collinear to a hundredth, under a linear kernel, whose fit on
/// two atoms is the ridge regression on the two features: just past the line
/// the rows are kept, within the digits the old ridge left of the normal
/// equations `crate::oracle`'s LU solves, and under it the fit starts again.
#[test]
fn both_sides_of_the_line_on_features_of_any_shape() {
    // The kinds' sizes, and how much of the first the second repeats.
    for (sizes, shared) in [([1.0, 1.0], 0.0), ([300.0, 0.03], 0.0), ([1.0, 0.01], 1.0)] {
        for (rows, kept, digits, lost) in [(40, 3e-14, 0.1, 1e-14), (1000, 1e-12, 0.02, 3e-13)] {
            for w in [kept, lost] {
                let mut s = 3;
                let mut cfg = saved(w, 0, false, &mut s).cfg;
                (cfg.n_features, cfg.kernel) = (2, KernelKind::Linear);
                (cfg.gamma, cfg.ald_threshold) = (None, Some(1e-10));
                cfg.ridge = 1.0 / w;
                let mut m = Krls::new(cfg).unwrap();
                let what = format!("{sizes:?} {rows} {w:e}");
                let (mut a, mut b, mut size) = ([0.0; 4], [0.0; 2], 0.0_f64);
                let mut again = false;
                for n in 0..rows + 100 {
                    if n == rows {
                        m.cfg.ridge = 1.0;
                        let Mode::Ald(a) = &mut m.mode else {
                            unreachable!()
                        };
                        (a.unit, a.sized) = (1.0, 1.0);
                    }
                    let u = [lcg(&mut s), lcg(&mut s)];
                    let x = [sizes[0] * u[0], sizes[1] * u[1] + shared * u[0]];
                    let y = u[0] - 2.0 * u[1] + 0.1 * lcg(&mut s);
                    m.step(&x, &[Some(y)], 1.0, w);
                    for i in 0..2 {
                        for j in 0..2 {
                            a[2 * i + j] += x[i] * x[j];
                        }
                        b[i] += x[i] * y;
                    }
                    size = size.max(y.abs());
                    again |= m.take_started_again();
                    if n < rows || again {
                        continue;
                    }
                    let Mode::Ald(fit) = &m.mode else {
                        unreachable!()
                    };
                    assert_eq!(m.n_atoms(), 2, "{what}");
                    let mut p = a;
                    p[0] += fit.sized / w;
                    p[3] += fit.sized / w;
                    let want = crate::oracle::solve(&p, &b);
                    let got = m.predict(&x, 0.0).pred[0];
                    let off = (got - x[0] * want[0] - x[1] * want[1]).abs() / size;
                    assert!(off < digits, "{what} row {n}: {off}");
                }
                assert_eq!(again, w == lost, "{what}");
            }
        }
    }
}

/// A row with no number for the ridge it would start from leaves the model
/// going on, where a row twice the least double's worth starts it again.
#[test]
fn a_ridge_that_is_no_number_starts_nothing() {
    let ridge = f64::from_bits(1) / 1e-100;
    for (own, want) in [
        (0.4e-100, Resized::Kept),
        (2e-100, Resized::StartAgain),
        (f64::INFINITY, Resized::Kept),
    ] {
        let mut s = 3;
        let mut m = saved(1e-90, 3, false, &mut s);
        m.cfg.ridge = ridge;
        let Mode::Ald(a) = &mut m.mode else {
            unreachable!()
        };
        let n = a.rhs.len();
        a.mat.fill(0.0);
        for i in 0..n {
            a.mat[ald::tri_row(i) + i] = ridge.sqrt();
        }
        a.unit = 0.5;
        let got = a.resize_ridge(&m.cfg, n, 0.0, 3.0, own, &mut Vec::new(), &mut Vec::new());
        assert_eq!(got, want, "{own:e}");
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
