//! A feature that never varies, a target's first solve under the gate that
//! holds learning back, the warm-up counted over the features in use, the
//! rows the selection scores, a window's reads and the split sweep's ends.

use super::split::cd_sweep_split;
use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn cfg(k: usize, m: usize, path: Vec<f64>) -> LassoCfg {
    LassoCfg {
        min_weight_holds_learning: false,
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        lasso_path: path,
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        target_gaps: TargetGaps::OwnRows,
        max_iter: 2000,
        tol: 1e-13,
        positive: false,
    }
}

/// A feature that is the same on every row is left out of the fit: its
/// coefficient is 0 and the others are those of the fit without it, through
/// the intercept or through the origin (where the constant is 0).
#[test]
fn a_feature_that_never_varies_is_left_out() {
    for intercept in [true, false] {
        for held in [0, 2] {
            let mut c = cfg(3, 1, vec![0.01]);
            c.fit_intercept = intercept;
            let mut without = cfg(2, 1, vec![0.01]);
            without.fit_intercept = intercept;
            let (mut with, mut plain) = (Lasso::new(c).unwrap(), Lasso::new(without).unwrap());
            let mut s = 5;
            for t in 0..60 {
                let a = lcg(&mut s);
                let b = 0.4 * a + lcg(&mut s);
                let y = 2.0 * a - b + 0.3 + 0.1 * lcg(&mut s);
                let fixed = if intercept { 5.0 } else { 0.0 };
                let mut x = vec![a, b];
                x.insert(held, fixed);
                let d = if t == 0 { 0.0 } else { 1.0 };
                with.step(&x, &[Some(y)], d, 1.0);
                plain.step(&[a, b], &[Some(y)], d, 1.0);
            }
            let off = usize::from(intercept);
            let got = &with.coefficients().unwrap()[0][0];
            let want = &plain.coefficients().unwrap()[0][0];
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{intercept} {held}: {got:?}"
            );
            assert_eq!(got[off + held], 0.0, "{intercept} {held}");
            let mut others = got.clone();
            others.remove(off + held);
            for (g, w) in others.iter().zip(want) {
                assert!(
                    (g - w).abs() < 1e-10,
                    "{intercept} {held}: {got:?} {want:?}"
                );
            }
        }
    }
}

/// A feature so small that its squares are 0 has no scale, though its
/// products with the target are not 0: it is held at 0, and the others are
/// those of the fit with a feature of zeros in its place, converged to the
/// tolerance.
#[test]
fn a_feature_whose_squares_underflow_leaves_the_others_converged() {
    for intercept in [true, false] {
        let mut c = cfg(3, 1, vec![0.01]);
        c.fit_intercept = intercept;
        // One solve long after the first: nothing but its own sweeps
        // converges it.
        c.solve_every = 1e12;
        c.max_rows_between_solves = 40;
        let (mut with, mut zeros) = (Lasso::new(c.clone()).unwrap(), Lasso::new(c).unwrap());
        let mut s = 5;
        for t in 0..60 {
            let a = lcg(&mut s);
            let b = 0.8 * a + 0.3 * lcg(&mut s);
            let tiny = 1e-170 * lcg(&mut s);
            let y = 2.0 * a + b + 0.3 + 0.1 * lcg(&mut s);
            let d = if t == 0 { 0.0 } else { 1.0 };
            with.step(&[a, b, tiny], &[Some(y)], d, 1.0);
            zeros.step(&[a, b, 0.0], &[Some(y)], d, 1.0);
        }
        let got = &with.coefficients().unwrap()[0][0];
        let want = &zeros.coefficients().unwrap()[0][0];
        assert_eq!(*got.last().unwrap(), 0.0, "{intercept}: {got:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-10, "{intercept}: {got:?} {want:?}");
        }
    }
}

/// A target no row has carried has no fit, however many solves have run.
#[test]
fn a_target_never_seen_has_no_fit_after_later_solves() {
    let mut m = Lasso::new(cfg(1, 2, vec![0.01])).unwrap();
    let mut s = 3;
    for t in 0..8 {
        let x = lcg(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        m.step(&[x], &[Some(x), None], d, 1.0);
        let b = &m.coefficients().unwrap()[1][0];
        assert!(b.iter().all(|v| v.is_nan()), "row {t}: {b:?}");
    }
}

/// Where the gate holds learning back and no cadence is due, a target that
/// joins late is solved on the row its own weight first reaches its own
/// `min_weight`: at 0, its first row; at 4, its fourth.
#[test]
fn a_late_target_is_solved_when_its_own_weight_reaches_its_own_floor() {
    for (floor, solved_at) in [(0.0, 5), (4.0, 8)] {
        let mut c = cfg(1, 2, vec![0.01]);
        c.min_weight_holds_learning = true;
        c.min_weight = 3.0;
        c.target_min_weight = vec![3.0, floor];
        c.solve_every = 1e12;
        c.max_rows_between_solves = u32::MAX as _;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 7;
        for t in 0..10 {
            let x = lcg(&mut s);
            let d = if t == 0 { 0.0 } else { 1.0 };
            let late = (t >= 5).then_some(2.0 * x + 1.0);
            m.step(&[x], &[Some(x), late], d, 1.0);
            let fitted = m
                .coefficients()
                .is_some_and(|b| b[1][0].iter().all(|v| v.is_finite()));
            assert_eq!(fitted, t >= solved_at, "floor {floor}, row {t}");
        }
    }
}

/// The warm-up is judged by the features the descent works on: eight that
/// never vary beside two that all but repeat each other do not excuse a
/// descent that ran out of sweeps on rows enough for two. The two are close
/// enough (`1 - r` about 1e-10) that no exact step is taken.
#[test]
fn a_feature_that_never_varies_is_not_counted_in_the_warm_up() {
    let mut c = cfg(10, 1, vec![1e-9]);
    c.max_iter = 100;
    c.tol = 1e-12;
    let mut m = Lasso::new(c).unwrap();
    let mut s = 11;
    for t in 0..20 {
        let a = lcg(&mut s);
        let b = a + 1e-5 * lcg(&mut s);
        let mut x = vec![3.0; 10];
        x[0] = a;
        x[1] = b;
        let d = if t == 0 { 0.0 } else { 1.0 };
        m.step(&x, &[Some(1e5 * (b - a))], d, 1.0);
    }
    assert!(m.solve_failures > 0, "the descent met its sweeps' cap");
}

/// Predictions handed for the row that are not one per point of the path are
/// set aside for the step's own.
#[test]
fn served_predictions_of_another_length_are_not_scored() {
    let run = |served: bool| {
        let mut m = Lasso::new(cfg(1, 1, vec![0.5, 0.01])).unwrap();
        let mut s = 13;
        for t in 0..12 {
            let x = lcg(&mut s);
            let d = if t == 0 { 0.0 } else { 1.0 };
            if served {
                m.score_served_next(&[0.0]);
            }
            m.step(&[x], &[Some(3.0 * x)], d, 1.0);
        }
        (m.sel_err.clone(), m.sel_w.clone())
    };
    assert_eq!(run(true), run(false));
}

/// A row is scored for a target only where that target had a prediction:
/// a target's first row, predicted by nothing while another target's
/// prediction is finite, adds no weight to its selection.
#[test]
fn a_target_with_no_prediction_is_not_scored() {
    let mut c = cfg(1, 2, vec![0.5, 0.01]);
    c.min_weight_holds_learning = true;
    c.target_min_weight = vec![0.0, 0.0];
    let mut m = Lasso::new(c).unwrap();
    let mut s = 17;
    for t in 0..6 {
        let x = lcg(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        m.step(&[x], &[Some(x), None], d, 1.0);
    }
    assert!(m.sel_w[0] > 0.0);
    m.step(&[0.3], &[Some(0.3), Some(1.0)], 1.0, 1.0);
    assert_eq!(m.sel_w[1], 0.0);
    m.step(&[0.1], &[Some(0.1), Some(0.5)], 1.0, 1.0);
    assert_eq!(m.sel_w[1], 1.0);
}

/// A restored state with one `min_weight` for each target.
#[test]
fn a_state_with_each_targets_floor_restores() {
    let mut c = cfg(1, 2, vec![0.1]);
    c.min_weight_holds_learning = true;
    c.target_min_weight = vec![1.0, 2.0];
    let mut m = Lasso::new(c).unwrap();
    m.step(&[1.0], &[Some(1.0), Some(2.0)], 0.0, 1.0);
    let back = Lasso::restore(&m.state()).expect("a sound state");
    assert_eq!(back.cfg().target_min_weight, [1.0, 2.0]);
}

/// A new correlation matrix's finiteness is read afresh.
#[test]
fn a_new_matrix_is_read_for_finiteness_again() {
    let mut s = Support {
        finite: Some(true),
        ..Support::default()
    };
    s.reset();
    assert_eq!(s.finite, None);
}

/// A windowed model whose slope turns over as the rows go, solved every
/// `solve_every` clock units.
fn windowed(solve_every: f64, rows: usize) -> Lasso {
    let mut c = cfg(1, 1, vec![0.001]);
    c.window = Some(6.0);
    c.solve_every = solve_every;
    c.max_rows_between_solves = u32::MAX as _;
    let mut m = Lasso::new(c).unwrap();
    let mut s = 19;
    for t in 0..rows {
        let x = lcg(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        m.step(&[x], &[Some((t as f64 - 8.0) * x)], d, 1.0);
    }
    m
}

/// A read at a stamp where the window has moved on differs from the model as
/// it stands, and `settle` there, `settle_step` to it and the settled read
/// after either give what `predict` gives from its copy.
#[test]
fn a_settled_read_is_the_predict_at_that_clock() {
    let m = windowed(0.0, 20);
    let x = [0.4];
    let want = m.predict(&x, 3.0);
    let mut by_stamp = m.clone();
    by_stamp.settle(m.next_stamp(3.0).unwrap());
    let mut by_step = m.clone();
    by_step.settle_step(3.0);
    for mut settled in [by_stamp, by_step] {
        let mut out = Step::default();
        settled.predict_settled_into(&x, &[], 3.0, &mut out);
        assert_eq!(out.pred, want.pred);
        assert_eq!(
            settled.predict_settled_with_floor(&x, &[], 3.0, 0.0).pred,
            want.pred
        );
        assert_ne!(settled.coefficients(), m.coefficients(), "the window moved");
    }
}

/// A read at a stamp is keyed where the fit is due or the window's cut
/// moves there, and the key holds for that read; where neither, no key.
#[test]
fn a_read_is_keyed_where_the_fit_is_due_or_the_cut_moves() {
    let due = windowed(0.0, 20);
    assert_eq!(due.fit_age, Some(crate::FitAge::Due));
    let mut solved = due.clone();
    solved.settle(due.next_stamp(0.0).unwrap());
    let still = solved.next_stamp(0.0).unwrap();
    assert!(solved.read_key_at(still).is_none());
    // Due, the cut where the last read left it.
    let mut read = solved.clone();
    read.fit_age = Some(crate::FitAge::Due);
    let key = read.read_key_at(still).expect("due");
    assert!(read.read_key_holds(still, &key));
    // Not due, the cut moving.
    let later = solved.next_stamp(3.0).unwrap();
    let key = solved.read_key_at(later).expect("the cut moves");
    assert!(solved.read_key_holds(later, &key));
}

/// A held step predicts from the fit as it stands, though its row is past
/// the last read's cut.
#[test]
fn a_held_step_does_not_settle() {
    let m = windowed(0.0, 20);
    let x = [0.4];
    let mut plain = m.clone();
    let settled = plain.step(&x, &[None], 3.0, 1.0);
    let mut held = m.clone();
    held.hold_settle();
    let out = held.step(&x, &[None], 3.0, 1.0);
    let b = &m.coefficients().unwrap()[0][0];
    assert_eq!(out.pred, [b[0] + b[1] * x[0]]);
    assert_ne!(out.pred, settled.pred);
}

/// A solve a learned row brought due waits for the next read, though a row
/// that brings none is learned first, by a held step.
#[test]
fn a_due_solve_outlasts_a_held_row() {
    let mut m = windowed(4.0, 9);
    let mut due = 0;
    for t in 0..8 {
        let was = m.fit_age;
        m.step(&[0.1 * t as f64], &[Some(1.0)], 1.0, 1.0);
        if m.fit_age == Some(crate::FitAge::Due) && was != m.fit_age {
            due += 1;
            break;
        }
    }
    assert_eq!(due, 1, "a row brought a solve due");
    m.hold_settle();
    m.step(&[0.7], &[Some(2.0)], 1.0, 1.0);
    assert_eq!(m.fit_age, Some(crate::FitAge::Due));
}

/// Between solves the fit stays where the last one left it, though the
/// window moves on.
#[test]
fn the_fit_stays_between_solves_as_the_window_moves() {
    let mut m = windowed(1e12, 7);
    let at = m.next_stamp(0.0).unwrap();
    m.settle(at);
    let first = m.coefficients().cloned().unwrap();
    let mut s = 23;
    for t in 0..12 {
        let x = lcg(&mut s);
        m.step(&[x], &[Some(-9.0 * x)], 1.0, 1.0);
        assert_eq!(m.coefficients(), Some(&first), "row {t}");
    }
}

/// Run `body` on its own thread; a sweep that never ends fails the test.
fn ends<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(body());
    });
    rx.recv_timeout(std::time::Duration::from_secs(20))
        .expect("the sweep ends")
}

/// The split sweep visits each coordinate once and ends, and its move leaves
/// out a feature with no scale, whose coefficient it sets to 0.
#[test]
fn the_split_sweep_ends_and_moves_only_the_features_in_use() {
    let (moved, b) = ends(|| {
        let k = 41;
        let mut c = vec![0.0; k * k];
        for i in 0..k {
            c[i * k + i] = 1.0;
        }
        let d = vec![0.5; k];
        let mut s = vec![1.0; k];
        s[6] = 0.0;
        let mut b = vec![0.0; k];
        b[6] = 100.0;
        let (mut acc, mut finite) = (Vec::new(), None);
        let moved = cd_sweep_split::<false>(&c, k, &d, &s, 0.0, 0.0, &mut b, &mut acc, &mut finite);
        (moved, b)
    });
    assert_eq!(moved, 0.5);
    assert_eq!(b[6], 0.0);
    assert!(b.iter().enumerate().all(|(i, &v)| i == 6 || v == 0.5));
}

/// Lazy `face::definite`: well-conditioned single-penalty solves and first
/// multi-penalty solves skip the O(k^3) definiteness Cholesky entirely when CD
/// settles on its own, while an ill-conditioned solve invokes `face::definite`
/// lazily (once per solve, not per sweep) when `face::due` triggers.
#[test]
fn lazy_definite_skips_cholesky_when_cd_converges_and_triggers_when_face_due() {
    let calls = || face::DEFINITE_CALLS.with(std::cell::Cell::get);

    // 1. Well-conditioned single-penalty (`np == 1`, no window, default tol): zero `face::definite` calls.
    let mut c1 = cfg(6, 1, vec![0.15]);
    c1.tol = 1e-4;
    c1.solve_every = 1e12;
    c1.max_rows_between_solves = 25;
    let mut m1 = Lasso::new(c1).unwrap();
    let mut s = 17u64;
    let n0 = calls();
    for t in 0..80 {
        let mut x = vec![0.0; 6];
        x[t % 6] = if (t / 6) % 2 == 0 { 1.0 } else { -1.0 };
        let y = 1.5 * x[0] - 0.8 * x[2] + 0.05 * lcg(&mut s);
        m1.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert_eq!(
        calls(),
        n0,
        "well-conditioned single-penalty solve should not call face::definite"
    );
    assert!(
        m1.coefficients().unwrap()[0][0]
            .iter()
            .all(|v| v.is_finite())
    );

    // 2. First solve of multi-penalty (`np == 3`, `beta == None`, no window): zero calls.
    let mut c2 = cfg(6, 1, vec![0.3, 0.2, 0.15]);
    c2.tol = 1e-4;
    c2.solve_every = 1e12;
    c2.max_rows_between_solves = 48;
    let mut m2 = Lasso::new(c2).unwrap();
    let n1 = calls();
    for t in 0..48 {
        let mut x = vec![0.0; 6];
        x[t % 6] = if (t / 6) % 2 == 0 { 1.0 } else { -1.0 };
        let y = 1.5 * x[0] - 0.8 * x[2] + 0.05 * lcg(&mut s);
        m2.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert_eq!(
        calls(),
        n1,
        "first multi-penalty solve without window should not call face::definite"
    );

    // 3. Ill-conditioned nearly-collinear single-penalty solve triggers `face::due`
    //    and lazily invokes `face::definite` exactly once for that solve, then runs `face::step`.
    let mut c3 = cfg(4, 1, vec![1e-4]);
    c3.l1_ratio = 0.5;
    c3.solve_every = 1e12;
    c3.max_rows_between_solves = 60;
    let mut m3 = Lasso::new(c3).unwrap();
    let n2 = calls();
    crate::scratch::with_borrow_mut(&switches::FACE_STEPS, |v| *v = Some(Vec::new()));
    for t in 0..60 {
        let base = lcg(&mut s);
        let x = [
            base,
            base + 1e-4 * lcg(&mut s),
            base - 1e-4 * lcg(&mut s),
            base + 2e-4 * lcg(&mut s),
        ];
        let y = 2.0 * base + 0.5 * (x[1] - x[0]) * 1e4 + 0.01 * lcg(&mut s);
        m3.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let steps = crate::scratch::with_borrow_mut(&switches::FACE_STEPS, |v| v.take().unwrap());
    assert_eq!(
        calls(),
        n2 + 1,
        "ill-conditioned single-penalty solve should call face::definite lazily once"
    );
    assert!(
        !steps.is_empty(),
        "lazy face::definite should still run active-face steps once due"
    );
    assert!(
        m3.coefficients().unwrap()[0][0]
            .iter()
            .all(|v| v.is_finite())
    );

    // 4. Definite windowed first solve checks definiteness lazily and skips walking.
    let mut c4 = cfg(4, 1, vec![0.05]);
    c4.l1_ratio = 0.5;
    c4.window = Some(40.0);
    c4.solve_every = 1e12;
    c4.max_rows_between_solves = 30;
    let mut m4 = Lasso::new(c4).unwrap();
    let n3 = calls();
    crate::scratch::with_borrow_mut(&switches::WALKED, |v| *v = Some(Vec::new()));
    for t in 0..30 {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let y = 1.5 * x[0] - 0.8 * x[2] + 0.05 * lcg(&mut s);
        m4.stamp_next(crate::Stamp::from((t + 1) as f64));
        m4.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let walked = crate::scratch::with_borrow_mut(&switches::WALKED, |v| v.take().unwrap());
    assert_eq!(
        calls(),
        n3 + 1,
        "windowed first solve with l1_ratio > 0 should check definiteness once"
    );
    assert!(
        walked.is_empty(),
        "definite windowed first solve must not walk: {walked:?}"
    );
    assert!(
        m4.coefficients().unwrap()[0][0]
            .iter()
            .all(|v| v.is_finite())
    );
}
