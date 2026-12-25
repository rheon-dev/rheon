//! What the model hands to its wrapped fit, and the window's reads.

use super::*;

/// A VAR(1) of two series under a window of 15 rows, with `n` rows learned.
fn windowed(solve_every: f64, n: usize) -> VectorAr {
    let (_, y) = series(n, 137);
    let mut m = VectorAr::new(VectorArCfg {
        window: Some(15.0),
        solve_every,
        max_rows_between_solves: u32::MAX,
        ..cfg(2, 1, 0, Decay::Halflife(20.0))
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    m
}

fn plain() -> VectorAr {
    VectorAr::new(cfg(2, 1, 0, INF)).unwrap()
}

/// Where the window moves on to the next row, the model keys a copy, reads it
/// as `predict` does, and settling gives the same coefficients; where
/// nothing moves, there is no key and no copy.
#[test]
fn a_read_beyond_the_window_is_the_settled_copy() {
    let mut m = windowed(0.0, 40);
    m.settle(m.fit.next_stamp(0.0).unwrap());
    let still = m.fit.next_stamp(0.0).unwrap();
    let later = m.fit.next_stamp(3.0).unwrap();
    assert!(m.read_key_at(still).is_none());
    assert!(m.read_copy_at(still).is_none());
    let key = m.read_key_at(later).expect("the cut moves");
    assert!(m.read_key_holds(later, &key));
    assert!(!m.read_key_holds(still, &key));
    let want = m.predict(&[], 3.0).pred;
    let copy = m.read_copy_at(later).expect("the cut moves");
    let mut out = Step::default();
    copy.predict_settled_into(&[], &[], 3.0, &mut out);
    assert_eq!(out.pred, want);
    for mut settled in [
        {
            let mut s = m.clone();
            s.settle(later);
            s
        },
        {
            let mut s = m.clone();
            s.settle_step(3.0);
            s
        },
        {
            let mut s = m.clone();
            s.stamp_next(later);
            s
        },
        {
            let mut s = m.clone();
            s.stamp_next_on_rows(later);
            s
        },
    ] {
        assert_ne!(settled.coefficients(), m.coefficients(), "the window moved");
        assert_eq!(settled.coefficients(), copy.coefficients());
        let mut out = Step::default();
        settled.predict_settled_into(&[], &[], 3.0, &mut out);
        assert_eq!(out.pred, want);
        assert_eq!(
            settled.predict_settled_with_floor(&[], &[], 3.0, 0.0).pred,
            want
        );
        assert!(
            settled
                .predict_settled_with_floor(&[], &[], 3.0, 1e9)
                .pred
                .iter()
                .all(|v| v.is_nan())
        );
    }
    let mut by_floor = m.clone();
    assert_eq!(by_floor.predict_with_floor(&[], &[], 3.0, 0.0).pred, want);
    assert!(plain().read_copy_at(still).is_none());
}

/// A held step predicts from the fit as it stands, though its row is past
/// the last read's cut; the step after it settles again.
#[test]
fn a_held_step_does_not_settle() {
    let m = windowed(0.0, 40);
    let before = m.coefficients().unwrap();
    let mut settled = m.clone();
    let want_settled = settled.step(&[], &[None, None], 3.0, 1.0).pred;
    let mut held = m.clone();
    held.hold_settle();
    let got = held.step(&[], &[None, None], 3.0, 1.0).pred;
    for j in 0..2 {
        let z = held.ring();
        let want = before[j][0] + before[j][1] * z[0] + before[j][2] * z[1];
        assert!((got[j] - want).abs() < 1e-12, "{got:?} vs {want}");
    }
    assert_ne!(got, want_settled);
}

/// The copy a due solve is run in: coefficients the model itself has not
/// taken yet.
#[test]
fn a_solved_copy_runs_the_due_solve() {
    let m = windowed(0.0, 40);
    assert_eq!(m.fit.fit_age(), Some(crate::FitAge::Due));
    let copy = m.solved_copy().expect("a solve is due");
    assert_ne!(copy.coefficients(), m.coefficients());
}

/// A window that a gap empties withholds, and says so; outside a window
/// nothing is emptied.
#[test]
fn an_emptied_window_is_reported() {
    let mut m = windowed(0.0, 40);
    assert!(!m.window_emptied());
    m.stamp_next(m.fit.next_stamp(1000.0).unwrap());
    assert!(m.window_emptied());
    assert!(!plain().window_emptied());
}

/// The window's budget, size, shadow and closedness are the wrapped fit's:
/// a budget of one byte is over, a model without a window holds nothing.
#[test]
fn the_window_is_the_wrapped_fits() {
    let mut m = windowed(0.0, 40);
    let mut none = plain();
    assert!(m.window_bytes() > 1);
    assert_eq!(none.window_bytes(), 0);
    assert!(m.window_shadow().is_some());
    assert!(none.window_shadow().is_none());
    assert_eq!(m.window_over_budget(), None);
    assert!(!m.window_could_refuse(100));
    assert!(!none.window_could_refuse(100));
    none.set_window_budget(Some(crate::WindowBudget::Refuse(1e-6)));
    assert_eq!(none.window_over_budget(), None);
    m.set_window_budget(Some(crate::WindowBudget::Refuse(1e-6)));
    assert!(m.window_could_refuse(100));
    let (bytes, _) = m.window_over_budget().expect("past one byte");
    assert!(bytes > 1, "{bytes}");
}

/// A window closed on both sides keeps the row exactly its length old, so
/// the fit is least squares on one row more.
#[test]
fn a_window_closed_on_both_sides_keeps_one_row_more() {
    let (x, y) = series(60, 139);
    let fit = |closed| {
        let mut m = VectorAr::new(VectorArCfg {
            window: Some(15.0),
            ..cfg(2, 1, 0, INF)
        })
        .unwrap();
        m.set_window_closed(closed);
        for yt in &y {
            m.step(&[], &row(yt, 2), 1.0, 1.0);
        }
        m.solved_copy().unwrap().coefficients().unwrap()
    };
    for (closed, rows) in [
        (crate::WindowClosed::Right, 15),
        (crate::WindowClosed::Both, 16),
    ] {
        let kept: Vec<usize> = (y.len() - rows..y.len()).collect();
        let want = wls(&x, &y, &kept, &vec![1.0; y.len()], 2, 1, 0);
        assert!(rel_gap(&fit(closed), &want) < 1e-9, "{closed:?}");
    }
}

/// The settings a bank changes on a model reach the wrapped fit.
#[test]
fn a_banks_settings_reach_the_wrapped_fit() {
    let mut m = VectorAr::new(VectorArCfg {
        solve_every: 100.0,
        ..cfg(2, 1, 0, INF)
    })
    .unwrap();
    m.set_first_period_by_share(true);
    assert!(m.fit.in_first_period());
    assert_eq!(m.solve_share(), None);
    m.set_solve_share(Some(0.25));
    assert_eq!(m.solve_share(), Some(0.25));
    assert_eq!(m.fit.cfg().solve_share, Some(0.25));
    assert_eq!((m.n_targets(), m.n_features()), (2, 0));
    let three = VectorAr::new(cfg(3, 1, 4, INF)).unwrap();
    assert_eq!((three.n_targets(), three.n_features()), (3, 4));
    assert_eq!(three.cfg().lags, 1);
}

/// Every target is learned on the same rows, so each reports the fit's
/// weight; the noise gate answers, and the spread's deflator only under the
/// bound.
#[test]
fn the_reads_of_the_wrapped_fit_answer() {
    let (_, y) = series(30, 149);
    let mut m = plain();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    let mut out = vec![-1.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [29.0, 29.0]);
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    assert_eq!(out.len(), 2);
    let mut gate = Vec::new();
    assert!(m.error_inflation_gate_into(&[], 0.0, &mut gate, 10.0));
    assert_eq!(gate, out);
    assert!(!m.spread_inflation_into(&mut out));
    m.set_inflation_form(crate::InflationForm::Bound);
    assert!(m.spread_inflation_into(&mut out));
    let want = crate::bound_ratio(3.0, 29.0);
    assert!(out.iter().all(|v| (v - want).abs() < 1e-12), "{out:?}");
}

/// A null the row carries for want of lags is named so, and the model's own
/// wait is its ring, then its fit's identification.
#[test]
fn the_reason_names_the_ring_then_the_identification() {
    let mut m = plain();
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    let mut s = Step {
        pred: vec![f64::NAN; 2],
        ..Step::default()
    };
    m.name_nulls(&mut s);
    assert_eq!(s.withheld, crate::Reason::WarmRows);
    m.step(&[], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    // Collinear: in the ring, never identified.
    m.step(&[], &[Some(2.0), Some(4.0)], 1.0, 1.0);
    assert_eq!(m.own_reason(), crate::Reason::NotIdentified);
    let (_, y) = series(30, 151);
    let mut m = plain();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    assert_eq!(m.own_reason(), crate::Reason::None);
}

/// Under `select`, an order without its coefficients, which no solve leaves
/// but a file may, deflates the spread to nothing: infinite.
#[test]
fn an_order_without_its_coefficients_deflates_nothing() {
    let (_, y) = series(30, 181);
    let mut m = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Aic),
        ..cfg(2, 2, 0, INF)
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut out = Vec::new();
    assert!(m.spread_inflation_into(&mut out));
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    m.last.chosen.clear();
    assert!(m.spread_inflation_into(&mut out));
    assert!(out.iter().all(|v| v.is_infinite()), "{out:?}");
}

/// The copy that runs the due solve reads it as the model's own settle does:
/// the tests and the order move with the solve.
#[test]
fn a_solved_copy_reads_its_solve() {
    let (_, y) = series(40, 269);
    let mut m = VectorAr::new(VectorArCfg {
        window: Some(15.0),
        causality: vec![VectorArTest {
            caused: vec![0],
            causing: vec![1],
        }],
        ..cfg(2, 1, 0, INF)
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    assert_eq!(m.fit.fit_age(), Some(crate::FitAge::Due));
    let copy = m.solved_copy().expect("a solve is due");
    let mut settled = m.clone();
    settled.settle(m.fit.next_stamp(0.0).unwrap());
    assert_eq!(copy.last, settled.last);
    assert_ne!(copy.last.wald, m.last.wald);
}
