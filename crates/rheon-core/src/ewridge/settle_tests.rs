//! PLAN 688: a windowed fit saved between a learned row and the next read,
//! in each of the three places it can stand against the cut (behind, due,
//! current), goes on to the bit as the unbroken model does; and a read of a
//! copy cut at a row's stamp is the read of the model settled there.

use super::*;
use crate::{FitAge, OnlineModel, Stamp};

fn cfg(every: u32) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: every,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: Some(6.0),
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn row(i: usize) -> ([f64; 2], f64, f64) {
    let a = ((i * 37) % 11) as f64 / 11.0;
    let b = ((i * 53) % 7) as f64 / 7.0;
    // Steps of 1 and 2: the cut moves by one row, two, or none.
    let d = if i == 0 {
        0.0
    } else {
        1.0 + f64::from(u8::from(i.is_multiple_of(3)))
    };
    ([a, b], 0.5 + 2.0 * a - b + 0.01 * ((i % 5) as f64), d)
}

fn reload(m: &EwRidge) -> EwRidge {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    EwRidge::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap()
}

fn same(a: &Step, b: &Step, what: &str) {
    assert_eq!(a.pred.len(), b.pred.len(), "{what}");
    for (x, y) in a.pred.iter().zip(&b.pred) {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: {a:?} against {b:?}");
    }
    assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "{what}");
}

/// Each state reached between a learned row and the next read, saved and
/// loaded there, goes on to the bit: behind (a learned row that solved
/// nothing after a read that solved), due (a learned row that brought a
/// solve due) and current (a read that ran it).
#[test]
fn every_state_against_the_cut_goes_on_to_the_bit_across_a_save() {
    let mut seen = [false; 3];
    for every in [1, 3] {
        let mut whole = EwRidge::new(cfg(every)).unwrap();
        let mut clock = 0.0;
        for i in 0..60 {
            let (x, y, d) = row(i);
            clock += d;
            // A read between rows, as a held row or one of weight 0 is
            // read, on every fifth row: it may run a due solve (current).
            if i % 5 == 4 {
                whole.settle(Stamp::from(clock + 0.5));
            }
            let age = whole.fit_age();
            seen[match age {
                None => 0,
                Some(FitAge::Due) => 1,
                Some(FitAge::Current) => 2,
            }] = true;
            let (mut a, mut b) = (whole.clone(), reload(&whole));
            for j in i + 1..(i + 12).min(60) {
                let (x, y, d) = row(j);
                let (sa, sb) = (
                    a.step(&x, &[Some(y)], d, 1.0),
                    b.step(&x, &[Some(y)], d, 1.0),
                );
                same(
                    &sa,
                    &sb,
                    &format!("every {every}, saved after row {i} ({age:?}), row {j}"),
                );
            }
            whole.step(&x, &[Some(y)], d, 1.0);
        }
    }
    assert_eq!(
        seen, [true; 3],
        "each of behind, due and current is reached"
    );
}

/// A read at a row's stamp of a copy is the read of the model settled
/// there, to the bit, at every stamp from the newest row learned to past
/// the window.
#[test]
fn a_read_copy_is_the_settled_models_read() {
    let mut m = EwRidge::new(cfg(3)).unwrap();
    let mut clock = 0.0;
    for i in 0..40 {
        let (x, y, d) = row(i);
        clock += d;
        m.step(&x, &[Some(y)], d, 1.0);
    }
    for k in 0..20 {
        let ahead = 0.5 * k as f64;
        let now = Stamp::from(clock + ahead);
        let x = [0.3, 0.7];
        let mut settled = m.clone();
        settled.settle(now);
        let mut want = Step::default();
        settled.predict_into(&x, ahead, &mut want);
        let got = match m.read_copy_at(now) {
            Some(copy) => {
                let mut out = Step::default();
                copy.predict_into(&x, ahead, &mut out);
                out
            }
            None => {
                let mut out = Step::default();
                m.predict_into(&x, ahead, &mut out);
                out
            }
        };
        same(&got, &want, &format!("{ahead} past the newest row"));
        assert_eq!(m.read_copy_at(now).is_some(), m.read_key_at(now).is_some());
    }
}

/// A learned row handed the copy a read of the same window made, with
/// nothing learned since, takes its fit from it rather than solve again
/// (`stamp_next_taking`), and is left bit for bit as `stamp_next` leaves
/// it: the saved state, the fit's age, the step after. Reads at half a
/// step and at the step itself, so the cut sometimes moves between the
/// read and the row, and the copy is then not handed.
#[test]
fn a_learned_row_handed_the_reads_copy_is_left_as_stamp_next_leaves_it() {
    let bytes = |m: &EwRidge| rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut taken = 0;
    for every in [1, 3] {
        for on_rows in [false, true] {
            let (mut a, mut b) = (
                EwRidge::new(cfg(every)).unwrap(),
                EwRidge::new(cfg(every)).unwrap(),
            );
            let mut clock = 0.0;
            for i in 0..80 {
                let (x, y, d) = row(i);
                let now = Stamp::from(clock + d);
                let read = Stamp::from(clock + if i % 2 == 0 { 0.5 * d } else { d });
                let copy = b
                    .read_key_at(read)
                    .filter(|k| !k.is_empty() && b.read_key_holds(now, k))
                    .and_then(|_| b.read_copy_at(read));
                clock += d;
                if on_rows {
                    a.stamp_next_on_rows(now);
                } else {
                    a.stamp_next(now);
                }
                match copy {
                    Some(c) => {
                        taken += 1;
                        b.stamp_next_taking(now, on_rows, c);
                    }
                    None if on_rows => b.stamp_next_on_rows(now),
                    None => b.stamp_next(now),
                }
                assert_eq!(a.fit_age(), b.fit_age(), "row {i}");
                assert_eq!(bytes(&a), bytes(&b), "every {every}, row {i}: the state");
                let (sa, sb) = (
                    a.step(&x, &[Some(y)], d, 1.0),
                    b.step(&x, &[Some(y)], d, 1.0),
                );
                same(&sa, &sb, &format!("every {every}, row {i}"));
            }
        }
    }
    assert!(taken > 40, "the copy is handed on most rows: {taken}");
}

/// PLAN 688's cost: a read's copy made over the last one
/// (`read_copy_reusing`) is checked, wherever the tests run, against the
/// copy made afresh (`same_copy`), in its state's bytes and every field.
/// Driven here through each kind of read that makes one: rows of weight 0
/// between learned rows (a masked stream), a long run of reads past the
/// newest row whose cut moves (a `predict` stream), and reads past the
/// whole window (emptied), under both edges; and the reused copy's read is
/// the fresh one's to the bit.
#[test]
fn a_copy_made_over_the_last_is_the_copy_made_afresh() {
    let mut reused = 0;
    // A block a row, and one every third, where a read pools the older blocks
    // of both stacks and keeps the pooling (task 1205).
    let forms = [(1, 6.0, None), (3, 6.0, None), (1, 24.0, Some(3))];
    for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
        for (every, window, block) in forms {
            let mut c = cfg(every);
            (c.window, c.max_rows_between_snapshots) = (Some(window), block);
            let mut m = EwRidge::new(c).unwrap();
            m.set_window_closed(closed);
            let mut old: Option<EwRidge> = None;
            let mut read = |m: &EwRidge, now: Stamp, old: &mut Option<EwRidge>| {
                let copy = match old.take() {
                    Some(o) => {
                        reused += 1;
                        m.read_copy_reusing(now, o)
                    }
                    None => m.read_copy_at(now),
                };
                let fresh = m.read_copy_at(now);
                assert_eq!(copy.is_some(), fresh.is_some());
                if let (Some(c), Some(f)) = (&copy, &fresh) {
                    let x = [0.3, 0.7];
                    let (mut a, mut b) = (Step::default(), Step::default());
                    c.predict_into(&x, 0.0, &mut a);
                    f.predict_into(&x, 0.0, &mut b);
                    same(
                        &a,
                        &b,
                        &format!("{closed:?}, every {every}, a block of {block:?}"),
                    );
                }
                if copy.is_some() {
                    *old = copy;
                }
            };
            let mut clock = 0.0;
            // Masked: three reads of weight 0 between learned rows.
            for i in 0..50 {
                let (x, y, d) = row(i);
                for r in 1..4 {
                    read(&m, Stamp::from(clock + 0.25 * r as f64 * d), &mut old);
                }
                clock += d;
                m.stamp_next(Stamp::from(clock));
                m.step(&x, &[Some(y)], d, 1.0);
            }
            // Predict: reads walking past the newest row, the cut moving,
            // and on past the window, where it is read empty.
            for j in 1..60 {
                let on = 0.2 * j as f64 * window / 6.0;
                read(&m, Stamp::from(clock + on), &mut old);
            }
        }
    }
    assert!(reused > 400, "copies made over the last: {reused}");
}

/// What a call reports of the model as its last read left it: no fit where
/// that read found the window empty, with rows learned since or none, and
/// not the fit of rows that have left.
#[test]
fn an_emptied_window_has_no_fit_to_report() {
    let fitted = |m: &EwRidge| {
        let slots = m.coefficients().unwrap_or_default();
        slots.iter().flatten().any(|b| b.is_finite())
    };
    for block in [None, Some(3)] {
        let mut c = cfg(1);
        c.max_rows_between_snapshots = block;
        let mut m = EwRidge::new(c).unwrap();
        for i in 0..30 {
            let (x, y, d) = row(i);
            m.step(&x, &[Some(y)], d, 1.0);
        }
        let now = Stamp::from(1000.0);
        assert!(fitted(&m) && m.solved_copy().is_none_or(|c| fitted(&c)));
        m.settle(now);
        let copy = m.solved_copy().expect("a fit due at the empty window");
        assert!(!fitted(&copy), "{block:?}");
        assert_eq!(copy.n_eff(), 0.0);
        let (x, y, _) = row(30);
        m.stamp_next(now);
        m.step(&x, &[Some(y)], 900.0, 1.0);
        let copy = m.solved_copy().expect("the row's fit");
        assert!(fitted(&copy), "{block:?}");
    }
}

fn prior_cfg(every: u32, solve_share: Option<f64>) -> EwRidgeCfg {
    let mut c = cfg(every);
    c.window = None;
    c.solve_every = if solve_share.is_some() { 1e9 } else { 0.0 };
    c.solve_share = solve_share;
    c.prior_weight = Some(10.0);
    c
}

/// An unwindowed fit with a non-decaying `prior_weight` under finite decay
/// goes on to the bit across a save in each of the three fit-age states
/// (behind, due, current), including across clock gaps.
#[test]
fn prior_fit_age_states_continue_to_the_bit_across_save() {
    let mut seen = [false; 3];
    for (every, share) in [(1, None), (10, Some(crate::DEFAULT_SOLVE_SHARE))] {
        let mut whole = EwRidge::new(prior_cfg(every, share)).unwrap();
        whole
            .set_dynamic_prior(Some(vec![vec![0.1, 0.2, -0.3]]))
            .unwrap();
        let mut clock = 0.0;
        for i in 0..50 {
            let (x, y, mut d) = row(i);
            if i == 25 {
                d = 40.0;
            }
            if i % 5 == 4 {
                whole.settle(Stamp::from(clock + 15.0));
            }
            let age = whole.fit_age();
            seen[match age {
                None => 0,
                Some(FitAge::Due) => 1,
                Some(FitAge::Current) => 2,
            }] = true;
            let (mut a, mut b) = (whole.clone(), reload(&whole));
            let mut sub_clock = clock;
            for j in i..(i + 8).min(50) {
                let (x, y, mut d) = row(j);
                if j == 25 {
                    d = 40.0;
                }
                sub_clock += d;
                let s = Stamp::from(sub_clock);
                a.stamp_next(s);
                b.stamp_next(s);
                let (sa, sb) = (
                    a.step(&x, &[Some(y)], d, 1.0),
                    b.step(&x, &[Some(y)], d, 1.0),
                );
                same(
                    &sa,
                    &sb,
                    &format!("prior save every {every} share {share:?} at {i} ({age:?}) row {j}"),
                );
            }
            clock += d;
            whole.stamp_next(Stamp::from(clock));
            whole.step(&x, &[Some(y)], d, 1.0);
        }
    }
    assert_eq!(seen, [true; 3], "behind, due, and current all reached");
}

/// For an unwindowed decaying prior, `read_copy_reusing`, `read_key_at`,
/// `read_key_holds`, and `stamp_next_taking` match `stamp_next` bit-for-bit
/// and reuse copies only when `read_lam` matches.
#[test]
fn prior_read_copy_reuse_and_stamp_taking_match_stamp_next() {
    let bytes = |m: &EwRidge| rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut taken = 0;
    let mut reused = 0;
    let (mut a, mut b) = (
        EwRidge::new(prior_cfg(10, Some(crate::DEFAULT_SOLVE_SHARE))).unwrap(),
        EwRidge::new(prior_cfg(10, Some(crate::DEFAULT_SOLVE_SHARE))).unwrap(),
    );
    a.set_dynamic_prior(Some(vec![vec![0.1, 0.2, -0.3]]))
        .unwrap();
    b.set_dynamic_prior(Some(vec![vec![0.1, 0.2, -0.3]]))
        .unwrap();
    let mut old: Option<EwRidge> = None;
    let mut clock = 0.0;
    for i in 0..60 {
        let (x, y, mut d) = row(i);
        if i == 20 || i == 40 {
            d = 35.0;
        }
        let now = Stamp::from(clock + d);
        let read = Stamp::from(clock + if i % 2 == 0 { 0.5 * d } else { d });
        let copy = b.read_key_at(read).and_then(|k| {
            let c = match old.take() {
                Some(o) => {
                    reused += 1;
                    b.read_copy_reusing(read, o)
                }
                None => b.read_copy_at(read),
            }?;
            if b.read_key_holds(now, &k) {
                Some(c)
            } else {
                old = Some(c);
                None
            }
        });
        clock += d;
        a.stamp_next(now);
        match copy {
            Some(c) => {
                taken += 1;
                b.stamp_next_taking(now, false, c);
            }
            None => b.stamp_next(now),
        }
        assert_eq!(a.fit_age(), b.fit_age(), "row {i}");
        assert_eq!(bytes(&a), bytes(&b), "row {i}: state");
        let (sa, sb) = (
            a.step(&x, &[Some(y)], d, 1.0),
            b.step(&x, &[Some(y)], d, 1.0),
        );
        same(&sa, &sb, &format!("prior row {i}"));
    }
    assert!(taken > 15, "taking ran on matching stamps: {taken}");
    assert!(reused > 10, "reuse ran across reads: {reused}");
}

/// Clock-only share trigger fires above the schedule's share, skips below it,
/// and solves extreme decay underflow (`W_dec == 0`) cleanly to the prior
/// limit without NaN.
#[test]
fn prior_share_threshold_and_extreme_gap_underflow() {
    let mut m = EwRidge::new(prior_cfg(100, Some(0.05))).unwrap();
    let bp = vec![0.4, -0.5, 0.8];
    m.set_dynamic_prior(Some(vec![bp.clone()])).unwrap();
    let mut clock = 0.0;
    for i in 0..30 {
        let (x, y, d) = row(i);
        clock += d;
        m.stamp_next(Stamp::from(clock));
        m.step(&x, &[Some(y)], d, 1.0);
    }
    // Settle the due solve at clock + 1.0 so fit_age is Current.
    let t0 = clock + 1.0;
    assert!(m.settle_at(Stamp::from(t0)));
    let solves_before = m.solves();
    // Small additional step (0.1 clock units -> share moves < 0.001 < 0.05): no solve.
    assert!(!m.settle_at(Stamp::from(t0 + 0.1)));
    assert_eq!(m.solves(), solves_before);
    // Large gap (30 clock units -> share moves >> 0.05): triggers solve.
    assert!(m.settle_at(Stamp::from(t0 + 30.0)));
    assert_eq!(m.solves(), solves_before + 1);
    // Extreme gap (1e5 clock units -> read_lam underflows to 0.0): solves cleanly to bp.
    assert!(m.settle_at(Stamp::from(t0 + 1e5)));
    let coef = &m.coefficients().unwrap()[0];
    for i in 0..3 {
        assert!(
            (coef[i] - bp[i]).abs() < 1e-12,
            "extreme underflow limit i={i}: got {} want {}",
            coef[i],
            bp[i]
        );
    }
}

/// Restore refuses damaged `prior_clock` invariants.
#[test]
fn restore_refuses_damaged_prior_clock() {
    let mut m = EwRidge::new(prior_cfg(1, None)).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.1, 0.2, -0.3]]))
        .unwrap();
    m.stamp_next(Stamp::from(1.0));
    m.step(&[0.5, -0.2], &[Some(1.0)], 0.0, 1.0);
    m.stamp_next(Stamp::from(2.0));
    let base = m.state();
    assert!(EwRidge::restore(&base).is_ok());

    // Wrong `solved_w` length.
    let mut bad = base.clone();
    if let ModelState::EwRidge(ref mut ew) = bad.model {
        ew.prior_clock.as_mut().unwrap().solved_w = vec![1.0, 2.0];
    }
    assert!(EwRidge::restore(&bad).is_err());

    // Negative `solved_w` other than `-1.0`.
    let mut bad = base.clone();
    if let ModelState::EwRidge(ref mut ew) = bad.model {
        ew.prior_clock.as_mut().unwrap().solved_w = vec![-2.0];
    }
    assert!(EwRidge::restore(&bad).is_err());

    // Non-finite `newest` stamp.
    let mut bad = base.clone();
    if let ModelState::EwRidge(ref mut ew) = bad.model {
        ew.prior_clock.as_mut().unwrap().newest = Some(Stamp::Raw(f64::NAN, 0.0));
    }
    assert!(EwRidge::restore(&bad).is_err());

    // `prior_clock` on a model without `prior_weight`.
    let mut plain = EwRidge::new(cfg(1)).unwrap();
    plain.step(&[0.5, -0.2], &[Some(1.0)], 0.0, 1.0);
    let mut bad = plain.state();
    if let ModelState::EwRidge(ref mut ew) = bad.model {
        ew.prior_clock = Some(Box::new(settle::PriorClock {
            newest: Some(Stamp::from(1.0)),
            solved_w: vec![1.0],
        }));
    }
    assert!(EwRidge::restore(&bad).is_err());
}
