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
    for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
        for every in [1, 3] {
            let mut m = EwRidge::new(cfg(every)).unwrap();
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
                    same(&a, &b, &format!("{closed:?}, every {every}"));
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
                read(&m, Stamp::from(clock + 0.2 * j as f64), &mut old);
            }
        }
    }
    assert!(reused > 400, "copies made over the last: {reused}");
}
