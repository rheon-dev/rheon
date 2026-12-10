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
