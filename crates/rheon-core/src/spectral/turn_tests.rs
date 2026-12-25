//! A live target's sums are not turned on a row that adds nothing to them
//! and does not decay them (PLAN 801): the clock is owed and turned once at
//! the target's next learned row. Without a decay a null target's rows
//! turned `X` and `U`, rounding them, while `A`, `B`, `S` and the count of
//! roundings saw none of it, so after 10,000 such rows the linear sums
//! certified a spread rows of one value never had and the target restarted.

use super::tests::{lcg, normal};
use super::*;

fn ls(h: f64) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        ..super::tests::cfg(vec![0.2, 0.45], Decay::Halflife(h))
    })
    .unwrap()
}

/// One row of `1e6 π`, then 10,000 rows whose target is null, then a
/// series about the value, without a decay: the null rows are a gap of the
/// clock and nothing else. Every read and every byte but the owed clock is
/// that of the same rows with the 10,000 rows taken out and their clock
/// steps given to the next row, and the first departure sets the sums to
/// the first row's value (two rows held, no restart).
#[test]
fn null_rows_without_a_decay_are_a_gap_of_the_clock() {
    let c = 1e6 * std::f64::consts::PI;
    let (mut lazy, mut gap) = (ls(f64::INFINITY), ls(f64::INFINITY));
    lazy.step(&[], &[Some(c)], 0.0, 1.0);
    gap.step(&[], &[Some(c)], 0.0, 1.0);
    for _ in 0..10_000 {
        lazy.step(&[], &[None], 1.0, 1.0);
    }
    assert_eq!(lazy.sums, gap.sums, "nothing turned");
    let mut seed = 7u64;
    for i in 0..80 {
        let v = c + 2.0 * (std::f64::consts::TAU * 0.2 * i as f64).sin() + normal(&mut seed);
        let a = lazy.step(&[], &[Some(v)], 1.0, 1.0);
        let b = gap.step(&[], &[Some(v)], if i == 0 { 10_001.0 } else { 1.0 }, 1.0);
        for (p, q) in a.pred.iter().zip(&b.pred) {
            assert_eq!(p.to_bits(), q.to_bits(), "row {i}");
        }
        if i == 0 {
            assert_eq!(lazy.sums[0].a, 2.0, "the first row kept: no restart");
        }
        assert_eq!(lazy.sums, gap.sums, "row {i}");
    }
}

/// The owed clock: carried by rows that add nothing and do not decay (a
/// null target without a decay), turned at the next learned row, and none
/// under a decay, whose rows turn and decay the sums as before. A break
/// and a restart clear it with the sums. Saved, it loads back the same; a
/// state without it owes nothing, and one with another length, a value
/// not a finite number, or one where the model keeps none, is damage.
#[test]
fn the_owed_clock_is_kept_and_loaded() {
    let mut m = ls(f64::INFINITY);
    let mut seed = 3u64;
    for i in 0..30 {
        m.step(
            &[],
            &[Some(3.0 + normal(&mut seed))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    assert_eq!(m.owed, vec![0.0]);
    m.step(&[], &[None], 0.5, 1.0);
    m.step(&[], &[None], 2.0, 1.0);
    assert_eq!(m.owed, vec![2.5]);
    let back = Spectral::restore(&m.state()).unwrap();
    assert_eq!(back, m);
    // The same through the bytes a bank writes: an owed turn is in them.
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let saved = Spectral::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(saved.owed, vec![2.5], "the owed turn is saved");
    let mut saved = saved;
    let mut kept = m.clone();
    saved.step(&[], &[Some(3.0)], 1.0, 1.0);
    kept.step(&[], &[Some(3.0)], 1.0, 1.0);
    assert_eq!(saved.sums, kept.sums, "the loaded model turns by it");
    m.step(&[], &[Some(3.0)], 1.0, 1.0);
    assert_eq!(m.owed, vec![0.0], "turned at the learned row");
    let mut decayed = ls(20.0);
    decayed.step(&[], &[Some(3.0)], 0.0, 1.0);
    decayed.step(&[], &[None], 1.5, 1.0);
    assert_eq!(decayed.owed, vec![0.0], "a decay turns as it decays");
    let mut broken = back.clone();
    broken.clear_lags();
    assert_eq!(broken.owed, vec![0.0]);
    let mut old = back.clone();
    old.owed.clear();
    let loaded = Spectral::restore(&old.state()).unwrap();
    assert_eq!(loaded.owed, vec![0.0], "a state without it owes nothing");
    for bad in [vec![1.0, 1.0], vec![f64::NAN], vec![f64::INFINITY]] {
        let mut b = back.clone();
        b.owed = bad.clone();
        assert!(Spectral::restore(&b.state()).is_err(), "{bad:?}");
    }
    let mut w = Spectral::new(SpectralCfg {
        window: Some(15.0),
        ..super::tests::cfg(vec![0.2], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    w.owed = vec![1.0];
    assert!(
        Spectral::restore(&w.state()).is_err(),
        "a window keeps none"
    );
    let _ = lcg(&mut seed);
}

/// The window's reference moves to the open block once it is more than two
/// windows old, and not at two: rows one clock unit apart under a window of 4
/// keep their reference through the row 8 units past it (a mutation of the
/// comparison to `>=` survived, 2026-12-24).
#[test]
fn a_windows_reference_moves_once_it_is_past_two_windows_old() {
    let mut m = Spectral::new(SpectralCfg {
        window: Some(4.0),
        ..super::tests::cfg(vec![0.25], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    let mut before = 0.0;
    let mut moved = 0;
    for i in 0..60 {
        m.step(&[], &[Some(f64::from(i % 3))], 1.0, 1.0);
        let win = m.win.as_ref().expect("a window");
        let now = win.clock;
        if i > 0 && win.reference != before {
            assert!(now - before > 8.0, "row {i}: moved at {}", now - before);
            moved += 1;
        }
        before = win.reference;
    }
    assert!(moved > 3, "the reference moved {moved} times");
}
