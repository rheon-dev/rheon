//! The classifier under `alternates` (PLAN 735): it adapts after a change
//! of concept, holds the alternates within their share and the tree within
//! its cap on every row, continues to the bit through a save and load at
//! every row, learns nothing from a zero-weight row, and is the plain tree
//! to the bit until its first alternate grows.

use super::*;
use crate::cluster::SplitMix64;

/// A stream of `n` rows over `k` features uniform on `[0, 1]`, its class
/// a box (`x0 > 0.4` and `x1 > 0.3`, or `x0 > 0.8`) before row `flip` and
/// the other class from it, with `noise` of the labels flipped.
fn flip_stream(seed: u64, n: usize, k: usize, flip: usize, noise: f64) -> Vec<(Vec<f64>, f64)> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
            let boxed = (x[0] > 0.4 && x[1] > 0.3) || x[0] > 0.8;
            let mut y = if i < flip { boxed } else { !boxed };
            if rng.uniform() < noise {
                y = !y;
            }
            (x, f64::from(u8::from(y)))
        })
        .collect()
}

fn cfg(k: usize, alternates: Option<AlternateCfg>) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: 2,
        alternates,
        ..Default::default()
    }
}

/// Accuracy over rows `from..` of the out-of-sample reads.
fn run(m: &mut HoeffdingTreeClassifier, rows: &[(Vec<f64>, f64)], from: usize) -> f64 {
    let (mut right, mut n) = (0usize, 0usize);
    for (i, (x, y)) in rows.iter().enumerate() {
        let out = m.step(x, &[Some(*y)], 1.0, 1.0);
        if i >= from {
            n += 1;
            right += usize::from(out.pred[0] == *y);
        }
    }
    right as f64 / n as f64
}

#[test]
fn alternates_recover_after_a_change_of_concept() {
    let mut gains = Vec::new();
    for seed in 0..6u64 {
        let rows = flip_stream(seed, 9_000, 3, 5_000, 0.05);
        let mut plain = HoeffdingTreeClassifier::new(cfg(3, None)).unwrap();
        let mut adapt =
            HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
        let a_plain = run(&mut plain, &rows, 6_000);
        let a_adapt = run(&mut adapt, &rows, 6_000);
        let (grown, swapped, _) = adapt.alternate_counts();
        assert!(
            grown >= 1 && swapped >= 1,
            "seed {seed}: {:?}",
            adapt.alternate_counts()
        );
        gains.push(a_adapt - a_plain);
        // Measured: 0.91-0.93 adapted, 0.11-0.33 for the plain tree, whose
        // leaves hold the old concept's weight.
        assert!(
            a_adapt > 0.85,
            "seed {seed}: accuracy {a_adapt} after the change"
        );
    }
    let mean = gains.iter().sum::<f64>() / gains.len() as f64;
    assert!(mean > 0.5, "mean gain {mean}: {gains:?}");
}

/// On a stationary stream the race keeps the main tree: few alternates
/// grow, and none of them takes its place.
#[test]
fn a_stationary_stream_keeps_its_tree() {
    let mut swaps = 0;
    for seed in 0..6u64 {
        let rows = flip_stream(100 + seed, 6_000, 3, usize::MAX, 0.1);
        let mut adapt =
            HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
        let mut plain = HoeffdingTreeClassifier::new(cfg(3, None)).unwrap();
        let a = run(&mut adapt, &rows, 2_000);
        let p = run(&mut plain, &rows, 2_000);
        assert!(
            a >= p - 0.01,
            "seed {seed}: {a} against the plain tree's {p}"
        );
        swaps += adapt.alternate_counts().1;
    }
    assert!(swaps <= 1, "{swaps} swaps over six stationary streams");
}

/// Until the first alternate grows, the tree is the plain one: the same
/// reads to the bit, and the same nodes.
#[test]
fn before_any_alternate_the_tree_is_the_plain_one() {
    let rows = flip_stream(9, 2_500, 4, usize::MAX, 0.1);
    let mut plain = HoeffdingTreeClassifier::new(cfg(4, None)).unwrap();
    let mut adapt =
        HoeffdingTreeClassifier::new(cfg(4, Some(AlternateCfg::with_share(0.25)))).unwrap();
    for (x, y) in &rows {
        let a = adapt.step(x, &[Some(*y)], 1.0, 1.0);
        let p = plain.step(x, &[Some(*y)], 1.0, 1.0);
        if adapt.alternate_counts().0 > 0 {
            break;
        }
        assert_eq!(a.pred.len(), p.pred.len());
        for (u, v) in a.pred.iter().zip(&p.pred) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
        assert_eq!(adapt.leaves, plain.leaves);
        assert_eq!(adapt.branches, plain.branches);
    }
}

/// Under tight caps, every row keeps the alternates within their share and
/// the tree within its cap, and the state's shape holds.
#[test]
fn the_share_and_the_cap_hold_on_every_row() {
    for (cap, share, k) in [(6_000u64, 0.3, 3usize), (12_000, 0.2, 5), (40_000, 0.5, 4)] {
        let mut c = cfg(k, Some(AlternateCfg::with_share(share)));
        c.max_state_bytes = Some(cap);
        c.grace_period = 50.0;
        let mut m = HoeffdingTreeClassifier::new(c).unwrap();
        let mut rng = SplitMix64::new(cap);
        for i in 0..12_000usize {
            let x: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
            // A new concept every 2,000 rows.
            let y = match (i / 2_000) % 3 {
                0 => x[0] > 0.5,
                1 => x[1] < 0.3 || x[0] < 0.2,
                _ => x[0] + x[2 % k] < 0.8,
            };
            let w = 0.5 + rng.uniform();
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, w);
            assert!(
                m.reserved_bytes() <= cap,
                "row {i}: {} > {cap}",
                m.reserved_bytes()
            );
            assert!(
                m.alternate_bytes() <= (share * cap as f64) as u64,
                "row {i}: alternates {} past their share",
                m.alternate_bytes()
            );
            assert!(m.has_shape(), "row {i}");
        }
        assert!(m.alternate_counts().0 >= 1, "cap {cap}: no alternate grew");
    }
}

/// A save and load at every row continues to the bit, alternates included.
#[test]
fn a_save_and_load_at_every_row_continues_to_the_bit() {
    let rows = flip_stream(4, 5_000, 3, 1_500, 0.05);
    let mut whole =
        HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut reloaded = whole.clone();
    for (i, (x, y)) in rows.iter().enumerate() {
        let a = whole.step(x, &[Some(*y)], 1.0, 1.0);
        let state = reloaded.state();
        let bytes = rmp_serde::to_vec_named(&state).unwrap();
        let back: State = rmp_serde::from_slice(&bytes).unwrap();
        reloaded = HoeffdingTreeClassifier::restore(&back).unwrap();
        let b = reloaded.step(x, &[Some(*y)], 1.0, 1.0);
        for (u, v) in a.pred.iter().zip(&b.pred) {
            assert_eq!(u.to_bits(), v.to_bits(), "row {i}");
        }
    }
    assert_eq!(whole, reloaded);
    assert!(
        whole.alternate_counts().1 >= 1,
        "{:?}",
        whole.alternate_counts()
    );
}

/// A zero-weight row is read and teaches nothing: no watch, race or
/// alternate moves.
#[test]
fn a_zero_weight_row_teaches_the_alternates_nothing() {
    let rows = flip_stream(5, 5_000, 3, 1_500, 0.05);
    let mut m = HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut seen_alt = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        seen_alt |= m.n_live_alternates() > 0;
        let before = m.clone();
        m.step(x, &[Some(1.0 - *y)], 1.0, 0.0);
        assert_eq!(m, before);
    }
    assert!(seen_alt);
}

/// A cap too small for an alternate's first leaf within the share is
/// refused, as are settings out of range.
#[test]
fn a_share_that_holds_no_leaf_is_refused() {
    let mut c = cfg(10, Some(AlternateCfg::with_share(0.01)));
    c.max_state_bytes = Some(20_000);
    let err = HoeffdingTreeClassifier::new(c).unwrap_err();
    assert!(err.contains("alternate_share"), "{err}");
    let mut c = cfg(3, Some(AlternateCfg::with_share(0.25)));
    c.alternates.as_mut().unwrap().switch_significance = 1.0;
    assert!(HoeffdingTreeClassifier::new(c).is_err());
}

/// Shrinking the cap past what the alternates' share holds drops them.
#[test]
fn shrinking_the_cap_drops_the_alternates() {
    let rows = flip_stream(6, 4_000, 3, 1_500, 0.05);
    let mut m = HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut shrunk = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if m.n_live_alternates() > 0 {
            // A cap whose quarter is half what the alternates hold.
            let cap = 2 * m.alternate_bytes();
            m.shrink_to_cap(Some(cap));
            assert_eq!(m.n_live_alternates(), 0);
            assert_eq!(m.alternate_bytes(), 0);
            assert!(m.has_shape() || m.reserved_bytes() > cap);
            shrunk = true;
            break;
        }
    }
    assert!(shrunk, "no alternate grew");
}
