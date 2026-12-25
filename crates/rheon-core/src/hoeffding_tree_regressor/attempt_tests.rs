//! What a split attempt reads and leaves behind.

use super::*;
use crate::OnlineModel;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// Mean leaves, so that nothing but the observers and the schedule is in play.
fn cfg(n_features: usize, grace_period: f64) -> HoeffdingTreeRegressorCfg {
    HoeffdingTreeRegressorCfg {
        n_features,
        grace_period,
        leaf_prediction: RegLeafPrediction::Mean,
        ..Default::default()
    }
}

/// Two features that are one: the runner-up's merit is the best's, their
/// ratio 1, and only `eps < tau` can choose. Under river's frequency weights
/// `eps = sqrt(ln(1/delta) / (2 n))` with `n` the weight the observers saw:
/// 0.284 at 100 rows and `delta = 1e-7`.
#[test]
fn a_tie_between_features_is_split_at_hoeffdings_bound() {
    for (tau, split) in [(0.3, true), (0.1, false)] {
        let mut c = cfg(2, 100.0);
        c.merit_preprune = false;
        c.delta = 1e-7;
        c.tau = tau;
        c.max_depth = Some(1);
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        let mut s = 3u64;
        for i in 0..100 {
            let x = f64::from(i % 10) / 10.0;
            let y = f64::from(u8::from(x >= 0.5)) + 0.1 * lcg(&mut s);
            m.step(&[x, x], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.n_leaves(0), if split { 2 } else { 1 }, "tau {tau}");
    }
}

/// The two sides must differ over every cut scored: with ten distinct values
/// there are nine, and the best cut's `p`, Student's pooled two-sample test
/// computed here from the rows, is held to `delta / 9`.
#[test]
fn the_level_is_shared_among_the_cuts_scored() {
    let rows: Vec<(f64, f64)> = {
        let mut s = 11u64;
        (0..200)
            .map(|i| {
                let x = f64::from(i % 10);
                let y = 0.5 * f64::from(u8::from(x >= 5.0)) + lcg(&mut s) + lcg(&mut s) - 1.0;
                (x, y)
            })
            .collect()
    };
    // At unit weights the cut of the greatest variance reduction is the cut
    // of the greatest `t^2`.
    let t2 = (1..10)
        .map(|cut| {
            let side = |low: bool| {
                let ys: Vec<f64> = rows
                    .iter()
                    .filter(|(x, _)| (*x < f64::from(cut)) == low)
                    .map(|r| r.1)
                    .collect();
                let n = ys.len() as f64;
                let mean = ys.iter().sum::<f64>() / n;
                let ss = ys.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>();
                (n, mean, ss)
            };
            let ((nl, ml, sl), (nr, mr, sr)) = (side(true), side(false));
            nl * nr / (nl + nr) * (ml - mr) * (ml - mr) / ((sl + sr) / (nl + nr - 2.0))
        })
        .fold(0.0f64, f64::max);
    let p = 2.0 * crate::special::student_t_sf(libm::sqrt(t2), 198.0);
    assert!(p > 0.0 && 20.0 * p < 1.0, "{p}");
    for (times, split) in [(3.0, false), (20.0, true)] {
        let mut c = cfg(1, 200.0);
        c.delta = times * p;
        c.radius = Some(0.5);
        c.max_depth = Some(1);
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        for &(x, y) in &rows {
            m.step(&[x], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.n_leaves(0), if split { 2 } else { 1 }, "{times} p");
    }
}

/// The radii a split leaves its children, until their first rows, are eight
/// bytes a feature of the tree's state.
#[test]
fn a_childs_pending_radii_are_counted_in_the_state() {
    let c = cfg(2, 50.0);
    let mut m = HoeffdingTreeRegressor::new(c.clone()).unwrap();
    let mut s = 5u64;
    for _ in 0..2000 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = 10.0 * f64::from(u8::from(x[0] > 0.5)) + 0.1 * lcg(&mut s);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if m.n_leaves(0) > 1 {
            break;
        }
    }
    let mut tree = m.trees[0].clone();
    assert_eq!(tree.leaves.len(), 2, "split");
    let held: usize = tree.leaves.iter().map(|l| l.pending_radii.len()).sum();
    assert!(held > 0 && tree.leaves.iter().all(|l| l.obs.is_none()));
    let with = tree.state_bytes(&c);
    for leaf in &mut tree.leaves {
        leaf.pending_radii.clear();
    }
    assert_eq!(with - tree.state_bytes(&c), 8 * held as u64);
}

/// A schedule standing ahead of what the observers hold, which a leaf's own
/// rows cannot make, starts over from what they hold instead of waiting to
/// be caught up.
#[test]
fn a_schedule_ahead_of_the_observers_starts_over() {
    type Ahead = fn(&mut RegLeaf);
    let cases: [(&str, Ahead); 2] = [
        ("weight", |l| l.last_split_attempt = 1e9),
        ("squared weight", |l| l.last_split_attempt_w2 = 1e18),
    ];
    for (what, ahead) in cases {
        let mut c = cfg(1, 50.0);
        c.max_depth = Some(1);
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        ahead(&mut m.trees[0].leaves[0]);
        let mut s = 9u64;
        for _ in 0..600 {
            let x = lcg(&mut s);
            let y = 10.0 * f64::from(u8::from(x > 0.5)) + 0.1 * lcg(&mut s);
            m.step(&[x], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.n_leaves(0), 2, "{what}");
    }
}

/// An attempt freezes the observers' radius, merging their slots, and the
/// schedule then starts from the weight they hold after it, to the bit.
#[test]
fn a_failed_attempt_starts_the_schedule_from_what_the_observers_then_hold() {
    let mut merged = 0;
    for seed in 0..20u64 {
        let mut c = cfg(1, 100.0);
        c.max_slots = 4;
        // A level no noise reaches: every attempt fails.
        c.delta = 1e-12;
        let mut m = HoeffdingTreeRegressor::new(c).unwrap();
        let mut s = seed + 1;
        for _ in 0..400 {
            let (x, y) = (lcg(&mut s), lcg(&mut s));
            let w = 0.1 + lcg(&mut s);
            let before = m.trees[0].leaves[0].last_split_attempt;
            m.step(&[x], &[Some(y)], 1.0, w);
            let leaf = &m.trees[0].leaves[0];
            if leaf.last_split_attempt != before {
                let obs = leaf.obs.as_deref().expect("observers");
                assert_eq!(
                    (leaf.last_split_attempt, leaf.last_split_attempt_w2),
                    obs[0].total_w_w2(),
                    "seed {seed}"
                );
                merged += 1;
            }
        }
        assert_eq!(m.n_leaves(0), 1, "seed {seed}");
    }
    assert!(merged >= 20, "{merged}");
}

/// One tree of river's frequency weights, stepped over `n` rows of `row` to
/// its first split attempt, and whether it split.
fn splits_at_first_attempt(
    n: u32,
    tau: f64,
    delta: f64,
    row: impl Fn(u32) -> (Vec<f64>, f64),
) -> bool {
    let mut c = cfg(row(0).0.len(), f64::from(n));
    c.merit_preprune = false;
    c.tau = tau;
    c.delta = delta;
    c.max_depth = Some(1);
    let mut m = HoeffdingTreeRegressor::new(c).unwrap();
    for i in 0..n {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m.n_leaves(0) == 2
}

/// Both tests of FIMT-DD are strict: with `eps = 1`, which `delta = e^-200`
/// gives at 100 rows, a tie between features is not broken at `tau = 1`, and
/// a runner-up of no merit at all does not pass the ratio's `0 < 1 - eps`.
#[test]
fn a_ratio_or_a_tie_break_exactly_at_its_bound_does_not_split() {
    let delta = libm::exp(-200.0);
    assert_eq!((libm::log(1.0 / delta) / 200.0).sqrt(), 1.0);
    let bit = |i: u32| f64::from(i % 2);
    // The second feature is the first: ratio 1.
    let twins = |i| (vec![bit(i), bit(i)], bit(i));
    assert!(!splits_at_first_attempt(100, 1.0, delta, twins));
    assert!(splits_at_first_attempt(100, 1.5, delta, twins));
    // The second feature has 2 rows on one side, under `min_child_weight`:
    // merit 0, ratio 0.
    let lopsided = |i| (vec![bit(i), f64::from(u8::from(i < 2))], bit(i));
    assert!(!splits_at_first_attempt(100, 0.0, delta, lopsided));
    assert!(splits_at_first_attempt(100, 0.0, 1e-7, lopsided));
}

/// A target that never varies leaves no merit to choose by, whatever the
/// tie-break.
#[test]
fn no_merit_is_no_split() {
    let flat = |i: u32| (vec![f64::from(i % 2), f64::from(i % 3)], 1.0);
    assert!(!splits_at_first_attempt(100, 2.0, 1e-7, flat));
}

/// The pending radii of the two children of a tree's first split.
fn child_radii(n_features: usize, row: impl Fn(&mut u64) -> (Vec<f64>, f64)) -> [Vec<f64>; 2] {
    let mut m = HoeffdingTreeRegressor::new(cfg(n_features, 100.0)).unwrap();
    let mut s = 17u64;
    for _ in 0..2000 {
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if m.n_leaves(0) > 1 {
            break;
        }
    }
    let leaves = &m.trees[0].leaves;
    assert_eq!(leaves.len(), 2, "split");
    [
        leaves[0].pending_radii.clone(),
        leaves[1].pending_radii.clone(),
    ]
}

/// A child is handed a radius for each feature that varied on its side, `0`
/// for one that did not, and no list at all where none did.
#[test]
fn a_child_is_handed_the_radii_of_the_features_that_varied_on_its_side() {
    let step = |x: f64, s: &mut u64| f64::from(u8::from(x > 0.5)) + 0.01 * lcg(s);
    // One continuous feature: each side of it varies.
    for side in child_radii(1, |s| {
        let x = lcg(s);
        (vec![x], step(x, s))
    }) {
        assert!(side.len() == 1 && side[0] > 0.0, "{side:?}");
    }
    // One feature of two values: neither side varies.
    for side in child_radii(1, |s| {
        let x = f64::from(u8::from(lcg(s) > 0.5));
        (vec![x], step(x, s))
    }) {
        assert!(side.is_empty(), "{side:?}");
    }
    // The split feature varies and the other never does.
    for side in child_radii(2, |s| {
        let x = lcg(s);
        (vec![x, 5.0], step(x, s))
    }) {
        assert!(
            side.len() == 2 && side[0] > 0.0 && side[1] == 0.0,
            "{side:?}"
        );
    }
    // Neither of two features varies on a side.
    for side in child_radii(2, |s| {
        let x = f64::from(u8::from(lcg(s) > 0.5));
        (vec![x, 5.0], step(x, s))
    }) {
        assert!(side.is_empty(), "{side:?}");
    }
    // The split feature has two values and the other varies.
    for side in child_radii(2, |s| {
        let x = f64::from(u8::from(lcg(s) > 0.5));
        (vec![x, lcg(s)], step(x, s))
    }) {
        assert!(
            side.len() == 2 && side[0] == 0.0 && side[1] > 0.0,
            "{side:?}"
        );
    }
}
