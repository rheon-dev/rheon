//! What the solve does on the way to its answer, which the answer does not
//! show: how many systems each exact step may solve, and the penalties a
//! window's first one is walked to through.

use super::record_tests::{FACE_STEPS, WALKED};
use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// An exact step solves one system while the descent is in the first quarter
/// of its sweeps, and from there each step twice as many as the one before,
/// no more than there are features.
#[test]
fn a_step_solves_twice_as_many_systems_past_a_quarter_of_the_sweeps() {
    const K: usize = 12;
    let max_iter = 40;
    let c: Vec<f64> = (0..K * K)
        .map(|i| if i % (K + 1) == 0 { 1.0 } else { 0.999 })
        .collect();
    let mut s = 3;
    let d: Vec<f64> = (0..K).map(|_| lcg(&mut s)).collect();
    let mut b = vec![0.0; K];
    FACE_STEPS.set(Some(Vec::new()));
    // A negative limit settles no sweep that moves anything, so the steps go
    // on to the last sweep.
    descend(
        &c,
        K,
        &d,
        &[1.0; K],
        (1e-3, 0.0),
        false,
        &mut b,
        max_iter,
        -1.0,
        true,
        &mut Support::default(),
    );
    let steps = FACE_STEPS.take().unwrap();
    let mut want = 1;
    let (mut early, mut late) = (0, 0);
    for &(sweep, systems) in &steps {
        if sweep >= max_iter / 4 {
            want = (2 * want).min(K as u32);
            late += 1;
        } else {
            early += 1;
        }
        assert_eq!(systems, want, "sweep {sweep} of {steps:?}");
    }
    assert!(early >= 2 && late >= 5 && want == K as u32, "{steps:?}");
}

/// Under a window, a problem with many solutions reaches its first penalty by
/// way of larger ones, each of the path's own mix of l1 and l2.
#[test]
fn a_walk_is_through_penalties_of_the_paths_own_mix() {
    let c = LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        lasso_path: vec![1e-9],
        l1_ratio: 0.5,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: Some(8.0),
        window_every: None,
        max_rows_between_snapshots: None,
        target_gaps: TargetGaps::OwnRows,
        max_iter: 100,
        tol: 1e-9,
        positive: false,
    };
    let mut m = Lasso::new(c).unwrap();
    WALKED.set(Some(Vec::new()));
    let mut s = 4;
    for t in 0..20 {
        let x = lcg(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        // The second feature repeats the first: many solutions.
        m.step(&[x, x], &[Some(x + 0.1 * lcg(&mut s))], d, 1.0);
    }
    m.solve();
    let walked = WALKED.take().unwrap();
    assert!(walked.len() > 20, "{}", walked.len());
    for (l1, l2) in walked {
        // At a ratio of a half the two parts are one number.
        assert_eq!(l1, l2);
    }
}

/// The walk's least penalty is the settling limit, or the doubles' spacing at
/// the penalty where every slope vanishes, whichever is more; a first penalty
/// that is not under it is walked to from three times itself.
#[test]
fn the_walk_starts_at_three_times_a_penalty_that_is_not_under_its_least() {
    let of = |l1: f64, vanishes: f64, limit: f64| {
        let mut out = Vec::new();
        walk::points(l1, vanishes, limit, &mut out);
        out
    };
    for vanishes in [0.25, 4.0] {
        assert_eq!(of(0.0, vanishes, 0.0)[0], f64::EPSILON * vanishes);
    }
    let least = 1e-10;
    assert_eq!(of(least, 1.0, least)[0], 3.0 * least);
    assert_eq!(of(least.next_down(), 1.0, least)[0], least);
}
