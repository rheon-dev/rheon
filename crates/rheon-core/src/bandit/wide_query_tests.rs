//! A score at a query so far from the history that an unpulled arm's width
//! overflows: the pooled features spread over `1e-150`, a `ridge` of
//! `1.7e-116` and a query of `1e100` put the unpulled arm's `t = R⁻ᵀz` at
//! about `(8e57, 1.5e308, 1.5e308)`, every entry finite and `‖t‖` not. So the
//! width and its bound are both infinite, and a score must not read them
//! where the definition does not: at `alpha = 0` the score is the arm's mean,
//! and a Thompson draw `mean + alpha σ̂ t'n` is finite wherever `t'n` is.

use super::*;
use crate::oracle;

const SPREAD: f64 = 1e-150;
const FAR: f64 = 1e100;
const RIDGE: f64 = 1.7e-116;
const NOISE: [f64; 12] = [
    0.11, -0.23, 0.05, 0.17, -0.08, 0.02, -0.14, 0.21, -0.03, 0.09, -0.19, 0.06,
];

/// The two indicators of row `i`: a balanced design, three rows a cell.
fn cell(i: usize) -> [f64; 2] {
    [(i % 2) as f64, (i / 2 % 2) as f64]
}

fn reward(i: usize) -> f64 {
    let [a, b] = cell(i);
    1.0 + 2.0 * a + 3.0 * b + NOISE[i]
}

/// Arm 0 taught the twelve rows, arm 1 nothing.
fn taught(policy: BanditPolicy, alpha: f64, seed: u64) -> Bandit {
    let mut b = Bandit::new(BanditCfg {
        n_features: 2,
        n_arms: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        policy,
        alpha,
        epsilon: 0.1,
        ridge: RIDGE,
        min_weight: 0.0,
        seed,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: false,
        scale_free: true,
        confidence: None,
    })
    .unwrap();
    for i in 0..12 {
        let x = cell(i).map(|v| v * SPREAD);
        b.step(&x, &[Some(reward(i)), Some(0.0)], 1.0, 1.0);
    }
    b
}

/// The definition, from the least-squares fit of the twelve rewards on the
/// indicators (the ridge is nothing beside twelve rows): arm 0's mean at the
/// far query, arm 1's mean (the pooled mean reward), `σ̂² = RSS / (12 − 3)`,
/// and arm 1's `t = z / √ridge`, `z` the query standardised by the pooled
/// mean and spread.
fn by_hand() -> (f64, f64, f64, [f64; 3]) {
    let mut gram = [0.0; 9];
    let mut rhs = [0.0; 3];
    for i in 0..12 {
        let [a, b] = cell(i);
        let z = [1.0, a, b];
        for r in 0..3 {
            rhs[r] += z[r] * reward(i);
            for c in 0..3 {
                gram[3 * r + c] += z[r] * z[c];
            }
        }
    }
    let beta = oracle::solve(&gram, &rhs);
    let rss: f64 = (0..12)
        .map(|i| {
            let [a, b] = cell(i);
            (reward(i) - beta[0] - beta[1] * a - beta[2] * b).powi(2)
        })
        .sum();
    let u = FAR / SPREAD;
    let mean0 = beta[0] + beta[1] * u + beta[2] * u;
    let mean1 = (0..12).map(reward).sum::<f64>() / 12.0;
    // Each indicator has mean 1/2 and spread 1/2.
    let z = (FAR - 0.5 * SPREAD) / (0.5 * SPREAD);
    let t = [1.0, z, z].map(|v| v / RIDGE.sqrt());
    (mean0, mean1, (rss / 9.0).sqrt(), t)
}

/// `t'n` of arm 1's draw at row 12: arm 0 takes the first three normals,
/// arm 1 the next three.
fn draw(seed: u64, t: [f64; 3]) -> f64 {
    let stream = DrawStream::new(seed, 0, 0);
    let mut reader = stream.reader(LANE_POLICY_NORMAL, 12, 0);
    for _ in 0..3 {
        reader.next_normal();
    }
    t.iter().fold(0.0, |s, &v| s + v * reader.next_normal())
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs()
}

/// At `alpha = 0` a score is the arm's mean, whatever the width: no term is
/// added, so an infinite width or draw reaches no score.
#[test]
fn a_score_at_alpha_zero_is_the_mean_under_an_infinite_width() {
    let (mean0, mean1, _, t) = by_hand();
    assert!(t.iter().all(|v| v.is_finite()) && norm(&t).is_infinite());
    let x = [FAR, FAR];
    let mut infinite_draws = 0;
    for policy in [BanditPolicy::Linucb, BanditPolicy::Lints] {
        for seed in 0..16 {
            infinite_draws += usize::from(!draw(seed, t).is_finite());
            let p = taught(policy, 0.0, seed).predict(&x, 0.0).pred;
            assert!(close(p[2], mean0), "{policy:?}: {} {mean0}", p[2]);
            assert!(close(p[3], mean1), "{policy:?}: {} {mean1}", p[3]);
            assert_eq!((p[0], p[1]), (0.0, p[2]), "{policy:?}");
        }
    }
    assert!(
        infinite_draws > 0,
        "no seed's draw overflows, so no seed reaches it"
    );
}

/// A width equal to its bound is not past it, so a draw is not rescaled
/// there, infinite as both are: the score is `mean + alpha σ̂ t'n`.
#[test]
fn a_draw_at_a_width_equal_to_its_bound_is_not_rescaled() {
    let (mean0, mean1, sigma, t) = by_hand();
    let alpha = 1e-10;
    let x = [FAR, FAR];
    let mut finite_draws = 0;
    for seed in 0..16 {
        let dot = draw(seed, t);
        if !dot.is_finite() {
            continue;
        }
        finite_draws += 1;
        let p = taught(BanditPolicy::Lints, alpha, seed)
            .predict(&x, 0.0)
            .pred;
        let want = mean1 + alpha * sigma * dot;
        assert!(close(p[3], want), "seed {seed}: {} {want}", p[3]);
        // Arm 0's own term, `alpha σ̂ ‖t‖` of a few parts in `1e11`, is
        // under the tolerance beside its mean.
        assert!(close(p[2], mean0), "seed {seed}: {} {mean0}", p[2]);
    }
    assert!(finite_draws > 0, "every seed's draw overflows");
}
