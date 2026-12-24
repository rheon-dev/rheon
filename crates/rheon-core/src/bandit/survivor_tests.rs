//! What the bandit does at the edges of its arithmetic: a weight decayed to
//! the edge of the normal doubles, and a row learned late.

use super::*;

/// An arm's decayed weight counts while it is a normal double and is
/// forgotten once it is below the smallest one. A forgotten arm is as one
/// never pulled: with the noise scale not yet identified, the arms are pulled
/// in turn, least learned weight first, ties to the lowest index.
///
/// One row of weight 1 teaches arm 0, then the row's age under a half-life of
/// 1 is exactly 1022 halvings (the smallest normal double) and then 1023
/// (below it). At the first, arm 0 still outweighs the never-pulled arm 1, so
/// arm 1 is pulled; at the second both weigh nothing and arm 0 is.
#[test]
fn an_arm_weight_below_the_smallest_normal_double_is_forgotten() {
    let mut b = Bandit::new(BanditCfg {
        n_features: 1,
        n_arms: 2,
        fit_intercept: true,
        decay: Decay::Halflife(1.0),
        policy: BanditPolicy::Linucb,
        alpha: 1.0,
        epsilon: 0.0,
        ridge: 1.0,
        min_weight: 0.0,
        seed: 0,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: false,
        scale_free: true,
        confidence: None,
    })
    .unwrap();
    b.step(&[0.5], &[Some(2.0), Some(0.0)], 0.0, 1.0);
    let at_smallest_normal = b.predict(&[0.5], 1022.0);
    assert_eq!(at_smallest_normal.pred[0], 1.0);
    let below_it = b.predict(&[0.5], 1023.0);
    assert_eq!(below_it.pred[0], 0.0);
}

fn late_cfg() -> BanditCfg {
    BanditCfg {
        n_features: 2,
        n_arms: 2,
        fit_intercept: true,
        decay: Decay::Halflife(1.0),
        policy: BanditPolicy::Linucb,
        alpha: 0.5,
        epsilon: 0.0,
        ridge: 1.0,
        min_weight: 0.0,
        seed: 3,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: false,
        scale_free: true,
        confidence: None,
    }
}

/// A first row learned late, its weight `a` times its own `w` for an age `a`,
/// is the same row learned in place at weight `w` and then aged by `a`: the
/// mean weight reads it at `w`, not at the decayed `a w`, so its arm counts
/// for `a` of a row in both. Every score from there on is the same.
#[test]
fn a_late_first_row_is_the_prompt_row_aged() {
    for (own, halvings) in [(3.0, 1), (8.0, 2), (1.0, 1)] {
        let age = 0.5f64.powi(halvings);
        let mut late = Bandit::new(late_cfg()).unwrap();
        late.hold_row_age(age);
        late.step(&[0.5, -1.0], &[Some(2.0), Some(0.0)], 0.0, own * age);
        let mut prompt = Bandit::new(late_cfg()).unwrap();
        prompt.step(&[0.5, -1.0], &[Some(2.0), Some(0.0)], 0.0, own);
        prompt.step(&[0.5, -1.0], &[None, None], f64::from(halvings), 1.0);
        // The same rows on from there: the pooled mean weight, the arm
        // weights and the sums agree, so the choices and scores do.
        for (x, r, arm) in [
            ([1.0, 0.25], 1.0, 1.0),
            ([-0.5, 0.75], 3.0, 0.0),
            ([0.25, 0.5], 0.5, 1.0),
        ] {
            let y = [Some(r), Some(arm)];
            let (p, q) = (
                late.step(&x, &y, 1.0, own),
                prompt.step(&x, &y, 1.0, own),
            );
            for (p, q) in p.pred.iter().zip(&q.pred) {
                assert!(
                    (p - q).abs() <= 1e-12 * q.abs().max(1.0),
                    "own {own}, age {age}: {p} {q}"
                );
            }
        }
        for (p, q) in late.coefficients().iter().zip(prompt.coefficients()) {
            for (p, q) in p.iter().zip(&q) {
                assert!(
                    (p - q).abs() <= 1e-12 * q.abs().max(1.0),
                    "own {own}, age {age}: coefficient {p} {q}"
                );
            }
        }
    }
}

/// An age is the decay a late row has taken, above 0 and under 1. One outside
/// that range is a row in its place: the step is the same to the byte as
/// without it, on the first row and on a later one.
#[test]
fn an_age_outside_zero_to_one_is_a_row_in_its_place() {
    let bytes = |b: &Bandit| rmp_serde::to_vec_named(&b.state()).unwrap();
    for bad in [0.0, -0.5, 1.5, 2.0, f64::INFINITY, f64::NAN] {
        let mut held = Bandit::new(late_cfg()).unwrap();
        let mut plain = Bandit::new(late_cfg()).unwrap();
        for (i, w) in [3.0, 5.0, 0.25].into_iter().enumerate() {
            let x = [i as f64, 1.0 - i as f64];
            let y = [Some(1.0 + i as f64), Some((i % 2) as f64)];
            held.hold_row_age(bad);
            held.step(&x, &y, 1.0, w);
            plain.step(&x, &y, 1.0, w);
            assert_eq!(bytes(&held), bytes(&plain), "age {bad}, row {i}");
        }
    }
}
