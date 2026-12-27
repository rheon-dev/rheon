//! A step that is not finite is undone, and is then no step: the prior's pull
//! keeps the decay since the last step taken (PLAN 1105), as it does after a
//! step whose factorization fails.

use super::*;

/// One feature about `1e-100` in size and three classes, 200 rows at a
/// half-life of 2 rows; the model, once its start is over.
fn started(ridge: f64, weight: f64) -> Multinomial {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ridge,
        decay: Decay::Halflife(2.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..200usize {
        let z = ((i * 7919) % 199) as f64 / 99.0 - 1.0;
        let c = if i.is_multiple_of(5) {
            1
        } else if z > 0.0 {
            2
        } else {
            0
        };
        m.step(&[1e-100 * z], &[Some(c as f64)], 1.0, weight);
    }
    m
}

/// At weights of `1e50` a feature that goes from `1e-100` to `1e100` gives a
/// step past the largest double, whose factor stood. The row leaves the
/// model as one whose factor fails does. At weights of 1 the same row's step
/// is taken, and the pull starts again.
#[test]
fn an_undone_step_keeps_the_prior_s_pull() {
    let kept = 1.0 - Decay::Halflife(2.0).factor_at_run_time(1.0);
    for (weight, undone) in [(1e50, true), (1.0, false)] {
        let mut m = started(1.0, weight);
        assert!(m.started() && m.pull == 0.0);
        let mut failing = m.clone();
        failing.work.hook.factor_fails = true;
        let (at, failures) = (m.params.clone(), m.solve_failures);
        for model in [&mut m, &mut failing] {
            model.step(&[1e100], &[Some(2.0)], 1.0, weight);
        }
        assert!(m.work.read_ok, "the factor stood");
        assert_eq!(failing.pull, kept);
        assert_eq!(m.solve_failures - failures, u64::from(undone));
        if undone {
            assert_eq!(m.params, at);
            assert_eq!(m.pull, kept);
            assert!(m == failing, "the two ways a row gives no step agree");
        } else {
            assert_ne!(m.params, at);
            assert_eq!(m.pull, 0.0);
        }
    }
}
