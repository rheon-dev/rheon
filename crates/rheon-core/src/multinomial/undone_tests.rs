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
        let c = if i % 5 == 0 {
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

#[test]
fn an_undone_step_keeps_the_prior_s_pull() {
    let lam = 0.5f64.powf(0.5);
    let mut seen = 0;
    for ridge in [1.0, 1e-3, 1e-10, 1e-20] {
        for weight in [1.0, 1e50] {
            for jump in [1e10, 1e50, 1e100] {
                let mut m = started(ridge, weight);
                println!("CASE {ridge:e} {weight:e} {jump:e} started {}", m.started());
                if !m.started() || m.pull != 0.0 {
                    continue;
                }
                let mut failing = m.clone();
                failing.work.hook.factor_fails = true;
                let (at, failures) = (m.params.clone(), m.solve_failures);
                m.step(&[jump], &[Some(2.0)], 1.0, weight);
                println!(
                    "  failures {} read_ok {} pull {}",
                    m.solve_failures - failures,
                    m.work.read_ok,
                    m.pull
                );
                // The factor stood and the step did not.
                if m.solve_failures == failures || !m.work.read_ok {
                    continue;
                }
                seen += 1;
                assert_eq!(m.params, at);
                assert_eq!(m.pull, 1.0 - lam, "{ridge:e} {weight:e} {jump:e}");
                failing.step(&[jump], &[Some(2.0)], 1.0, weight);
                assert!(m == failing, "the two ways a row gives no step agree");
            }
        }
    }
    assert!(seen > 0);
}
