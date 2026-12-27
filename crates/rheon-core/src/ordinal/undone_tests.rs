//! A row that gives no step, its factor failed or its step not finite, is no
//! step: the prior's pull keeps the decay since the last step taken
//! (PLAN 1115).

use super::*;

const HALF_LIFE: f64 = 2.0;

/// Row `i` of the stream: a feature of size `size`, and its class.
fn row(i: usize, size: f64) -> (f64, f64) {
    let z = ((i * 7919) % 199) as f64 / 99.0 - 1.0;
    let c = if i.is_multiple_of(5) {
        1.0
    } else if z > 0.0 {
        2.0
    } else {
        0.0
    };
    (size * z, c)
}

/// The model after 200 rows of weight `weight`, its start over, at the
/// default ridge.
fn started(link: OrdinalLink, size: f64, weight: f64) -> Ordinal {
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 1,
        n_classes: 3,
        link,
        decay: Decay::Halflife(HALF_LIFE),
        ..OrdinalCfg::default()
    })
    .unwrap();
    for i in 0..200 {
        let (x, c) = row(i, size);
        m.step(&[x], &[Some(c)], 1.0, weight);
    }
    assert!(m.start.done && m.pull == 0.0, "{link:?}");
    m
}

/// The row, taken by the model and by one whose factor is made to fail: what
/// it leaves, and whether the model's own factor stood.
fn both(m: &mut Ordinal, x: f64, c: f64, weight: f64) -> (Ordinal, bool) {
    let mut never = m.clone();
    never.work.hook.factor_fails = true;
    for model in [&mut *m, &mut never] {
        model.step(&[x], &[Some(c)], 1.0, weight);
    }
    (never, m.work.read_ok)
}

/// At weights of `1e50` a feature that goes from `1e-100` to `1e100` gives a
/// step past the largest double, whose factor stood. At weights of 1 the
/// same row's step is taken, and the pull starts again.
#[test]
fn an_undone_step_keeps_the_prior_s_pull() {
    let kept = 1.0 - Decay::Halflife(HALF_LIFE).factor_at_run_time(1.0);
    for link in [OrdinalLink::Logit, OrdinalLink::Probit] {
        for (weight, undone) in [(1e50, true), (1.0, false)] {
            let mut m = started(link, 1e-100, weight);
            let (at, failures) = (m.params.clone(), m.solve_failures);
            let (never, stood) = both(&mut m, 1e100, 2.0, weight);
            let what = format!("{link:?} {weight:e}");
            assert!(stood, "{what}: the factor stood");
            assert_eq!(m.solve_failures - failures, u64::from(undone), "{what}");
            assert_eq!(never.pull, kept, "{what}");
            if undone {
                assert_eq!(m.params, at, "{what}");
                assert_eq!(m.pull, kept, "{what}");
                assert!(m == never, "{what}: the two ways to no step agree");
            } else {
                assert_ne!(m.params, at, "{what}");
                assert_eq!(m.pull, 0.0, "{what}");
            }
        }
    }
}

fn rnd(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// At a ridge of `1e-14`, after one row of `1e16` times the others' weight,
/// the matrix of the rows after it has no factor. Each such row in turn adds
/// its decay to the pull, and the first step taken after them starts it
/// again.
#[test]
fn a_failed_factor_keeps_the_prior_s_pull() {
    let lam = Decay::Halflife(HALF_LIFE).factor_at_run_time(1.0);
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ] {
        let mut m = Ordinal::new(OrdinalCfg {
            n_features: 1,
            n_classes: 3,
            link,
            ridge: 1e-14,
            decay: Decay::Halflife(HALF_LIFE),
            ..OrdinalCfg::default()
        })
        .unwrap();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let (mut pull, mut failed, mut taken_after) = (0.0, 0, false);
        for i in 0..400 {
            let x = 2.0 * rnd(&mut s) - 1.0;
            let z = x + rnd(&mut s) - 0.5;
            let c = 1.0 + f64::from(z > 0.4) - f64::from(z < -0.4);
            let what = format!("{link:?} row {i}");
            if i < 200 {
                m.step(&[x], &[Some(c)], 1.0, 1.0);
                continue;
            }
            if i == 200 {
                assert!(m.start.done && m.pull == 0.0, "{what}");
            }
            let weight = if i == 200 { 1e16 } else { 1.0 };
            let (at, failures) = (m.params.clone(), m.solve_failures);
            let (never, stood) = both(&mut m, x, c, weight);
            assert!(m.start.done, "{what}: it did not start again");
            pull = lam * pull + (1.0 - lam);
            assert_eq!(never.pull, pull, "{what}");
            if stood {
                assert_eq!(m.solve_failures, failures, "{what}");
                assert_eq!(m.pull, 0.0, "{what}");
                pull = 0.0;
                taken_after = failed > 1;
            } else {
                assert_eq!(m.solve_failures, failures + 1, "{what}");
                assert_eq!(m.params, at, "{what}");
                assert_eq!(m.pull, pull, "{what}");
                assert!(m == never, "{what}: a step never tried");
                failed += 1;
            }
            if taken_after {
                break;
            }
        }
        assert!(taken_after, "{link:?}: {failed} rows failed");
    }
}
