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

/// Each row in turn whose factor fails adds its decay to the pull and leaves
/// the fit, and the first step taken after them starts it again.
#[test]
fn a_failed_factor_keeps_the_prior_s_pull() {
    let lam = Decay::Halflife(HALF_LIFE).factor_at_run_time(1.0);
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ] {
        let mut m = started(link, 1.0, 1.0);
        let (at, failures) = (m.params.clone(), m.solve_failures);
        let mut pull = 0.0;
        for n in 1..=4 {
            let (x, c) = row(200 + n, 1.0);
            m.work.hook.factor_fails = true;
            m.step(&[x], &[Some(c)], 1.0, 1.0);
            pull = lam * pull + (1.0 - lam);
            assert_eq!(m.pull, pull, "{link:?} row {n}");
            assert_eq!(m.params, at, "{link:?} row {n}");
            assert_eq!(m.solve_failures, failures + n as u64, "{link:?} row {n}");
        }
        m.work.hook.factor_fails = false;
        let (x, c) = row(205, 1.0);
        m.step(&[x], &[Some(c)], 1.0, 1.0);
        assert_ne!(m.params, at, "{link:?}");
        assert_eq!((m.pull, m.solve_failures), (0.0, failures + 4), "{link:?}");
    }
}

/// One row of `1e16` times the others' weight leaves the feature no spread
/// but its own rounding. At a ridge of `1e-14` the steps after it had no
/// factor about 0; the reference moves to that row, whose own step has none, and
/// leaves what a step never tried leaves. Every later step is solved.
#[test]
fn a_row_that_outweighs_the_rest_stops_no_step() {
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
        for i in 0..400 {
            let (x, c) = row(i, 1.0);
            if i == 200 {
                let (never, stood) = both(&mut m, x, c, 1e16);
                assert!(!stood && !m.about.is_empty(), "{link:?}");
                assert_eq!(m.solve_failures, 1, "{link:?}");
                assert!(m == never, "{link:?}: a step never tried");
                continue;
            }
            m.step(&[x], &[Some(c)], 1.0, 1.0);
        }
        assert_eq!(m.solve_failures, 1, "{link:?}");
        assert!(m.start.done, "{link:?}");
    }
}
