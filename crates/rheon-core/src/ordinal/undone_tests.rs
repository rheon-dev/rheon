//! A row that gives no step, its factor failed or its step not finite, is no
//! step: the prior's pull keeps the decay since the last step taken
//! (PLAN 1115).

use super::*;

const HALF_LIFE: f64 = 2.0;

/// Row `i` of the stream: a feature of size `size`, and its class.
fn row(i: usize, size: f64) -> (f64, f64) {
    let z = ((i * 7919) % 199) as f64 / 99.0 - 1.0;
    let c = if i % 5 == 0 {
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
    let kept = 1.0 - 0.5f64.powf(1.0 / HALF_LIFE);
    for link in [OrdinalLink::Logit, OrdinalLink::Probit] {
        for (weight, undone) in [(1e50, true), (1.0, false)] {
            let mut m = started(link, 1e-100, weight);
            let (at, failures) = (m.params.clone(), m.solve_failures);
            let (never, stood) = both(&mut m, 1e100, 2.0, weight);
            let what = format!("{link:?} {weight:e}");
            println!(
                "CASE {what} stood {stood} failures {} pull {} never {}",
                m.solve_failures - failures,
                m.pull,
                never.pull
            );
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

/// After one row of `1e24` times the others' weight the matrix of a later
/// row has no factor. Each such row in turn adds its decay to the pull, and
/// the first step taken after them starts it again.
#[test]
fn a_failed_factor_keeps_the_prior_s_pull() {
    let lam = 0.5f64.powf(1.0 / HALF_LIFE);
    let mut m = started(OrdinalLink::Cloglog, 1.0, 1.0);
    m.step(&[-0.85], &[Some(0.0)], 1.0, 1e24);
    let (mut pull, mut failed, mut taken_after) = (m.pull, 0, 0);
    println!(
        "heavy failures {} pull {pull} installed {}",
        m.solve_failures, m.start.installed
    );
    for i in 200..500 {
        let (x, c) = row(i, 1.0);
        let (at, failures) = (m.params.clone(), m.solve_failures);
        let (never, stood) = both(&mut m, x, c, 1.0);
        assert!(m.start.installed, "row {i}: no restart");
        println!(
            "ROW {i} stood {stood} failures {} pull {}",
            m.solve_failures - failures,
            m.pull
        );
        pull = lam * pull + (1.0 - lam);
        if stood {
            assert_eq!(m.solve_failures, failures, "row {i}");
            assert_eq!(m.pull, 0.0, "row {i}");
            taken_after += usize::from(failed > 0);
            pull = 0.0;
        } else {
            assert_eq!(m.solve_failures, failures + 1, "row {i}");
            assert_eq!(m.params, at, "row {i}");
            assert_eq!(m.pull, pull, "row {i}");
            assert!(m == never, "row {i}: a step never tried");
            failed += 1;
        }
        if taken_after > 0 {
            break;
        }
    }
    assert!(failed > 1 && taken_after > 0, "{failed} {taken_after}");
}

#[test]
fn scratch_scan() {
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ] {
        for e in [12, 15, 16, 18, 20, 24, 30, 40, 60, 90] {
            let (mut hit, mut rows, mut back, mut first) = (0, 0, 0, None);
            for warm in 0..15 {
                for hx in [-0.85, -0.3, 0.05, 0.5, 0.9] {
                    for hc in [0.0, 1.0, 2.0] {
                        let mut m = started(link, 1.0, 1.0);
                        for i in 200..200 + warm {
                            let (x, c) = row(i, 1.0);
                            m.step(&[x], &[Some(c)], 1.0, 1.0);
                        }
                        m.step(&[hx], &[Some(hc)], 1.0, 10f64.powi(e));
                        let mut n = 0;
                        for i in 200 + warm..320 + warm {
                            let (x, c) = row(i, 1.0);
                            let f = m.solve_failures;
                            m.step(&[x], &[Some(c)], 1.0, 1.0);
                            if m.solve_failures > f && m.start.installed && !m.work.read_ok {
                                n += 1;
                                first.get_or_insert((warm, hx, hc, i));
                            } else if n > 0 && m.work.read_ok && m.solve_failures == f {
                                back += 1;
                                break;
                            }
                        }
                        hit += usize::from(n > 0);
                        rows += n;
                    }
                }
            }
            println!(
                "SCAN {link:?} 1e{e}: {hit} of 225, {rows} rows, {back} taken after, first {first:?}"
            );
        }
    }
}
