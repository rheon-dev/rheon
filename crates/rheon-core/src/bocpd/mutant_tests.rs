//! Tests that hold each line of `bocpd` the changed-lines mutation pass found
//! no test for (the survivors of W11's push): a saved state's shape checks one
//! at a time, and the warm-up's byte counts.

use super::tests::{Normals, cfg};
use super::*;
use crate::{ModelState, OnlineModel, Stamp, StateError};

fn warming(d: usize) -> BocpdCfg {
    BocpdCfg {
        prior_mean: None,
        prior_scale: None,
        prior_nu: None,
        ..cfg(d)
    }
}

/// A model after `n` rows of a two-feature stream.
fn stepped(c: BocpdCfg, n: usize) -> Bocpd {
    let mut g = Normals::new(11);
    let mut m = Bocpd::new(c).unwrap();
    for _ in 0..n {
        m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
    }
    m
}

/// The state of `m` after `damage` has touched it, restored.
fn restored(m: &Bocpd, damage: impl FnOnce(&mut Bocpd)) -> Result<Bocpd, StateError> {
    let mut s = m.state();
    let ModelState::Bocpd(inner) = &mut s.model else {
        unreachable!()
    };
    damage(inner);
    Bocpd::restore(&s)
}

fn refused(m: &Bocpd, what: &str, damage: impl FnOnce(&mut Bocpd)) {
    match restored(m, damage) {
        Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
        other => panic!("{what}: {:?}", other.map(|_| ())),
    }
}

fn warm_row() -> WarmRow {
    WarmRow {
        x: vec![0.0, 0.0],
        hazard: None,
        d_clock: 1.0,
        weight: 1.0,
    }
}

/// Each shape check on its own: a state damaged in one way and no other is
/// refused, and undamaged it loads. `||` joins the checks, so a test that
/// damages two at once (as a `logjoint` push beside an empty run list does)
/// cannot tell a check that stopped counting.
#[test]
fn each_shape_check_of_a_saved_state_refuses_alone() {
    let warm = stepped(warming(2), 2);
    let done = stepped(warming(2), 12);
    let span = stepped(
        BocpdCfg {
            warm_clock: Some(1e9),
            ..warming(2)
        },
        2,
    );
    assert!(warm.warming() && !done.warming());
    assert!(!warm.warm.is_empty() && done.warm.is_empty() && done.data_prior.is_some());
    for (name, m) in [("warm", &warm), ("done", &done), ("span", &span)] {
        assert!(restored(m, |_| {}).is_ok(), "{name} loads undamaged");
    }

    refused(&done, "no run", |m| {
        m.runs.clear();
        m.logjoint.clear();
    });
    refused(&done, "a log-joint short", |m| {
        m.logjoint.pop();
    });
    refused(&done, "a run's mean", |m| m.runs[0].mean.push(0.0));
    refused(&done, "a run's scatter", |m| m.runs[0].m2.push(0.0));
    refused(&done, "a run's low mean", |m| m.runs[0].mean_lo.push(0.0));
    refused(&done, "the prior's mean", |m| {
        m.data_prior.as_mut().unwrap().mean.push(0.0);
    });
    refused(&done, "the prior's scale", |m| {
        m.data_prior.as_mut().unwrap().scale.push(0.0);
    });
    refused(&warm, "a warm-up row's width", |m| {
        m.warm[0].x.push(0.0);
    });
    // Rows held after the prior is set.
    refused(&done, "warm rows beside the prior", |m| {
        m.warm.push(warm_row());
    });
    // A full buffer that should have set the prior, on rows (a span's is
    // closed by the clock, not by a count).
    // Under the scale's condition (PLAN 584 M16-6): nine rows of equal
    // weight set it.
    assert!(warm.cfg.warms_by_condition());
    refused(&warm, "a full warm-up buffer", |m| {
        while m.warm.len() < 9 {
            m.warm.push(warm_row());
        }
    });
    let not_full = |m: &mut Bocpd| {
        while m.warm.len() < 8 {
            m.warm.push(warm_row());
        }
    };
    assert!(restored(&warm, not_full).is_ok(), "one short of full loads");
    assert!(
        restored(&span, |m| {
            for _ in 0..8 {
                m.warm.push(warm_row());
            }
        })
        .is_ok(),
        "a span's buffer is not bounded by a count"
    );
    // The place of a span: held exactly where the cfg has one.
    refused(&span, "a span without its place", |m| m.place = None);
    refused(&warm, "a place without a span", |m| {
        m.place = Some(Place::default());
    });
}

#[test]
fn the_warm_up_counts_its_bytes_by_row_and_width() {
    for d in [2usize, 3, 5] {
        let m = Bocpd::new(BocpdCfg {
            warm_clock: Some(5.0),
            ..warming(d)
        })
        .unwrap();
        for rows in [0u64, 1, 5, 7] {
            assert_eq!(m.warm_bytes(rows as usize), rows * (d as u64 + 4) * 8);
        }
    }
    let m = Bocpd::new(warming(2)).unwrap();
    assert_eq!(m.warm_cap(), crate::clock_span::DEFAULT_STATE_BYTES);
}

/// A zero-weight row arriving while the warm-up span buffer is already at its
/// byte cap does not trigger a cap breach (`weight > 0.0`, not `>=`).
#[test]
fn zero_weight_row_at_warm_cap_does_not_breach() {
    let mut m = Bocpd::new(BocpdCfg {
        warm_clock: Some(1e12),
        ..warming(2)
    })
    .unwrap();
    let cap = m.warm_bytes(3);
    m.set_cap_for_test(cap);
    let mut g = Normals::new(23);
    for i in 0..3 {
        m.stamp_next(Stamp::Ns(i as i128 * 1_000_000_000));
        m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
    }
    assert_eq!(m.warm.len(), 3);
    assert_eq!(m.state_over_cap(), None);
    m.stamp_next(Stamp::Ns(3_000_000_000));
    m.step(&[g.normal(), g.normal()], &[], 1.0, 0.0);
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.warm.len(), 3);
}

/// The bytes the model's state holds now, as its own accountant counts them
/// ([`OnlineModel::grown_bytes`]): the whole of it, not none, and not a byte.
#[test]
fn grown_bytes_is_the_runs_and_the_warm_up_it_holds() {
    let mut m = Bocpd::new(cfg(2)).unwrap();
    let fresh = m.grown_bytes().unwrap();
    assert!(fresh > 1, "{fresh}");
    assert_eq!(fresh, m.grown());
    let mut n = Normals::new(5);
    for _ in 0..30 {
        let x = [n.normal(), n.normal()];
        m.step(&x, &[], 1.0, 1.0);
    }
    assert_eq!(m.grown_bytes(), Some(m.grown()));
    assert!(m.grown() > fresh, "the runs grow the state");
    let w = Bocpd::new(warming(2)).unwrap();
    assert!(w.grown() > 1);
}

/// A known variance is checked only where the emission is the known
/// variance, and by the variance's own square over the prior precision: the
/// prior variance of a regime's mean, `obs_var / kappa`, times `obs_var`
/// must be a normal double.
#[test]
fn the_known_variances_product_is_refused_only_where_it_is_not_a_normal_double() {
    let known = |obs: Option<Vec<f64>>, kappa: f64| BocpdCfg {
        emission: BocpdEmission::KnownVariance,
        prior_kappa: kappa,
        extras: obs.map(|v| {
            Box::new(BocpdCfgExtras {
                nb_hazard: None,
                obs_var: Some(v),
                max_state_bytes: None,
                ..Default::default()
            })
        }),
        prior_scale: None,
        ..cfg(2)
    };
    // `obs_var / kappa = 1e-310` is subnormal, its product with `1e-160` zero.
    assert!(known(Some(vec![1e-160]), 1e150).refuse_unusable().is_err());
    // The same variance at a unit precision: `1e-320`, no better; at a
    // precision of 1e-150 the prior variance is `1e-10`, a normal product.
    assert!(known(Some(vec![1e-160]), 1.0).refuse_unusable().is_err());
    assert!(known(Some(vec![1e-160]), 1e-150).refuse_unusable().is_ok());
    assert!(known(Some(vec![1.0, 2.0]), 1.0).refuse_unusable().is_ok());
    // Another emission reads no known variance, whatever is set; and a
    // known-variance emission with none set has nothing to check.
    let other = BocpdCfg {
        emission: BocpdEmission::Diag,
        ..known(Some(vec![1e-160]), 1e150)
    };
    assert!(other.refuse_unusable().is_ok());
    assert!(known(None, 1.0).refuse_unusable().is_ok());
}

/// A saved run's length is a whole count of rows, and the fold keeps none
/// past `max_run − 1`: that one is a state, the next is not.
#[test]
fn a_saved_runs_length_may_be_at_most_the_most_the_fold_keeps() {
    let mut c = cfg(2);
    c.max_run = 10;
    let mut m = Bocpd::new(c).unwrap();
    let mut n = Normals::new(9);
    for _ in 0..30 {
        m.step(&[n.normal(), n.normal()], &[], 1.0, 1.0);
    }
    let load =
        |m: &Bocpd| Bocpd::restore(&crate::State::new(ModelState::Bocpd(Box::new(m.clone()))));
    assert!(load(&m).is_ok());
    let longest = m.runs.iter().map(|r| r.len).fold(0.0, f64::max);
    assert_eq!(longest, 9.0, "the fold keeps runs to max_run − 1");
    let mut over = m.clone();
    let at = over.runs.iter().position(|r| r.len == 9.0).unwrap();
    over.runs[at].len = 10.0;
    assert!(load(&over).is_err(), "a run of max_run rows");
}

/// A cap given to a model without extras is kept in the extras it is given.
#[test]
fn a_state_cap_given_to_a_model_without_extras_is_kept() {
    let mut m = Bocpd::new(cfg(2)).unwrap();
    assert_eq!(m.cfg().max_state_bytes(), None);
    m.set_state_cap(Some(123_456));
    assert_eq!(m.cfg().max_state_bytes(), Some(123_456));
    m.set_state_cap(Some(654_321));
    assert_eq!(m.cfg().max_state_bytes(), Some(654_321));
    m.set_state_cap(None);
    assert_eq!(m.cfg().max_state_bytes(), None);
}
