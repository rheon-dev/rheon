//! The HMM's edges: its output count, the state matrix under the diagonal
//! prior, the data weights of a conjugate covariance prior, and a switching
//! model's refusals.

use super::*;
use crate::OnlineModel;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Two regimes at `−1` and `1` in runs of 7 rows.
fn rows(d: usize, n: usize) -> Vec<Vec<f64>> {
    let mut s = 5;
    (0..n)
        .map(|i| {
            let at = if (i / 7) % 2 == 0 { -1.0 } else { 1.0 };
            (0..d).map(|_| at + lcg(&mut s)).collect()
        })
        .collect()
}

fn cfg(d: usize, decay: Decay) -> HmmCfg {
    HmmCfg {
        decay,
        warm_rows: 20,
        ..tests_stabilized::cfg(d, 20.0, HmmCovariance::Full)
    }
}

/// The count of output slots is that of their names.
#[test]
fn every_output_slot_is_counted() {
    for k in [2, 3, 5] {
        for smooth in [false, true] {
            assert_eq!(
                Hmm::n_outputs_with(k, smooth),
                Hmm::labels_with(k, smooth).len(),
                "{k} {smooth}"
            );
        }
    }
    assert_eq!(Hmm::n_outputs_with(3, true), 11);
}

/// A state loaded from a build before the pooled target reads `(W·C +
/// P₀Ψ)/(W + P₀)` with `Ψ` diagonal.
#[test]
fn the_state_matrix_under_the_diagonal_prior_adds_it_to_the_diagonal() {
    let d = 3;
    let m = tests_584::diagonal_target(|| {
        let mut m = Hmm::new(cfg(d, Decay::Halflife(20.0))).unwrap();
        for x in rows(d, 60) {
            m.step(&x, &[], 1.0, 1.0);
        }
        m
    });
    let st = m.stabilized().unwrap();
    assert!(!st.pooled() && st.shape().is_none());
    for s in 0..2 {
        let cov = &m.states[s];
        let (c, w) = (cov.comoments().to_full(), cov.n_eff());
        let got = m.state_matrix(s);
        for i in 0..d {
            for j in 0..=i {
                let prior = if i == j {
                    st.prior_rows * st.psi()[i]
                } else {
                    0.0
                };
                let want = (w * c[i * d + j] + prior) / (w + st.prior_rows);
                assert!(
                    (got[i * d + j] - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "state {s} ({i}, {j}): {} against {want}",
                    got[i * d + j]
                );
            }
        }
    }
}

fn conjugate(d: usize, decay: Decay) -> HmmCfg {
    HmmCfg {
        extras: Some(Box::new(HmmCfgExtras {
            covariance_prior: Some(vec![0.5]),
            covariance_weight: Some(4.0),
            ..Default::default()
        })),
        ..cfg(d, decay)
    }
}

/// Under a conjugate covariance prior the states seeded from the warm-up hold
/// its weight between them.
#[test]
fn the_seeded_states_hold_the_warm_ups_weight() {
    let mut m = Hmm::new(conjugate(2, Decay::Halflife(f64::INFINITY))).unwrap();
    for x in rows(2, 20) {
        m.step(&x, &[], 1.0, 1.0);
    }
    assert!(m.seeded && m.uses_conjugate_covars());
    let held = m.data_w();
    assert!(held.iter().all(|&g| g > 0.0), "{held:?}");
    assert_eq!(held.iter().sum::<f64>(), 20.0);
}

/// Under a conjugate covariance prior a prediction across a gap is the read
/// the step over it gives.
#[test]
fn a_conjugate_priors_prediction_is_the_steps_read() {
    let mut m = Hmm::new(conjugate(2, Decay::Halflife(10.0))).unwrap();
    let data = rows(2, 80);
    for x in &data[..60] {
        m.step(x, &[], 1.0, 1.0);
    }
    for (x, gap) in data[60..].iter().zip([1.0, 7.0, 40.0].iter().cycle()) {
        let want = m.clone().step(x, &[], *gap, 1.0).pred;
        let got = m.predict(x, *gap).pred;
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{got:?} {want:?}"
            );
        }
        m.step(x, &[], *gap, 1.0);
    }
}

/// A model with a target takes no Gaussian state's means or covariances,
/// either alone.
#[test]
fn a_switching_model_refuses_means_or_covs_alone() {
    let switching = || HmmCfg {
        precision_prior: 1e-6,
        warm_rows: 30,
        extras: Some(Box::new(HmmCfgExtras {
            switching: Some(Box::new(SwitchingCfg {
                intercept: true,
                order: 0,
                switching: vec![true; 2],
                switching_variance: true,
                coefs: None,
                variances: None,
            })),
            ..Default::default()
        })),
        ..cfg(1, Decay::Halflife(f64::INFINITY))
    };
    switching().validate().unwrap();
    for (means, covs) in [(Some(vec![-1.0, 1.0]), None), (None, Some(vec![1.0, 1.0]))] {
        let why = HmmCfg {
            means,
            covs,
            ..switching()
        }
        .validate()
        .unwrap_err();
        assert!(why.contains("a Gaussian state's"), "{why}");
    }
}

/// [`cfg`] with the extensions given.
fn extended(d: usize, covariance: HmmCovariance, extras: HmmCfgExtras) -> HmmCfg {
    HmmCfg {
        covariance,
        extras: Some(Box::new(extras)),
        ..cfg(d, Decay::Lam(0.9))
    }
}

/// Each state's weight, whatever its covariance's form.
fn weights(m: &Hmm) -> Vec<f64> {
    (m.states.iter().map(EwCov::n_eff))
        .chain(m.diag_states.iter().map(EwCovDiag::n_eff))
        .chain(m.spherical_states().iter().map(EwCovSpherical::n_eff))
        .collect()
}

/// A learned row's weight is split between the states by their posteriors,
/// which sum to 1: the states' weights together go from `W` to `λ W + w`,
/// whatever the covariance's form, whichever parameters learn, and with or
/// without a conjugate prior on the covariances. `W` itself is a decayed
/// count of rows of weight 1, so below `1 / (1 − λ) = 10`.
#[test]
fn a_rows_weight_is_split_between_the_states() {
    for covariance in [
        HmmCovariance::Full,
        HmmCovariance::Diagonal,
        HmmCovariance::Spherical,
    ] {
        for (params, conjugate) in [
            ("tmc", false),
            ("m", false),
            ("c", false),
            ("tmc", true),
            ("c", true),
        ] {
            let extras = HmmCfgExtras {
                params: Some(params.into()),
                covariance_weight: conjugate.then_some(4.0),
                ..HmmCfgExtras::default()
            };
            let case = format!("{covariance:?} {params} conjugate {conjugate}");
            let mut m = Hmm::new(extended(2, covariance, extras)).unwrap();
            let data = rows(2, 31);
            for x in &data[..30] {
                m.step(x, &[], 1.0, 1.0);
            }
            assert!(m.seeded, "{case}");
            let before: f64 = weights(&m).iter().sum();
            assert!(before > 1.0 && before <= 10.0 + 1e-9, "{case}: {before}");
            m.step(&data[30], &[], 1.0, 2.5);
            let after = weights(&m);
            assert_eq!(after.len(), 2, "{case}");
            let got: f64 = after.iter().sum();
            let want = 0.9 * before + 2.5;
            assert!((got - want).abs() < 1e-9 * want, "{case}: {got} for {want}");
        }
    }
}

/// What a state holds is what it reports: the bytes of a warm-up's rows
/// while it holds them, under their cap, and one row more costs the
/// difference; nothing once it has seeded, or with no warm-up over a span.
#[test]
fn a_warm_ups_rows_are_what_the_state_holds() {
    let c = HmmCfg {
        warm_clock: Some(100.0),
        warm_rows: 2,
        ..cfg(2, Decay::Lam(0.9))
    };
    let mut m = Hmm::new(c).unwrap();
    for (i, x) in rows(2, 7).iter().enumerate() {
        m.stamp_next(crate::Stamp::from(i as f64));
        m.step(x, &[], 1.0, 1.0);
    }
    assert!(!m.seeded && m.buffer.len() == 7);
    let cap = crate::clock_span::DEFAULT_STATE_BYTES;
    assert_eq!(m.held_state(), Some((m.warm_bytes(7), cap)));
    assert_eq!(m.state_row_bytes(), Some(m.warm_bytes(8) - m.warm_bytes(7)));
    assert!(m.warm_bytes(8) > m.warm_bytes(7));
    let mut plain = Hmm::new(cfg(2, Decay::Lam(0.9))).unwrap();
    for x in rows(2, 30) {
        plain.step(&x, &[], 1.0, 1.0);
    }
    assert!(plain.seeded);
    assert_eq!((plain.held_state(), plain.state_row_bytes()), (None, None));
    let mut unseeded = Hmm::new(cfg(2, Decay::Lam(0.9))).unwrap();
    unseeded.step(&[0.5, 0.5], &[], 1.0, 1.0);
    assert!(!unseeded.seeded);
    assert_eq!(
        (unseeded.held_state(), unseeded.state_row_bytes()),
        (None, None),
        "a warm-up counted in rows is bounded by them"
    );
    for i in 7..102 {
        m.stamp_next(crate::Stamp::from(i as f64));
        m.step(&rows(2, 1)[0], &[], 1.0, 1.0);
    }
    assert!(m.seeded);
    assert_eq!((m.held_state(), m.state_row_bytes()), (None, None));
}

/// A smoother on the clock that its configuration could not have made is
/// refused on load: here one with transition matrices, as under `tvtp`, in
/// a model with none.
#[test]
fn a_smoother_of_another_shape_is_refused_on_load() {
    let extras = HmmCfgExtras {
        smooth_span: Some(5.0),
        ..HmmCfgExtras::default()
    };
    let mut m = Hmm::new(extended(2, HmmCovariance::Full, extras)).unwrap();
    for (i, x) in rows(2, 30).iter().enumerate() {
        m.stamp_next(crate::Stamp::from(i as f64));
        m.step(x, &[], 1.0, 1.0);
    }
    assert!(Hmm::restore(&m.state()).is_ok());
    m.extras.as_deref_mut().unwrap().smoother = Some(smooth::HmmSmoother::new_span(5.0, true));
    match Hmm::restore(&m.state()) {
        Err(crate::StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
        other => panic!("{other:?}"),
    }
}

/// A factored state whose weight is below 0, which no stream writes, is
/// refused on load.
#[test]
fn a_factored_states_weight_below_zero_is_refused_on_load() {
    let d = Hmm::FACTOR_FROM;
    let mut m = Hmm::new(cfg(d, Decay::Lam(0.9))).unwrap();
    for x in rows(d, 40) {
        m.step(&x, &[], 1.0, 1.0);
    }
    assert!(m.factored());
    assert!(Hmm::restore(&m.state()).is_ok());
    m.factor_states[0].age(-1.0);
    match Hmm::restore(&m.state()) {
        Err(crate::StateError::Invalid(e)) => assert!(e.contains("saved weights"), "{e}"),
        other => panic!("{other:?}"),
    }
}

/// Only a state from before the factor form (schema 69) is factored as it
/// loads: a later one, held in co-moments, loads as it was saved.
#[test]
fn a_state_in_comoments_from_schema_69_on_loads_as_saved() {
    let d = Hmm::FACTOR_FROM;
    // Given states and nothing to learn: no prior beside the co-moments.
    let given = HmmCfg {
        learn: false,
        means: Some([vec![-1.0; d], vec![1.0; d]].concat()),
        covs: Some(
            (0..2 * d * d)
                .map(|i| f64::from(u8::from((i % (d * d)).is_multiple_of(d + 1))))
                .collect(),
        ),
        ..cfg(d, Decay::Lam(0.9))
    };
    let m = tests_factor::old(|| {
        let mut m = Hmm::new(given).unwrap();
        for x in rows(d, 3) {
            m.step(&x, &[], 1.0, 1.0);
        }
        m
    });
    assert!(m.seeded && !m.factored());
    let mut state = m.state();
    assert!(!Hmm::restore(&state).unwrap().factored(), "current schema");
    state.schema_version = 72;
    assert!(!Hmm::restore(&state).unwrap().factored(), "schema 72");
    state.schema_version = 67;
    assert!(Hmm::restore(&state).unwrap().factored(), "schema 67");
}

/// A cap of 0 bytes is refused for itself; the smoother is not then measured
/// against it.
#[test]
fn a_cap_of_no_bytes_is_refused_once() {
    let extras = HmmCfgExtras {
        smooth_lag: Some(2),
        max_state_bytes: Some(0),
        ..HmmCfgExtras::default()
    };
    let e = extended(2, HmmCovariance::Full, extras)
        .validate()
        .unwrap_err();
    assert!(e.contains("max_state_bytes must be above 0"), "{e}");
    assert!(!e.contains("smooth_lag = "), "{e}");
}

/// PLAN 1044: with no features and no target the refusal is the missing
/// feature's, and the check ends there: a `covariance_prior`'s size is not
/// read, which divides by the number of features. With one it is read.
#[test]
fn a_covariance_prior_with_no_features_is_refused_for_the_features() {
    let with = |d: usize, prior: Vec<f64>| {
        let mut c = conjugate(d, Decay::Halflife(20.0));
        c.extras.as_deref_mut().unwrap().covariance_prior = Some(prior);
        c.validate()
    };
    for prior in [vec![1.0], vec![]] {
        let why = with(0, prior).unwrap_err();
        assert!(why.contains("needs at least one feature"), "{why}");
        assert!(!why.contains("covariance_prior"), "{why}");
    }
    with(1, vec![1.0]).unwrap();
    let why = with(1, vec![]).unwrap_err();
    assert!(why.contains("covariance_prior must hold 1"), "{why}");
}
