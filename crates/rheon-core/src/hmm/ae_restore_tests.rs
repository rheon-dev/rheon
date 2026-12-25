//! What a restore refuses: each saved part against the settings, one broken at
//! a time, beside the untouched state of every shape, which restores.

use super::tests_factor::{blobs, wide};
use super::*;
use crate::hmm::options::HmmCfgExtras;
use crate::{ModelState, OnlineModel, State};

fn cfg(covariance: HmmCovariance) -> HmmCfg {
    HmmCfg {
        n_features: 2,
        k: 2,
        decay: Decay::Halflife(50.0),
        covariance,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 6,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn with(mut c: HmmCfg, ex: HmmCfgExtras) -> HmmCfg {
    c.extras = Some(Box::new(ex));
    c
}

fn row(i: usize, d: usize) -> Vec<f64> {
    (0..d)
        .map(|j| ((i * (7 + j) + j) % 11) as f64 / 3.0 - 1.5)
        .collect()
}

fn fed(c: HmmCfg, rows: usize) -> Hmm {
    let d = c.n_features;
    let mut m = Hmm::new(c).unwrap();
    for i in 0..rows {
        m.step(&row(i, d), &[], 1.0, 1.0);
    }
    m
}

fn state_of(m: &Hmm) -> State {
    State::new(ModelState::Hmm(Box::new(m.clone())))
}

fn restores(m: &Hmm) -> Result<Hmm, crate::StateError> {
    Hmm::restore(&state_of(m))
}

/// The untouched state restores, and each change alone is refused.
fn refused(m: &Hmm, what: &str, change: impl FnOnce(&mut Hmm)) {
    restores(m).unwrap_or_else(|e| panic!("{what}: the untouched state: {e}"));
    let mut bad = m.clone();
    change(&mut bad);
    assert!(restores(&bad).is_err(), "{what}");
}

fn shapes() -> [Hmm; 4] {
    [
        fed(cfg(HmmCovariance::Full), 20),
        fed(cfg(HmmCovariance::Shared), 20),
        fed(cfg(HmmCovariance::Diagonal), 20),
        fed(cfg(HmmCovariance::Spherical), 20),
    ]
}

fn factored() -> Hmm {
    let mut m = Hmm::new(wide(13, Decay::Halflife(50.0))).unwrap();
    for (x, dt) in &blobs(13, 150, 17) {
        m.step(x, &[], *dt, 1.0);
    }
    assert!(m.factored());
    m
}

/// Every shape keeps its `k` states in its own list and nothing in the others,
/// each of the model's width.
#[test]
fn each_shape_keeps_its_states_in_its_own_list() {
    let [full, shared, diag, sphere] = shapes();
    let wide_factor = factored();
    let three = {
        let mut c = cfg(HmmCovariance::Full);
        c.n_features = 3;
        fed(c, 20)
    };
    let extra_full = full.states[0].clone();
    let extra_diag = diag.diag_states[0].clone();
    let extra_factor = wide_factor.factor_states[0].clone();
    let extra_sphere = sphere.spherical_states()[0].clone();
    for (name, m) in [
        ("full", &full),
        ("tied", &shared),
        ("diag", &diag),
        ("spherical", &sphere),
        ("factored", &wide_factor),
    ] {
        let spherical = !m.spherical_states().is_empty();
        let diagonal = !m.diag_states.is_empty();
        if !spherical && !diagonal && !m.factored() {
            refused(m, name, |b| b.states.truncate(1));
        } else {
            refused(m, name, |b| b.states.push(extra_full.clone()));
        }
        if diagonal {
            refused(m, name, |b| b.diag_states.truncate(1));
        } else {
            refused(m, name, |b| b.diag_states.push(extra_diag.clone()));
        }
        if m.factored() {
            refused(m, name, |b| b.factor_states.truncate(1));
        } else {
            refused(m, name, |b| b.factor_states.push(extra_factor.clone()));
        }
        if spherical {
            refused(m, name, |b| {
                b.extras.as_mut().unwrap().spherical_states.truncate(1)
            });
        } else {
            refused(m, name, |b| {
                b.extras.get_or_insert_with(Box::default).spherical_states =
                    vec![extra_sphere.clone(); 2]
            });
        }
    }
    refused(&full, "a state of another width", |b| {
        b.states[1] = three.states[1].clone()
    });
    refused(&diag, "a variance list of another width", |b| {
        b.diag_states[1] = {
            let mut c = cfg(HmmCovariance::Diagonal);
            c.n_features = 3;
            fed(c, 20).diag_states[1].clone()
        }
    });
    refused(&sphere, "a sphere of another width", |b| {
        let mut c = cfg(HmmCovariance::Spherical);
        c.n_features = 3;
        let other = fed(c, 20).spherical_states()[1].clone();
        b.extras.as_mut().unwrap().spherical_states[1] = other;
    });
    refused(&wide_factor, "a factor of another width", |b| {
        let mut m = Hmm::new(wide(14, Decay::Halflife(50.0))).unwrap();
        for (x, dt) in &blobs(14, 150, 17) {
            m.step(x, &[], *dt, 1.0);
        }
        b.factor_states[1] = m.factor_states[1].clone();
    });
}

#[test]
fn the_chain_and_the_buffer_keep_their_sizes() {
    let full = fed(cfg(HmmCovariance::Full), 20);
    refused(&full, "probabilities", |b| b.p.push(0.0));
    refused(&full, "counts", |b| b.a.truncate(3));
    refused(&full, "a warm-up beside seeded states", |b| {
        b.buffer.push((vec![0.0; 2], 1.0))
    });
    let warming = fed(cfg(HmmCovariance::Full), 3);
    assert!(!warming.seeded);
    refused(&warming, "a buffered row of another width", |b| {
        b.buffer[1].0.push(0.0)
    });
    refused(&warming, "a buffered weight below 0", |b| {
        b.buffer[1].1 = -1.0
    });
    for (what, change) in [
        ("n_eff", (|b: &mut Hmm| b.n_eff = -1.0) as fn(&mut Hmm)),
        ("n_eff nan", |b| b.n_eff = f64::NAN),
        ("p below 0", |b| (b.p[0], b.p[1]) = (-0.5, 1.5)),
        ("p all 0", |b| b.p.fill(0.0)),
        ("counts below 0", |b| b.a[1] = -1.0),
    ] {
        refused(&full, what, change);
    }
}

#[test]
fn the_clock_s_fields_are_only_under_a_span() {
    let full = fed(cfg(HmmCovariance::Full), 20);
    refused(&full, "a place with no span", |b| {
        b.place = Some(Default::default())
    });
    refused(&full, "a warm-up's start with no span", |b| {
        b.warm_first = Some(crate::Stamp::from(1.0))
    });
    refused(&full, "a cap passed with no span", |b| b.over = Some(1));
    let mut c = cfg(HmmCovariance::Full);
    c.warm_clock = Some(30.0);
    let spanning = fed(c, 5);
    assert!(!spanning.seeded && spanning.place.is_some());
    refused(&spanning, "no place under a span", |b| b.place = None);
    let mut kept = spanning.clone();
    kept.over = Some(7);
    restores(&kept).unwrap();
    // The buffer is held to the cap the settings write.
    let bytes = spanning.warm_bytes(spanning.buffer.len());
    refused(&spanning, "a buffer past its cap", |b| {
        b.cfg.extras = Some(Box::new(HmmCfgExtras {
            max_state_bytes: Some(bytes - 1),
            ..Default::default()
        }))
    });
    let mut at = spanning.clone();
    at.cfg.extras = Some(Box::new(HmmCfgExtras {
        max_state_bytes: Some(bytes),
        ..Default::default()
    }));
    restores(&at).unwrap();
}

#[test]
fn a_smoother_is_held_to_its_settings() {
    let lag = with(
        cfg(HmmCovariance::Full),
        HmmCfgExtras {
            smooth_lag: Some(3),
            ..Default::default()
        },
    );
    let lag = fed(lag, 20);
    refused(&lag, "no smoother under a lag", |b| {
        b.extras.as_mut().unwrap().smoother = None
    });
    let span = with(
        cfg(HmmCovariance::Full),
        HmmCfgExtras {
            smooth_span: Some(3.0),
            ..Default::default()
        },
    );
    let span = fed(span, 20);
    refused(&span, "another span", |b| {
        b.cfg.extras.as_mut().unwrap().smooth_span = Some(4.0)
    });
    let plain = fed(cfg(HmmCovariance::Full), 20);
    refused(&plain, "a smoother the settings do not ask", |b| {
        b.extras.get_or_insert_with(Box::default).smoother =
            lag.extras.as_ref().unwrap().smoother.clone()
    });
}

#[test]
fn the_data_weights_are_a_conjugate_prior_s_alone() {
    let conjugate = with(
        cfg(HmmCovariance::Full),
        HmmCfgExtras {
            covariance_prior: Some(vec![1.0]),
            ..Default::default()
        },
    );
    let conjugate = fed(conjugate, 20);
    for (what, change) in [
        (
            "short",
            (|w: &mut Vec<f64>| w.truncate(1)) as fn(&mut Vec<f64>),
        ),
        ("long", |w| w.push(1.0)),
        ("below 0", |w| w[1] = -1.0),
        ("not finite", |w| w[1] = f64::INFINITY),
    ] {
        refused(&conjugate, what, |b| {
            change(&mut b.extras.as_mut().unwrap().data_w)
        });
    }
    let plain = fed(cfg(HmmCovariance::Full), 20);
    refused(&plain, "weights with no conjugate prior", |b| {
        b.extras.get_or_insert_with(Box::default).data_w = vec![1.0; 2]
    });
}

/// The stabilized prior is there where covariances learn under it, and holds a
/// factor where the states are factored.
#[test]
fn the_stabilized_prior_fits_the_settings() {
    let full = fed(cfg(HmmCovariance::Full), 20);
    assert!(full.stabilized.is_some());
    refused(&full, "no prior where covariances learn under one", |b| {
        b.stabilized = None
    });
    let shared = fed(cfg(HmmCovariance::Shared), 20);
    refused(&shared, "a prior under tied", |b| {
        b.stabilized = full.stabilized.clone()
    });
    let wide_factor = factored();
    refused(&wide_factor, "factored states that may not be", |b| {
        b.cfg.extras = Some(Box::new(HmmCfgExtras {
            params: Some("m".into()),
            ..Default::default()
        }))
    });
    refused(&wide_factor, "factored states not yet seeded", |b| {
        b.seeded = false
    });
}
