//! Every kind [`State::lift_cap`] names raises its own cap and never lowers it.

use crate::isotonic::IsotonicCfg;
use crate::spectral::SpectralCfg;
use crate::tdigest_model::TDigestModelCfg;
use crate::{
    DEFAULT_STATE_BYTES, Decay, Expectile, ExpectileCfg, Hawkes, HawkesCfg, Hmm, HmmCfg,
    HmmCovariance, Isotonic, IsotonicOutOfBounds, ModelState, SeedRule, Spectral, SpectralMethod,
    SpectralScaling, State, TDigestModel, WindowClosed,
};

const FOREVER: Decay = Decay::Halflife(f64::INFINITY);

fn state(model: ModelState) -> State {
    State {
        schema_version: crate::SCHEMA_VERSION,
        model,
    }
}

/// The cap a state of one of these kinds carries.
fn carried(s: &State) -> Option<u64> {
    match &s.model {
        ModelState::Expectile(m) => m.cfg.max_state_bytes,
        ModelState::Hawkes(m) => m.cfg.max_state_bytes,
        ModelState::Isotonic(m) => m.cfg.max_state_bytes,
        ModelState::Spectral(m) => m.cfg.max_state_bytes,
        ModelState::TDigest(m) => m.cfg.max_state_bytes,
        ModelState::Hmm(m) => m.cfg.max_state_bytes(),
        _ => unreachable!(),
    }
}

fn with_cap(mut s: State, cap: Option<u64>) -> State {
    match &mut s.model {
        ModelState::Expectile(m) => m.cfg.max_state_bytes = cap,
        ModelState::Hawkes(m) => m.cfg.max_state_bytes = cap,
        ModelState::Isotonic(m) => m.cfg.max_state_bytes = cap,
        ModelState::Spectral(m) => m.cfg.max_state_bytes = cap,
        ModelState::TDigest(m) => m.cfg.max_state_bytes = cap,
        ModelState::Hmm(m) => crate::OnlineModel::set_state_cap(&mut **m, cap),
        _ => unreachable!(),
    }
    s
}

fn kinds() -> Vec<State> {
    let expectile = Expectile::new(ExpectileCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: FOREVER,
        expectile: 0.7,
        ridge: 1e-2,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
        adaptive_refit: false,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    })
    .unwrap();
    let hawkes = Hawkes::new(HawkesCfg {
        n_targets: 1,
        kernel_decays: vec![1.0],
        decay: FOREVER,
        min_weight: 0.0,
        window_events: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    })
    .unwrap();
    let isotonic = Isotonic::new(IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: IsotonicOutOfBounds::Nan,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: FOREVER,
        max_state_bytes: None,
    })
    .unwrap();
    let spectral = Spectral::new(SpectralCfg {
        n_targets: 1,
        frequencies: vec![0.1],
        spacing: 1.0,
        decay: FOREVER,
        method: SpectralMethod::Dft,
        scaling: SpectralScaling::Density,
        detrend: true,
        min_weight: 0.0,
        max_state_bytes: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    })
    .unwrap();
    let tdigest = TDigestModel::new(TDigestModelCfg {
        n_targets: 1,
        compression: 100.0,
        levels: vec![0.5],
        max_state_bytes: None,
        decay: FOREVER,
    })
    .unwrap();
    let hmm = Hmm::new(HmmCfg {
        n_features: 1,
        k: 2,
        decay: FOREVER,
        covariance: HmmCovariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 2,
        seed_rule: SeedRule::Lloyd,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    })
    .unwrap();
    [
        ModelState::Expectile(Box::new(expectile)),
        ModelState::Hawkes(Box::new(hawkes)),
        ModelState::Isotonic(Box::new(isotonic)),
        ModelState::Spectral(Box::new(spectral)),
        ModelState::TDigest(Box::new(tdigest)),
        ModelState::Hmm(Box::new(hmm)),
    ]
    .into_iter()
    .map(state)
    .collect()
}

/// A cap below the one asked for is raised to it, one at or above it stays,
/// and no cap reads as the default: left unwritten where that already holds
/// the bytes.
#[test]
fn each_kind_raises_a_cap_and_never_lowers_one() {
    for s in kinds() {
        let what = s.model.kind();
        let lifted = |from: Option<u64>, to: u64| {
            let mut s = with_cap(s.clone(), from);
            s.lift_cap(to);
            carried(&s)
        };
        assert_eq!(lifted(Some(5000), 4999), Some(5000), "{what}");
        assert_eq!(lifted(Some(5000), 5000), Some(5000), "{what}");
        assert_eq!(lifted(Some(5000), 5001), Some(5001), "{what}");
        let full = DEFAULT_STATE_BYTES;
        assert_eq!(lifted(None, full), None, "{what}");
        assert_eq!(lifted(None, full + 1), Some(full + 1), "{what}");
    }
}
