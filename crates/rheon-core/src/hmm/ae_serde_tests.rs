//! The hand-written `Serialize` of the settings and of the model: an optional
//! field is written where it or a later one holds something, the layout every
//! saved state has, and a state reads back to itself.

use super::*;
use crate::OnlineModel;
use crate::hmm::options::{HmmCfgExtras, HmmExtras};

fn cfg() -> HmmCfg {
    HmmCfg {
        n_features: 2,
        k: 2,
        decay: Decay::Halflife(50.0),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

/// The names of the fields `v` writes, in order.
fn keys<T: serde::Serialize>(v: &T) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(v).unwrap();
    match rmpv::decode::read_value(&mut &bytes[..]).unwrap() {
        rmpv::Value::Map(m) => m
            .into_iter()
            .map(|(k, _)| k.as_str().unwrap().to_string())
            .collect(),
        other => panic!("not a map: {other}"),
    }
}

const SETTINGS: [&str; 16] = [
    "n_features",
    "k",
    "decay",
    "covariance",
    "precision_prior",
    "min_weight",
    "learn",
    "transition_prior",
    "transition",
    "means",
    "covs",
    "warm_rows",
    "seed_rule",
    "seed",
    "tvtp",
    "prior_rows",
];

#[test]
fn the_settings_write_the_clock_span_and_extensions_as_a_suffix() {
    let with = |warm_clock, extras: Option<HmmCfgExtras>| HmmCfg {
        warm_clock,
        extras: extras.map(Box::new),
        ..cfg()
    };
    let lag = HmmCfgExtras {
        smooth_lag: Some(2),
        ..Default::default()
    };
    let none = HmmCfgExtras::default();
    for (c, more) in [
        (with(None, None), &[][..]),
        (with(None, Some(none.clone())), &[]),
        (with(Some(3.0), None), &["warm_clock"]),
        (with(None, Some(lag.clone())), &["warm_clock", "extras"]),
        (with(Some(3.0), Some(lag)), &["warm_clock", "extras"]),
    ] {
        let want: Vec<&str> = SETTINGS.iter().chain(more).copied().collect();
        assert_eq!(keys(&c), want);
        let bytes = rmp_serde::to_vec_named(&c).unwrap();
        let back: HmmCfg = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
        assert_eq!(back.warm_clock, c.warm_clock);
        assert_eq!(back.smooth_lag(), c.smooth_lag());
    }
}

const STATE: [&str; 10] = [
    "cfg",
    "states",
    "p",
    "a",
    "n_eff",
    "buffer",
    "seeded",
    "solve_failures",
    "diag_states",
    "factor_states",
];

#[test]
fn a_model_writes_its_optional_fields_as_a_suffix() {
    let mut plain = Hmm::new(cfg()).unwrap();
    plain.stabilized = None;
    let check = |m: &Hmm, more: &[&str]| {
        let want: Vec<&str> = STATE.iter().chain(more).copied().collect();
        assert_eq!(keys(m), want, "{more:?}");
        let bytes = rmp_serde::to_vec_named(m).unwrap();
        let back: Hmm = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes, "{more:?}");
    };
    check(&plain, &[]);
    let mut m = Hmm::new(cfg()).unwrap();
    assert!(m.stabilized.is_some());
    check(&m, &["stabilized"]);
    m.stabilized = None;
    let mut placed = m.clone();
    placed.place = Some(Default::default());
    check(&placed, &["stabilized", "place"]);
    let mut first = m.clone();
    first.warm_first = Some(crate::Stamp::from(1.0));
    check(&first, &["stabilized", "place", "warm_first"]);
    let mut over = m.clone();
    over.over = Some(9);
    check(&over, &["stabilized", "place", "warm_first", "over"]);
    let mut warned = m.clone();
    warned.warned = true;
    let all = ["stabilized", "place", "warm_first", "over", "warned"];
    check(&warned, &all);
    // Extensions that hold nothing are not written.
    let mut empty = warned.clone();
    empty.warned = false;
    empty.extras = Some(Box::new(HmmExtras {
        spherical_states: Vec::new(),
        smoother: None,
        data_w: Vec::new(),
        switching: None,
    }));
    check(&empty, &[]);
    let mut held = empty.clone();
    held.extras.as_mut().unwrap().data_w = vec![0.0; 2];
    let mut with: Vec<&str> = all.to_vec();
    with.push("extras");
    check(&held, &with);
}
