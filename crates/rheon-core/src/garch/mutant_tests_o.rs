//! The garch family's names, reports and counts (the survivors of a mutation
//! sweep, 2026-12-24).

use super::filter::Filter;
use super::*;

fn cfg(vol: GarchVol, dist: GarchDist, n_targets: usize) -> GarchCfg {
    GarchCfg {
        n_targets,
        vol,
        dist,
        truncation: None,
        variance_targeting: false,
        warm_rows: 500,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: Decay::Halflife(f64::INFINITY),
    }
}

/// Each process's and distribution's names are those the outputs and the
/// refusals give.
#[test]
fn each_process_and_distribution_is_named() {
    for (vol, name, params) in [
        (GarchVol::Garch, "garch", &["omega", "alpha", "beta"][..]),
        (GarchVol::Gjr, "gjr", &["omega", "alpha", "gamma", "beta"]),
        (
            GarchVol::Egarch,
            "egarch",
            &["omega", "alpha", "gamma", "beta"],
        ),
        (GarchVol::Figarch, "figarch", &["omega", "phi", "d", "beta"]),
    ] {
        assert_eq!(vol.name(), name);
        assert_eq!(vol.names(), params, "{name}");
    }
    for (dist, name, shape) in [
        (GarchDist::Normal, "normal", &[][..]),
        (GarchDist::T, "t", &["nu"]),
        (GarchDist::Skewt, "skewt", &["nu", "lambda"]),
    ] {
        assert_eq!(dist.name(), name);
        assert_eq!(dist.names(), shape, "{name}");
    }
}

/// The models' counts are their settings', and the bytes a held state has are
/// reported.
#[test]
fn the_targets_and_the_bytes_are_the_models() {
    let m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 2)).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.grown_bytes(), Some(m.bytes()));
}

/// EGARCH's guard reads each started series' own parameters and residuals, 0
/// before the start whatever its bins hold.
#[test]
fn the_invertibility_is_read_from_a_started_series_only() {
    let mut m = Garch::new(cfg(GarchVol::Egarch, GarchDist::Normal, 2)).unwrap();
    for s in &mut m.series {
        s.theta = vec![0.1, 0.2, 0.05, 0.9];
        s.zbins[guard::bin(1.5)] = 3.0;
    }
    m.series[0].started = true;
    let want = guard::mean_log_mu(&m.series[0].theta, &m.series[0].zbins);
    assert!(want < 0.0);
    assert_eq!(m.invertibility(), [want, 0.0]);
    // A process without the guard keeps no bins and reads 0.
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1)).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.1, 0.1, 0.8];
    assert_eq!(m.invertibility(), [0.0]);
}

/// A variance that is not a positive number (a state from outside this build
/// can hold one) is not reported and has no score: the row is not learned.
#[test]
fn a_zero_variance_is_neither_reported_nor_learned() {
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1)).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.0, 0.0, 0.0];
    m.series[0].filter = Filter::new(GarchVol::Garch, 3, 0, 1.0);
    m.series[0].w_sum = 10.0;
    let out = m.step(&[], &[Some(0.3)], 1.0, 1.0);
    assert!(out.pred[0].is_nan(), "{}", out.pred[0]);
    assert_eq!(m.series[0].w_sum, 10.0);
}
