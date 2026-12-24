//! The positive families' running fits, stated against their definitions.

use super::*;

fn cfg(family: DistFamily, floc: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles: vec![0.5],
        es_levels: vec![],
        floc,
        max_state_bytes: None,
        resolution: None,
    }
}

fn fit(family: DistFamily, floc: Option<f64>, rows: &[(f64, f64)]) -> DistFit {
    let mut m = DistFit::new(cfg(family, floc)).unwrap();
    for &(y, w) in rows {
        m.step(&[], &[Some(y)], 1.0, w);
    }
    m
}

/// Positive values of several sizes, each at a weight of its own.
fn rows(floc: f64) -> Vec<(f64, f64)> {
    (0..40)
        .map(|i| {
            let t = f64::from(i);
            let z = (0.7 * t).sin() + 0.3 * (0.13 * t).cos();
            (floc + libm::exp(0.4 + 0.9 * z), 1.0 + f64::from(i % 3))
        })
        .collect()
}

/// The lognormal's `μ` and `s` are the weighted mean and the root of the
/// weighted variance of `ln(y − floc)`, and its scale is `e^μ`.
#[test]
fn a_lognormals_running_fit_is_the_logs_mean_and_spread() {
    for floc in [0.0, 2.5] {
        let rows = rows(floc);
        let total: f64 = rows.iter().map(|r| r.1).sum();
        let logs: Vec<f64> = rows.iter().map(|r| libm::log(r.0 - floc)).collect();
        let mu: f64 = logs.iter().zip(&rows).map(|(l, r)| r.1 * l).sum::<f64>() / total;
        let var: f64 = logs
            .iter()
            .zip(&rows)
            .map(|(l, r)| r.1 * (l - mu) * (l - mu))
            .sum::<f64>()
            / total;
        let m = fit(DistFamily::Lognormal, Some(floc), &rows);
        let (got_floc, got_mu, got_s) = m.lognormal_params(0).expect("a fit");
        assert_eq!(got_floc, floc);
        assert!((got_mu - mu).abs() <= 1e-13 * mu.abs(), "{got_mu} {mu}");
        assert!((got_s - var.sqrt()).abs() <= 1e-12 * var.sqrt(), "{got_s}");
        let (loc, scale) = m.params(0);
        assert_eq!(loc, floc);
        assert!((scale - libm::exp(mu)).abs() <= 1e-12 * scale, "{scale}");
    }
}

/// There is no lognormal fit before two distinct values, nor for another
/// family.
#[test]
fn there_is_no_lognormal_fit_without_a_spread() {
    let none = |m: &DistFit| {
        assert_eq!(m.lognormal_params(0), None);
    };
    none(&fit(DistFamily::Lognormal, None, &[]));
    none(&fit(DistFamily::Lognormal, None, &[(3.0, 1.0)]));
    none(&fit(DistFamily::Lognormal, None, &[(3.0, 1.0); 5]));
    let (loc, scale) = fit(DistFamily::Lognormal, Some(1.0), &[(3.0, 1.0)]).params(0);
    assert_eq!(loc, 1.0);
    assert!(scale.is_nan());
    none(&fit(DistFamily::Normal, None, &rows(0.0)));
}
