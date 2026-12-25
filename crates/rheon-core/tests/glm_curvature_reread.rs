//! Under a link that is not the log, the past rows' curvature is re-read at
//! the fit each row moves to. Held here through the public API, in the build a
//! user runs: the crate's unit tests compile a test switch beside that line.

use rheon_core::{Decay, Glm, GlmCfg, GlmFamily, GlmLink, OnlineModel};

/// A fit of an intercept alone (the feature is 0) over rows of one weight is
/// the maximum likelihood estimate on every row, the running mean, where each
/// past row's Fisher weight is read at the fit as it stands now. The identity
/// link's rows rise and the inverse link's fall, so that each row enters at
/// the weight of its own fit; the first 20 are constant and start both.
#[test]
fn an_intercept_fit_is_the_running_mean() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Identity),
        (GlmFamily::Gamma, GlmLink::Inverse),
    ] {
        let mut m = Glm::new(GlmCfg {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Lam(1.0),
            family,
            link,
            var_power: 1.5,
            ridge: 1e-12,
            min_weight: 0.0,
            refit_rows: 20,
            refit_clock: None,
            max_step: f64::INFINITY,
            max_state_bytes: None,
            adaptive_refit: false,
            standardize: None,
            solve_every: None,
            max_rows_between_solves: None,
            dispersion_confidence: 0.95,
            max_se: 1.0,
            emit_se_eta: false,
            se_gate: Default::default(),
            offset: false,
            exposure: false,
        })
        .unwrap();
        let rising = link == GlmLink::Identity;
        let (mut sum, mut n) = (0.0, 0.0);
        for i in 0..150 {
            let step = f64::from((i - 20).max(0));
            let y = if rising {
                100.0 + step
            } else {
                100.0 - 0.5 * step
            };
            let pred = m.step(&[0.0], &[Some(y)], 1.0, 1.0).pred[0];
            if i > 20 {
                let mean: f64 = sum / n;
                assert!(
                    (pred / mean - 1.0).abs() < 1e-6,
                    "{family:?} {link:?} row {i}: {pred} against {mean}"
                );
            }
            sum += y;
            n += 1.0;
        }
    }
}
