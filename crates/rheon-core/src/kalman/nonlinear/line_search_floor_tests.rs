//! The backtracking's floor, `t |step| > ε (1 + |η + δ|)`: a trial is worth
//! taking while the step is longer than the rounding of the index it moves,
//! `η + δ`, not of its two parts apart. Read from the prior and the move
//! together, these rows are settled by the loop's own trials; read from
//! anything else they run out of steps and need the bracket.

use super::*;

/// The mode of `row`, reached without the bracket, and within a thousandth of
/// the posterior's standard deviation of the sign change of `f'` (`slope`,
/// with `f''` as `curvature`).
fn reached_by_the_loop(
    row: &RowPosterior<'_>,
    slope: impl Fn(f64) -> f64,
    curvature: impl Fn(f64) -> f64,
) {
    BRACKETS.with(|c| c.set(0));
    let m = row.mode(None).expect("a mode");
    assert_eq!(BRACKETS.with(std::cell::Cell::get), 0, "eta {}", row.eta);
    let e = row.eta + m.delta;
    let h = 1e-3 / curvature(e).sqrt();
    assert!(
        slope(e - h) < 0.0 && slope(e + h) > 0.0,
        "eta {}: {e}",
        row.eta
    );
}

/// A Poisson count of 84 on a prior index near 0 (`f' = (e − η)/v −
/// w (y − e^e)/φ`), and a Binomial proportion of 1 under a near-flat prior
/// (`1 − μ = 1/(1 + e^e)`).
#[test]
fn a_row_the_backtracking_settles_needs_no_bracket() {
    let poisson = KalmanObs {
        family: KalmanFamily::Poisson,
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let binomial = KalmanObs {
        family: KalmanFamily::Binomial,
        link: KalmanLink::Logit,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let (eta, v, y, w, phi): (f64, f64, f64, f64, f64) = (
        0.014_201_393_656_714_79,
        3.554_091_850_838_920_8,
        84.0,
        0.703_743_472_421_784_4,
        0.002_730_326_013_071_190_8,
    );
    reached_by_the_loop(
        &RowPosterior {
            obs: &poisson,
            eta,
            v,
            y,
            weight: w,
            phi,
        },
        |e| (e - eta) / v - w * (y - e.exp()) / phi,
        |e| 1.0 / v + w * e.exp() / phi,
    );
    let (eta, v, w, phi) = (
        6.750_266_377_005_093,
        10_499.912_520_845_164,
        12.750_397_921_379_033,
        0.006_520_185_053_659_49,
    );
    reached_by_the_loop(
        &RowPosterior {
            obs: &binomial,
            eta,
            v,
            y: 1.0,
            weight: w,
            phi,
        },
        |e| (e - eta) / v - w / (1.0 + e.exp()) / phi,
        |e| 1.0 / v + w / ((1.0 + e.exp()) * (1.0 + (-e).exp())) / phi,
    );
}
