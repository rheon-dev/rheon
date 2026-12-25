//! Rows whose mode the loop's own steps reach: Newton's where the curvature
//! is positive, Fisher scoring's where it is not, and none once a step is
//! under the index's rounding. None of them needs the bracket.

use super::*;

/// Where `Tweedie(2.5)` under the log link has its target far below its
/// mean, the objective's curvature in the index is negative on part of the
/// way down. Both rows end at the mode by the loop's own steps: a longer or
/// shorter step, or a tighter rounding floor, runs out of steps and needs the
/// bracket.
#[test]
fn a_row_with_negative_curvature_reaches_its_mode_without_the_bracket() {
    let obs = KalmanObs {
        family: KalmanFamily::Tweedie,
        link: KalmanLink::Log,
        var_power: Some(2.5),
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    // `η`, `v`, `y`, `w`, `φ`.
    for (eta, v, y, w, phi) in [
        (
            4.897_022_239_808_308,
            1_540.369_091_620_716,
            5.504_265_039_068_28e-6,
            4.523_257_767_488_233,
            639.129_851_611_787_1,
        ),
        (
            14.275_619_278_309_023,
            0.001_477_946_214_154_735_1,
            0.017_009_698_422_702_776,
            17_226.218_370_603_125,
            0.010_514_449_867_148_456,
        ),
    ] {
        let row = RowPosterior {
            obs: &obs,
            eta,
            v,
            y,
            weight: w,
            phi,
        };
        BRACKETS.with(|c| c.set(0));
        let m = row.mode(None).expect("a mode");
        assert_eq!(BRACKETS.with(std::cell::Cell::get), 0, "{eta}");
        // `f(e) = (e − η)² / 2v + w d(y, e^e) / 2φ`, whose derivative is
        // `(e − η) / v − w (y e^(−1.5 e) − e^(−0.5 e)) / φ`, and curvature
        // `1 / v + w (1.5 y e^(−1.5 e) − 0.5 e^(−0.5 e)) / φ`.
        let slope = |e: f64| (e - eta) / v - w * (y * (-1.5 * e).exp() - (-0.5 * e).exp()) / phi;
        let curvature =
            |e: f64| 1.0 / v + w * (1.5 * y * (-1.5 * e).exp() - 0.5 * (-0.5 * e).exp()) / phi;
        let e = eta + m.delta;
        let h = 1e-9 * (1.0 + e.abs());
        assert!(slope(e - h) < 0.0 && slope(e + h) > 0.0, "{eta}: {e}");
        assert!(
            (0..=1000).any(|i| curvature(e + (eta - e) * f64::from(i) / 1000.0) <= 0.0),
            "{eta}: {e}"
        );
    }
}

/// The mode of `row`, reached without the bracket, with `f'` changing sign
/// there as `slope` gives it.
fn reached(row: &RowPosterior<'_>, slope: impl Fn(f64) -> f64) {
    BRACKETS.with(|c| c.set(0));
    let m = row.mode(None).expect("a mode");
    assert_eq!(BRACKETS.with(std::cell::Cell::get), 0, "{}", row.eta);
    let e = row.eta + m.delta;
    let h = 1e-9 * (1.0 + e.abs());
    assert!(slope(e - h) < 0.0 && slope(e + h) > 0.0, "{}: {e}", row.eta);
}

/// Where the curvature is positive the step is Newton's, on a link that is
/// not the family's canonical one too: Fisher scoring closes on a Gamma
/// mode under the log link only linearly.
#[test]
fn a_row_with_positive_curvature_takes_newtons_steps() {
    let obs = KalmanObs {
        family: KalmanFamily::Gamma,
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let (eta, v, y, w, phi) = (
        -4.511_754_133_636_153_5,
        1.986_339_700_330_166_2,
        246.051_416_056_487_3,
        0.161_400_124_803_228_43,
        1.483_705_690_868_971_9,
    );
    let row = RowPosterior {
        obs: &obs,
        eta,
        v,
        y,
        weight: w,
        phi,
    };
    // `f(e) = (e − η)² / 2v + w d(y, e^e) / 2φ` with the Gamma deviance
    // `2 (y/μ − 1 − ln(y/μ))`.
    reached(&row, |e| (e - eta) / v - w * (y * (-e).exp() - 1.0) / phi);
}

/// A step under the index's rounding settles the row, however large its
/// decrement: a Gaussian mean of `e^19` under a precision of `1e23` leaves no
/// index closer to the mode.
#[test]
fn a_step_under_the_indexs_rounding_settles_the_row() {
    let obs = KalmanObs {
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let (eta, v, y, w, phi) = (
        -18.042_780_219_254_656,
        82_807.777_572_167_22,
        220_120_747.130_118_16,
        16_461.680_509_517_268,
        0.002_760_038_894_836_174_6,
    );
    let row = RowPosterior {
        obs: &obs,
        eta,
        v,
        y,
        weight: w,
        phi,
    };
    let mu = |e: f64| e.exp();
    reached(&row, |e| (e - eta) / v - w * (y - mu(e)) * mu(e) / phi);
}
