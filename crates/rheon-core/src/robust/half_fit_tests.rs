//! One half of an adaptive try's rows fit apart (`half_fit`): under a
//! redescending norm the fit starts from the Huber fit of the same rows, and
//! what comes back with it is read from its own residuals; and the two places
//! `min_weight` withholds a row's output by Kish's size.

use super::*;
use crate::OnlineModel;
use crate::huber_refit::Rows;

const Q3: f64 = 0.674_489_750_196_081_7;

fn model(loss: RobustLoss, norm: crate::HuberNorm, kish: bool, min_weight: f64) -> Robust {
    let cfg = RobustCfg {
        n_features: 1,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss,
        ridge: 1e-6,
        standardize: false,
        min_weight,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm,
    };
    let mut m = Robust::new(cfg).expect("a valid configuration");
    m.set_min_weight_kish(kish);
    m
}

/// Rows of one feature, each `[x, y, weight 1, decay 1, scale decay 1]`.
fn buffer(data: &[(f64, f64)]) -> Vec<f64> {
    data.iter()
        .flat_map(|&(x, y)| [x, y, 1.0, 1.0, 1.0])
        .collect()
}

fn median(mut a: Vec<f64>) -> f64 {
    a.sort_by(f64::total_cmp);
    let n = a.len();
    // The least value with half the rows at or below it.
    a[n.div_ceil(2) - 1]
}

/// Iteratively reweighted least squares of a line, from `start`, at the weight
/// `psi(|r| / s) ` of each residual at the median-absolute-residual scale.
fn irls(data: &[(f64, f64)], start: (f64, f64), weight: impl Fn(f64) -> f64) -> (f64, f64) {
    let mut b = start;
    for _ in 0..2000 {
        let r: Vec<f64> = data.iter().map(|&(x, y)| y - b.0 - b.1 * x).collect();
        let s = median(r.iter().map(|r| r.abs()).collect()) / Q3;
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&(x, y), r) in data.iter().zip(&r) {
            let w = weight(r.abs() / s);
            sw += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
        }
        let slope = (sxy - sx * sy / sw) / (sxx - sx * sx / sw);
        b = ((sy - slope * sx) / sw, slope);
    }
    b
}

fn least_squares(data: &[(f64, f64)]) -> (f64, f64) {
    irls(data, (0.0, 0.0), |_| 1.0)
}

/// A third of the rows sit far out along the feature, off the line of the rest.
fn leverage_data() -> Vec<(f64, f64)> {
    (0..100)
        .map(|i| {
            let t = (f64::from(i) * 0.618_034).fract();
            let x = (f64::from(i) * 0.37).sin();
            let e = 0.05 * (f64::from(i) * 2.71).sin();
            if t < 0.3 {
                (8.0 + 0.3 * x, e)
            } else {
                (x, 1.0 + 2.0 * x + e)
            }
        })
        .collect()
}

/// Under a redescending norm a half's fit is the norm's fixed point reached
/// from the Huber fit at its default cut, not from least squares, which lies
/// in another basin here.
#[test]
fn a_redescending_half_fit_starts_from_the_huber_fit() {
    let delta = 1.5;
    let tukey = |u: f64| {
        let v = u / delta;
        if v < 1.0 {
            (1.0 - v * v) * (1.0 - v * v)
        } else {
            0.0
        }
    };
    let huber = |u: f64| if u <= 1.345 { 1.0 } else { 1.345 / u };
    let data = leverage_data();
    let warm = irls(&data, irls(&data, least_squares(&data), huber), tukey);
    let cold = irls(&data, least_squares(&data), tukey);
    assert!((warm.1 - cold.1).abs() > 0.3, "{warm:?} {cold:?}");

    let m = model(
        RobustLoss::Huber { delta },
        crate::HuberNorm::Tukey,
        false,
        1.0,
    );
    let buf = buffer(&data);
    let ages = vec![0.0; data.len()];
    let rows = Rows::new(&buf, &ages, 1);
    let v = vec![1.0; data.len()];
    let got = m.half_fit(&rows, &v, &v).expect("fits");
    assert!(
        (got.b[0] - warm.0).abs() < 1e-5 && (got.b[1] - warm.1).abs() < 1e-5,
        "{:?} against {warm:?}",
        got.b
    );

    // The scale and the ratio are those of the fit's own residuals.
    let r: Vec<f64> = data
        .iter()
        .map(|&(x, y)| y - got.b[0] - got.b[1] * x)
        .collect();
    let s = median(r.iter().map(|r| r.abs()).collect()) / Q3;
    assert!((got.s - s).abs() < 1e-9 * s, "{} against {s}", got.s);
    let rho = m.rho_at(&rows, &r, &v, &v, 2);
    assert!(
        (got.rho - rho).abs() < 1e-9 * rho,
        "{} against {rho}",
        got.rho
    );
}

/// Residuals that all lie past the cut give no information: the half gives no
/// fit.
#[test]
fn a_half_whose_ratio_is_unbounded_gives_no_fit() {
    let data: Vec<(f64, f64)> = (0..40)
        .map(|i| {
            let x = f64::from(i / 2) * 0.25 - 2.5;
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            (x, 1.0 + 2.0 * x + side)
        })
        .collect();
    let m = model(
        RobustLoss::Huber { delta: 0.1 },
        crate::HuberNorm::Huber,
        false,
        1.0,
    );
    let buf = buffer(&data);
    let ages = vec![0.0; data.len()];
    let rows = Rows::new(&buf, &ages, 1);
    let v = vec![1.0; data.len()];
    assert!(m.half_fit(&rows, &v, &v).is_none());
}

fn feed(m: &mut Robust, rows: u32, second_present: bool) {
    for i in 0..rows {
        let x = [(f64::from(i) * 0.7).sin()];
        let y1 = second_present.then_some(x[0]);
        m.step(&x, &[Some(x[0]), y1], 1.0, 1.0);
    }
}

/// Under Kish's floor a row is withheld while no target has rows enough, and a
/// floor of 0 withholds none; without the floor the targets are not masked.
#[test]
fn kishs_floor_withholds_until_a_target_has_the_rows() {
    let loss = RobustLoss::Huber { delta: 1.345 };
    let norm = crate::HuberNorm::Huber;
    let m = model(loss, norm, true, 5.0);
    assert!(m.withheld());
    let m = model(loss, norm, true, 0.0);
    assert!(!m.withheld());

    let mut m = model(loss, norm, true, 5.0);
    feed(&mut m, 8, false);
    assert!(!m.withheld());

    let mut pred = vec![1.0, 2.0];
    assert!(m.mask_kish_withheld(&mut pred));
    assert_eq!(pred[0], 1.0);
    assert!(pred[1].is_nan());

    feed(&mut m, 8, true);
    let mut pred = vec![1.0, 2.0];
    assert!(!m.mask_kish_withheld(&mut pred));
    assert_eq!(pred, [1.0, 2.0]);
}

#[test]
fn a_floor_of_zero_or_no_kish_floor_masks_nothing() {
    let loss = RobustLoss::Huber { delta: 1.345 };
    let norm = crate::HuberNorm::Huber;
    for m in [model(loss, norm, true, 0.0), model(loss, norm, false, 5.0)] {
        let mut pred = vec![1.0, 2.0];
        assert!(!m.mask_kish_withheld(&mut pred));
        assert_eq!(pred, [1.0, 2.0]);
    }
}
