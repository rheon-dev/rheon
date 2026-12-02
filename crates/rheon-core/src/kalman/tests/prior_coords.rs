//! Review 584's M1-3: `coef_prior` is a function `x ↦ c_0 + Σ c_i x_i` in
//! the caller's units, and a change of coordinates must not move it. Under
//! `standardize` a slope waits for its feature's scale; while it waits its
//! prior slope is a known offset on the raw feature, and on the row it is
//! sized at the anchor `(m^a_i, s^a_i)`, `b_i = c_i s^a_i` and `b_0 += c_i
//! m^a_i`. So the standardized filter holds the prior it was given, and
//! predicts as the unstandardized one with the same prior does.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn cfg(standardize: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![f64::INFINITY],
        q: None,
        obs_var: Some(0.01),
        p0: 0.01,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: Some(vec![vec![0.0, 2.0]]),
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

/// The review's stream (`prior_std.py`): `y = 2x + N(0, 0.1²)`, `x ~ N(10,
/// 1)`, the prior the truth with `obs_var` and a tight `p0`. Unstandardized
/// the prediction is within the noise from its first row; standardized it
/// was 17.2 off at row 1, 9.4 at row 100 and 1.5 at row 1,000, the intercept
/// placed in the centred coordinates as if they were the caller's.
#[test]
fn a_standardized_prior_predicts_as_the_unstandardized_one() {
    let mut raw = Kalman::new(cfg(false)).unwrap();
    let mut std = Kalman::new(cfg(true)).unwrap();
    assert_eq!(std.coefficients(), vec![vec![0.0, 2.0]], "before any row");
    let mut s = 5u64;
    for t in 0..1_000 {
        let x = 10.0 + normal(&mut s);
        let y = 2.0 * x + 0.1 * normal(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        let pr = raw.step(&[x], &[Some(y)], d, 1.0).pred[0];
        let ps = std.step(&[x], &[Some(y)], d, 1.0).pred[0];
        assert_eq!(pr.is_nan(), ps.is_nan(), "row {t}");
        if ps.is_finite() {
            assert!(
                (ps - 2.0 * x).abs() < 0.5,
                "row {t}: standardized {ps} against the truth {}",
                2.0 * x
            );
            assert!((ps - pr).abs() < 0.2, "row {t}: {ps} against {pr}");
        }
    }
    let (cr, cs) = (raw.coefficients(), std.coefficients());
    assert!(
        (cr[0][0] - cs[0][0]).abs() < 0.2 && (cr[0][1] - cs[0][1]).abs() < 0.02,
        "{cr:?} against {cs:?}"
    );
}

/// The same with a learned noise, the intercept diffuse: the prior slope
/// is read as an offset on the raw feature until the slot is sized, so the
/// first innovation the intercept takes is the level net of it, and the
/// slope's sizing moves no prediction.
#[test]
fn a_standardized_prior_slope_is_an_offset_until_it_is_sized() {
    let mut c = cfg(true);
    c.obs_var = None;
    c.half_life = vec![200.0];
    c.p0 = 1e-4;
    let mut m = Kalman::new(c).unwrap();
    let mut s = 11u64;
    for t in 0..200 {
        let x = 10.0 + normal(&mut s);
        let y = 2.0 * x + 0.1 * normal(&mut s);
        let d = if t == 0 { 0.0 } else { 1.0 };
        let p = m.step(&[x], &[Some(y)], d, 1.0).pred[0];
        if p.is_finite() {
            assert!(
                (p - 2.0 * x).abs() < 0.6,
                "row {t}: {p} against {}",
                2.0 * x
            );
        }
    }
    let c = m.coefficients();
    assert!((c[0][1] - 2.0).abs() < 0.01, "{c:?}");
}
