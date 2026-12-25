//! The plan `coef_half_life`'s discount makes for a covariance: which path
//! decides it and the per-slot factor, `min(2^(d / (2 h)), sqrt(cap / P_ii))`
//! for a slot with a half-life `h`.

use super::*;

/// What a scratch buffer holds where nothing was written to it.
const UNWRITTEN: f64 = -7.0;

fn filter(intercept: bool, k: usize, half_life: Vec<f64>, standardize: bool) -> Kalman {
    Kalman::new(KalmanCfg {
        n_features: k - usize::from(intercept),
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(200.0),
        half_life,
        q: None,
        obs_var: Some(1.0),
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    })
    .unwrap()
}

/// The covariance with `d` down its diagonal and zeros elsewhere (in
/// `FACTOR` form, the factor itself).
fn diagonal(d: &[f64]) -> Vec<f64> {
    let k = d.len();
    let mut p = vec![0.0; k * k];
    for i in 0..k {
        p[i * k + i] = d[i];
    }
    p
}

/// The plan over one clock step, with the two scratch buffers it was handed:
/// the diagonal it read and the per-slot factors.
fn plan<const FACTOR: bool>(
    m: &Kalman,
    p: &[f64],
    d_clock: f64,
    cap: f64,
    f: Option<f64>,
) -> (DiscountPlan, Vec<f64>, Vec<f64>) {
    let k = m.cfg.k_total();
    let (a, c, phi) = (vec![1.0; k], vec![0.0; k], vec![1.0; k]);
    let (mut diag, mut scale) = (vec![UNWRITTEN; k], vec![UNWRITTEN; k]);
    let mut g = vec![0.0; k];
    let made = m.discount_factors_with_f::<FACTOR>(
        p, d_clock, cap, &a, &c, &phi, &mut diag, &mut scale, &mut g, f,
    );
    (made, diag, scale)
}

fn uniform(made: &DiscountPlan) -> f64 {
    match made {
        DiscountPlan::Uniform(s) => *s,
        _ => panic!("not a uniform discount"),
    }
}

/// A standardized filter whose intercept alone is sized, well under the cap:
/// the fast path decides it from the covariance's diagonal, and neither the
/// diagonal in current coordinates nor the per-slot factors are formed.
#[test]
fn an_intercept_sized_alone_is_discounted_without_reading_the_current_diagonal() {
    let m = filter(true, 3, vec![10.0], true);
    let (made, diag, scale) = plan::<false>(&m, &diagonal(&[1.0, 0.0, 0.0]), 1.0, 1000.0, None);
    assert_eq!(uniform(&made), (1.0f64 / 20.0).exp2());
    assert_eq!(diag, vec![UNWRITTEN; 3]);
    assert_eq!(scale, vec![UNWRITTEN; 3]);
}

/// A clock step too small to move the factor off 1 discounts nothing.
#[test]
fn a_step_whose_factor_rounds_to_one_is_no_discount() {
    let m = filter(true, 3, vec![10.0], false);
    let (made, ..) = plan::<false>(&m, &diagonal(&[1.0, 1.0, 1.0]), 1e-18, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Noop));
}

/// Two slopes past the trace bound under a cap, the intercept diffuse: two
/// slots with a finite half-life, so the eigen-direction cap decides.
#[test]
fn two_sized_slopes_under_an_open_intercept_go_to_the_eigen_cap() {
    let m = filter(true, 3, vec![10.0], true);
    let (made, ..) = plan::<false>(&m, &diagonal(&[0.0, 600.0, 600.0]), 1.0, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Eigen));
}

/// One sized slot, past the cap, and one unsized: the sized one is held where
/// it is and the unsized one is left alone, which is no discount at all, and
/// no eigen-direction question.
#[test]
fn one_slot_past_the_cap_and_one_unsized_discount_nothing() {
    let m = filter(false, 2, vec![10.0], false);
    let (made, _, scale) = plan::<false>(&m, &diagonal(&[5000.0, 0.0]), 1.0, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Noop));
    assert_eq!(scale, vec![1.0, 1.0]);
}

/// Per-slot half-lives: the same one for two slots is one factor,
/// `2^(d / (2 h))`; different ones are factors of their own.
#[test]
fn per_slot_half_lives_make_one_factor_only_where_they_agree() {
    let p = diagonal(&[1.0, 2.0]);
    let same = filter(false, 2, vec![10.0, 10.0], false);
    let (made, ..) = plan::<false>(&same, &p, 1.0, f64::INFINITY, None);
    assert_eq!(uniform(&made), (1.0f64 / 20.0).exp2());

    let differ = filter(false, 2, vec![10.0, 20.0], false);
    let (made, _, scale) = plan::<false>(&differ, &p, 1.0, f64::INFINITY, None);
    assert!(matches!(made, DiscountPlan::General { coupled: false }));
    assert_eq!(scale, vec![(1.0f64 / 20.0).exp2(), (1.0f64 / 40.0).exp2()]);
}

/// A factor's entry is a standard deviation, held under `sqrt(cap)`: the
/// factor `f` where `d f` is under it, `sqrt(cap) / d` where it is not, the
/// two told apart down to a part in `10^12`.
#[test]
fn a_factor_slot_is_scaled_up_to_the_square_root_of_the_cap_and_no_further() {
    let m = filter(false, 1, vec![10.0], false);
    let (d, cap) = (40.0, 10_000.0);
    let held = 100.0 / 40.0;
    for f in [4.0, 2.5125, 2.5 * (1.0 + 5e-13)] {
        let (made, ..) = plan::<true>(&m, &[d], 1.0, cap, Some(f));
        assert_eq!(uniform(&made), held, "f = {f}");
    }
    let (made, ..) = plan::<true>(&m, &[d], 1.0, cap, Some(2.0));
    assert_eq!(uniform(&made), 2.0);
}

/// A covariance's entry is a variance, held under the cap: the factor `f`
/// where `d f²` is under it, `sqrt(cap / d)` where it is not.
#[test]
fn a_covariance_slot_is_scaled_up_to_the_cap_and_no_further() {
    let m = filter(false, 1, vec![10.0], false);
    let cap = 100.0;
    for (d, f) in [(10.0, 4.0), (40.0, 8.0), (25.0, 2.0 * (1.0 + 2.5e-13))] {
        let (made, ..) = plan::<false>(&m, &[d], 1.0, cap, Some(f));
        assert_eq!(uniform(&made), (cap / d).sqrt(), "d = {d}, f = {f}");
    }
}

/// Where `cap / d` is past the doubles, the factor is still `sqrt(cap / d)`,
/// taken as the ratio of the two roots.
#[test]
fn a_cap_past_a_slot_by_more_than_the_doubles_span_still_bounds_it() {
    let m = filter(false, 1, vec![10.0], false);
    let (made, ..) = plan::<false>(&m, &[1e-100], 1.0, 1e300, Some(1e250));
    assert!((uniform(&made) / 1e200 - 1.0).abs() < 1e-12);
}
