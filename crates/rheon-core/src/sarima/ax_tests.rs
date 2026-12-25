//! What `cargo mutants` found untested in `sarima.rs`, each held against the
//! documented count or rule.

use super::est_tests::{estimated, normal, opened, params, run, simulate, some};
use super::*;
use crate::model::OnlineModel;
use crate::sarima::{poly, series};

/// A spec of the given orders at given parameters.
fn given(order: [usize; 3], seasonal_order: [usize; 4], k: usize) -> SarimaCfg {
    SarimaCfg {
        n_features: k,
        n_targets: 1,
        order,
        seasonal_order,
        params: vec![SarimaParams {
            exog: vec![0.1; k],
            ar: vec![0.001; order[0]],
            ma: vec![0.001; order[2]],
            seasonal_ar: vec![0.001; seasonal_order[0]],
            seasonal_ma: vec![0.001; seasonal_order[2]],
            sigma2: 1.0,
        }],
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: None,
        estimate: None,
        decay: Decay::Halflife(f64::INFINITY),
    }
}

/// A state written without `max_se` loads with the documented default, 0.1.
#[test]
fn an_estimate_without_max_se_is_accepted_at_a_tenth() {
    let e: SarimaEstimate =
        serde_json::from_str(r#"{"enforce_stationarity":true,"enforce_invertibility":true}"#)
            .unwrap();
    assert_eq!(e.max_se, 0.1);
    assert_eq!(SarimaEstimate::default().max_se, 0.1);
}

/// Kish's count must pass the number of parameters estimated: one a feature,
/// one a lag of each of the four polynomials, and `sigma2`.
#[test]
fn the_structural_minimum_is_the_number_of_parameters() {
    let c = given([2, 0, 3], [1, 0, 1, 40], 4);
    assert_eq!(c.structural_minimum(), 12.0);
    let c = given([1, 0, 5], [3, 1, 2, 40], 0);
    assert_eq!(c.structural_minimum(), 12.0);
}

/// Any one of the seasonal orders makes the model seasonal: `P` or `Q`
/// raises the states by a season, `D` the slots the differencing reads.
#[test]
fn one_seasonal_order_alone_is_a_season() {
    let c = given([0, 0, 0], [1, 0, 0, 12], 0);
    assert_eq!((c.states(), c.depth()), (12, 0));
    let c = given([0, 0, 0], [0, 1, 0, 12], 0);
    assert_eq!((c.states(), c.depth()), (1, 12));
    let c = given([0, 0, 0], [0, 0, 1, 12], 0);
    assert_eq!((c.states(), c.depth()), (13, 0));
    // With none, the season is not read.
    let c = given([0, 0, 0], [0, 0, 0, 12], 0);
    assert_eq!((c.states(), c.depth()), (1, 0));
}

/// A season is at least 2 slots.
#[test]
fn a_season_of_two_slots_is_the_shortest() {
    assert!(given([0, 0, 0], [1, 0, 0, 2], 0).validate().is_ok());
    let err = given([0, 0, 0], [1, 0, 0, 1], 0).validate().unwrap_err();
    assert!(err.contains("a season s of at least 2 slots"), "{err}");
}

/// A lag past what memory is set aside for is refused with the bytes it
/// needs, and, where no count of bytes holds it, says so.
#[test]
fn a_lag_too_deep_is_refused_with_the_bytes_it_needs() {
    let d = crate::lag_most(None) + 1;
    let err = given([0, d, 0], [0, 0, 0, 0], 0).validate().unwrap_err();
    // The state holds each of the `d` slots as a 9-byte double.
    let need: u64 = err
        .split(" bytes")
        .next()
        .and_then(|s| s.rsplit('(').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no byte count: {err}"));
    assert!(need >= 9 * d as u64, "{need}: {err}");
    // A state past what 64 bits count: so many targets to estimate.
    let many = SarimaCfg {
        n_targets: usize::MAX,
        params: vec![],
        estimate: Some(SarimaEstimate::default()),
        ..given([0, d, 0], [0, 0, 0, 0], 0)
    };
    let err = many.validate().unwrap_err();
    assert!(err.contains("no count of bytes holds"), "{err}");
}

/// The state's bound counts each given coefficient as one 9-byte double a
/// target, in whichever polynomial it sits. Each pair of specs has the same
/// states and differencing.
#[test]
fn each_given_coefficient_adds_nine_bytes_to_the_states_bound() {
    let bytes = |order, seasonal, k| Sarima::state_bytes(&given(order, seasonal, k));
    // `q + sQ s + 1 = 39` states: a lag added to the autoregression moves none.
    let base = bytes([3, 0, 30], [2, 0, 2, 4], 2);
    assert_eq!(bytes([4, 0, 30], [2, 0, 2, 4], 2), base + 9, "ar");
    assert_eq!(bytes([3, 0, 30], [3, 0, 2, 4], 2), base + 9, "seasonal ar");
    // `p + sP s = 38` states: a lag added to the moving average moves none.
    let base = bytes([30, 0, 3], [2, 0, 2, 4], 2);
    assert_eq!(bytes([30, 0, 4], [2, 0, 2, 4], 2), base + 9, "ma");
    assert_eq!(bytes([30, 0, 3], [2, 0, 3, 4], 2), base + 9, "seasonal ma");
    // A feature also has its ring's header, 8 bytes where the ring is empty.
    assert_eq!(bytes([30, 0, 3], [2, 0, 2, 4], 3), base + 9 + 8, "feature");
    // A random walk has no coefficient and is bounded and built all the same.
    assert!(Sarima::new(given([0, 1, 0], [0, 0, 0, 0], 0)).is_ok());
}

/// A buffered slot holds its differenced value, its weight and its `k`
/// differenced regressors, 9 bytes each.
#[test]
fn a_buffered_slot_is_nine_bytes_a_double() {
    for k in [0, 1, 3] {
        let c = given([1, 0, 0], [0, 0, 0, 0], k);
        assert_eq!(Sarima::buffer_bytes(&c), 9 * (2 + k as u64), "k = {k}");
    }
}

/// Before a target's start is accepted its coefficients are NaN, as many of
/// them as there are parameters.
#[test]
fn coefficients_not_yet_estimated_are_one_nan_a_parameter() {
    let c = SarimaCfg {
        estimate: Some(SarimaEstimate::default()),
        params: vec![],
        ..given([2, 0, 3], [1, 0, 1, 4], 1)
    };
    let m = Sarima::new(c).unwrap();
    let got = m.coefficients();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].len(), 9);
    assert!(got[0].iter().all(|v| v.is_nan()));
}

/// `held` names why a fitted start was withheld; a start still buffering
/// has not been withheld.
#[test]
fn a_start_withheld_on_the_bound_is_held_and_a_buffering_one_is_not() {
    let mut m = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 0)).unwrap();
    assert_eq!(m.held(), None);
    // A series that alternates: its autoregression fits at -1.
    let mut rng = 4;
    let ys: Vec<f64> = (0..600)
        .map(|t| if t % 2 == 0 { 5.0 } else { -5.0 } + 0.01 * normal(&mut rng))
        .collect();
    let w = vec![1.0; ys.len()];
    run(&mut m, &some(&ys[..1]), &[], &w[..1]);
    assert_eq!(m.wait(0), Some(SarimaWait::Buffering));
    assert_eq!(m.held(), None);
    run(&mut m, &some(&ys[1..]), &[], &w[1..]);
    assert_eq!(m.held(), Some(SarimaWait::OnBound));
}

/// An estimated model on the differences predicts a level: a constant added
/// to every row is added to every prediction.
#[test]
fn an_estimated_differenced_fit_moves_with_the_level() {
    let (order, seasonal) = ([1, 1, 0], [0, 0, 0, 0]);
    let truth = params(&[0.5], &[], &[], &[], 1.0);
    let n = 1500;
    let ys = simulate(order, seasonal, &truth, &[], n, 7);
    let preds = |level: f64| {
        let mut m = Sarima::new(estimated(order, seasonal, 0)).unwrap();
        let ys: Vec<f64> = ys.iter().map(|v| v + level).collect();
        run(&mut m, &some(&ys), &[], &vec![1.0; n])
    };
    let (at_0, at_1000) = (preds(0.0), preds(1000.0));
    let open = opened(&at_0).expect("the start is accepted");
    assert!(open < n - 100, "{open}");
    assert_eq!(opened(&at_1000), Some(open));
    for t in open..n {
        let moved = at_1000[t] - at_0[t];
        assert!((moved - 1000.0).abs() < 1e-6, "row {t}: {moved}");
    }
}

/// The buffer the differenced regressors are read into is kept from row to
/// row, so a row allocates none.
#[test]
fn the_regressors_buffer_is_kept_for_the_next_row() {
    let mut m = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 2)).unwrap();
    let mut out = Step::default();
    m.step_into(&[1.0, 2.0], &[Some(3.0)], 1.0, 1.0, &mut out);
    assert!(m.xw.0.capacity() >= 2, "{}", m.xw.0.capacity());
}

/// Whether `m`'s saved state is loaded after `damage`.
fn loads(m: &Sarima, damage: impl FnOnce(&mut Sarima)) -> bool {
    let mut m = m.clone();
    damage(&mut m);
    Sarima::restore(&m.state()).is_ok()
}

/// An estimated AR(1) after `n` rows.
fn fed(cfg: SarimaCfg, n: usize) -> Sarima {
    let truth = params(&[0.6], &[], &[], &[], 1.0);
    // The simulated series sits at a level of 10, which an AR without a
    // mean would read as a unit root.
    let ys: Vec<f64> = simulate([1, 0, 0], [0, 0, 0, 0], &truth, &[], n, 4)
        .iter()
        .map(|v| v - 10.0)
        .collect();
    let mut m = Sarima::new(cfg).unwrap();
    let k = m.cfg().n_features;
    run(&mut m, &some(&ys), &vec![0.0; k * n], &vec![1.0; n]);
    m
}

/// A state loads only where each part has the shape the settings give it,
/// each part on its own.
#[test]
fn a_state_of_the_wrong_shape_is_refused_whichever_part_is_wrong() {
    let m = fed(estimated([1, 0, 0], [0, 0, 0, 0], 0), 500);
    assert!(m.est[0].run.is_some(), "the start is accepted");
    assert!(loads(&m, |_| {}));
    // The run: its shape, and whether it decays as the settings do.
    assert!(!loads(&m, |m| m.est[0].run.as_mut().unwrap().x.push(0.0)));
    assert!(!loads(&m, |m| m.est[0].run.as_mut().unwrap().v2 = Some(1.0)));
    // The rings: no longer than the differencing reads.
    assert!(!loads(&m, |m| {
        m.series[0].ys.push_back(0.0);
        m.series[0].seen.push_back(true);
    }));
    // The filter: a mean and a covariance of the states' size.
    assert!(!loads(&m, |m| m.series[0].a.push(0.0)));
    assert!(!loads(&m, |m| m.series[0].p.push(0.0)));
}

/// The row's place on the grid is within half a slot.
#[test]
fn a_place_past_half_a_slot_is_refused() {
    let m = fed(estimated([1, 0, 0], [0, 0, 0, 0], 0), 50);
    for (pos, ok) in [
        (0.5, true),
        (-0.5, true),
        (0.7, false),
        (-0.7, false),
        (f64::NAN, false),
    ] {
        assert_eq!(loads(&m, |m| m.pos = pos), ok, "{pos}");
    }
}

/// A buffer holds at most its share of the cap: one at the share loads, one
/// past it does not.
#[test]
fn a_buffer_loads_up_to_its_share_of_the_cap() {
    let c = estimated([1, 0, 0], [0, 0, 0, 0], 0);
    let cap = Sarima::state_bytes(&c) + 6 * Sarima::buffer_bytes(&c);
    let c = SarimaCfg {
        max_state_bytes: Some(cap),
        ..c
    };
    assert_eq!(c.buffer_slots(), 6);
    let m = fed(c, 6);
    assert_eq!(m.est[0].buf.len(), 6);
    assert!(loads(&m, |_| {}));
    assert!(!loads(&m, |m| {
        let b = &mut m.est[0].buf;
        b.w.push_back(0.0);
        b.weight.push_back(1.0);
    }));
}

/// A buffer's forward scale is at least a half and below its ceiling under
/// a decay.
#[test]
fn a_forward_scale_out_of_its_range_is_refused() {
    let c = SarimaCfg {
        decay: Decay::Halflife(100.0),
        ..estimated([1, 0, 0], [0, 0, 0, 0], 0)
    };
    let m = fed(c, 3);
    assert!(m.est[0].buffering());
    let ceiling = forward_ceiling();
    for (g, ok) in [
        (0.5, true),
        (ceiling / 2.0, true),
        (0.25, false),
        (ceiling, false),
        (2.0 * ceiling, false),
    ] {
        assert_eq!(loads(&m, |m| m.est[0].forward = g), ok, "{g}");
    }
}

/// A decayed run's weights are finite and at or above 0, and its parameters
/// inside the region.
#[test]
fn a_decayed_run_out_of_range_is_refused() {
    let c = SarimaCfg {
        decay: Decay::Halflife(1000.0),
        ..estimated([1, 0, 0], [0, 0, 0, 0], 0)
    };
    let m = fed(c, 800);
    assert!(m.est[0].run.is_some(), "the start is accepted");
    assert!(loads(&m, |_| {}));
    for v2 in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(
            !loads(&m, |m| m.est[0].run.as_mut().unwrap().v2 = Some(v2)),
            "{v2}"
        );
    }
    assert!(!loads(&m, |m| m.est[0].run.as_mut().unwrap().x[0] = 1.5));
}

/// The model reports its own numbers of targets and features.
#[test]
fn a_model_reports_its_targets_and_features() {
    let c = SarimaCfg {
        n_targets: 3,
        n_features: 2,
        params: vec![],
        estimate: Some(SarimaEstimate::default()),
        ..given([1, 0, 0], [0, 0, 0, 0], 2)
    };
    let m = Sarima::new(c).unwrap();
    assert_eq!((m.n_targets(), m.n_features()), (3, 2));
}

/// The coefficients of `1 - phi_1 z - ... - phi_p z^p` whose partial
/// autocorrelations are `r`, by the Levinson-Durbin step up.
fn from_partials(r: &[f64]) -> Vec<f64> {
    let mut phi: Vec<f64> = Vec::new();
    for &rk in r {
        let back: Vec<f64> = phi.iter().rev().copied().collect();
        for (a, b) in phi.iter_mut().zip(back) {
            *a -= rk * b;
        }
        phi.push(rk);
    }
    phi
}

/// A factor's largest partial autocorrelation in size, and infinity where
/// one reaches 1 or is not a number.
#[test]
fn the_largest_partial_of_a_factor_is_that_of_the_partials_it_was_built_from() {
    let (mut a, mut next) = (Vec::new(), Vec::new());
    let mut most = |phi: &[f64], ma| poly::largest_partial(phi, ma, &mut a, &mut next);
    for r in [
        vec![0.7, -0.2, 0.3],
        vec![0.2, -0.5, 0.9, 0.3],
        vec![-0.1, 0.4, -0.8, 0.2, 0.5],
    ] {
        let want = r.iter().fold(0.0_f64, |m, v: &f64| m.max(v.abs()));
        let phi = from_partials(&r);
        let got = most(&phi, false);
        assert!((got - want).abs() < 1e-9, "{r:?}: {got}");
        // The moving average's sign is the other one.
        let theta: Vec<f64> = phi.iter().map(|v| -v).collect();
        let got = most(&theta, true);
        assert!((got - want).abs() < 1e-9, "ma {r:?}: {got}");
    }
    for r in [1.0, 1.5, -2.0, f64::NAN] {
        assert_eq!(most(&[r], false), f64::INFINITY, "{r}");
        assert_eq!(most(&[0.3, r], false), f64::INFINITY, "{r} last");
    }
    assert_eq!(most(&[], false), 0.0);
}

/// The stationary variance of an AR(1) is `sigma2 / (1 - phi^2)` at every
/// scale of `sigma2`: the doubling stops by the size of what it adds beside
/// what it holds.
#[test]
fn the_stationary_variance_is_right_at_every_scale() {
    for sigma2 in [1e-20, 1.0, 1e20] {
        let m = poly::Ssm::new(&[0.9], &[], &[], &[], 0, sigma2);
        let got = m.stationary_cov().unwrap()[0];
        let want = sigma2 / (1.0 - 0.81);
        assert!((got / want - 1.0).abs() < 1e-12, "{got} against {want}");
    }
}

/// White noise's stationary variance is `sigma2` itself, a variance so small
/// that its own last bit is 0 among them.
#[test]
fn white_noise_of_a_vanishing_variance_has_it_as_its_covariance() {
    for sigma2 in [1.0, 1e-310] {
        let m = poly::Ssm::new(&[], &[], &[], &[], 0, sigma2);
        assert_eq!(m.stationary_cov(), Some(vec![sigma2]), "{sigma2:e}");
    }
}

/// A packed covariance holds the upper triangle row by row, each entry the
/// mean of the pair it stands for.
#[test]
fn a_packed_matrix_holds_the_mean_of_each_pair() {
    let full = [1.0, 2.0, 7.0, 4.0, 5.0, 6.0, 9.0, 8.0, 10.0];
    let mut got = Vec::new();
    poly::pack(&full, 3, &mut got);
    assert_eq!(got, [1.0, 3.0, 8.0, 5.0, 7.0, 10.0]);
}

/// Where the prediction's variance is 0 the filter learns nothing from the
/// slot, rather than divide by it: the state stays finite and the next
/// slot's variance is the innovations'.
#[test]
fn a_slot_of_no_variance_teaches_the_filter_nothing() {
    let ssm = poly::Ssm::new(&[0.5], &[], &[], &[], 0, 2.0);
    let diff = series::Diff {
        d: 0,
        big_d: 0,
        s: 0,
    };
    let mut s = series::Series::new(0, 1, &[0.0]);
    let mut work = series::Work::default();
    s.slot(&ssm, diff, Some(1.0), 0.0, true, true, &mut work);
    assert_eq!(s.a, [0.0]);
    assert_eq!(s.p, [2.0]);
}
