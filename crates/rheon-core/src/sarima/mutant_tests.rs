//! What `cargo mutants` found untested in `sarima.rs`, each held against the
//! documented count or rule.

use super::*;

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
