//! What a `holt` config is read and refused as.

use super::*;

/// A config written before the fixed forms has neither half-life of theirs:
/// it loads with a season that never forgets and an undamped trend.
#[test]
fn a_config_without_the_fixed_forms_half_lives_neither_forgets_nor_damps() {
    let json =
        r#"{"n_targets": 1, "level_half_life": 10.0, "trend_half_life": 40.0, "min_weight": 0.0}"#;
    let c: HoltCfg = serde_json::from_str(json).expect("loads without the fields");
    assert_eq!(c.seasonal_half_life, f64::INFINITY);
    assert_eq!(c.damping_half_life, f64::INFINITY);
}

/// As many horizons as the most are taken, and one more is refused.
#[test]
fn the_most_horizons_are_taken_and_one_more_is_refused() {
    let with = |n: usize| {
        Holt::new(HoltCfg {
            horizons: (0..n).map(|k| k as f64).collect(),
            ..Default::default()
        })
    };
    assert_eq!(
        with(HOLT_MAX_HORIZONS).unwrap().n_outputs(),
        1 + 2 * HOLT_MAX_HORIZONS
    );
    let e = with(HOLT_MAX_HORIZONS + 1).unwrap_err();
    assert!(e.contains("at most 64"), "{e}");
}

/// Horizons are refused beside every fixed form that has no forecast to
/// integrate, and taken beside the one that does: a known start with no
/// season and no damping.
#[test]
fn horizons_go_beside_the_known_start_alone_of_the_fixed_forms() {
    let known = |season, periods, damping| HoltCfg {
        start: HoltStart::Known,
        season,
        season_periods: periods,
        damping_half_life: damping,
        initial_level: vec![1.0],
        initial_trend: vec![0.5],
        initial_seasonal: if periods > 0 {
            vec![vec![0.0; periods]]
        } else {
            Vec::new()
        },
        horizons: vec![2.0],
        ..Default::default()
    };
    let refused = |c: HoltCfg| {
        let e = Holt::new(c.clone()).unwrap_err();
        assert!(e.contains("forecasts of the plain level"), "{c:?}: {e}");
    };
    Holt::new(known(HoltSeason::None, 0, f64::INFINITY)).expect("the plain known start");
    refused(known(HoltSeason::Add, 4, f64::INFINITY));
    refused(known(HoltSeason::None, 0, 30.0));
    refused(known(HoltSeason::Add, 4, 30.0));
    refused(HoltCfg {
        start: HoltStart::Heuristic,
        horizons: vec![2.0],
        ..Default::default()
    });
    // The warm start is no fixed form.
    Holt::new(HoltCfg {
        horizons: vec![2.0],
        ..Default::default()
    })
    .expect("the warm start's horizons");
}
