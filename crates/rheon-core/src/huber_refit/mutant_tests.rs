use super::*;

/// The released default: 500 rows, or ten a feature past 50, and none past
/// 100 features.
#[test]
fn the_released_refit_count() {
    for (features, rows) in [
        (0, 500),
        (49, 500),
        (50, 500),
        (51, 510),
        (100, 1000),
        (101, 0),
    ] {
        assert_eq!(released_refit_rows(features), rows, "{features}");
    }
}

/// The room holds as many rows as fit every target's reservation, at most
/// [`MAX_REFIT_ROWS`].
#[test]
fn the_adaptive_cap_is_the_room_over_the_rows_bytes() {
    // 2 features, no MAD: 8 (2 + 4 + 16) = 176 bytes a row and target.
    assert_eq!(adaptive_refit_cap_rows(2, 3, false, 528 * 7 + 100), 7);
    // Under the MAD, six numbers more.
    assert_eq!(adaptive_refit_cap_rows(2, 1, true, 224 * 5 + 1), 5);
    assert_eq!(adaptive_refit_cap_rows(2, 0, false, 176 * 3), 3);
    assert_eq!(
        adaptive_refit_cap_rows(2, 1, false, u64::MAX),
        MAX_REFIT_ROWS
    );
}

/// The default refit is on where the room holds two rows a coefficient,
/// the intercept counted.
#[test]
fn the_default_refit_waits_for_two_rows_a_coefficient() {
    // 3 features and an intercept: 4 coefficients, 184 bytes a row.
    assert!(default_adaptive_refit(3, 1, true, false, 184 * 8));
    assert!(!default_adaptive_refit(3, 1, true, false, 184 * 8 - 1));
    // Without the intercept, 3 coefficients.
    assert!(default_adaptive_refit(3, 1, false, false, 184 * 6));
    assert!(!default_adaptive_refit(3, 1, false, false, 184 * 6 - 1));
}

/// A refit ran to its cap at the last of its passes and not before.
#[test]
fn ran_to_cap_is_the_last_pass() {
    assert!(!status_ran_to_cap(REFIT_PASSES as u32 - 1));
    assert!(status_ran_to_cap(REFIT_PASSES as u32));
    assert!(!status_ran_to_cap(0));
}

/// `κ = (Σ v ψ² / Σ v) / (s Σ v ψ' / Σ v)²`, 1 without a scale, infinite
/// where no row has a slope.
#[test]
fn the_variance_per_row_of_information() {
    let clip = |r: f64| (r.clamp(-1.0, 1.0), if r.abs() <= 1.0 { 1.0 } else { 0.0 });
    let (r, v) = ([1.0, -2.0, 0.5, 3.0], [1.0, 2.0, 3.0, 4.0]);
    // Σ v = 10, Σ v ψ² = 1 + 2 + 3/4 + 4 = 7.75, Σ v ψ' = 1 + 3 = 4.
    let want = 0.775 / (2.0 * 0.4_f64).powi(2);
    assert!((m_rho(&r, &v, Some(2.0), clip) - want).abs() < 1e-14);
    assert_eq!(m_rho(&r, &v, None, clip), 1.0);
    // A redescending ψ that is 0 past the cut leaves no information.
    let gone = |_: f64| (0.0, 0.0);
    assert_eq!(m_rho(&r, &v, Some(2.0), gone), f64::INFINITY);
    let nan = |_: f64| (1.0, f64::NAN);
    assert_eq!(m_rho(&r, &v, Some(2.0), nan), f64::INFINITY);
}
