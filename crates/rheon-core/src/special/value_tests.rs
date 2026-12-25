//! The logarithms and quantiles the tails are read through, against mpmath's
//! 60 digits.

use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, ulps: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= ulps * EPS * want.abs(),
        "{at:?}: {got:e} vs {want:e}"
    );
}

#[test]
#[allow(clippy::approx_constant)]
fn ln_basic_is_mpmaths_from_the_subnormals_up() {
    const ROWS: &[(f64, f64)] = &[
        (1e-310, -713.8013788281542),
        (5e-324, -744.4400719213812),
        (0.3, -1.2039728043259361),
        (1.3, 0.26236426446749106),
        (1.4, 0.3364722366212129),
        (1.5, 0.4054651081081644),
        (1.9999, 0.6930971793099037),
        // Just under 1, where a mantissa near 2 would cancel `ln 2`.
        (0.9999990463256836, -9.5367477115389e-07),
        (0.999999, -1.000000500029089e-06),
        (2.0, std::f64::consts::LN_2),
        (1000.0, 6.907755278982137),
        (1e300, 690.7755278982137),
    ];
    for &(x, want) in ROWS {
        near(ln_basic(x), want, 4.0, x);
    }
    assert_eq!(ln_basic(1.0), 0.0);
    assert_eq!(ln_basic(0.0), f64::NEG_INFINITY);
    assert_eq!(ln_basic(f64::INFINITY), f64::INFINITY);
    assert!(ln_basic(f64::NAN).is_nan() && ln_basic(-1.0).is_nan());
}

#[test]
fn the_quantile_is_odd_about_a_half() {
    let p = 2f64.powi(-10);
    assert_eq!(norm_ppf(1.0 - p), -norm_ppf(p));
    assert!(norm_ppf(1.0 - p) > 3.0);
    // At a half the quantile is +0, not the −0 of a reflected one.
    assert_eq!(ndtri(0.5).to_bits(), 0.0f64.to_bits());
}

/// Below the normal range of `p` the quantile is Newton's root of the tail's
/// expansion, to mpmath's root within two ulps.
#[test]
fn the_quantile_of_a_log_probability_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (-709.0, -37.53545169805092),
        (-800.0, -39.88469483825668),
        (-1000.0, -44.6157477319694),
        (-5000.0, -99.9447481748411),
        (-1e6, -1414.2077829910174),
    ];
    for &(lp, want) in ROWS {
        near(ndtri_ln(lp), want, 1.0, lp);
    }
}

/// `ln(1 + u) − u` by its own series under `10⁻³` and by the incomplete
/// gamma's above.
#[test]
fn ln_1p_minus_u_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (-9e-4, -4.052431641431866e-07),
        (-5e-4, -1.2504168229791928e-07),
        (1e-4, -4.999666691664667e-09),
        (5e-4, -1.2495834895208594e-07),
        (9e-4, -4.047571639069905e-07),
        (2e-3, -1.997337326943982e-06),
        (-0.3, -0.056674943938732375),
    ];
    for &(u, want) in ROWS {
        near(ln_1p_minus_u(u), want, 4.0, u);
    }
    // Just under 10⁻³ the series' last term, `u⁷/7`, is some two and a half
    // units in the last place: the series is within one of them.
    const NEAR_THE_SWITCH: &[(f64, f64)] = &[
        (9.99e-4, -4.986_684_144_696_626e-7),
        (-9.99e-4, -4.993_330_835_336_669e-7),
        (9.9e-4, -4.897_268_069_589_612e-7),
        (-9.9e-4, -4.903_736_733_393_575e-7),
        (9.95e-4, -4.946_843_865_508_203e-7),
        (9.8e-4, -4.798_864_997_447_367e-7),
    ];
    for &(u, want) in NEAR_THE_SWITCH {
        near(ln_1p_minus_u(u), want, 1.0, u);
    }
}

/// Where `P` itself is a subnormal, and so holds few digits, its log is
/// summed from the series' prefactor in logs.
#[test]
fn the_log_of_a_subnormal_lower_tail_keeps_its_digits() {
    near(ln_gammainc(0.999, 1e-320), -736.0899911882823, 4.0, "");
}

#[test]
fn the_log_of_a_lower_tail_of_a_shape_that_is_not_a_number_is_none() {
    for x in [0.0, -1.0, 1.0, f64::NAN] {
        assert!(ln_gammainc(f64::NAN, x).is_nan(), "{x}");
    }
    assert!(ln_gammainc(2.0, f64::NAN).is_nan());
}
