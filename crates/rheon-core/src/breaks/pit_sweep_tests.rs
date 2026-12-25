//! The chi-square transform past Temme's error-function form, past the
//! doubles, and outside its domain.

use super::pit::{chi2_as_normal, chi2_ratio_as_normal, slow_kish};

/// Where `a φ ≥ 685` (`a = df / 2`, `φ = ratio − 1 − ln ratio`) inside
/// Temme's `|η| ≤ 0.3`, the tail is read in logs: `z` against 80-digit
/// mpmath, the tail from the incomplete gamma's series (`ratio < 1`) or its
/// continued fraction, `ln Φ(−|z|)` solved for `z`
/// (`.claude/coord/batch-k/gen_chi2.py`). The first rows of each `df` lie
/// just past 685, where the asymptotic series' terms still show; the last
/// four have `y` past `10¹²`. Held to two ulps; the worst measured is 1.9e-16.
#[test]
fn the_far_tail_of_the_uniform_expansion_is_mpmaths() {
    const BOUND: f64 = 4e-16;
    const REF: &[(f64, f64, f64)] = &[
        (1e5, 0.842, -37.381993992551855),
        (1e5, 1.175, 37.05798421347656),
        (1e5, 0.8, -48.10622776474001),
        (1e5, 1.22, 45.98966058835139),
        (1e5, 0.75, -61.38420059226314),
        (1e5, 1.32, 65.09236270365822),
        (1e6, 0.946, -38.893098274844874),
        (1e6, 1.056, 38.88253086343937),
        (1e6, 0.8, -152.12956757490124),
        (1e6, 1.25, 163.87983463325045),
        (1e14, 0.75, -1941187.0711443308),
        (1e14, 1.25, 1638793.723620876),
        (4e14, 0.8, -3042600.9474927452),
        (4e14, 1.2, 2659206.137631731),
    ];
    for &(df, ratio, want) in REF {
        let got = chi2_ratio_as_normal(ratio, ratio - 1.0, df);
        let err = (got - want).abs() / f64::abs(want);
        assert!(
            err <= BOUND,
            "df {df} ratio {ratio}: {got} vs {want}, {err:e}"
        );
    }
}

/// Where `a · ratio` is past the doubles the tail is its leading term,
/// `z² = df (ratio − 1 − ln ratio)`: the rest is under one part in `10³⁰⁰`.
#[test]
fn a_chi_square_past_the_doubles_is_read_from_its_leading_term() {
    for (ratio, df) in [(20.0, 2e307), (1e307, 100.0), (3e307, 40.0)] {
        let want = f64::sqrt(df) * (ratio - 1.0 - f64::ln(ratio)).sqrt();
        let got = chi2_ratio_as_normal(ratio, ratio - 1.0, df);
        assert!(
            (got - want).abs() <= 1e-14 * want,
            "ratio {ratio} df {df}: {got} vs {want}"
        );
    }
}

/// Outside its domain the transform is not a number, whatever else is at an
/// edge; at a ratio of 0 it is `−∞`.
#[test]
fn outside_its_domain_the_chi_square_transform_is_not_a_number() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    for (x, df) in [
        (0.0, nan),
        (0.0, -1.0),
        (0.0, 0.0),
        (-1.0, inf),
        (-inf, 3.0),
        (nan, 3.0),
    ] {
        assert!(chi2_as_normal(x, df).is_nan(), "x {x} df {df}");
    }
    for (ratio, s, df) in [
        (nan, 0.0, inf),
        (0.0, nan, 5.0),
        (0.0, -1.0, nan),
        (0.0, -1.0, -1.0),
        (0.0, -1.0, 0.0),
        (-1.0, 0.0, inf),
    ] {
        assert!(
            chi2_ratio_as_normal(ratio, s, df).is_nan(),
            "{ratio} {s} {df}"
        );
    }
    assert_eq!(chi2_ratio_as_normal(0.0, -1.0, 5.0), -inf);
    // At infinite degrees of freedom the ratio is 1 exactly or in a tail.
    assert_eq!(chi2_ratio_as_normal(1.0, 0.0, inf), 0.0);
    assert_eq!(chi2_ratio_as_normal(1.5, 0.5, inf), inf);
    assert_eq!(chi2_ratio_as_normal(0.5, -0.5, inf), -inf);
}

/// The slow sums' Kish size is `4 K` once filled, however far past.
#[test]
fn a_long_filled_stream_has_four_times_the_fast_kish_size() {
    for x in [200.0, 1e3, 1e300, f64::INFINITY] {
        assert_eq!(slow_kish(10.0, x), 40.0, "{x}");
    }
}

/// Beside `x = df`, where `ratio − 1` is small and the expansion reads its
/// logarithm from it, at 200 and 1000 degrees of shape: `z` against 80-digit
/// mpmath's regularized incomplete gamma, `erfinv` of it, held to `10⁻¹²` of a `z` near 0.
#[test]
fn beside_its_degrees_of_freedom_the_transform_is_mpmaths() {
    const REF: &[(f64, f64, f64)] = &[
        (399.999755859375, 400.0, 0.023564426009664408),
        (400.000244140625, 400.0, 0.023581686962451203),
        (1999.9998779296875, 2000.0, 0.01053924912947606),
        (2000.0001220703125, 2000.0, 0.010543109224481928),
    ];
    for &(x, df, want) in REF {
        let got = chi2_as_normal(x, df);
        assert!(
            (got - want).abs() <= 1e-12,
            "x {x} df {df}: {got} vs {want}"
        );
    }
}
