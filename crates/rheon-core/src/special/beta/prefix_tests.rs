//! `ln B` at its extreme shapes, and `xᵃ yᵇ / B(a, b)` in its product and
//! log forms, against mpmath's 80 digits.

use super::super::gamma::costs;
use super::*;

fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= tol * want.abs(),
        "{at:?}: {got:e} vs {want:e}"
    );
}

/// Both shapes below 20, one of them subnormal: `Γ`'s ratio overflows and the
/// log gammas are summed.
#[test]
fn ln_beta_of_a_subnormal_shape_is_mpmaths() {
    near(ln_beta(1e-310, 5.0), 713.801_378_828_154_2, 1e-15, "");
}

/// `ln(xᵃ yᵇ / B)` with `y` the exact complement: near 1 the power is read
/// from the other side of `x`, which keeps the digits of a tiny `y`.
#[test]
fn the_log_front_reads_the_powers_from_the_small_side() {
    // (a, b, x, y, value)
    const ROWS: &[(f64, f64, f64, f64, f64)] = &[
        (1e12, 1.0, 1.0, 1e-17, -11.512935464970228),
        (1.0, 1e12, 1e-17, 1.0, -11.512935464970228),
        (2.0, 3.0, 0.75, 0.25, -2.2493405784752336),
        (3.0, 2.0, 0.25, 0.75, -2.2493405784752336),
        (1e15, 2.0, 1.0, 1e-18, -13.816510557964273),
    ];
    for &(a, b, x, y, want) in ROWS {
        near(ln_front(a, b, x, y), want, 1e-13, (a, b, x, y));
    }
}

/// The product of the powers and `1 / B` is taken only where each is a normal
/// number; elsewhere the log form is, which keeps the digits where a power
/// underflows.
#[test]
fn the_front_is_a_product_only_of_normal_factors() {
    let products = |a: f64, b: f64, x: f64| {
        costs::take();
        let v = front(a, b, x, 1.0 - x, inv_beta(a, b));
        (costs::take(), v)
    };
    assert_eq!(products(2.0, 3.0, 0.5).0, 1);
    // Both powers 2^-1000 and `1 / B` past the doubles: the product of them
    // is 0 times infinity.
    let (n, v) = products(1000.0, 1000.0, 0.5);
    assert_eq!(n, 0);
    near(v, 8.919_505_572_927_16, 1e-12, "a = b = 1000");
    // `x^a` subnormal, the whole product normal.
    let (n, v) = products(1100.0, 1.0, 0.5225);
    assert_eq!(n, 0);
    near(v, 4.123_730_951_792_719e-308, 1e-12, "a = 1100");
}

/// `1 / B(a, b)` is read from `Γ` where `a + b <= 20`, else from `ln B`.
#[test]
fn one_over_beta_is_read_from_gamma_for_small_shapes_alone() {
    for (a, b, from_gamma) in [
        (3.0, 4.0, 1),
        (15.0, 5.0, 1),
        (15.0, 10.0, 0),
        (30.0, 0.5, 0),
    ] {
        costs::take_from_gamma();
        let v = inv_beta(a, b);
        assert_eq!(costs::take_from_gamma(), from_gamma, "{a} {b}: {v}");
    }
    near(inv_beta(2.0, 3.0), 12.0, 1e-15, "");
}

#[test]
fn a_cached_pair_reads_one_over_beta() {
    near(BetaPair::new(2.0, 3.0).inv(), 12.0, 1e-15, "");
}

#[test]
fn a_quantile_outside_the_domain_is_not_a_number() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for (a, b, p) in [
        (nan, 2.0, 0.5),
        (2.0, nan, 0.5),
        (2.0, 2.0, nan),
        (0.0, 2.0, 0.5),
        (2.0, 0.0, 0.5),
        (-1.0, 2.0, 0.5),
        (2.0, -1.0, 0.5),
        (2.0, 2.0, -0.1),
        (2.0, 2.0, 1.1),
        (inf, 2.0, 0.5),
        (2.0, inf, 0.5),
    ] {
        assert!(beta_inc_inv(a, b, p).is_nan(), "{a} {b} {p}");
    }
}
