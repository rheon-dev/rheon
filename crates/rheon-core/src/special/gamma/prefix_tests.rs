//! The prefix `xᵃ e⁻ˣ / Γ(a)` in its two forms, and the small functions the
//! tails are read through, against mpmath's 60 digits.

use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, ulps: f64, at: impl std::fmt::Debug) {
    let tol = ulps * EPS * want.abs().max(1.0);
    assert!((got - want).abs() <= tol, "{at:?}: {got:e} vs {want:e}");
}

#[test]
fn ln_gamma_1p_outside_zero_to_one_is_ln_gamma_of_one_more() {
    let half_ln_pi = 0.572_364_942_924_700_1;
    near(ln_gamma_1p(2.0), std::f64::consts::LN_2, 100.0, 2.0);
    near(ln_gamma_1p(3.0), 1.791_759_469_228_055, 100.0, 3.0);
    near(ln_gamma_1p(-0.5), half_ln_pi, 100.0, -0.5);
}

/// `ln(xᵃ e⁻ˣ / Γ(a))`. Below `a = 1` through `ln Γ(1 + a)`, which keeps the
/// digits the shifted `ln Γ(a)` loses (1e-14 of them near `a = 1`).
#[test]
fn the_log_prefix_is_mpmaths() {
    // (a, x, value)
    const SMALL: &[(f64, f64, f64)] = &[
        (0.001, 2.0, -8.906485738203294),
        (0.5, 0.25, -1.5155121234846454),
        (0.99, 1.0, -1.0058548067647097),
        (0.999, 1.5, -1.0955183955328351),
        (0.9999, 1.0, -1.0000577297915612),
        (0.999999, 1.0, -1.0000005772164875),
    ];
    const LARGE: &[(f64, f64, f64)] = &[
        (1.0, 0.5, -1.1931471805599454),
        (1.5, 0.3, -1.985176968853659),
        (5.0, 2.0, -1.712317927548219),
        (19.5, 30.0, -1.5377375665490671),
        (20.0, 20.5, 0.5686135356877559),
        (25.0, 100.0, -39.655474748410036),
        (25.0, 3.0, -30.31942218140958),
        (200.0, 201.0, 1.7273117859577134),
        (1000.0, 700.0, -54.14008816577654),
    ];
    for &(a, x, want) in SMALL {
        near(ln_prefix(a, x), want, 4.0, (a, x));
    }
    // Below 20 the shifted `ln Γ(a)` is off by up to 100 ε; from 20 up the
    // terms of size `a ln a` are never formed.
    for &(a, x, want) in LARGE {
        near(ln_prefix(a, x), want, 150.0, (a, x));
    }
}

/// The product of `pow`, `exp` and `tgamma` is taken only below `a = 170`,
/// for `x` up to 708, and only where each factor and the product are normal
/// numbers; elsewhere the log form is.
#[test]
fn the_product_form_is_taken_only_where_it_holds_its_digits() {
    let products = |a: f64, x: f64| {
        costs::take();
        let v = prefix(a, x);
        (costs::take(), v)
    };
    assert_eq!(products(5.0, 2.0).0, 1);
    assert_eq!(products(169.5, 50.0).0, 1);
    for (a, x) in [(170.0, 50.0), (170.5, 50.0), (200.0, 201.0), (100.0, 708.2)] {
        assert_eq!(products(a, x).0, 0, "{a} {x}");
    }
    // `x^a e^-x / Γ(a)` is subnormal here, so no product of it is.
    let (n, v) = products(1e-300, 20.0);
    assert!(n == 0 && v > 0.0 && v < f64::MIN_POSITIVE, "{n} {v:e}");
}

/// The next point of an inverse's bracket: a factor of 2 past an open end,
/// the geometric mean of ends more than a factor of 2 apart and the midpoint
/// of closer ones, the root formed from the ratio where the product of the
/// ends is past the doubles.
#[test]
fn a_bisection_step_is_geometric_across_wide_brackets_and_arithmetic_within() {
    assert_eq!(bisect(1.0, f64::INFINITY, 4.0), 8.0);
    assert_eq!(bisect(0.0, 5.0, 4.0), 2.0);
    assert_eq!(bisect(1.0, 100.0, 7.0), 10.0);
    assert_eq!(bisect(4.0, 100.0, 7.0), 20.0);
    assert_eq!(bisect(1.0, 2.0, 7.0), 1.5);
    assert_eq!(bisect(1.0, 3.0, 7.0), 3f64.sqrt());
    assert_eq!(bisect(8.0, 9.0, 7.0), 8.5);
    near(bisect(1e200, 1e300, 7.0) / 1e250, 1.0, 4.0, "overflow");
    near(bisect(1e-300, 1e-200, 7.0) / 1e-250, 1.0, 4.0, "underflow");
}

/// `ln(1 + t) − t` to the rounding on both sides of `|t| = ½`, where the
/// series gives way to the difference as written.
#[test]
fn log1pmx_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (-0.999, -5.908755278982136),
        (-0.9, -1.402585092994046),
        (-0.51, -0.20334988787746477),
        (-0.5, -0.19314718055994531),
        (-0.499, -0.19214917789727226),
        (-0.4, -0.1108256237659907),
        (-0.1, -0.005360515657826302),
        (-0.001, -5.003335835335002e-07),
        (1e-08, -4.999999966666667e-17),
        (0.1, -0.00468982019567514),
        (0.4, -0.06352776337878707),
        (0.499, -0.09420178087953934),
        (0.5, -0.09453489189183562),
        (0.51, -0.09789034917316704),
        (1.0, -0.3068528194400547),
        (10.0, -7.602104727201629),
        (1000.0, -993.0912452206848),
        (100000000.0, -99999981.57931924),
    ];
    for &(t, want) in ROWS {
        let got = log1pmx(t);
        assert!(
            (got - want).abs() <= 4.0 * EPS * want.abs(),
            "{t}: {got:e} vs {want:e}"
        );
    }
    assert!(log1pmx(f64::NAN).is_nan());
}

#[test]
fn the_log_of_an_upper_tail_at_no_argument_is_not_a_number() {
    assert!(ln_gamma_q(2.0, 0.0).is_nan());
    assert!(ln_gamma_q(0.5, 0.0).is_nan());
    assert!(ln_gamma_q(9.5, 0.0).is_nan());
}

/// `Q(a, x) = O(a)` for a small shape: from the smallest normal shape up it
/// is read (normal where `x` is small), and it keeps its digits for shapes
/// below 1 where `1 − P` would lose them.
#[test]
fn the_upper_tail_of_a_tiny_shape_keeps_its_digits() {
    let q = gamma_pq(f64::MIN_POSITIVE, 1e-300).1;
    let want = 1.5357422217361341e-305;
    assert!((q - want).abs() <= 1e-12 * want, "{q:e}");
    let q = gamma_pq(1e-10, 0.5).1;
    let want = 5.597735948054988e-11;
    assert!((q - want).abs() <= 1e-13 * want, "{q:e}");
}
