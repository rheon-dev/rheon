//! The bisection fallback of the power link's step, called on its own: its
//! root in closed form at `m = 1`, its bracket at `a = 0`, and the rows it
//! refuses.

use super::*;

/// At `m = 1` the root of `u − a − c / u` is the positive root of
/// `u² − a u − c`, for `a` well above, about and below 0.
#[test]
fn the_bracketed_root_is_the_quadratics_at_m_of_one() {
    for a in [30.0, 10.0, 3.0, 0.5, 0.0, -0.5, -10.0] {
        for c in [1e-3, 1.0, 100.0] {
            let r = f64::sqrt(a * a + 4.0 * c);
            let want = if a >= 0.0 {
                0.5 * (a + r)
            } else {
                2.0 * c / (r - a)
            };
            let got = prox_root_bracketed(a, c, 1.0).unwrap_or_else(|| panic!("a {a} c {c}"));
            assert!((got.u / want - 1.0).abs() < 1e-12, "a {a} c {c}: {got:?}");
            assert!((got.mu * got.u - 1.0).abs() < 1e-12, "a {a} c {c}: {got:?}");
        }
    }
}

/// At `a = 0` the root is `c^(1/(m + 1))` and both ends of the bracket are
/// there, so it is closed in far fewer halvings than the doubles' range
/// takes.
#[test]
fn the_bracket_at_a_of_zero_is_the_root() {
    for (c, m) in [(3.0, 1.0), (0.01, 0.5), (50.0, 2.0)] {
        let got = prox_root_bracketed(0.0, c, m).unwrap();
        let want = f64::powf(c, 1.0 / (m + 1.0));
        assert!((got.u / want - 1.0).abs() < 1e-12, "c {c} m {m}: {got:?}");
        assert!(got.passes <= 20, "c {c} m {m}: {got:?}");
    }
}

/// No step is taken for an `m` that is not above 0 and finite, or an `a`
/// that is not finite.
#[test]
fn the_bracket_refuses_an_exponent_or_an_end_it_cannot_take() {
    for m in [0.0, -0.5, -2.0, f64::INFINITY, f64::NAN] {
        for a in [-1.0, 0.0, 1.0] {
            for c in [0.1, 1.0, 10.0] {
                assert!(prox_root_bracketed(a, c, m).is_none(), "a {a} c {c} m {m}");
            }
        }
    }
    for a in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(prox_root_bracketed(a, 1.0, 1.0).is_none(), "a {a}");
    }
}

/// A Newton step counts as at the root by rounding where it is a few ulps of
/// the iterate, not a share of it.
#[test]
fn a_step_at_the_roots_rounding_is_a_few_ulps() {
    let ulps = ROOT_ROUNDING / f64::EPSILON;
    assert!((4.0..=1024.0).contains(&ulps), "{ulps}");
}
