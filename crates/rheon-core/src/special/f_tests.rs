//! The F and χ² tails against their closed forms (moved with `vector_ar`'s
//! own copy of them, PLAN 584 M13-9), and at shapes a long stream reaches.

use super::*;

fn close(a: f64, b: f64, rel: f64) {
    assert!(
        (a - b).abs() <= rel * b.abs(),
        "{a} against {b}: {} relative",
        (a - b).abs() / b.abs()
    );
}

/// `χ²(2)`'s tail is `e^{−s/2}`, in closed form.
#[test]
fn chi2_with_two_degrees_of_freedom_is_the_exponential() {
    for s in [1e-6, 0.1, 1.0, 2.0, 3.5, 10.0, 50.0, 200.0, 700.0] {
        close(chi2_sf(s, 2.0), (-s / 2.0).exp(), 1e-13);
    }
}

/// `F(2, d₂)`'s tail is `(1 + 2f/d₂)^{−d₂/2}` and `F(d₁, 2)`'s is
/// `1 − (d₁f / (d₁f + 2))^{d₁/2}`, in closed form, fractional degrees of
/// freedom included.
#[test]
fn f_with_two_degrees_of_freedom_has_a_closed_form() {
    for d2 in [1.0, 3.0, 7.5, 40.0, 1000.0, 9873.2] {
        for f in [0.01, 0.5, 1.0, 3.0, 20.0, 400.0] {
            close(
                f_sf(f, 2.0, d2),
                (1.0 + 2.0 * f / d2).powf(-d2 / 2.0),
                1e-12,
            );
        }
    }
    for d1 in [1.0, 4.0, 9.0, 2.5] {
        for f in [0.01, 0.5, 1.0, 3.0] {
            let x: f64 = d1 * f / (d1 * f + 2.0);
            close(f_sf(f, d1, 2.0), 1.0 - x.powf(d1 / 2.0), 1e-12);
        }
    }
}

/// A far tail keeps its digits: `χ²(2)` at 1400 is `e^{−700}`, near the
/// smallest normal double, and the F tail goes down with it.
#[test]
fn a_far_tail_is_relative() {
    close(chi2_sf(1400.0, 2.0), (-700.0_f64).exp(), 1e-12);
    let f = 1e6;
    close(
        f_sf(f, 2.0, 50.0),
        (1.0 + 2.0 * f / 50.0).powf(-25.0),
        1e-12,
    );
}

/// As the denominator's degrees of freedom grow, `d₁ F(d₁, d₂)` tends to
/// `χ²(d₁)`: at `d₂ = 3.3e7`, a long undecayed stream's, the two tails
/// agree to the law's own `O(1/d₂)` (the large-shape prefactor keeps the
/// digits a direct `lnΓ` difference loses there).
#[test]
fn a_large_denominator_tends_to_the_chi_square() {
    for (d1, f) in [(250.0, 1.1), (4.0, 2.5), (40.0, 1.6)] {
        let a = f_sf(f, d1, 3.3e7);
        let b = chi2_sf(d1 * f, d1);
        close(a, b, 1e-4);
    }
}

#[test]
fn outside_the_domain_is_nan_and_the_edges_are_exact() {
    assert!(f_sf(1.0, 0.0, 3.0).is_nan());
    assert!(f_sf(1.0, 2.0, -1.0).is_nan());
    assert!(f_sf(f64::NAN, 2.0, 3.0).is_nan());
    assert!(chi2_sf(1.0, 0.0).is_nan());
    assert!(chi2_sf(f64::NAN, 1.0).is_nan());
    assert_eq!(f_sf(0.0, 2.0, 3.0), 1.0);
    assert_eq!(f_sf(f64::INFINITY, 2.0, 3.0), 0.0);
    assert_eq!(chi2_sf(0.0, 3.0), 1.0);
    assert_eq!(chi2_sf(f64::INFINITY, 3.0), 0.0);
}
