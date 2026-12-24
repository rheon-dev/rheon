//! `ordinal`'s arithmetic against its definitions: each helper of a row's
//! step and of the batch fit, computed a second way here from the formulas
//! in the module docs (quadrature, dense matrix products, central
//! differences), never from the code under test.

use super::fit::{self, density_deriv_diff};
use super::*;

const LINKS: [OrdinalLink; 3] = [
    OrdinalLink::Logit,
    OrdinalLink::Probit,
    OrdinalLink::Cloglog,
];

/// The latent density `f`, its derivative `f'` and its second derivative
/// `f''` in plain arithmetic.
fn density(link: OrdinalLink, u: f64) -> (f64, f64, f64) {
    match link {
        OrdinalLink::Logit => {
            // f = e^{-u} / (1 + e^{-u})², written by the cosh for symmetry.
            let f = 0.25 / (0.5 * u).cosh().powi(2);
            (f, -f * (0.5 * u).tanh(), f * (1.0 - 6.0 * f))
        }
        OrdinalLink::Probit => {
            let f = (-0.5 * u * u).exp() / std::f64::consts::TAU.sqrt();
            (f, -u * f, (u * u - 1.0) * f)
        }
        OrdinalLink::Cloglog => {
            let e = u.exp();
            let f = (u - e).exp();
            (f, (1.0 - e) * f, (1.0 - 3.0 * e + e * e) * f)
        }
    }
}

/// Composite Simpson's rule of `g` on `[a, b]`.
fn simpson(a: f64, b: f64, g: impl Fn(f64) -> f64) -> (f64, f64) {
    let n = 1 << 16;
    let h = (b - a) / n as f64;
    let (mut s, mut mass) = (g(a) + g(b), g(a).abs() + g(b).abs());
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        let v = g(a + h * i as f64);
        s += w * v;
        mass += w * v.abs();
    }
    (s * h / 3.0, mass * h.abs() / 3.0)
}

/// `f'(u_b) − f'(u_a) = ∫ f''`, to its digits for a narrow gap as for a
/// wide one, in the middle and in the tails. A difference of the two
/// derivatives loses every digit of a gap of 1e-12.
#[test]
fn a_density_derivatives_difference_is_the_integral_of_the_second_derivative() {
    for link in LINKS {
        for mid in [
            -30.0, -20.0, -11.0, -6.0, -2.3, -0.4, 0.0, 0.9, 2.7, 3.6, 4.5, 6.0, 9.0,
        ] {
            for d in [1e-12, 1e-8, 1e-4, 0.02, 0.09, 0.0999, 0.1001, 0.7, 3.0] {
                let (u_a, u_b) = (mid - 0.5 * d, mid + 0.5 * d);
                let (want, mass) = simpson(u_a, u_b, |u| density(link, u).2);
                if !(mass > 1e-280) {
                    continue;
                }
                let got =
                    density_deriv_diff(link, u_a, u_b, density(link, u_a).1, density(link, u_b).1);
                // A gap below 0.1 is read by quadrature where `f''` is smooth
                // over it; past that the difference of `f'` itself carries the
                // rounding of its two terms.
                let slack = density(link, u_a).1.abs().max(density(link, u_b).1.abs());
                let smooth = d < 0.1
                    && match link {
                        OrdinalLink::Logit => true,
                        OrdinalLink::Probit => d * mid.abs().max(1.0) < 1.0,
                        OrdinalLink::Cloglog => mid < 3.0,
                    };
                let tol = 1e-11 * mass + if smooth { 0.0 } else { 1e-14 * slack };
                assert!(
                    (got - want).abs() <= tol,
                    "{link:?} mid {mid} d {d}: {got:e} {want:e}"
                );
            }
        }
    }
}

/// A gap of no width, a negative one, and a gap with an end at infinity (an
/// outer threshold) have no difference to read: 0, whatever the two ends'
/// derivatives are.
#[test]
fn a_gap_with_no_finite_width_has_no_difference() {
    for link in LINKS {
        for (a, b) in [
            (0.4, 0.4),
            (0.9, 0.3),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (f64::NAN, 1.0),
        ] {
            assert_eq!(
                density_deriv_diff(link, a, b, 0.25, -0.5),
                0.0,
                "{link:?} {a} {b}"
            );
        }
    }
}

/// `ln f(u)` in the form that keeps its digits in both tails.
fn ln_density(link: OrdinalLink, u: f64) -> f64 {
    match link {
        OrdinalLink::Logit => -u.abs() - 2.0 * (-u.abs()).exp().ln_1p(),
        OrdinalLink::Probit => -0.5 * u * u - 0.5 * std::f64::consts::TAU.ln(),
        OrdinalLink::Cloglog => u - u.exp(),
    }
}

/// How far past `u`, towards `dir`, the density falls to `e^-45` of its
/// value at `u`: what is past it adds nothing to an integral from `u`.
fn reach(link: OrdinalLink, u: f64, dir: f64) -> f64 {
    let at = ln_density(link, u);
    let mut l = 1e-3;
    while ln_density(link, u + dir * l) > at - 45.0 {
        l *= 1.25;
    }
    u + dir * l
}

/// One class `(lo, hi]` of the latent variable, from the definitions: its
/// probability, the two ratios `A = f(lo)/p`, `B = f(hi)/p` (0 at an
/// infinite end), `B − A = ∫f'/p`, and the parts of its curvature `O =
/// α j_a j_a' + β j_b j_b' + AB (j_b − j_a)(j_b − j_a)'`, where `−∂² ln p`
/// in the lower end is `A² + f'(lo)/p = α + AB` and in the upper end `B² −
/// f'(hi)/p = β + AB`.
#[derive(Debug, Clone, Copy)]
struct Class {
    p: f64,
    a: f64,
    b: f64,
    bma: f64,
    alpha: f64,
    beta: f64,
    ab: f64,
    /// The size of the terms `alpha` and `beta` are a difference of, over
    /// which their rounding is read.
    mass: f64,
}

fn class(link: OrdinalLink, lo: f64, hi: f64) -> Class {
    let from = if lo.is_finite() {
        lo
    } else {
        reach(link, hi, -1.0)
    };
    let to = if hi.is_finite() {
        hi
    } else {
        reach(link, lo, 1.0)
    };
    let p = simpson(from, to, |u| density(link, u).0).0;
    let end = |u: f64| {
        if u.is_finite() {
            let (f, fp, _) = density(link, u);
            (f / p, fp / p)
        } else {
            (0.0, 0.0)
        }
    };
    let (a, fa) = end(lo);
    let (b, fb) = end(hi);
    let int_fp = simpson(from, to, |u| density(link, u).1).0;
    // An infinite end's density is 0, so `∫f'` runs from or to 0.
    let bma = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => int_fp / p,
        (false, _) => b,
        (_, false) => -a,
    };
    let ab = a * b;
    Class {
        p,
        a,
        b,
        bma,
        alpha: if lo.is_finite() { a * a + fa - ab } else { 0.0 },
        beta: if hi.is_finite() { b * b - fb - ab } else { 0.0 },
        ab,
        mass: a * a + b * b + fa.abs() + fb.abs(),
    }
}

/// The class intervals that cross every arm of the helpers: the middle, both
/// tails of each link, gaps from 1e-4 to 50.
fn intervals(link: OrdinalLink) -> Vec<(f64, f64)> {
    let mids: &[f64] = match link {
        OrdinalLink::Logit => &[
            -30.0, -12.0, -8.5, -3.0, -0.5, 0.0, 0.3, 3.0, 8.5, 12.0, 30.0,
        ],
        OrdinalLink::Probit => &[
            -25.0, -11.0, -9.0, -7.5, -3.0, -0.5, 0.0, 0.3, 3.0, 7.5, 9.0, 11.0, 25.0,
        ],
        OrdinalLink::Cloglog => &[
            -30.0, -12.0, -3.0, -0.5, 0.0, 0.3, 1.0, 2.0, 3.0, 3.5, 4.5, 5.5,
        ],
    };
    let mut out = Vec::new();
    for &mid in mids {
        for d in [
            1e-4, 0.01, 0.05, 0.099, 0.101, 0.4, 0.9, 1.1, 2.5, 5.0, 20.0,
        ] {
            let (lo, hi) = (mid - 0.5 * d, mid + 0.5 * d);
            // Past this the oracle's own probability is 0 in the doubles.
            let low = match link {
                OrdinalLink::Logit => ln_density(link, lo).max(ln_density(link, hi)) > -600.0,
                OrdinalLink::Probit => ln_density(link, lo).max(ln_density(link, hi)) > -600.0,
                OrdinalLink::Cloglog => hi < 6.0 && lo > -500.0,
            };
            if low {
                out.push((lo, hi));
            }
        }
    }
    out
}

fn near(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        (got - want).abs() <= scale,
        "{what}: {got:e}, by its definition {want:e}"
    );
}

/// Every class of three against its definition: `B − A` (the score on `η`),
/// and the parts `α`, `β`, `AB` of the class's own curvature, at the
/// thresholds the class lies between.
#[test]
fn each_classs_score_and_curvature_are_their_definitions() {
    for link in LINKS {
        for (lo, hi) in intervals(link) {
            let theta = [lo, hi];
            let mut cats = Cats::default();
            cats.eval(link, &theta, 0.0);
            let ends = [(f64::NEG_INFINITY, lo), (lo, hi), (hi, f64::INFINITY)];
            for (c, &(l, h)) in ends.iter().enumerate() {
                let want = class(link, l, h);
                if !(want.p > 1e-250) || !cats.scored(c) {
                    continue;
                }
                let what = format!("{link:?} ({l}, {h}] class {c}");
                // The roundings of the thresholds and of the quadrature.
                let rel = 3e-10;
                near(
                    fit::b_minus_a(link, &theta, 0.0, &cats, c),
                    want.bma,
                    rel * (want.bma.abs() + 1e-3 * (want.a + want.b)) + 1e-14,
                    &format!("{what} B - A"),
                );
                let (alpha, beta, ab) = fit::observed(link, &theta, 0.0, &cats, c);
                let slack = rel * (want.alpha.abs() + want.beta.abs()) + 1e-11 * want.mass;
                near(alpha, want.alpha, slack, &format!("{what} alpha"));
                near(beta, want.beta, slack, &format!("{what} beta"));
                if c == 1 {
                    near(ab, want.ab, rel * want.ab, &format!("{what} AB"));
                }
            }
        }
    }
}
