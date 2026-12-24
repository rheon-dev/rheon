//! The fit's small parts at their definitions: the 3×3 inverse and the
//! finiteness of a row's likelihood.

use super::*;
use crate::oracle;

/// `inv3` is the inverse, entry by entry (the oracle's LU), and refuses a
/// singular matrix and one whose determinant overflows.
#[test]
fn the_three_by_three_inverse_is_the_inverse() {
    let m: Mat = [[4.0, 1.3, -0.7], [1.3, 3.0, 0.4], [-0.7, 0.4, 2.5]];
    let got = inv3(&m).unwrap();
    let want = oracle::inverse(&m.concat());
    for i in 0..3 {
        for j in 0..3 {
            let (g, w) = (got[i][j], want[i * 3 + j]);
            assert!((g - w).abs() < 1e-14, "({i}, {j}): {g} {w}");
        }
    }
    let singular: Mat = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 1.0]];
    assert_eq!(inv3(&singular), None);
    let huge: Mat = [[1e200, 0.0, 0.0], [0.0, 1e200, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(inv3(&huge), None);
}

/// A row whose log likelihood or whose score is not finite is refused: a
/// location score past the doubles beside a finite log likelihood, and an
/// infinite log likelihood beside a finite score.
#[test]
fn a_likelihood_with_an_infinite_term_is_refused() {
    let theta = [0.0, -700.0, NU_MIN];
    let s = libm::exp(theta[1]);
    let y = s * 1e-16;
    let z = y / s;
    let [d_mu, ..] = scores(z, NU_MIN);
    assert!((d_mu / s).is_infinite() && log_density(z, NU_MIN).is_finite());
    assert_eq!(eval(y, &theta), None);
    // `ln s = ∞`: the log likelihood is `−∞`, the score at `z = 0` finite.
    assert_eq!(eval(1.0, &[1.0, f64::INFINITY, 2.0]), None);
}

/// A light-tailed sample's maximum runs to the shape's upper bound, the
/// uniform limit of the family and no fit of it: no start is taken there. A
/// normal sample of the same size starts.
#[test]
fn a_maximum_at_the_uniform_limit_is_no_start() {
    let n = 400;
    let uniform = |i: usize| ((i * 7919 % n) as f64 + 0.5) / n as f64 * 2.0 - 1.0;
    let normal = |i: usize| super::super::ppf(((i * 7919 % n) as f64 + 0.5) / n as f64, 2.0);
    for (rows, starts) in [
        (&uniform as &dyn Fn(usize) -> f64, false),
        (&normal as &dyn Fn(usize) -> f64, true),
    ] {
        let mut fit = GedFit::new();
        let mut started = false;
        for i in 0..n {
            started |= fit.try_start(rows(i), 1.0, n, None);
        }
        assert_eq!(started, starts);
        assert_eq!(fit.started(), starts);
    }
}

/// A step crosses a row's cusp where the shape is at most 1 and the row is
/// within the step's span of the location.
#[test]
fn a_step_crosses_the_cusp_within_its_span_at_a_shape_of_at_most_one() {
    let cusp = |nu: f64, step: f64| GedLikelihood.cusp(1.5, &[1.0, 0.0, nu], step);
    for step in [0.6, -0.6, 0.5] {
        assert!(cusp(0.9, step), "{step}");
        assert!(cusp(1.0, step), "{step}");
        assert!(!cusp(1.5, step), "{step}");
    }
    for step in [0.4, -0.4] {
        assert!(!cusp(0.9, step), "{step}");
    }
}

/// `P(y − h/2 ≤ Y ≤ y + h/2)` at `θ` by Simpson's rule over the density.
fn bin_probability(y: f64, theta: &[f64; 3], h: f64) -> f64 {
    let [loc, ln_s, nu] = *theta;
    let s = libm::exp(ln_s);
    let (a, b, n) = (y - 0.5 * h, y + 0.5 * h, 4_000);
    let d = (b - a) / n as f64;
    let f = |x: f64| libm::exp(log_density((x - loc) / s, nu) - ln_s);
    let inner: f64 = (1..n)
        .map(|i| if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + d * i as f64))
        .sum();
    (f(a) + inner + f(b)) * d / 3.0
}

/// A lattice row's log likelihood is the log of its interval's probability,
/// and its score that log's derivative, at a location away from 0.
#[test]
fn a_lattice_rows_likelihood_is_its_intervals_probability() {
    let h = 0.5;
    for theta in [[1.7, 0.2, 1.6], [-2.5, -0.4, 3.0]] {
        // Within two scales of the location: far out the crate's quadrature
        // of a bin is the coarser of the two.
        for y in [0.3, -1.1, 1.4].map(|dy| theta[0] + dy) {
            let (ll, score) = eval_lattice(y, &theta, h).unwrap();
            let want = libm::log(bin_probability(y, &theta, h));
            assert!((ll - want).abs() < 1e-7, "{theta:?} {y}: {ll} {want}");
            for k in 0..3 {
                let step = 1e-5;
                let (mut up, mut down) = (theta, theta);
                up[k] += step;
                down[k] -= step;
                let d = (libm::log(bin_probability(y, &up, h))
                    - libm::log(bin_probability(y, &down, h)))
                    / (2.0 * step);
                assert!(
                    (score[k] - d).abs() < 1e-5 * d.abs().max(1.0),
                    "{theta:?} {y} {k}: {} {d}",
                    score[k]
                );
            }
        }
    }
}

/// The lattice's information does not depend on where the location is.
#[test]
fn the_lattice_information_is_the_same_at_every_location() {
    for h in [0.5, 2.0, 5.0] {
        for nu in [0.8, 1.6, 4.0] {
            let at = |loc: f64| info_lattice(&[loc, 0.0, nu], h).unwrap();
            let (zero, far) = (at(0.0), at(17.25));
            for k in 0..6 {
                assert!(
                    (zero[k] - far[k]).abs() <= 1e-9 * zero[k].abs().max(1.0),
                    "{h} {nu} {k}: {zero:?} {far:?}"
                );
            }
        }
    }
}

/// The lattice start's first guess is the normal's shape at the sample's
/// scale, `s = sd √2` for the generalized error distribution at `ν = 2`, the
/// sd floored at a quarter of the step; no guess without a positive one. The
/// start pins the log scale.
#[test]
fn the_lattice_guess_is_the_normal_at_the_floored_sd() {
    let lik = GedLatticeLikelihood { h: 0.4 };
    for (sd, used) in [(3.0, 3.0), (0.01, 0.1)] {
        let got = lik.guess(1.5, sd).unwrap();
        let want = [1.5, libm::log(used * std::f64::consts::SQRT_2), 2.0];
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 1e-12, "{sd}: {got:?} {want:?}");
        }
    }
    for sd in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(lik.guess(1.5, sd), None, "{sd}");
    }
    assert_eq!(lik.pinned(&[0.0; 3]), [[0.0, 1.0, 0.0]]);
}

/// On a lattice too, a light-tailed sample's maximum at the shape's upper
/// bound is no start, and a normal sample starts.
#[test]
fn a_lattice_maximum_at_the_uniform_limit_is_no_start() {
    let (n, h) = (400, 0.02);
    let round = move |y: f64| (y / h).round() * h;
    let uniform = |i: usize| round(((i * 7919 % n) as f64 + 0.5) / n as f64 * 2.0 - 1.0);
    let normal =
        |i: usize| round(super::super::ppf(((i * 7919 % n) as f64 + 0.5) / n as f64, 2.0));
    for (rows, starts) in [
        (&uniform as &dyn Fn(usize) -> f64, false),
        (&normal as &dyn Fn(usize) -> f64, true),
    ] {
        let mut fit = GedFit::new();
        for i in 0..n {
            fit.try_start_lattice(rows(i), 1.0, n, None, h);
        }
        assert_eq!(fit.started(), starts);
    }
}

/// A row's decay ages every buffered weight before the start and every
/// trusted sum after it.
#[test]
fn decay_ages_the_buffer_and_the_trusted_sums() {
    let mut fit = GedFit::new();
    fit.start.push(0.3, 2.0, 10);
    fit.decay(0.5);
    assert_eq!(fit.start.rows, [[0.3, 1.0]]);
    fit.fit = Some(GedState {
        theta: [0.0, 0.0, 2.0],
        anchor: [0.0, 0.0, 2.0],
        g_t: [2.0, -4.0, 6.0],
        c_t: [8.0, 0.0, 0.0, 4.0, 0.0, 2.0],
        w_t: 16.0,
    });
    fit.decay(0.5);
    let st = fit.fit.as_ref().unwrap();
    assert_eq!(st.g_t, [1.0, -2.0, 3.0]);
    assert_eq!(st.c_t, [4.0, 0.0, 0.0, 2.0, 0.0, 1.0]);
    assert_eq!(st.w_t, 8.0);
}
