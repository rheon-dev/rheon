//! `tobit`'s readings far in a tail, one-sided rows and brackets, against
//! quadratures of positive integrands, and a row far out in a stream
//! against the maximum of the likelihood its rows have.

use super::fit::{self, Design};
use super::tests::{cfg, stream};
use super::{OnlineModel, Tobit, TobitCfg};
use crate::oracle;

/// `∫₀ᴸ f(s) ds` for each of `f`'s numbers, by Simpson's rule on `n`
/// intervals, summed exactly.
fn simpson<const M: usize>(len: f64, n: usize, f: impl Fn(f64) -> [f64; M]) -> [f64; M] {
    let h = len / n as f64;
    let at: Vec<[f64; M]> = (0..=n)
        .map(|i| {
            let c = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            f(h * i as f64).map(|v| c * v)
        })
        .collect();
    std::array::from_fn(|m| oracle::sum(at.iter().map(|v| v[m])) * h / 3.0)
}

/// `λ(−z)` and its curvature `λ(λ − z)`. Mills' ratio is `R = ∫₀^∞ exp(−zt −
/// t²/2) dt` and `1 − zR = ∫₀^∞ t exp(−zt − t²/2) dt`, so with `t = s/z` and
/// `J_i = ∫₀^∞ sⁱ exp(−s − s²/(2z²)) ds` they are `z/J₀` and `J₁/J₀²`: no
/// subtraction at any `z`.
fn one_sided(z: f64) -> (f64, f64) {
    let [j0, j1] = simpson(50.0, 160_000, |s| {
        let (r, e) = (s / z, (-s).exp());
        let v = e * (-0.5 * r * r).exp();
        [v, s * v]
    });
    (z / j0, j1 / (j0 * j0))
}

/// A one-sided row's score and curvature at every distance: on both sides
/// of 5, where the reading changes form, of `1e8`, and out to `1e100`. The
/// curvature was formed as `(1 − zR)/R²`, whose error grows as `z²` ulps: it
/// was off by 2e-4 at `1e6`, and 0 or 1 by chance past `1e8`.
#[test]
fn a_one_sided_row_keeps_its_curvature_at_every_distance() {
    for z in [
        2.0, 4.0, 4.999, 5.0, 5.001, 6.0, 9.0, 38.0, 700.0, 1e4, 1e6, 3e7, 9.9e7, 1e8, 1.01e8, 3e8,
        1e9, 4.9e9, 1e12, 1e20, 1e100,
    ] {
        let (lam, curv) = one_sided(z);
        // Above −5 the curvature is `λ(a + λ)`, off by `z²` ulps at most.
        let tol = if z < 5.0 { 2e-13 } else { 1e-14 };
        for (zg, kind, sign) in [(z, fit::LEFT, -1.0), (-z, fit::RIGHT, 1.0)] {
            let r = fit::read_row(zg, 1.0, 0.0, kind).unwrap();
            assert!(
                (r.g - sign * lam).abs() <= 1e-14 * lam,
                "z={z}: {} {lam}",
                r.g
            );
            assert!((r.c - curv).abs() <= tol * curv, "z={z}: {} {curv}", r.c);
            assert!(r.c <= 1.0, "z={z}: {}", r.c);
        }
    }
}

/// `E[(a − Z)⁺]` far below 0 keeps its digits: `φ(a)(1 − zR)` with `1 − zR =
/// J₁/z²` of [`one_sided`]'s integrals.
#[test]
fn the_mean_above_a_far_limit_keeps_its_digits() {
    for z in [5.0, 5.001, 8.0, 20.0, 37.0] {
        let [j1] = simpson(50.0, 160_000, |s| {
            let r = s / z;
            [s * (-s).exp() * (-0.5 * r * r).exp()]
        });
        let want = fit::density(-z) * j1 / (z * z);
        let got = fit::excess(-z);
        assert!((got - want).abs() <= 1e-14 * want, "z={z}: {got} {want}");
    }
}

/// The information of a bracket `[t, t₂]` at `θ = 1` and `z'γ = zg`, on
/// `(z'γ, θ)`, from the moments of a normal truncated to it. With `y` the
/// latent value and `e = y − zg`, a row seen at `y` has score `(e, 1 − ye)`
/// and information `[1, −y; −y, 1 + y²]`, and a row known only to lie in the
/// bracket has the mean of the second less the variance of the first.
/// Integrated from the end nearer the fit, where the density decays as
/// `exp(−cu − u²/2)`, `c` that end's distance.
fn truncated_information(zg: f64, t: f64, t2: f64) -> [f64; 3] {
    let (c, near, side) = if t2 <= zg {
        (zg - t2, t2, -1.0)
    } else {
        (t - zg, t, 1.0)
    };
    assert!(c >= 0.0, "a bracket in a tail");
    let len = (t2 - t).min(50.0 / c.max(1.0));
    let density = |u: f64| (-c * u - 0.5 * u * u).exp();
    let [p, m1] = simpson(len, 4_000, |u| [density(u), density(u) * u]);
    let mean = m1 / p;
    // Central moments of `u`, then of `y = y₀ + side (u − mean)`.
    let [v2, v3, v4] = simpson(len, 4_000, |u| {
        let q = u - mean;
        [2, 3, 4].map(|i| density(u) * q.powi(i))
    });
    let y0 = near + side * mean;
    let (v2, v3, v4) = (v2 / p, side * v3 / p, v4 / p);
    // `y e = y² − zg y`, and `y² − zg y = const + (2y₀ − zg) q + q²`.
    let slope = 2.0 * y0 - zg;
    [
        1.0 - v2,
        -y0 + slope * v2 + v3,
        1.0 + y0 * y0 + v2 - (slope * slope * v2 + 2.0 * slope * v3 + v4 - v2 * v2),
    ]
}

/// A bracket's information in the sums, `G̃` as [`fit::sums`] adds it plus the
/// share `alpha/θ²` it counts as exact, against [`truncated_information`]: at
/// 3 to `1e9` standard deviations on both sides, for widths `d` from the
/// midpoint form through each form of the two ends (`d M` on both sides of
/// 1, the midpoint and the ends on both sides of 5 and of 8), and the matrix
/// with no negative part.
#[test]
fn a_brackets_information_keeps_its_digits_at_every_distance() {
    let d = Design {
        nf: 0,
        icpt: true,
        two: true,
        about: None,
    };
    for m in [
        3.0, 5.0, 5.2, 7.9, 8.0, 8.2, 30.0, 1e3, 1e5, 1e6, 1e7, 1e8, 1e9,
    ] {
        for dm in [1.9e-4, 2.1e-4, 1e-3, 0.03, 0.5, 0.99, 1.01, 2.0, 5.0, 20.0] {
            for sign in [-1.0, 1.0] {
                let w = dm / m;
                if 0.5 * w > m {
                    // Across 0, where nothing cancels.
                    continue;
                }
                let zg = sign * m;
                let (t, t2) = (-0.5 * w, 0.5 * w);
                let (mut gram, mut score, mut work) = ([0.0; 3], [0.0; 2], [0.0; 4]);
                let row = [t, t2, fit::INTERVAL, 1.0];
                let (exact, all) =
                    fit::sums(&d, &row, 1.0, &[zg, 1.0], &mut gram, &mut score, &mut work);
                assert_eq!(all, 1.0, "m={zg} d={w}: the row is read");
                let got = [gram[0], gram[1], gram[2] + exact];
                let want = truncated_information(zg, t, t2);
                for i in 0..3 {
                    assert!(
                        (got[i] - want[i]).abs() < 2e-8,
                        "m={zg} d={w} [{i}]: {got:?} {want:?}"
                    );
                }
                assert!(
                    gram[0] >= 0.0 && gram[0] * gram[2] >= gram[1] * gram[1] * (1.0 - 1e-12),
                    "m={zg} d={w}: {gram:?}"
                );
            }
        }
    }
}

/// The maximum over `(μ, σ)` of the likelihood of targets with one mean,
/// censored below at 0, by successive refinement of a grid: `n₀ ln Φ(−μ/σ) −
/// n₁ ln σ − Σ (y − μ)²/(2σ²)`, `Φ` by [`simpson`].
fn one_mean_maximum(ys: &[f64]) -> (f64, f64) {
    let above: Vec<f64> = ys.iter().copied().filter(|&y| y > 0.0).collect();
    let (n0, n1) = ((ys.len() - above.len()) as f64, above.len() as f64);
    let (s1, s2) = (
        above.iter().sum::<f64>(),
        above.iter().map(|y| y * y).sum::<f64>(),
    );
    let ll = |mu: f64, sigma: f64| {
        let [p] = simpson(10.0, 400, |u| [fit::density(mu / sigma + u)]);
        n0 * p.ln() - n1 * sigma.ln() - (s2 - 2.0 * mu * s1 + n1 * mu * mu) / (2.0 * sigma * sigma)
    };
    let (mut mu, mut sigma, mut h) = (s1 / ys.len() as f64, 1.5, 0.4);
    while h > 1e-7 {
        let mut best = (f64::NEG_INFINITY, mu, sigma);
        for i in -2..=2 {
            for j in -2..=2 {
                let (a, b) = (mu + h * f64::from(i), sigma + h * f64::from(j));
                let v = if b > 0.05 {
                    ll(a, b)
                } else {
                    f64::NEG_INFINITY
                };
                if v > best.0 {
                    best = (v, a, b);
                }
            }
        }
        if (best.1, best.2) == (mu, sigma) {
            h *= 0.5;
        }
        (mu, sigma) = (best.1, best.2);
    }
    (mu, sigma)
}

/// 2,000 good rows, one censored row at `x`, 2,000 good rows. The row's
/// likelihood `Φ(−(β₀ + β₁x)/σ)` holds the slope at or below about `−β₀/x`,
/// at no cost once it is there, so the maximum of these rows' likelihood
/// goes to that of a slope of 0 as `x` grows: the row takes the slope, and
/// the intercept and noise are those of the good rows with one mean. The
/// fit read a curvature of 0 at some of these `x`, and its coefficients
/// went to `1e28`.
#[test]
fn a_censored_row_far_out_leaves_the_maximum_of_its_likelihood() {
    let before = stream(1, 2_000, 5, Some(0.0), None);
    let after = stream(1, 2_000, 6, Some(0.0), None);
    let ys: Vec<f64> = before.iter().chain(&after).map(|r| r.1).collect();
    let (mu, sigma) = one_mean_maximum(&ys);
    for x in [1e6, 1e8, 2e8, 1e9, 2e9, 1e10, 1e12] {
        for sign in [1.0, -1.0] {
            let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
            for (f, y) in &before {
                m.step(f, &[Some(*y)], 1.0, 1.0);
            }
            // At `−x` the good slope explains the row, which then teaches
            // nothing.
            m.step(&[sign * x], &[Some(0.0)], 1.0, 1.0);
            for (f, y) in &after {
                m.step(f, &[Some(*y)], 1.0, 1.0);
            }
            let c = &m.coefficients()[0];
            assert_eq!(m.solve_failures(), 0, "x={x}");
            if sign < 0.0 {
                assert!((c[1] - 0.5).abs() < 0.1, "x=-{x}: {c:?}");
                continue;
            }
            // A standard error of either is about 0.03: held to a tenth.
            assert!(
                (c[0] - mu).abs() < 3e-3 && (c[2] - sigma).abs() < 3e-3,
                "x={x}: {c:?} against {mu} {sigma}"
            );
            assert!(c[1] < 0.0 && c[1] * x > -20.0, "x={x}: {c:?}");
        }
    }
}

/// The same with a bracket far out, `[0, 1]` at `x`, beside good brackets of
/// width 1: a target near 0 at `x` fixes the slope at `−β₀/x`.
#[test]
fn a_bracket_far_out_leaves_the_maximum_of_its_likelihood() {
    let run = |x: f64| {
        let mut m = Tobit::new(TobitCfg {
            left: None,
            brackets: vec![true],
            ..cfg(1, None, None)
        })
        .unwrap();
        let mut take = |f: &[f64], lo: f64| {
            m.step(f, &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
        };
        for (f, y) in stream(1, 2_000, 5, None, None) {
            take(&f, y.floor());
        }
        take(&[x], 0.0);
        for (f, y) in stream(1, 2_000, 6, None, None) {
            take(&f, y.floor());
        }
        assert_eq!(m.solve_failures(), 0, "x={x}");
        m.coefficients()[0].clone()
    };
    // The bracket's midpoints' mean and deviation, less the width's own
    // variance (Sheppard's correction): a standard error is about 0.025.
    let ys: Vec<f64> = [5, 6]
        .iter()
        .flat_map(|&s| stream(1, 2_000, s, None, None))
        .map(|r| r.1.floor() + 0.5)
        .collect();
    let mean = ys.iter().sum::<f64>() / 4e3;
    let sd = (ys.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / 4e3 - 1.0 / 12.0).sqrt();
    for x in [1e4, 1e6, 1e8, 2e8, 1e9, 2e9, 1e10] {
        let c = run(x);
        assert!(
            (c[0] - mean).abs() < 5e-3 && (c[2] - sd).abs() < 5e-3,
            "x={x}: {c:?} against {mean} {sd}"
        );
        assert!((c[0] + c[1] * x - 0.5).abs() < 1.5, "x={x}: {c:?}");
    }
}
