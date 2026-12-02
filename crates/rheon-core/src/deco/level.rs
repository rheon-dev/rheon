//! The bounded level's map (PLAN 584 M14-6): `g_n(ρ) = E[u]` for a row of
//! `n` Gaussian columns at equicorrelation `ρ`, and its inverse.
//!
//! In a standardised row the mean direction and the rest are independent:
//! `S₁²/n = a = (1 + (n − 1)ρ)·χ²₁` and `S₂ − S₁²/n = b = (1 − ρ)·χ²_{n−1}`,
//! so `u = (n/(n − 1))·a/(a + b) − 1/(n − 1)`. With `B = χ²₁/(χ²₁ +
//! χ²_{n−1}) ~ Beta(1/2, (n − 1)/2)` and `κ = (1 + (n − 1)ρ)/(1 − ρ)`,
//! `a/(a + b) = κB/(1 − (1 − κ)B)`. `u` does not see the row's scale, so
//! `g_n` is the same under every elliptical law with that correlation.
//!
//! `B = t²/(1 + t²)`, `t = eˣ` turns `E[κB/(1 − (1 − κ)B)]` into
//!
//! ```text
//! ∫ κ e³ˣ/(1 + κe²ˣ)·(1 + e²ˣ)^(−n/2) dx  /  ∫ eˣ (1 + e²ˣ)^(−n/2) dx
//! ```
//!
//! over the whole line, both analytic in the strip `|Im x| < π/2`, where the
//! trapezoid rule of step `h` errs by about `e^(−π²/h)`: below `1e-16` at
//! `h = 1/10` (the strip narrows as `n` grows: at `1/4` it erred by 2e-13 at `n = 10`). At `n = 2` it is `√κ/(1 + √κ)` exactly (`E[X/(X + cY)]` for
//! two `χ²₁`).

/// The trapezoid's step and half-range in `x`: the integrands fall as
/// `eˣ` to the left and at least as `e⁻ˣ` to the right.
const STEP: f64 = 0.1;
const REACH: f64 = 42.0;

/// `E[a/(a + b)]` at `κ` for `n` columns, and its derivative in `κ`.
fn share(kappa: f64, n: f64) -> (f64, f64) {
    if n == 2.0 {
        let r = kappa.sqrt();
        // d/dκ √κ/(1 + √κ) = 1/(2√κ (1 + √κ)²).
        return (r / (1.0 + r), 0.5 / (r * (1.0 + r) * (1.0 + r)));
    }
    let (mut num, mut dnum, mut den) = (0.0, 0.0, 0.0);
    let steps = (2.0 * REACH / STEP) as usize;
    for i in 0..=steps {
        let x = -REACH + i as f64 * STEP;
        let ex = libm::exp(x);
        let y = ex * ex;
        let tail = libm::exp(-0.5 * n * libm::log1p(y));
        let ky = 1.0 + kappa * y;
        num += kappa * y * ex / ky * tail;
        dnum += y * ex / (ky * ky) * tail;
        den += ex * tail;
    }
    (num / den, dnum / den)
}

/// `g_n(ρ) = E[u]` and its derivative in `ρ`.
pub(super) fn mean_u(rho: f64, n: f64) -> (f64, f64) {
    let kappa = (1.0 + (n - 1.0) * rho) / (1.0 - rho);
    let (s, ds) = share(kappa.max(0.0), n);
    let dkappa = n / ((1.0 - rho) * (1.0 - rho));
    ((n * s - 1.0) / (n - 1.0), n / (n - 1.0) * ds * dkappa)
}

/// `g_n⁻¹(ū)`: the equicorrelation whose expected `u` is `ū`, for `n ≥ 2`
/// columns. `ū` at or past `g_n`'s ends, `−1/(n − 1)` and 1, reads them.
/// Newton's steps kept inside a bracket that bisects where a step leaves
/// it; NaN for `ū` not a number or fewer than two columns.
pub(super) fn level_of(u_bar: f64, n: f64) -> f64 {
    if !(u_bar.is_finite() && n >= 2.0) {
        return f64::NAN;
    }
    let lo_end = -1.0 / (n - 1.0);
    if u_bar <= lo_end {
        return lo_end;
    }
    if u_bar >= 1.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (lo_end, 1.0);
    // `E[u]` is below `ρ` for `ρ > 0` and above it below 0: `ū` itself
    // starts the search on the near side.
    let mut rho = u_bar;
    for _ in 0..100 {
        let (g, dg) = mean_u(rho, n);
        let f = g - u_bar;
        if f > 0.0 {
            hi = rho;
        } else {
            lo = rho;
        }
        let next = rho - f / dg;
        let next = if next > lo && next < hi && next.is_finite() {
            next
        } else {
            0.5 * (lo + hi)
        };
        if (next - rho).abs() <= 1e-15 * (1.0 + rho.abs()) || hi - lo <= 1e-15 {
            return next;
        }
        rho = next;
    }
    rho
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `E[u]` against a Monte-Carlo-free second computation: the same
    /// expectation by Gauss–Legendre quadrature in `θ` (`B = sin²θ`) with a
    /// fine composite rule, and the closed form at `n = 2`; the limits at
    /// `ρ = 0` (`E[u] = 0`, since `u` is then symmetric about 0 in law:
    /// `E[a/(a + b)] = 1/n` exactly) and the ends.
    #[test]
    fn the_expected_row_estimate_is_its_beta_integral() {
        for n in [2.0, 3.0, 5.0, 10.0, 40.0] {
            assert!(mean_u(0.0, n).0.abs() < 1e-14, "n {n}");
            for rho in [-0.9 / (n - 1.0), -0.5 / (n - 1.0), 0.2, 0.5, 0.8, 0.95] {
                let kappa = (1.0 + (n - 1.0) * rho) / (1.0 - rho);
                // Composite midpoint in θ over the Beta(1/2, (n−1)/2) law
                // written as the density 2 cos^(n−2)θ / W on [0, π/2].
                let m = 200_000;
                let (mut a, mut w) = (0.0, 0.0);
                for i in 0..m {
                    let th = (i as f64 + 0.5) / m as f64 * std::f64::consts::FRAC_PI_2;
                    let (s, c) = th.sin_cos();
                    let dens = c.powf(n - 2.0);
                    a += kappa * s * s / (c * c + kappa * s * s) * dens;
                    w += dens;
                }
                let want = (n * (a / w) - 1.0) / (n - 1.0);
                let got = mean_u(rho, n).0;
                assert!(
                    (got - want).abs() < 1e-9,
                    "n {n} rho {rho}: {got} vs {want}"
                );
                // And the inverse returns the level.
                let back = level_of(got, n);
                assert!((back - rho).abs() < 1e-11, "n {n} rho {rho}: {back}");
            }
        }
    }

    /// The table the review's replica gave (Gaussian rows, `E[u]` at the
    /// truth 0.5 is below it), the map is monotone, and the ends.
    #[test]
    fn the_map_is_monotone_and_reads_its_ends() {
        for n in [2.0, 7.0, 25.0] {
            let mut last = f64::NEG_INFINITY;
            for i in 0..200 {
                let rho = -1.0 / (n - 1.0) + (i as f64 + 0.5) / 200.0 * (1.0 + 1.0 / (n - 1.0));
                let g = mean_u(rho, n).0;
                assert!(g > last, "n {n} at {rho}");
                last = g;
            }
            assert_eq!(level_of(1.0, n), 1.0);
            assert_eq!(level_of(-1.0, n), -1.0 / (n - 1.0));
            assert!(level_of(f64::NAN, n).is_nan());
        }
        // E[u] at a true 0.6 for two series is 1/3 (the module docs).
        let g = mean_u(0.6, 2.0).0;
        assert!((g - 1.0 / 3.0).abs() < 1e-15, "{g}");
    }
}
