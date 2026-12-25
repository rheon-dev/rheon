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
//!
//! **Math library.** `Nodes::new` calls `libm::exp` and `libm::log1p` once per
//! distinct column count `n` and caches the quadrature table, costing nothing
//! on the per-row path while keeping the bracketed Newton root solver identical
//! across platforms.

/// The trapezoid's step and half-range in `x`: the integrands fall as
/// `eˣ` to the left and at least as `e⁻ˣ` to the right.
const STEP: f64 = 0.1;
const REACH: f64 = 42.0;

/// The share of the numerator a node range may leave out, `2⁻⁶⁰`: below
/// the rounding of the sum it is added to.
const LEFT_OUT: f64 = 1.0 / (1u64 << 60) as f64;

/// The trapezoid's nodes at `n` columns, each integrand's part that does
/// not read `κ`: `y = e²ˣ` and `a = eˣ (1 + e²ˣ)^(−n/2)`; the denominator
/// `Σ a`; and the sums that bound what a range of nodes leaves out of the
/// numerator `Σ a φ(κy)`, `φ(z) = z/(1 + z)`: `Σ a y` over the nodes
/// before each, `Σ a` over the nodes from each on, and `Σ a` over `x ≥ 0`.
/// Computed once for an `n` (the exponentials a row paid for every
/// evaluation), so an evaluation is a pass of multiplies and one divide a
/// node over the nodes that carry the numerator.
#[derive(Debug, Clone)]
pub(super) struct Nodes {
    n: f64,
    y: Vec<f64>,
    a: Vec<f64>,
    den: f64,
    ay_before: Vec<f64>,
    a_from: Vec<f64>,
    a_right: f64,
}

impl Nodes {
    fn new(n: f64) -> Self {
        let steps = (2.0 * REACH / STEP) as usize;
        let (mut y, mut a) = (Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1));
        let mut den = 0.0;
        let mut a_right = 0.0;
        for i in 0..=steps {
            let x = -REACH + i as f64 * STEP;
            let ex = libm::exp(x);
            let yi = ex * ex;
            let tail = libm::exp(-0.5 * n * libm::log1p(yi));
            let ai = ex * tail;
            den += ai;
            if x >= 0.0 {
                a_right += ai;
            }
            y.push(yi);
            a.push(ai);
        }
        let mut ay_before = Vec::with_capacity(y.len() + 1);
        let mut acc = 0.0;
        ay_before.push(0.0);
        for (yi, ai) in y.iter().zip(&a) {
            acc += ai * yi;
            ay_before.push(acc);
        }
        let mut a_from = vec![0.0; a.len() + 1];
        for i in (0..a.len()).rev() {
            a_from[i] = a_from[i + 1] + a[i];
        }
        Self {
            n,
            y,
            a,
            den,
            ay_before,
            a_from,
            a_right,
        }
    }

    /// The nodes `l..r` that carry the numerator at `κ` to within
    /// [`LEFT_OUT`] of it. The numerator is at least `φ(κ)` times the
    /// weight at `x ≥ 0`, where `y ≥ 1`. The nodes before `l` add at most
    /// `κ Σ a y` (`φ(z) ≤ z`), so `l` is the last whose `(1 + κ) Σ a y`
    /// before it is within the share of that weight; the nodes from `r`
    /// add at most `Σ a` (`φ < 1`), so `r` is the first whose `(1 + κ)/κ`
    /// times its `Σ a` from it is.
    fn range(&self, kappa: f64) -> (usize, usize) {
        let room = LEFT_OUT * self.a_right;
        let l = self
            .ay_before
            .partition_point(|s| (1.0 + kappa) * s <= room)
            .saturating_sub(1);
        let r = self
            .a_from
            .partition_point(|s| (1.0 + kappa) / kappa * s > room)
            .min(self.a.len());
        (l, r.max(l))
    }
}

/// The node sets of the column counts seen, most recent first: a model's
/// blocks read at most a few counts (a row's missing values lower it), and
/// past [`Cache::KEPT`] the oldest is let go. Not state: a copy and a
/// restored model start empty, and the nodes are the same numbers whenever
/// they are built.
#[derive(Debug, Clone, Default)]
pub(super) struct Cache(Vec<Nodes>);

impl Cache {
    const KEPT: usize = 4;

    fn nodes(&mut self, n: f64) -> &Nodes {
        if let Some(i) = self.0.iter().position(|c| c.n.to_bits() == n.to_bits()) {
            if i > 0 {
                let c = self.0.remove(i);
                self.0.insert(0, c);
            }
        } else {
            self.0.truncate(Self::KEPT - 1);
            self.0.insert(0, Nodes::new(n));
        }
        &self.0[0]
    }
}

impl PartialEq for Cache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// `E[a/(a + b)]` at `κ` for `n` columns, and its derivative in `κ`.
fn share(kappa: f64, n: f64, cache: &mut Cache) -> (f64, f64) {
    if n == 2.0 {
        let r = kappa.sqrt();
        // d/dκ √κ/(1 + √κ) = 1/(2√κ (1 + √κ)²).
        return (r / (1.0 + r), 0.5 / (r * (1.0 + r) * (1.0 + r)));
    }
    let nodes = cache.nodes(n);
    let (l, r) = nodes.range(kappa);
    let (mut num, mut dnum) = (0.0, 0.0);
    for (y, a) in nodes.y[l..r].iter().zip(&nodes.a[l..r]) {
        let q = 1.0 / (1.0 + kappa * y);
        let ay = a * y;
        num += kappa * ay * q;
        dnum += ay * q * q;
    }
    (num / nodes.den, dnum / nodes.den)
}

/// `g_n(ρ) = E[u]` and its derivative in `ρ`.
pub(super) fn mean_u(rho: f64, n: f64, cache: &mut Cache) -> (f64, f64) {
    #[cfg(test)]
    costs::evaluation();
    let kappa = (1.0 + (n - 1.0) * rho) / (1.0 - rho);
    let (s, ds) = share(kappa.max(0.0), n, cache);
    let dkappa = n / ((1.0 - rho) * (1.0 - rho));
    ((n * s - 1.0) / (n - 1.0), n / (n - 1.0) * ds * dkappa)
}

/// `g_n⁻¹(ū)`: the equicorrelation whose expected `u` is `ū`, for `n ≥ 2`
/// columns. `ū` at or past `g_n`'s ends, `−1/(n − 1)` and 1, reads them.
/// Newton's steps kept inside a bracket that bisects where a step leaves
/// it, from `warm` (the last row's level, a state's number, so a restored
/// model takes the same steps) where it lies inside the ends, else from
/// `ū`; NaN for `ū` not a number or fewer than two columns.
///
/// It stops on a step within `1e-15 (1 + |ρ|)`, or on one whose own error
/// is: Newton's error after a step `s` is about `C s²`, and two steps in a
/// row read `C` as `|s|/|s_prev|²`, so a step whose `C s²` is within the
/// tolerance is taken and not evaluated again. From a warm start the
/// first step is the row's move, the second its square, and the third is
/// past the tolerance: three evaluations where a cold start took five or six.
pub(super) fn level_of(u_bar: f64, n: f64, warm: f64, cache: &mut Cache) -> f64 {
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
    let mut rho = if warm > lo_end && warm < 1.0 {
        warm
    } else {
        u_bar
    };
    // The last Newton step, `None` after a bisection.
    let mut last: Option<f64> = None;
    for _ in 0..100 {
        let (g, dg) = mean_u(rho, n, cache);
        let f = g - u_bar;
        if f > 0.0 {
            hi = rho;
        } else {
            lo = rho;
        }
        let newton = rho - f / dg;
        let inside = newton > lo && newton < hi && newton.is_finite();
        let next = if inside { newton } else { 0.5 * (lo + hi) };
        let s = (next - rho).abs();
        let tol = 1e-15 * (1.0 + rho.abs());
        if s <= tol || hi - lo <= 1e-15 {
            return next;
        }
        if let (true, Some(p)) = (inside, last) {
            let c = s / (p * p);
            if s < p && c * s * s <= tol {
                return next;
            }
        }
        last = inside.then_some(s);
        rho = next;
    }
    rho
}

/// The evaluations of `g_n` a test's thread has made: the solver's cost.
#[cfg(test)]
pub(super) mod costs {
    use std::cell::Cell;

    thread_local!(static EVALUATIONS: Cell<usize> = const { Cell::new(0) });

    pub(super) fn evaluation() {
        EVALUATIONS.with(|c| c.set(c.get() + 1));
    }

    /// The evaluations since the last take.
    pub(crate) fn take() -> usize {
        EVALUATIONS.with(|c| c.replace(0))
    }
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
            assert!(
                mean_u(0.0, n, &mut Cache::default()).0.abs() < 1e-14,
                "n {n}"
            );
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
                let got = mean_u(rho, n, &mut Cache::default()).0;
                assert!(
                    (got - want).abs() < 1e-9,
                    "n {n} rho {rho}: {got} vs {want}"
                );
                // And the inverse returns the level.
                let back = level_of(got, n, f64::NAN, &mut Cache::default());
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
                let g = mean_u(rho, n, &mut Cache::default()).0;
                assert!(g > last, "n {n} at {rho}");
                last = g;
            }
            assert_eq!(level_of(1.0, n, f64::NAN, &mut Cache::default()), 1.0);
            assert_eq!(
                level_of(-1.0, n, f64::NAN, &mut Cache::default()),
                -1.0 / (n - 1.0)
            );
            assert!(level_of(f64::NAN, n, f64::NAN, &mut Cache::default()).is_nan());
        }
        // E[u] at a true 0.6 for two series is 1/3 (the module docs).
        let g = mean_u(0.6, 2.0, &mut Cache::default()).0;
        assert!((g - 1.0 / 3.0).abs() < 1e-15, "{g}");
    }

    /// The numerator over the nodes that carry it is the sum over every
    /// node to within its rounding: the range leaves out at most `2⁻⁶⁰` of
    /// it, across the levels from the lower end to near 1.
    #[test]
    fn the_nodes_kept_are_the_whole_sum() {
        for n in [3.0, 5.0, 10.0, 40.0, 200.0] {
            let mut cache = Cache::default();
            for kappa in [1e-9, 1e-4, 0.01, 0.3, 1.0, 4.0, 50.0, 1e4, 1e8] {
                let (got, dgot) = share(kappa, n, &mut cache);
                let nodes = Nodes::new(n);
                let (mut num, mut dnum) = (0.0, 0.0);
                for (y, a) in nodes.y.iter().zip(&nodes.a) {
                    num += kappa * y * a / (1.0 + kappa * y);
                    dnum += y * a / ((1.0 + kappa * y) * (1.0 + kappa * y));
                }
                let (want, dwant) = (num / nodes.den, dnum / nodes.den);
                assert!(
                    (got - want).abs() <= 4.0 * f64::EPSILON * want,
                    "n {n} kappa {kappa}: {got} vs {want}"
                );
                assert!(
                    (dgot - dwant).abs() <= 1e-12 * dwant,
                    "n {n} kappa {kappa}: {dgot} vs {dwant}"
                );
            }
        }
    }

    /// A warm start reads the level a cold start reads, to the solver's
    /// tolerance, from a level near the root (a row's move) and from one
    /// far from it, on both sides; and it takes fewer evaluations.
    #[test]
    fn a_warm_start_reads_the_cold_level() {
        for n in [3.0, 7.0, 25.0] {
            let mut cache = Cache::default();
            for rho in [-0.4 / (n - 1.0), 0.05, 0.3, 0.6, 0.9, 0.99] {
                let u = mean_u(rho, n, &mut cache).0;
                let cold = level_of(u, n, f64::NAN, &mut cache);
                assert!((cold - rho).abs() < 1e-12, "n {n} rho {rho}: {cold}");
                for warm in [rho - 1e-3, rho + 1e-3, rho - 0.2, 0.5 * (rho + 1.0), 0.0] {
                    let got = level_of(u, n, warm, &mut cache);
                    assert!(
                        (got - cold).abs() <= 4e-15 * (1.0 + cold.abs()),
                        "n {n} rho {rho} warm {warm}: {got} vs {cold}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "level_survivor_tests.rs"]
mod survivor_tests;
