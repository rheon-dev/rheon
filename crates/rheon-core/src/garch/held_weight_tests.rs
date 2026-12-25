//! FIGARCH's weight a rounding below 0: read as 0 where the largest square
//! makes it more than `10⁻¹⁰` of the constant, left as it is where not.

use super::*;

/// The likelihood of two rows, `(far, 10⁻²⁰)` and `(30, 1)`, at `θ = (ω, φ,
/// d, β)` with a backcast of 1 and `m` lags, from the definition: `δ₁ = d`,
/// `δ_j = δ_(j−1) (j−1−d)/j`, `λ₁ = d − β + φ`, `λ_j = β λ_(j−1) + δ_j − φ
/// δ_(j−1)`, `h_t = ω/(1−β) + Σ λ_j e²_(t−j)`, the lags before the first row
/// the backcast. `first` is what stands for `λ₁`, which is formed in the
/// code's order, `d − β + φ`: another order rounds otherwise.
fn want(theta: [f64; 4], m: usize, far: f64, first: impl Fn(f64) -> f64) -> f64 {
    let [omega, phi, d, beta] = theta;
    let mut lam = vec![0.0; m + 1];
    let (mut delta, mut prev) = (d, d - beta + phi);
    lam[1] = first(prev);
    for (j, slot) in lam.iter_mut().enumerate().skip(2) {
        let next = delta * (j as f64 - 1.0 - d) / j as f64;
        prev = beta * prev + next - phi * delta;
        *slot = prev;
        delta = next;
    }
    let base = omega / (1.0 - beta);
    let tail = |from: usize| lam[from..].iter().sum::<f64>();
    [
        (far, 1e-20, base + tail(1)),
        (30.0, 1.0, base + lam[1] * far * far + tail(2)),
    ]
    .iter()
    .map(|&(y, w, h)| -0.5 * w * ((std::f64::consts::TAU * h).ln() + y * y / h))
    .sum()
}

/// On the face `β = φ + d` the first weight is `−2⁻⁵⁵`, and its part of a
/// variance is that times the largest square. Past `10⁻¹⁰ ω` it is read as 0:
/// at `ω` = 0.1, so at `10⁻¹¹`, returns of 2,000 and of 10⁴ put it at
/// `1.1·10⁻¹⁰` and `2.8·10⁻⁹`. Under it (a return of 100, `2.8·10⁻¹³`) it
/// stays, and at exactly it, too: at `ω = 10¹⁰·2⁻³⁷` a return of 512 puts
/// it at `10⁻¹⁰ ω` to the bit.
#[test]
fn a_weight_below_0_counts_by_the_largest_square() {
    let tie = 1e10 * 2f64.powi(-37);
    let m = 6;
    for (omega, far, zeroed) in [
        (0.1, 100.0, false),
        (tie, 512.0, false),
        (0.1, 2e3, true),
        (0.1, 1e4, true),
    ] {
        let theta = [omega, 0.1, 0.2, 0.1 + 0.2];
        assert!(theta[2] - theta[3] + theta[1] < 0.0);
        let rows = [[far, 1e-20], [30.0, 1.0]];
        let got = figarch_likelihood(&rows, 1.0, m, &theta, false).f;
        let read = |l: f64| if zeroed { l.max(0.0) } else { l };
        let wanted = want(theta, m, far, read);
        // The two readings part by more than the tolerance.
        let other = want(theta, m, far, |l| if zeroed { l } else { l.max(0.0) });
        assert!((wanted - other).abs() > 5e-13 * wanted.abs(), "{far}");
        assert!(
            (got - wanted).abs() <= 1e-13 * wanted.abs(),
            "{far}: {got} for {wanted}"
        );
    }
}
