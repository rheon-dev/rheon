//! The skew t's observed information against the slope of its score.

use super::*;

/// The score of `log f((y − μ)/σ) − ln σ` in `(μ, ln σ, η, λ)`.
fn score(y: f64, th: [f64; 4]) -> [f64; 4] {
    let [mu, ln_s, eta, lam] = th;
    let s = ln_s.exp();
    let sh = Shape::new(eta, lam);
    let (mut g, _) = sh.row((y - mu) / s, &sh.derivs());
    g[0] /= s;
    g
}

/// The observed information a row hands back is `−∂` of its score in each of
/// `(μ, ln σ, η, λ)`, read at `μ = 0`, `σ = 1`, away from the kink.
#[test]
fn the_observed_information_is_the_slope_of_the_score() {
    let h = 1e-5;
    for eta in [0.002, 0.08, 0.3] {
        for lam in [-0.6, 0.0, 0.45] {
            for y in [-4.0, -1.7, -0.6, 0.9, 2.5, 5.0] {
                let sh = Shape::new(eta, lam);
                if (sh.b * y + sh.a).abs() < 0.2 {
                    continue;
                }
                let (_, info) = sh.row(y, &sh.derivs());
                let at = [0.0, 0.0, eta, lam];
                let mut k = 0;
                for r in 0..4 {
                    for c in r..4 {
                        let (mut lo, mut hi) = (at, at);
                        lo[c] -= h;
                        hi[c] += h;
                        let num = -(score(y, hi)[r] - score(y, lo)[r]) / (2.0 * h);
                        let got = info[k];
                        assert!(
                            (got - num).abs() <= 1e-4 * (1.0 + num.abs()),
                            "eta {eta} lam {lam} y {y} ({r},{c}): {got} against {num}"
                        );
                        k += 1;
                    }
                }
            }
        }
    }
}
