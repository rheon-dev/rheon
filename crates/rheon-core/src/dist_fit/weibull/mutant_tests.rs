//! The shortfall, the lattice cell and its score's refusal.

use super::*;

/// The mean of `g` over `(0, α)` by the substitution `p = α I_t(4, 4)`, which
/// takes out a steep quantile at either end, and composite Simpson's rule.
fn mean_below(alpha: f64, g: impl Fn(f64) -> f64) -> f64 {
    let n = 4_000;
    let h = 1.0 / n as f64;
    let at = |t: f64| {
        if t == 0.0 || t == 1.0 {
            return 0.0;
        }
        let s = t * t * t * t * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)));
        let ds = 140.0 * (t * (1.0 - t)).powi(3);
        g(alpha * s) * ds
    };
    let mut sum = 0.0;
    for i in 1..n {
        sum += at(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    sum * h / 3.0
}

/// The shortfall is the mean of the quantile below its level, on both sides
/// of the series' switch at `−ln(1 − α) = 2 + 1/c`.
#[test]
fn the_shortfall_is_the_mean_of_the_quantile_below_its_level() {
    for (scale, shape, alpha) in [
        (1.0, 1.5, 0.05),
        (2.0, 1.5, 0.9),
        (1.0, 0.5, 0.9),
        (1.0, 0.5, 0.999),
        (3.0, 4.0, 0.999),
        (0.5, 1.0, 0.99),
    ] {
        let (ln_scale, ln_c) = (libm::log(scale), libm::log(shape));
        let want = mean_below(alpha, |p| ppf_offset(p, ln_scale, ln_c));
        let got = lower_es_offset(alpha, ln_scale, ln_c);
        assert!(
            (got / want - 1.0).abs() < 1e-7,
            "scale {scale} shape {shape} at {alpha}: {got} {want}"
        );
    }
}

/// A lattice cell is the survival function's difference over `[y − h/2, y +
/// h/2]` above `floc`, and its mid-probability.
#[test]
fn a_lattice_cell_is_the_mass_above_the_floor() {
    let (ln_scale, ln_c): (f64, f64) = (0.3, 0.4);
    let (scale, shape) = (libm::exp(ln_scale), libm::exp(ln_c));
    let survival = |x: f64| libm::exp(-libm::pow(x.max(0.0) / scale, shape));
    let (floc, width) = (2.0, 0.5);
    for y in [2.25, 3.0, 4.5] {
        let (pit, ll) = lattice_scores(y, floc, ln_scale, ln_c, width);
        let (lo, hi) = (y - 0.5 * width - floc, y + 0.5 * width - floc);
        let mass = survival(lo) - survival(hi);
        let mid = 1.0 - 0.5 * (survival(lo) + survival(hi));
        assert!((libm::exp(ll) / mass - 1.0).abs() < 1e-8, "{y}: {ll}");
        assert!((pit - mid).abs() < 1e-12, "{y}: {pit} {mid}");
    }
}

/// A cell so steep that its score passes the float range, while its log
/// probability does not, is refused whole. At `c = 1000` and `(x/λ)^c ≈
/// e^707`, the score `c (u − 1)` is past `1.8·10³⁰⁸`.
#[test]
fn a_cell_whose_score_overflows_is_refused() {
    let ax = libm::exp(0.707);
    let width = ax * 5e-10;
    assert_eq!(eval_interval(ax, width, &[0.0, libm::log(1_000.0)]), None);
    // The same cell at a tenth of the steepness has its score.
    assert!(eval_interval(ax, width, &[0.0, libm::log(100.0)]).is_some());
}
