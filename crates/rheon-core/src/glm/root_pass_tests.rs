//! The passes of the negative binomial's proximal root: few from the Fisher
//! step, and the root a bisection's.

use super::*;

/// The root of `δ/wq (1/y + α ω) + ω = 1`, `ω = e^(δ − top)`, by bisection
/// of the sign of its left side less 1 on `[0, top]`.
fn by_bisection(top: f64, wq: f64, alpha: f64, y: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, top);
    loop {
        let m = lo + 0.5 * (hi - lo);
        if !(m > lo && m < hi) {
            return lo;
        }
        let om = f64::exp(m - top);
        if m / wq * (1.0 / y + alpha * om) + f64::exp_m1(m - top) > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
}

/// The root and its passes at `(eta, ln y - eta, wq, alpha)`.
fn solved(eta: f64, y: f64, wq: f64, alpha: f64) -> (f64, u32) {
    let (d, passes) = negative_binomial_root(eta, f64::exp(eta), wq, alpha, y);
    let top = f64::ln(y) - eta;
    let want = by_bisection(top, wq, alpha, y);
    assert!(
        (d - want).abs() <= 1e-9 * want.max(1e-6),
        "eta {eta} y {y} wq {wq} alpha {alpha}: {d} against {want}"
    );
    (d, passes)
}

/// A move far under a rounding of the bracket is the Fisher step, found in
/// one or two passes; any finite, positive `wq` takes at least one.
#[test]
fn a_tiny_move_is_found_from_the_fisher_step() {
    for eta in [-4.0, 0.0, 3.0, 5.0] {
        for alpha in [1e-3, 0.5, 2.0, 50.0] {
            let (_, passes) = solved(eta, f64::exp(eta + 1.0), 1e-14, alpha);
            assert!(
                (1..=2).contains(&passes),
                "eta {eta} alpha {alpha}: {passes}"
            );
        }
    }
    // A short gap above the mean: the pass is Newton's on the logarithm of
    // the cleared equation, which needs one or two more.
    let (_, passes) = solved(-2.0, f64::exp(-1.99), 1e-10, 0.5);
    assert!(passes <= 3, "{passes}");
}

/// Far from the Fisher step too the passes are few: a pass that would leave
/// the bracket is replaced, not repeated to the cap.
#[test]
fn a_move_far_from_the_fisher_step_takes_few_passes() {
    for (eta, y, wq, alpha, most) in [
        (
            0.943_532_201_969_901_5,
            1_694_185_553_624.807_4,
            0.040_558_323_968_720_26,
            76_919_547_129.618_94,
            14,
        ),
        (
            14.563_334_583_590_702,
            49_443_467_293.417_984,
            5.393_521_854_768_642_5e-11,
            0.000_644_267_647_123_779,
            5,
        ),
        (
            27.058_028_426_240_12,
            563_912_929_184.531_4,
            178.834_850_703_541_6,
            1_359.262_316_874_577_7,
            4,
        ),
    ] {
        let (_, passes) = solved(eta, y, wq, alpha);
        assert!(
            passes <= most,
            "eta {eta} y {y} wq {wq} alpha {alpha}: {passes}"
        );
    }
}
