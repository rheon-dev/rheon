//! The Student-t predictive's two differences of near-equal terms, and the
//! forms that take them at a large `ν`: the gamma terms, and the kernel
//! `ln(1 + q/ν)`.

use crate::special::ln_gamma_lanczos as ln_gamma;

/// `2^26 = 1/√ε`: from here the two log gammas of [`gamma_diff`] agree in
/// half their digits and more, and `1 + q/ν` keeps less than half of
/// `q/ν`'s. Below it both are the plain forms, to the bit.
pub(super) const BIG_NU: f64 = 67_108_864.0;

/// The Student-t predictive's gamma terms, `ln Γ((ν+a)/2) − ln Γ(ν/2)`:
/// `a` is the dimension the density is over, `d` under `gaussian` and 1 per
/// feature otherwise. Grouped as the density's expression groups them, so
/// the value is the one the expression took inline.
///
/// Each log gamma grows as `x ln x`, `x = ν/2`, and the difference as `ln x`,
/// so the difference of the two is noise of `u x ln x`: `1e-7` nats at `ν =
/// 1e8`, `6e-3` at `1e12`, and the whole of it from about `1e16`. From
/// [`BIG_NU`] it is taken from Stirling's series instead, whose large terms
/// cancel on paper: with `b = a/2`,
///
/// ```text
/// ln Γ(x + b) − ln Γ(x) = b ln x + ((x + b − ½) ln(1 + b/x) − b) + (s(x + b) − s(x))
/// ```
///
/// and the last term, at most `b/(12 x²)`, is under `4e-18` of the value
/// there and left out. A `ν` that is not a number takes the first form.
pub(super) fn gamma_diff(nu: f64, a: f64) -> f64 {
    if nu >= BIG_NU {
        let (x, b) = (0.5 * nu, 0.5 * a);
        return b * x.ln() + ((x + b - 0.5) * (b / x).ln_1p() - b);
    }
    ln_gamma((nu + a) / 2.0) - ln_gamma(nu / 2.0)
}

/// `ln(1 + q/ν)`, the kernel of one density. From [`BIG_NU`] by `ln_1p`: the
/// sum rounds `q/ν` to a double beside 1, which `(ν + a)/2` then multiplies,
/// and from `ν` of about `1e16` nothing of it is left.
#[inline]
pub(super) fn ln_kernel(q: f64, nu: f64) -> f64 {
    if nu >= BIG_NU {
        (q / nu).ln_1p()
    } else {
        (1.0 + q / nu).ln()
    }
}

/// `Σ ln(1 + tᵢ)` over values at least 0, block by block of 8 as
/// [`super::ln_prod::ln_sum_prod_from_floor`] takes `Σ ln vᵢ`, with the
/// product grown without its 1: `s ← s + t + s t` from 0 is `Π(1 + t) − 1`,
/// and `ln_1p(s)` its log. A block whose product nears the largest double,
/// or is not a number, takes its logs one at a time.
pub(super) fn ln_sum_prod_1p(t: &[f64]) -> f64 {
    let mut total = 0.0;
    for block in t.chunks(8) {
        let s = block.iter().fold(0.0, |s, t| s + t + s * t);
        total += if s < 1e280 {
            s.ln_1p()
        } else {
            #[cfg(test)]
            BLOCKS_ALONE.with(|c| c.set(c.get() + 1));
            block.iter().map(|t| t.ln_1p()).sum::<f64>()
        };
    }
    total
}

#[cfg(test)]
thread_local! {
    /// The blocks this thread's [`ln_sum_prod_1p`] took one log at a time.
    static BLOCKS_ALONE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "big_nu_alone_tests.rs"]
mod alone_tests;
