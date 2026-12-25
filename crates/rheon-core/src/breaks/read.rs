//! The breaks' reads under a horizon, at the long-run factor's degrees of
//! freedom `ν`: a statistic through Student's `t` onto the normal's scale
//! ([`through_t`]), and a Wald statistic through `F(k, ν)` onto `chi2(k)`'s
//! ([`wald_on_chi2`]).
//!
//! **What is formed once.** A row reads `cusum`, `cusum_sq` and
//! `break_wald` at one `ν`, the factor's group's. Each tail is a regularized
//! incomplete beta function `I_x(a, b)` at `b = ν / 2`, and its prefactor's
//! `1 / B(a, b)` depends on `(a, b)` alone: about 50 ns of the read's
//! logarithms of `Γ`. It is kept per thread, keyed on the bits of `ν` and on
//! `k`, and formed again only when either changes, so `t`'s reads give the
//! bits the direct calls give ([`crate::special::BetaPair`]). `F`'s `1 /
//! B(k/2, ν/2)` is `t`'s `1 / B(½, ν/2)` (odd `k`) or `ν / 2` (even `k`)
//! times `k / 2` ratios ([`f_inv`]), within a few ulps of the logarithms'
//! value. Nothing here is in a state.
//!
//! **`t` at many degrees of freedom.** Where `ν ≥ 20` and the statistic is
//! not far in the tail, `t`'s read is Hill's closed-form transform
//! ([`hill`]), within about `10⁻¹⁰` of the exact read, which is taken
//! everywhere else.
//!
//! **The `chi2(k)` quantile.** `k` is a count of coefficients, so `k / 2` is
//! an integer or a half-integer and `chi2(k)`'s tails have closed forms,
//! with `h = x / 2`:
//!
//! ```text
//! k = 2m:      Q = e^{−h} Σ_{j<m} h^j / j!
//! k = 2m + 1:  Q = erfc(√h) + e^{−h} Σ_{j=1..m} h^{j−½} / Γ(j + ½)
//! P = e^{−h} h^{k/2} / Γ(k/2 + 1) · Σ_{n≥0} h^n / ((k/2 + 1) ⋯ (k/2 + n))
//! ```
//!
//! each a sum of positive terms. The quantile solves `ln Q(x) = ln q` (or
//! `ln P(x) = ln(1 − q)` where `q` is above ½, so the smaller tail is the one
//! matched) by Halley's method from `w + w ((k/2 − 1) − w / 2) / ν`, the
//! map's first order in `1 / ν` about the answer at `ν = ∞`, `w`. A step's
//! error is of the cube of the one before, so the steps stop at one within
//! `10⁻⁶` of `x`, which leaves `x` within the rounding: two steps on most
//! rows. At
//! `k = 1` the read is `t`'s at `√w`, squared (`F(1, ν)` is `t²` and
//! `chi2(1)` is `z²`), and at `k = 2` it is `ν ln(1 + w / ν)` (`F(2, ν)`'s
//! tail is `(1 + w / ν)^{−ν/2}`, `chi2(2)`'s `e^{−x/2}`). Where a tail is
//! not a normal number, or the steps do not close, the general route reads
//! it ([`crate::special::chi2_isf`] of [`crate::special::f_sf`]).
//!
//! **Math library.** The pure-Rust `libm` crate, as the special functions
//! this replaces: special functions with no platform counterpart.

use std::cell::Cell;

use crate::special::{BetaPair, chi2_isf, ln_student_t_sf, ndtri, ndtri_ln, student_t_sf};

/// The pairs one `(ν, k)` reads at, formed once ([`READS`]).
#[derive(Debug, Clone, Copy)]
struct Reads {
    nu_bits: u64,
    k: usize,
    /// `t`'s central mass: `I_y(½, ν/2)`.
    t_mid: BetaPair,
    /// `t`'s tail: `I_x(ν/2, ½)`.
    t_tail: BetaPair,
    /// `F(k, ν)`'s tail below `x = ½`: `1 − I_x(k/2, ν/2)`.
    f_lo: BetaPair,
    /// and above it: `I_{1−x}(ν/2, k/2)`.
    f_hi: BetaPair,
    /// `Γ(k/2 + 1)`, `P`'s prefactor's, formed at the first `P`.
    gamma_a1: Option<f64>,
    /// `1 / B(k/2, ν/2)`, formed at the first `F` tail ([`f_inv`]).
    f_inv: Option<f64>,
}

impl Reads {
    fn new(nu: f64, k: usize) -> Self {
        let (b, a) = (0.5 * nu, 0.5 * k as f64);
        Self {
            nu_bits: nu.to_bits(),
            k,
            t_mid: BetaPair::new(0.5, b),
            t_tail: BetaPair::new(b, 0.5),
            f_lo: BetaPair::new(a, b),
            f_hi: BetaPair::new(b, a),
            gamma_a1: None,
            f_inv: None,
        }
    }
}

// For the tests: Halley steps taken, reads by the general route, and the
// route of the last `t` tail (1: the central mass, 2: the tail pair, 3:
// `student_t_sf`).
#[cfg(test)]
thread_local! {
    static STEPS: Cell<usize> = const { Cell::new(0) };
    static GENERAL: Cell<usize> = const { Cell::new(0) };
    static T_ROUTE: Cell<u8> = const { Cell::new(0) };
}

thread_local! {
    /// The last `(ν, k)`'s pairs on this thread: a `Cell` of a `Copy`
    /// value, taken and set back, never borrowed.
    static READS: Cell<Option<Reads>> = const { Cell::new(None) };
}

/// `f` on the pairs of `(ν, k)`, from the thread's last ones where they are
/// of the same `ν`'s bits and `k`, else formed afresh; set back after.
fn with_reads<T>(nu: f64, k: usize, f: impl FnOnce(&mut Reads) -> T) -> T {
    let mut r = READS
        .take()
        .filter(|r| r.nu_bits == nu.to_bits() && r.k == k)
        .unwrap_or_else(|| Reads::new(nu, k));
    let out = f(&mut r);
    READS.set(Some(r));
    out
}

/// `P(T_ν > ax)` for `ax > 0` finite: inside `ax² < ν` (below `ν =
/// 5·10⁵`) from the central mass `I_y(½, ν/2)`, `y = ax² / (ν + ax²)`, as ½
/// less half of it where it is at most ½, and as half its complement
/// above, which the pair forms without the subtraction (½ less a central
/// mass near 1 kept one digit of a tail near `10⁻¹⁶`: at `x = 8.526`, `ν =
/// 400`, `z` read 8.1607 for 8.1676); else [`student_t_sf`]'s tail.
fn t_upper(r: &mut Reads, ax: f64, nu: f64) -> f64 {
    if ax * ax < nu && nu < 5e5 {
        #[cfg(test)]
        T_ROUTE.set(1);
        let (mass, outside) = r.t_mid.pair(ax * ax / (nu + ax * ax));
        if mass <= 0.5 {
            0.5 - 0.5 * mass
        } else {
            0.5 * outside
        }
    } else if nu < 5e5 {
        #[cfg(test)]
        T_ROUTE.set(2);
        let t2 = ax * ax;
        if t2.is_finite() {
            0.5 * r.t_tail.pair(nu / (nu + t2)).0
        } else {
            0.0
        }
    } else {
        #[cfg(test)]
        T_ROUTE.set(3);
        student_t_sf(ax, nu)
    }
}

/// `Φ⁻¹(F_ν(x))`, [`super::t_as_normal`]'s read with the pairs kept and
/// the central mass's complement taken where it is small ([`t_upper`]).
fn t_as_normal_kept(r: &mut Reads, x: f64, nu: f64) -> f64 {
    if x.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let ax = x.abs();
    let tail = t_upper(r, ax, nu);
    let z = if tail >= f64::MIN_POSITIVE {
        -ndtri(tail)
    } else {
        -ndtri_ln(ln_student_t_sf(ax, nu))
    };
    if x < 0.0 { -z } else { z }
}

/// A statistic `x`, `N(0, 1)` given its variance, read through Student's
/// `t` at the factor's `ν` as a standard normal: `x` itself at `ν = ∞`.
pub(super) fn through_t(x: f64, nu: f64) -> f64 {
    if nu == f64::INFINITY {
        return x;
    }
    if nu.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return super::t_as_normal(x, nu);
    }
    if nu >= HILL_NU {
        let a = nu - 0.5;
        let w2 = a * libm::log1p(x * x / nu);
        if w2 <= HILL_W2 * nu {
            return hill(x, a, w2);
        }
    }
    t_exact(x, nu)
}

/// `t`'s read by the incomplete beta function, at any `ν > 0`.
pub(super) fn t_exact(x: f64, nu: f64) -> f64 {
    with_reads(nu, 0, |r| t_as_normal_kept(r, x, nu))
}

/// Hill's transform is read at `ν` from here up ([`hill`]).
pub(super) const HILL_NU: f64 = 20.0;
/// and where `w² ≤ ν / 2`, `|z|` up to about `√(ν / 2)`.
pub(super) const HILL_W2: f64 = 0.5;

/// Hill's (1970) normalizing transform of Student's `t`, `Φ⁻¹(F_ν(x))`
/// with `a = ν − ½`, `w² = a ln(1 + x² / ν)` and `b = 48 a²`:
///
/// ```text
/// z = w + (w³ + 3w) / b − (4w⁷ + 33w⁵ + 240w³ + 855w) / (10 b (b + 0.8 w⁴ + 100))
/// ```
///
/// an expansion in `1 / a` whose error falls as a power of `ν` and grows
/// with `w`. Against `Φ⁻¹` of the exact `t` tail at 60 digits (mpmath, 49
/// values of `ν` from 20 to `10⁶` and 30 of `w` to `√(ν / 2)`) it is within
/// `1.5·10⁻¹⁰` of `z` relative and `5.1·10⁻¹⁰` absolute: a millionth of the
/// `10⁻³` of a standard error under which a move of a statistic is
/// cosmetic. It costs a logarithm and a square root where the incomplete
/// beta function and `Φ⁻¹` cost about 200 ns; outside that domain the
/// exact read is taken.
fn hill(x: f64, a: f64, w2: f64) -> f64 {
    let w = w2.sqrt();
    let b = 48.0 * a * a;
    let w4 = w2 * w2;
    let p = w * (855.0 + w2 * (240.0 + w2 * (33.0 + 4.0 * w2)));
    let z = w + w * (w2 + 3.0) / b - p / (10.0 * b * (b + 0.8 * w4 + 100.0));
    z.copysign(x)
}

/// `1 / B(k/2, ν/2)` from `t`'s `1 / B(½, ν/2)` (odd `k`) or `ν / 2 = 1 /
/// B(1, ν/2)` (even `k`), by `B(a + 1, b) = B(a, b) a / (a + b)`: a product
/// of `k / 2` ratios where [`crate::special::ln_beta`] takes about 50 ns of
/// logarithms of `Γ`.
fn f_inv(r: &mut Reads, k: usize, b: f64) -> f64 {
    let (mut a, mut inv) = if k % 2 == 1 {
        (0.5, r.t_mid.inv())
    } else {
        (1.0, b)
    };
    while a < 0.5 * k as f64 {
        inv *= (a + b) / a;
        a += 1.0;
    }
    inv
}

/// `P(F(k, ν) > w / k)`: [`crate::special::f_sf`]'s regularized
/// incomplete beta function, its `1 / B` from [`f_inv`].
fn f_upper(r: &mut Reads, w: f64, kf: f64, nu: f64) -> f64 {
    if r.f_inv.is_none() {
        let inv = f_inv(r, r.k, 0.5 * nu);
        r.f_inv = Some(inv);
        r.f_lo = BetaPair::with_inv(0.5 * kf, 0.5 * nu, inv);
        r.f_hi = BetaPair::with_inv(0.5 * nu, 0.5 * kf, inv);
    }
    let f = w / kf;
    if f.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 1.0;
    }
    if f.is_infinite() {
        return 0.0;
    }
    let x = kf * f / (kf * f + nu);
    if x < 0.5 {
        r.f_lo.pair(x).1
    } else {
        r.f_hi.pair(nu / (nu + kf * f)).0
    }
}

/// `ln Q` and `d ln Q / dx` of `chi2(k)` at `x > 0` (module docs), `k ≥ 3`;
/// `None` where a term is not a normal number.
fn chi2_ln_q(k: usize, x: f64) -> Option<(f64, f64)> {
    let h = 0.5 * x;
    let m = k / 2;
    if k.is_multiple_of(2) {
        // Σ_{j<m} h^j / j!, its last term the density's.
        let (mut term, mut sum) = (1.0, 1.0);
        for j in 1..m {
            term *= h / j as f64;
            sum += term;
        }
        (sum.is_normal() && term.is_normal()).then(|| (libm::log(sum) - h, -0.5 * term / sum))
    } else {
        let e = libm::exp(-h);
        let rh = h.sqrt();
        // h^{j−½} / Γ(j + ½) from j = 1: 2√h / √π, then × h / (j + ½).
        let mut term = 2.0 * rh / std::f64::consts::PI.sqrt();
        let mut sum = term;
        for j in 1..m {
            term *= h / (j as f64 + 0.5);
            sum += term;
        }
        let q = libm::erfc(rh) + e * sum;
        let dens = 0.5 * e * term;
        (q.is_normal() && dens.is_normal() && e.is_normal()).then(|| (libm::log(q), -dens / q))
    }
}

/// `ln P` and `d ln P / dx` of `chi2(k)` at `x > 0` by its series (module
/// docs), `Γ(k/2 + 1)` given: `P` formed as the product of `h^{k/2}`,
/// `e^{−h}`, `1 / Γ(k/2 + 1)` and the series, each within an ulp or two, and
/// its log taken after, so `ln P` carries `P`'s relative rounding, not the
/// absolute rounding of a sum of logs. `None` where a factor is not a
/// normal number or the series does not close.
fn chi2_ln_p(k: usize, x: f64, gamma_a1: f64) -> Option<(f64, f64)> {
    let a = 0.5 * k as f64;
    let h = 0.5 * x;
    let (mut term, mut sum) = (1.0, 1.0);
    let mut n = 1.0;
    while term > sum * f64::EPSILON * 0.5 {
        if n > 1e4 {
            return None;
        }
        term *= h / (a + n);
        sum += term;
        n += 1.0;
    }
    let (ha, eh) = (libm::pow(h, a), libm::exp(-h));
    let p = ha * eh / gamma_a1 * sum;
    // d ln P / dx = density / P = a / (2 h S).
    (ha.is_normal() && eh.is_normal() && p.is_normal() && h > 0.0)
        .then(|| (libm::log(p), a / (2.0 * h * sum)))
}

/// `Γ(k/2 + 1)` by its product, `k/2` an integer or a half-integer: `a (a
/// − 1) ⋯` down to 1, or to ½ times `Γ(½) = √π`. Past `Γ`'s range, `∞`,
/// which [`chi2_ln_p`] reads as no `P`.
fn gamma_half_int(k: usize) -> f64 {
    let a = 0.5 * k as f64;
    let mut g = if k.is_multiple_of(2) {
        1.0
    } else {
        std::f64::consts::PI.sqrt()
    };
    let mut s = a;
    while s > 0.0 {
        g *= s;
        s -= 1.0;
    }
    g
}

/// The `x` with `chi2(k)`'s upper tail `q` (module docs), `k ≥ 3`, `w` the
/// Wald statistic: `None` where the steps do not close.
///
/// Halley's steps on `g = ln Q(x) − ln q` (or `ln P(x) − ln(1 − q)`), whose
/// derivatives are the density's: `g' = ∓ p / Q` and `g'' = g' ((k/2 − 1) /
/// x − ½) − g'²`. They start from `w + w ((k/2 − 1) − w / 2) / ν`, the
/// map's first order in `1 / ν` (`P(F > w / k) ≈ Q(w) − p'(w) w² / ν` for
/// `chi2(k)`'s density `p`). A step's error after it is of the cube of the
/// one before, so a step within `10⁻⁶` of `x` leaves `x` within the
/// rounding, and is the last.
fn chi2_isf_newton(r: &mut Reads, k: usize, q: f64, w: f64, nu: f64) -> Option<f64> {
    let upper = q < 0.5;
    let target = if upper { libm::log(q) } else { libm::log1p(-q) };
    if !target.is_finite() {
        return None;
    }
    let a = 0.5 * k as f64;
    let mut x = (w + w * ((a - 1.0) - 0.5 * w) / nu).clamp(0.5 * w, 2.0 * w);
    if !(x > 0.0 && x.is_finite()) {
        return None;
    }
    let lg = if upper {
        0.0
    } else {
        *r.gamma_a1.get_or_insert_with(|| gamma_half_int(k))
    };
    for _ in 0..100 {
        #[cfg(test)]
        STEPS.set(STEPS.get() + 1);
        let (g, d) = if upper {
            chi2_ln_q(k, x)?
        } else {
            chi2_ln_p(k, x, lg)?
        };
        let g = g - target;
        let d2 = d * ((a - 1.0) / x - 0.5) - d * d;
        let u = g / d;
        let step = u / (1.0 - 0.5 * u * d2 / d);
        if !step.is_finite() {
            return None;
        }
        let mut next = x - step;
        if next <= 0.0 {
            next = 0.25 * x;
        }
        if (next - x).abs() <= 1e-6 * x {
            return Some(next);
        }
        x = next;
    }
    None
}

/// A Wald statistic `w` over `k` coefficients, `chi2(k)` given its
/// long-run factor, read through `F(k, ν)` at the factor's degrees of
/// freedom `ν` and mapped onto `chi2(k)`'s scale, so its null and its
/// thresholds stay `chi2(k)`'s: `chi2_k⁻¹(F_{k,ν}(w / k))` by the upper
/// tails. `w` itself at `ν = ∞`. A tail below the smallest normal double
/// reads as that tail, `chi2(k)`'s value past every threshold (about 1,400
/// at `k = 1`). `None` for a `w` that is not a number or a `k` of 0.
pub fn wald_on_chi2(w: f64, k: usize, nu: f64) -> Option<f64> {
    if w.is_nan() || k == 0 || nu.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    if nu == f64::INFINITY {
        return Some(w);
    }
    let kf = k as f64;
    let general = |sf: f64| {
        #[cfg(test)]
        GENERAL.set(GENERAL.get() + 1);
        chi2_isf(sf.max(f64::MIN_POSITIVE), kf)
    };
    with_reads(nu, k, |r| {
        let sf = f_upper(r, w, kf, nu);
        if sf.is_nan() {
            return None;
        }
        if sf.partial_cmp(&f64::MIN_POSITIVE).is_none_or(|o| o.is_lt()) || sf >= 1.0 || w <= 0.0 {
            return Some(general(sf));
        }
        let fast = match k {
            // F(1, ν) is t², chi2(1) is z²: the upper tail's normal
            // quantile, squared. Below the median the general route, whose
            // series keeps the lower tail's digits.
            1 if sf < 0.5 => {
                let z = ndtri(0.5 * sf);
                Some(z * z)
            }
            1 => None,
            2 => Some(-2.0 * libm::log(sf)),
            _ => chi2_isf_newton(r, k, sf, w, nu),
        };
        Some(fast.unwrap_or_else(|| general(sf)))
    })
}

#[cfg(test)]
mod tests;
