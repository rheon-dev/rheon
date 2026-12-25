//! Special functions and statistical tail probabilities in pure Rust on
//! `libm`, with no external numerical dependencies and no `unsafe`:
//!
//! - [`ln_gamma`] and [`digamma`] (shared with `garch::dist`),
//! - [`betainc`] (regularized incomplete beta `I_x(a, b)`) and [`student_t_sf`],
//! - [`gammainc`] / [`gammaincc`] (regularized incomplete gamma `P(a, x)` /
//!   `Q(a, x)`) and [`chi2_sf`],
//! - [`bessel_k01e`] (the scaled modified Bessel functions `K₀ eˣ`, `K₁ eˣ`),
//! - [`cm_eb_bound`] and [`cm_eb_chunk`] (the conjugate-mixture empirical
//!   Bernstein uniform boundary of Howard, Ramdas, McAuliffe and Sekhon 2021).
//!
//! **Math library.** Implements special functions and tail probabilities with
//! no platform counterpart on Rust's `f64`, calling `libm` (`erfc`, `exp`,
//! `log`, `log1p`) so callers' discrete tests agree across platforms.

mod bessel;
mod beta;
mod gamma;

pub use bessel::{bessel_k0e, bessel_k01e, bessel_k1e};
pub(crate) use beta::beta_inc_pair;
pub use beta::{BetaPair, beta_inc_c, beta_inc_inv, betainc, ln_beta};
use beta::{beta_inc_xy, ln_beta_inc_far};
pub use gamma::{
    digamma, gamma_p_inv, gamma_q_inv, gammainc, gammaincc, ln_gamma, ln_gamma_1p, trigamma,
};
pub(crate) use gamma::{gamma_pq, ln_gamma_p, ln_gamma_q, log1pmx, temme_eval};
#[cfg(test)]
mod f_tests;
mod lanczos;
#[cfg(test)]
mod mine_tests;
mod normal;

pub(crate) use lanczos::ln_gamma_lanczos;
pub use normal::{ln_basic, ndtri, ndtri_ln, norm_cdf, norm_ppf};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
fn stirling_series(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0
        + r2 * (-1.0 / 360.0 + r2 * (1.0 / 1260.0 + r2 * (-1.0 / 1680.0 + r2 * (1.0 / 1188.0)))))
}

/// `ln(1 + u) − u`: below `|u| = 10⁻³` its Taylor series to `u⁷`, whose
/// first term left out is `10⁻¹⁹` of the value; above, the incomplete gamma
/// function's [`gamma::log1pmx`], which keeps its digits where `log1p(u) − u`
/// lost about `2/|u|` ulps to the cancellation (703 at `u = −1.01·10⁻³`,
/// against 50-digit mpmath; `a` turned it into about `|x − a|` ulps of the
/// CM-EB bound's log-supermartingale).
fn ln_1p_minus_u(u: f64) -> f64 {
    if u.abs() < 1e-3 {
        -u * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u * (1.0 / 6.0 - u / 7.0)))))
    } else {
        gamma::log1pmx(u)
    }
}

/// Cancellation-free `ψ₁(x) - ψ₁(x + 1/2)` for `x > 0`; `NaN` otherwise.
pub fn trigamma_half_diff(mut x: f64) -> f64 {
    if !(x > 0.0 && x.is_finite()) {
        return f64::NAN;
    }
    let mut shift = 0.0;
    while x < 20.0 {
        let y = x + 0.5;
        // 1/x² - 1/(x + 1/2)² = (x + 1/4) / (x² (x + 1/2)²)
        shift += (x + 0.25) / (x * x * y * y);
        x += 1.0;
    }
    let y = x + 0.5;
    let p = 1.0 / x;
    let q = 1.0 / y;
    let d = 0.5 * p * q; // 1/x - 1/y without cancellation
    let pow_diff = |m: usize| -> f64 {
        // `p^(m−1)` by plain products in a fixed order: `powi` is the
        // platform's, whose last bits Rust does not promise across targets,
        // and `garch`'s start reads this through the t's expected information
        let mut pm = 1.0;
        for _ in 1..m {
            pm *= p;
        }
        let (mut acc, mut qk) = (0.0, 1.0);
        for _ in 0..m {
            acc += pm * qk;
            pm /= p;
            qk *= q;
        }
        d * acc
    };
    let tail = (1.0 / 6.0) * pow_diff(3) - (1.0 / 30.0) * pow_diff(5) + (1.0 / 42.0) * pow_diff(7)
        - (1.0 / 30.0) * pow_diff(9)
        + (5.0 / 66.0) * pow_diff(11)
        - (691.0 / 2730.0) * pow_diff(13);
    d + 0.5 * (x + 0.25) * p * p * q * q + tail + shift
}
/// Upper tail survival function `P(T_df > t)` of Student's t distribution with
/// `df > 0` degrees of freedom.
pub fn student_t_sf(t: f64, df: f64) -> f64 {
    if df.is_nan() || df <= 0.0 || t.is_nan() {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t.is_sign_positive() { 0.0 } else { 1.0 };
    }
    if df.is_infinite() {
        return 0.5 * libm::erfc(t * INV_SQRT_2);
    }
    if t == 0.0 {
        return 0.5;
    }
    let ta = t.abs();
    // For df >= 5e5 and |t| <= 10, the three-term Cornish-Fisher expansion in
    // 1/df is accurate to < 5e-13 relative and runs in O(1) time; otherwise
    // `beta_inc_xy` reads the tail's exact (x, 1 − x) pair (keeping full
    // relative accuracy near x = 1 and in far tails), and if `t²` overflows
    // `ln_beta_inc_far` keeps normal tails for small `df`.
    let tail = if df >= 5e5 && ta <= 10.0 {
        let z = 0.5 * libm::erfc(ta * INV_SQRT_2);
        let t2 = ta * ta;
        let phi = libm::exp(-0.5 * t2 - LN_SQRT_2PI);
        let c1 = ta * (t2 + 1.0) * 0.25;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let c2 = ta * (3.0 * t6 - 7.0 * t4 - 5.0 * t2 - 3.0) / 96.0;
        let t8 = t4 * t4;
        let t10 = t8 * t2;
        let c3 = ta * (t10 - 11.0 * t8 + 14.0 * t6 + 6.0 * t4 - 3.0 * t2 - 15.0) / 384.0;
        let inv = 1.0 / df;
        let inv2 = inv * inv;
        (z + phi * (c1 * inv + c2 * inv2 + c3 * inv2 * inv)).clamp(0.0, 0.5)
    } else {
        let t2 = ta * ta;
        if !t2.is_finite() {
            let r = df / ta / ta;
            let ln_x = libm::log(df) - 2.0 * libm::log(ta) - libm::log1p(r);
            let ln_y = -libm::log1p(r);
            let far = ln_beta_inc_far(0.5 * df, 0.5, ln_x, ln_y);
            if far.is_nan() {
                0.0
            } else {
                libm::exp(far - std::f64::consts::LN_2)
            }
        } else {
            let denom = df + t2;
            let x = df / denom;
            let y = t2 / denom;
            0.5 * beta_inc_xy(0.5 * df, 0.5, x, y)
        }
    };
    if t > 0.0 { tail } else { 1.0 - tail }
}

/// `ln P(T_df > t)` for `t ≥ 0` and `df > 0`, where the tail is below the
/// doubles' normal range: `ln ½ + ln I_x(df/2, ½)`, `x = df / (df + t²)`,
/// with `ln x = ln df − 2 ln t − ln(1 + df/t²)` and `ln(1 − x) = −ln(1 + df/t²)`, so a `t`
/// whose square overflows still reads its tail. Within that range it is
/// `ln` of [`student_t_sf`]. `−∞` at `t = ∞`, NaN outside the domain.
pub fn ln_student_t_sf(t: f64, df: f64) -> f64 {
    if t.is_nan() || df.is_nan() || df <= 0.0 || t < 0.0 {
        return f64::NAN;
    }
    if t.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let p = student_t_sf(t, df);
    if p >= f64::MIN_POSITIVE || df.is_infinite() {
        return libm::log(p);
    }
    // Far in the tail `df/t²` is small: both logs from it, `t²` never formed.
    // ln x = ln df − 2 ln t − ln(1 + df/t²).
    let r = df / t / t;
    let ln_x = libm::log(df) - 2.0 * libm::log(t) - libm::log1p(r);
    let ln_y = -libm::log1p(r);
    let far = ln_beta_inc_far(0.5 * df, 0.5, ln_x, ln_y);
    if far.is_nan() {
        libm::log(p)
    } else {
        far - std::f64::consts::LN_2
    }
}

/// Upper quantile `t` of Student's t distribution with `df > 0` degrees of
/// freedom such that `P(T_df > t) = q`, for `q` in `[0, 1]`.
///
/// `+∞` at `q = 0`, `0` at `q = 0.5`, `−∞` at `q = 1`, `NaN` outside the
/// domain. Uses pure-Rust `ndtri` + Cornish-Fisher expansion for `df > 1e5`
/// and [`beta_inc_inv`] otherwise so discrete decisions agree across OSes.
pub fn student_t_isf(q: f64, df: f64) -> f64 {
    if q.is_nan() || df.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return f64::INFINITY;
    }
    if q == 1.0 {
        return f64::NEG_INFINITY;
    }
    if q == 0.5 {
        return 0.0;
    }
    if df.is_infinite() {
        return -ndtri(q);
    }
    let eta = 1.0 / df;
    if eta < 1e-5 {
        let x = -ndtri(q);
        let x2 = x * x;
        let g1 = (x2 + 1.0) * x / 4.0;
        let g2 = ((5.0 * x2 + 16.0) * x2 + 3.0) * x / 96.0;
        let g3 = (((3.0 * x2 + 19.0) * x2 + 17.0) * x2 - 15.0) * x / 384.0;
        return x + eta * (g1 + eta * (g2 + eta * g3));
    }
    let lo = q.min(1.0 - q);
    let t2 = if lo < 0.25 {
        let x = beta_inc_inv(0.5 * df, 0.5, 2.0 * lo);
        df * ((1.0 - x) / x)
    } else {
        let v = beta_inc_inv(0.5, 0.5 * df, 1.0 - 2.0 * lo);
        df * (v / (1.0 - v))
    };
    let t = t2.sqrt();
    if q < 0.5 { t } else { -t }
}

/// Cancellation-free log prefactor `-x + a ln x - ln Γ(a)` for `a > 0, x > 0`.
#[inline]
fn ln_gamma_prefactor(a: f64, x: f64) -> f64 {
    if a >= 20.0 {
        let u = (x - a) / a;
        if u > -1.0 {
            return a * ln_1p_minus_u(u) + 0.5 * libm::log(a) - LN_SQRT_2PI - stirling_series(a);
        }
    }
    -x + a * libm::log(x) - ln_gamma(a)
}
/// Upper tail survival function `P(X > x)` of the chi-square distribution with
/// `df > 0` degrees of freedom.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if !(df > 0.0 && df.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    gammaincc(0.5 * df, 0.5 * x)
}

/// The `x` with `P(χ²_df > x) = q`: the chi-square distribution's upper
/// quantile, `2 Q⁻¹(df/2, q)`. `+∞` at `q = 0`, `0` at `q = 1`, NaN for
/// `df ≤ 0` or `q` outside `[0, 1]`.
pub fn chi2_isf(q: f64, df: f64) -> f64 {
    if !(df > 0.0 && df.is_finite()) {
        return f64::NAN;
    }
    2.0 * gamma_q_inv(0.5 * df, q)
}

/// The level of the `j`-th test (`j` from 1) of a gate that opens once and
/// is retried until it does, when the gate's level `alpha` is spent over
/// all its tries: `α_j = α / (j (j + 1))`. The levels sum to `α` over any
/// number of tries, so the chance the gate ever opens where it should not
/// is at most `α` however long it waits, with no assumption on how the
/// tries depend on each other (Bonferroni over the sequence). A gate read
/// at a fixed level on each try opens on a stream with nothing to find
/// with chance `1 − (1 − α)^tries`, which tends to 1. `j = 0` reads as 1.
pub fn spent_level(alpha: f64, j: u32) -> f64 {
    let j = f64::from(j.max(1));
    alpha / (j * (j + 1.0))
}

/// `P(F > f)` for `F ~ F(d1, d2)`: NaN where a degree of freedom is not
/// positive or `f` is not a number, 1 at `f <= 0`, 0 at `f = ∞`. With `x =
/// d1 f / (d1 f + d2)` the upper tail is `1 − I_x(d1/2, d2/2)`, read as the
/// complement where `x < 1/2` and as `I_{1−x}(d2/2, d1/2)` with `1 − x =
/// d2 / (d2 + d1 f)` formed directly where it is not, so a far tail keeps
/// its relative digits.
pub fn f_sf(f: f64, d1: f64, d2: f64) -> f64 {
    if !(d1 > 0.0 && d2 > 0.0) || f.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 1.0;
    }
    if f.is_infinite() {
        return 0.0;
    }
    let x = d1 * f / (d1 * f + d2);
    if x < 0.5 {
        beta_inc_c(d1 / 2.0, d2 / 2.0, x)
    } else {
        betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))
    }
}

/// The most terms [`ln_gammainc`]'s series takes: the incomplete gamma function's own
/// cap, enough near `x = a` to `a` about `10⁸`.
const LN_GAMMAINC_TERMS: usize = 100_000;

/// Log of `P(a, x)`, returning `-inf` when `P(a, x) == 0`, and NaN where its
/// series below `x = a + 1` does not converge within its cap.
///
/// Below `x = a + 1`, `P(a, x)` is `x^a e^{-x} / Γ(a)` times a positive
/// series, and the log is taken of the prefactor's logarithm plus the log of
/// that series: nothing underflows, where `P` itself does (at `a = 150`,
/// `x = 10⁻⁶`, `P ≈ 10⁻¹¹⁶²`). Above it `P` is not small and the direct
/// value's log is exact enough.
fn ln_gammainc(a: f64, x: f64) -> f64 {
    if x.is_nan() || a.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= a + 1.0 {
        let p = gammainc(a, x);
        return if p <= 0.0 {
            f64::NEG_INFINITY
        } else {
            libm::log(p)
        };
    }
    // S = Σ_{n ≥ 0} x^n / (a (a+1) … (a+n)), a sum of positive terms ≥ 1/a
    // that stops once a term is below the sum's rounding. Near `x = a` it
    // takes about `9√a` terms; past `a = 2⁵³`, where `a + n` rounds to `a`,
    // a term at `x = a` never falls. A sum that has not met its stop test
    // within the cap is not a number, never a partial sum.
    let mut term = 1.0 / a;
    let mut sum = term;
    let mut n = 1.0;
    let mut steps = 0usize;
    while term > sum * f64::EPSILON * 0.5 {
        if steps == LN_GAMMAINC_TERMS {
            return f64::NAN;
        }
        term *= x / (a + n);
        sum += term;
        n += 1.0;
        steps += 1;
    }
    // The prefactor's log, direct: the Stirling form of `ln_gamma_prefactor`
    // loses about 1e-10 relative at a = 40, x = 10⁻⁶.
    -x + a * libm::log(x) - ln_gamma(a) + libm::log(sum)
}

/// Precomputed constants for the gamma-exponential mixture boundary with scale
/// `c = 1` (Howard et al. 2021; MAPIE's `GammaExponentialMixtureBound`).
#[derive(Debug, Clone, Copy)]
struct CmEbConst {
    rho: f64,
    /// `ln_gamma_prefactor(rho, rho) - ln_gammainc(rho, rho)`.
    base: f64,
}

impl CmEbConst {
    fn new(v_opt: f64, alpha: f64) -> Option<Self> {
        if !(v_opt > 0.0 && v_opt.is_finite() && alpha > 0.0 && alpha < 1.0) {
            return None;
        }
        // MAPIE passes `alpha_opt = alpha / 2`, then `_one_sided_best_rho` calls
        // `_two_sided_best_rho(v_opt, 2 * alpha_opt) = _two_sided_best_rho(v_opt, alpha)`.
        let log_term = libm::log(1.0 / alpha);
        let rho = v_opt / (2.0 * log_term + libm::log1p(2.0 * log_term));
        let base = ln_gamma_prefactor(rho, rho) - ln_gammainc(rho, rho);
        if !(rho > 0.0 && rho.is_finite() && base.is_finite()) {
            return None;
        }
        Some(Self { rho, base })
    }

    #[inline]
    fn log_supermg(&self, s: f64, v: f64) -> f64 {
        let a = v + self.rho;
        let x = s + a;
        self.base - ln_gamma_prefactor(a, x) + ln_gammainc(a, x)
    }

    fn bound(&self, v: f64, alpha_side: f64) -> f64 {
        if !(v >= 0.0 && v.is_finite() && alpha_side > 0.0 && alpha_side < 1.0) {
            return f64::NAN;
        }
        let log_threshold = libm::log(1.0 / alpha_side);
        let mut upper = v.max(1.0);
        let mut found = false;
        for _ in 0..80 {
            if self.log_supermg(upper, v) > log_threshold {
                found = true;
                break;
            }
            upper *= 2.0;
        }
        if !found {
            return f64::NAN;
        }
        let mut lo = 0.0;
        let mut hi = upper;
        for _ in 0..200 {
            #[cfg(test)]
            gamma::costs::step();
            let mid = 0.5 * (lo + hi);
            if self.log_supermg(mid, v) > log_threshold {
                hi = mid;
            } else {
                lo = mid;
            }
            if hi - lo <= 1e-12 * hi.max(1.0) {
                break;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Conjugate-mixture empirical-Bernstein half-width numerator `b(v)` at
/// cumulative empirical variance `v >= 0`, tuned for intrinsic time `v_opt > 0`
/// and two-sided confidence level `alpha in (0, 1)` (each side evaluated at
/// `alpha / 2`, matching MAPIE's `GammaExponentialMixtureBound(v_opt, c=1,
/// alpha_opt=alpha/2)(v, alpha=alpha/2)`).
pub fn cm_eb_bound(v: f64, v_opt: f64, alpha: f64) -> f64 {
    match CmEbConst::new(v_opt, alpha) {
        Some(c) => c.bound(v, 0.5 * alpha),
        None => f64::NAN,
    }
}

/// Running state of a streaming conjugate-mixture empirical-Bernstein
/// confidence sequence over observations `r_t in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CmEbState {
    pub t: u64,
    pub s: f64,
    pub v: f64,
    pub mu_prev: f64,
    pub lower: f64,
    pub upper: f64,
}

impl Default for CmEbState {
    fn default() -> Self {
        Self {
            t: 0,
            s: 0.0,
            v: 0.0,
            mu_prev: 0.5,
            lower: 0.0,
            upper: 1.0,
        }
    }
}

/// Advance a streaming CM-EB confidence sequence over `rs` (each entry in
/// `[0, 1]`; non-finite entries leave state unchanged and emit `NaN`).
/// Returns `(lowers, uppers)` of length `rs.len()`.
pub fn cm_eb_chunk(
    rs: &[f64],
    v_opt: f64,
    alpha: f64,
    running_intersection: bool,
    state: &mut CmEbState,
) -> (Vec<f64>, Vec<f64>) {
    let n = rs.len();
    let Some(cfg) = CmEbConst::new(v_opt, alpha) else {
        return (vec![f64::NAN; n], vec![f64::NAN; n]);
    };
    let alpha_side = 0.5 * alpha;
    let mut lowers = Vec::with_capacity(n);
    let mut uppers = Vec::with_capacity(n);
    for &r in rs {
        if !r.is_finite() {
            lowers.push(f64::NAN);
            uppers.push(f64::NAN);
            continue;
        }
        state.t += 1;
        state.s += r;
        let diff = r - state.mu_prev;
        state.v += diff * diff;
        let mu = state.s / (state.t as f64);
        state.mu_prev = mu;
        let bd = cfg.bound(state.v, alpha_side) / (state.t as f64);
        let lo = (mu - bd).max(0.0);
        let hi = (mu + bd).min(1.0);
        if running_intersection {
            state.lower = state.lower.max(lo);
            state.upper = state.upper.min(hi);
        } else {
            state.lower = lo;
            state.upper = hi;
        }
        lowers.push(state.lower);
        uppers.push(state.upper);
    }
    (lowers, uppers)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spent levels sum to the gate's level over any number of tries,
    /// and the χ² cut of each is the quantile its survival function gives
    /// back: at two restrictions `−2 ln α_j`, X1-6's 15.2, 17.4, 23.2 at
    /// tries 1, 2 and 10; at three, scipy's `chi2.isf(0.0005, 3)`.
    #[test]
    fn a_spent_level_sums_to_the_gate_and_its_cut_is_the_quantile() {
        let total: f64 = (1..=100_000).map(|j| spent_level(0.001, j)).sum();
        assert!(total < 0.001 && total > 0.001 * (1.0 - 1e-5), "{total}");
        assert_eq!(spent_level(0.001, 0), spent_level(0.001, 1));
        for (j, want) in [(1, 15.201_804_919_084_164), (2, 17.399_029_496_420_383)] {
            let got = chi2_isf(spent_level(0.001, j), 2.0);
            assert!((got - want).abs() <= 1e-12 * want, "{j}: {got}");
        }
        let ten = chi2_isf(spent_level(0.001, 10), 2.0);
        assert!((ten - 23.2).abs() < 0.05, "{ten}");
        let three = chi2_isf(0.0005, 3.0);
        assert!(
            (three - 17.729_996_228_945_925).abs() <= 1e-10 * three,
            "{three}"
        );
        for df in [1.0, 2.0, 3.0, 5.0, 11.0] {
            for q in [0.05, 1e-3, 1e-6, 1e-12] {
                let x = chi2_isf(q, df);
                assert!((chi2_sf(x, df) / q - 1.0).abs() < 1e-10, "{df} {q} {x}");
            }
        }
        assert!(chi2_isf(0.5, 0.0).is_nan());
        assert_eq!(chi2_isf(0.0, 2.0), f64::INFINITY);
    }

    #[test]
    fn ln_gamma_and_digamma_known_values() {
        assert!((ln_gamma(1.0) - 0.0).abs() < 1e-15);
        assert!((ln_gamma(2.0) - 0.0).abs() < 1e-15);
        assert!((ln_gamma(0.5) - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
        assert!((ln_gamma(6.0) - 120.0_f64.ln()).abs() < 1e-14);
        #[allow(clippy::approx_constant)]
        let euler_gamma = 0.577_215_664_901_532_9;
        assert!((digamma(1.0) + euler_gamma).abs() < 1e-14);
        assert!(ln_gamma(0.0).is_nan());
        assert!(ln_gamma(-1.0).is_nan());
        // ψ₁(1) = π²/6, ψ₁(1/2) = π²/2, recurrence ψ₁(x) - ψ₁(x+1) = 1/x²
        let pi2 = std::f64::consts::PI * std::f64::consts::PI;
        assert!((trigamma(1.0) - pi2 / 6.0).abs() < 1e-14);
        assert!((trigamma(0.5) - pi2 / 2.0).abs() < 1e-14);
        for x in [0.5_f64, 1.5, 19.5, 20.5, 150.0] {
            assert!((trigamma(x) - trigamma(x + 1.0) - 1.0 / (x * x)).abs() < 1e-14);
            let direct = trigamma(x) - trigamma(x + 0.5);
            let diff = trigamma_half_diff(x);
            assert!(
                (direct - diff).abs() <= 1e-14 * trigamma(x),
                "x={x}: {direct} vs {diff}"
            );
        }
        assert!(trigamma(0.0).is_nan());
        assert!(trigamma_half_diff(-1.0).is_nan());
    }

    #[test]
    fn student_t_and_chi2_exact_special_cases() {
        // df = 1 is Cauchy: sf(t) = 0.5 - atan(t)/pi
        for t in [-3.0_f64, -1.0, 0.0, 1.0, 3.0, 10.0] {
            let want = 0.5 - t.atan() / std::f64::consts::PI;
            let got = student_t_sf(t, 1.0);
            assert!((got - want).abs() < 1e-14, "t={t}: {got} vs {want}");
        }
        // df = 2: sf(t) = 0.5 * (1 - t / sqrt(2 + t^2))
        for t in [-4.0_f64, -0.5, 0.0, 1.5, 5.0] {
            let want = 0.5 * (1.0 - t / (2.0 + t * t).sqrt());
            let got = student_t_sf(t, 2.0);
            assert!((got - want).abs() < 1e-14, "t={t}: {got} vs {want}");
        }
        // chi2(df=2) is Exp(1/2): sf(x) = exp(-x/2)
        for x in [0.0_f64, 0.5, 2.0, 10.0, 30.0] {
            let want = (-0.5 * x).exp();
            let got = chi2_sf(x, 2.0);
            assert!(
                (got - want).abs() <= 1e-14 * want.max(1e-300),
                "x={x}: {got} vs {want}"
            );
        }
        // chi2(df=1): sf(x) = erfc(sqrt(x/2))
        for x in [0.25_f64, 1.0, 3.841_458_820_694_124, 15.0] {
            let want = libm::erfc((0.5 * x).sqrt());
            let got = chi2_sf(x, 1.0);
            assert!(
                (got - want).abs() <= 1e-13 * want.max(1e-300),
                "x={x}: {got} vs {want}"
            );
        }
    }

    /// The CM-EB confidence sequence keeps its coverage where its
    /// log-supermartingale reads `ln(1 + u) − u` at `|u| >= 10⁻³` (`u = s/a`,
    /// `s` the bound, `a = v + ρ`; here about 0.21 at the last row): over 200
    /// streams of 2,000 draws of a Bernoulli(0.3) as `r`, the running
    /// intersection at `α = 0.05` excludes the mean on at most `α` of them
    /// (none were, before and after `ln_1p_minus_u` read [`gamma::log1pmx`]
    /// there, whose bounds moved by at most 8.2e-13 relative, under the
    /// bisection's own 1e-12).
    #[test]
    #[ignore = "extended: a statistical test, 200 simulated streams of 2,000 rows"]
    fn cm_eb_covers_where_u_is_past_a_thousandth() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (mut missed, mut u_last) = (0, 0.0);
        for _ in 0..200 {
            let rs: Vec<f64> = (0..2000)
                .map(|_| f64::from(u8::from(uniform() < 0.3)))
                .collect();
            let mut st = CmEbState::default();
            let (lo, hi) = cm_eb_chunk(&rs, 1.0, 0.05, true, &mut st);
            if lo.iter().zip(&hi).any(|(l, h)| !(*l <= 0.3 && 0.3 <= *h)) {
                missed += 1;
            }
            let c = CmEbConst::new(1.0, 0.05).unwrap();
            u_last = c.bound(st.v, 0.025) / (st.v + c.rho);
        }
        assert!(u_last >= 1e-3, "{u_last}");
        assert!(f64::from(missed) <= 0.05 * 200.0, "{missed} of 200 missed");
    }

    #[test]
    fn cm_eb_chunk_invariance_and_bounds() {
        let rs = [0.6, 0.55, 0.7, 0.45, 0.8, 0.65, 0.5, 0.75, 0.6, 0.7];
        let mut s_whole = CmEbState::default();
        let (lo_w, hi_w) = cm_eb_chunk(&rs, 1.0, 0.05, true, &mut s_whole);

        let mut s_split = CmEbState::default();
        let (lo_1, hi_1) = cm_eb_chunk(&rs[..4], 1.0, 0.05, true, &mut s_split);
        let (lo_2, hi_2) = cm_eb_chunk(&rs[4..], 1.0, 0.05, true, &mut s_split);
        assert_eq!(lo_w, [lo_1, lo_2].concat());
        assert_eq!(hi_w, [hi_1, hi_2].concat());
        assert_eq!(s_whole, s_split);
        for (&l, &u) in lo_w.iter().zip(&hi_w) {
            assert!((0.0..=u).contains(&l) && u <= 1.0);
        }
    }

    #[test]
    fn student_t_isf_matches_closed_forms_and_inverts_sf() {
        // df = 1 (Cauchy): ISF(q) = cot(pi * q).
        for q in [0.001, 0.0125, 0.025, 0.1, 0.25] {
            let want = 1.0 / (std::f64::consts::PI * q).tan();
            let got = student_t_isf(q, 1.0);
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1.0),
                "df=1 q={q}: got {got} want {want}"
            );
        }
        // df = 2: ISF(q) = (1 - 2q) / sqrt(2 q (1 - q)).
        for q in [0.001_f64, 0.0125, 0.025, 0.1, 0.25] {
            let want = (1.0 - 2.0 * q) / (2.0 * q * (1.0 - q)).sqrt();
            let got = student_t_isf(q, 2.0);
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1.0),
                "df=2 q={q}: got {got} want {want}"
            );
        }
        // Round-trip student_t_sf(student_t_isf(q, df), df) == q across df & tails.
        for &df in &[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 100.0, 1e4, 1e5, 1e6, 1e9] {
            for &q in &[1e-5, 1e-3, 0.005, 0.0125, 0.025, 0.1, 0.5, 0.9] {
                let t = student_t_isf(q, df);
                assert!(t.is_finite(), "df={df} q={q}");
                let sf = student_t_sf(t, df);
                assert!(
                    (sf - q).abs() <= 1e-10 * q.max(1e-6),
                    "df={df} q={q}: t={t} sf={sf}"
                );
            }
        }
        // Continuity across the Cornish-Fisher threshold at df = 1e5.
        for &q in &[1e-4, 0.0025, 0.0125, 0.025] {
            let lo = student_t_isf(q, 1e5 - 1.0);
            let hi = student_t_isf(q, 1e5 + 1.0);
            assert!(
                (lo - hi).abs() <= 1e-9 * lo.abs().max(1.0),
                "continuity at 1e5 q={q}: {lo} vs {hi}"
            );
        }
        // df = inf matches normal ISF = -ndtri(q).
        for &q in &[0.0025, 0.0125, 0.025, 0.1] {
            let got = student_t_isf(q, f64::INFINITY);
            let want = -ndtri(q);
            assert!((got - want).abs() <= 1e-14);
        }
    }
}

#[cfg(test)]
mod gamma_edge_tests;

#[cfg(test)]
mod inverse_tests;

#[cfg(test)]
mod value_tests;

#[cfg(test)]
mod cm_eb_tests;

#[cfg(test)]
mod sf_value_tests;

#[cfg(test)]
mod normal_value_tests;
