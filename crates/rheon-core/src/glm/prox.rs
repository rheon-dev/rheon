//! Exact proximal row-step solvers for `glm` links whose domain is not all of
//! `ℝ` (`inverse`, `power`, `identity`, `sqrt`).
//!
//! Each learned row minimizes its penalized half-deviance along `P x̃`,
//!
//! ```text
//! Φ(u) = ½ (u − η)² + c · ½ d(y, μ(u)),      c = w q > 0,
//! ```
//!
//! over the link's open domain (`(0, ∞)`, or `(0, 1)` for `(Binomial, Identity)`),
//! so a row never steps outside the link's range.
//!
//! - Under `(Gamma, Inverse)` and `(Tweedie, Power)`, `Φ` is strictly convex
//!   in `u > 0` (`prox_root`).
//! - Under `(Poisson, Identity)` and `(Poisson, Sqrt)`, `Φ` is strictly convex
//!   with a closed-form quadratic minimizer.
//! - Under `(Binomial, Identity)`, `Φ` is strictly convex on `(0, 1)` with a
//!   unique root of `(u − η) u (1 − u) + c (u − y) = 0` for `0 < y < 1` and
//!   closed-form roots at boundary targets `y ∈ {0, 1}` when the interior root
//!   exists (falling back to the damped Fisher step inside `(0, 1)` when an
//!   in-domain `η` meets a large step toward a boundary target).
//! - Under `(Gamma, Identity)`, `(NegativeBinomial, Identity)` and
//!   `(InverseGaussian, Identity)` (`Tweedie` at `p = 3`), the deviance in `u`
//!   is non-convex and `Φ` can have two local minima on `(0, ∞)`. Because
//!   `V(u) > 0`, `Φ'(u) = P(u) / V(u)` shares the sign of the cubic or quartic
//!   numerator `P(u) = (u − η) V(u) + c (u − y)`, whose critical points
//!   partition `(0, max(η, y)]` into at most three monotonic intervals; each
//!   rising crossing is solved to rounding and the global minimum of `Φ` is
//!   picked.

use crate::family::{Family, GlmFamily, GlmLink};

/// The most passes a proximal root finder takes: a fixed cap so a loop never
/// runs on, matching [`super::Glm::prox_learn`]'s failure counter.
pub(super) const PROX_PASSES: u32 = 64;

/// A proximal step's solution: the row's new linear predictor `u`, its mean
/// `μ = g⁻¹(u)`, and the passes the root finder took (0 for a closed form).
#[derive(Debug, Clone, Copy)]
pub(super) struct Root {
    pub(super) u: f64,
    pub(super) mu: f64,
    pub(super) passes: u32,
}

/// The row's `η` where the pull to the fit before is the rows' alone
/// (`rows_share == 1.0`): the link at the pooled mean `mu`. `None` where the
/// result is not inside the link's open domain or not finite.
pub(super) fn pooled_step_root(fam: &Family, mu: f64) -> Option<Root> {
    if !(mu > 0.0 && mu.is_finite()) {
        return None;
    }
    match fam.link {
        GlmLink::Inverse => pooled_root(mu, 1.0),
        GlmLink::Power => pooled_root(mu, fam.power - 1.0),
        GlmLink::Identity => {
            if fam.family == GlmFamily::Binomial && mu >= 1.0 {
                return None;
            }
            Some(Root {
                u: mu,
                mu,
                passes: 0,
            })
        }
        GlmLink::Sqrt => {
            let u = mu.sqrt();
            (u > 0.0 && u.is_finite()).then_some(Root { u, mu, passes: 0 })
        }
        _ => None,
    }
}

/// The row's `η` after the exact proximal step for any `!defined_at_zero()`
/// link (`Inverse`, `Power`, `Identity`, `Sqrt`). `c = w * q > 0` is the step
/// weight (already folded with pooled weight `w + n` and `1 - rows_share` when
/// pooled). `mean` is `Some(μ)` if `η` itself lies inside the link's domain.
pub(super) fn exact_step_root(
    fam: &Family,
    eta: f64,
    c: f64,
    y: f64,
    mean: Option<f64>,
) -> Option<Root> {
    if !(c > 0.0 && c.is_finite() && y.is_finite() && eta.is_finite()) {
        return None;
    }
    match (fam.family, fam.link) {
        (GlmFamily::Gamma, GlmLink::Inverse) => prox_root(eta, c, y, 1.0),
        (GlmFamily::Tweedie, GlmLink::Power) => {
            let p1 = fam.power - 1.0;
            prox_root(eta, c / p1, y, 1.0 / p1)
        }
        (GlmFamily::Poisson, GlmLink::Identity) => poisson_identity_root(eta, c, y),
        (GlmFamily::Poisson, GlmLink::Sqrt) => poisson_sqrt_root(eta, c, y),
        (GlmFamily::Binomial, GlmLink::Identity) => binomial_identity_root(eta, c, y, mean),
        (GlmFamily::Gamma, GlmLink::Identity) => gamma_identity_root(fam, eta, c, y),
        (GlmFamily::NegativeBinomial, GlmLink::Identity) => nb_identity_root(fam, eta, c, y),
        (GlmFamily::Tweedie, GlmLink::Identity) if fam.power == 3.0 => {
            ig_identity_root(fam, eta, c, y)
        }
        _ => None,
    }
}

/// The row's `η` where the pull to the fit before is the rows' alone under the
/// inverse or power link: `u = μ^(1−p)`.
pub(super) fn pooled_root(mu: f64, p1: f64) -> Option<Root> {
    let u = if p1 == 1.0 { 1.0 / mu } else { mu.powf(-p1) };
    (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes: 0 })
}

/// The row's `η` after the exact proximal step under the inverse or power
/// link: the one `u > 0` with
///
/// ```text
/// f(u) = u − η + c (y − u^(−m)) = 0,    c = w q/(p − 1),  m = 1/(p − 1)
/// ```
///
/// (`p = 2`, `m = 1` for the Gamma), the stationary point of the row's half
/// deviance `w d(y, μ(u))/2` plus `(u − η)²/(2q)` along `P x̃`.
///
/// Newton's steps close on it from one side. Where `m` is far from 1 the
/// start can be as good as they get in the doubles while its rounding is
/// still far off (`u^(−m)` of a `u` near 1 at `m = 1000`), or they crawl past
/// their cap: a last step that is not at the root's rounding sends the row to
/// [`prox_root_bracketed`].
pub(super) fn prox_root(eta: f64, c: f64, y: f64, m: f64) -> Option<Root> {
    if !(c > 0.0 && c.is_finite() && y.is_finite() && eta.is_finite()) {
        return None;
    }
    let a = eta - c * y;
    let root = |u: f64, mu: f64, passes: u32| {
        (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes })
    };
    if m == 1.0 {
        let r = (a * a + 4.0 * c).sqrt();
        let u = if a >= 0.0 {
            0.5 * (a + r)
        } else {
            2.0 * c / (r - a)
        };
        return root(u, 1.0 / u, 0);
    }
    // The start `s` and its mean, `a^(−m)` read once where `s = a`.
    let am = if a > 0.0 { a.powf(-m) } else { f64::NAN };
    let (s, ms) = if c * am <= 2.0 * a {
        (a, am)
    } else {
        let v = (0.5 * c).powf(1.0 / (m + 1.0));
        let s = if -a <= v {
            v
        } else {
            (c / (-2.0 * a)).powf(1.0 / m)
        };
        (s, s.powf(-m))
    };
    let mut passes = 0;
    if m < 1.0 || c * m * ms <= s {
        let (mut u, mut mu) = (s, ms);
        let mut at_root = false;
        while passes < PROX_PASSES {
            let slope = 1.0 + c * m * mu / u;
            let next = u - (u - a - c * mu) / slope;
            if !(next > u && next.is_finite()) {
                // Near the least doubles the slope overflows, or a step rounds
                // to none.
                at_root = slope.is_finite()
                    && u >= f64::MIN_POSITIVE
                    && (next - u).abs() <= ROOT_ROUNDING * (1.0 + 1.0 / m) * u;
                break;
            }
            u = next;
            mu = u.powf(-m);
            passes += 1;
        }
        if at_root {
            return root(u, mu, passes);
        }
        return prox_root_bracketed(a, c, m);
    }
    let hi = if a >= 0.0 {
        a + c * ms
    } else {
        (c / (s - a)).powf(1.0 / m)
    };
    // `u = μ^(1−p) = μ^(−1/m)`, at the start the bound itself.
    let e = -1.0 / m;
    let (mut u, mut mu) = (hi, hi.powf(-m));
    let mut at_root = false;
    while passes < PROX_PASSES {
        let slope = e * u / mu - c;
        let next = mu - (u - c * mu - a) / slope;
        if !(next > mu && next.is_finite()) {
            // A mean that underflows has no slope to step by.
            at_root = slope.is_finite() && (next - mu).abs() <= ROOT_ROUNDING * (1.0 + m) * mu;
            break;
        }
        mu = next;
        u = mu.powf(e);
        passes += 1;
    }
    if at_root {
        return root(u, mu, passes);
    }
    prox_root_bracketed(a, c, m)
}

/// The step Newton's method takes at the root by rounding alone, relative to
/// the iterate, over the condition of the form it is read in (`1 + 1/m` in
/// `u`, `1 + m` in `μ`): a few ulps of each of `f`'s terms.
const ROOT_ROUNDING: f64 = 64.0 * f64::EPSILON;

/// The root of `u − a − c u^(−m)` (`a = η − c y`, [`prox_root`]) by bisection
/// in `ln u`, where the doubles' whole range is 1,500 wide, and one Newton
/// step in `u` from there. `f` rises through its one root. For `a > 0` that is
/// at least `a` and `c^(1/(m + 1))`, and at most the larger of `2a` and
/// `(2c)^(1/(m + 1))`; for `a < 0`, `u` and `−a` sum to `c u^(−m)`, so
/// neither is more than all of it and one is at least half.
fn prox_root_bracketed(a: f64, c: f64, m: f64) -> Option<Root> {
    if !(a.is_finite() && m > 0.0 && m.is_finite()) {
        return None;
    }
    let f = |l: f64| l.exp() - a - (c.ln() - m * l).exp();
    // `ln (k c)^(1/(m + 1))`, and `ln (c / (k |a|))^(1/m)`.
    let level = |k: f64| (k.ln() + c.ln()) / (m + 1.0);
    let pole = |k: f64| (c.ln() - k.ln() - (-a).ln()) / m;
    let (mut lo, mut hi) = if a > 0.0 {
        (level(1.0).max(a.ln()), level(2.0).max(2f64.ln() + a.ln()))
    } else if a < 0.0 {
        (level(0.5).min(pole(2.0)), level(1.0).min(pole(1.0)))
    } else {
        (level(1.0), level(1.0))
    };
    // The bounds' own rounding, and the doubles' range: past it there is no
    // step to take.
    let slack = |l: f64| 1e-12 * (1.0 + l.abs());
    (lo, hi) = ((lo - slack(lo)).max(-745.0), (hi + slack(hi)).min(710.0));
    if !(f(lo) <= 0.0 && f(hi) >= 0.0) {
        return None;
    }
    // To an ulp of `u`, or of `ln u` where that is more: at most 63 halvings
    // of the doubles' whole range.
    let mut passes = 0;
    while hi - lo > f64::EPSILON * lo.abs().max(1.0) {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        passes += 1;
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (mut u, mut mu) = (lo.exp(), (-m * lo).exp());
    let next = u - (u - a - c * mu) / (1.0 + c * m * mu / u);
    if (next / u - 1.0).abs() <= 1e-9 {
        u = next;
        mu = u.powf(-m);
    }
    pos_root(u, mu, passes)
}

#[inline]
fn pos_root(u: f64, mu: f64, passes: u32) -> Option<Root> {
    (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes })
}

#[inline]
fn unit_root(u: f64, passes: u32) -> Option<Root> {
    (u > 0.0 && u < 1.0 && u.is_finite()).then_some(Root { u, mu: u, passes })
}

/// Normalize finite `(1, ch)` (`ch >= 0`) into `(a0, a1)` summing to `1` with
/// `a0 > 0`. Callers handle `ch.is_infinite()` directly so `0.0 * inf = NaN`
/// can never arise.
#[inline]
fn norm_pair(ch: f64) -> (f64, f64) {
    let s = 1.0 + ch;
    (1.0 / s, ch / s)
}

/// Pure safe-Rust IEEE-754 binary64 `frexp`: splits finite nonzero `x` into
/// `(m, e)` with `x = m * 2^e` and `0.5 <= |m| < 1.0`.
#[inline]
pub(super) fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let mut bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32;
    let mut shift = 0i32;
    if exp == 0 {
        // Subnormal: scale into normal range by exact 2^54.
        const TWO_54: f64 = f64::from_bits((1023_u64 + 54) << 52);
        bits = (x * TWO_54).to_bits();
        exp = ((bits >> 52) & 0x7ff) as i32;
        shift = -54;
    }
    let mant = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1022_u64 << 52));
    (mant, (exp - 1022) + shift)
}

/// Pure safe-Rust IEEE-754 binary64 `ldexp`: computes `x * 2^e` with exact
/// round-to-nearest-even across normal, subnormal, overflow, and underflow.
#[inline]
pub(super) fn ldexp_f64(x: f64, e: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let (m, em) = frexp_f64(x);
    let exp_biased = 1022i64 + i64::from(em) + i64::from(e);
    if exp_biased >= 2047 {
        return f64::INFINITY.copysign(m);
    }
    if exp_biased >= 1 {
        let bits = (m.to_bits() & !(0x7ff_u64 << 52)) | ((exp_biased as u64) << 52);
        return f64::from_bits(bits);
    }
    if exp_biased < -52 {
        return 0.0_f64.copysign(m);
    }
    // Single multiply by exact 2^-54 performs IEEE-754 round-to-nearest-even
    // directly into the subnormal (or signed zero) with no double rounding.
    const TWO_NEG_54: f64 = f64::from_bits((1023_u64 - 54) << 52);
    let scaled_bits = (m.to_bits() & !(0x7ff_u64 << 52)) | (((exp_biased + 54) as u64) << 52);
    f64::from_bits(scaled_bits) * TWO_NEG_54
}

/// Overflow/underflow-free `∏ num / ∏ den` via IEEE-754 exponent separation.
#[inline]
pub(super) fn scaled_ratio(num: &[f64], den: &[f64]) -> f64 {
    let mut m = 1.0_f64;
    let mut e = 0i32;
    for &x in num {
        if x == 0.0 {
            return 0.0;
        }
        let (mx, ex) = frexp_f64(x);
        m *= mx;
        e += ex;
    }
    for &d in den {
        let (md, ed) = frexp_f64(d);
        m /= md;
        e -= ed;
    }
    ldexp_f64(m, e)
}

/// Validate a strictly positive analytical lower bound `cand` with `f(cand) <= 0`.
/// Falls back to `f64::MIN_POSITIVE` and the smallest positive subnormal so wide
/// geometric bisection always starts at `lo > 0`; returns `None` only when every
/// positive `f64` already sits above the root.
#[inline]
fn pos_lower_bound(f: impl Fn(f64) -> f64, cand: f64) -> Option<f64> {
    if cand > 0.0 && cand.is_finite() && f(cand) <= 0.0 {
        return Some(cand);
    }
    if f(f64::MIN_POSITIVE) <= 0.0 {
        return Some(f64::MIN_POSITIVE);
    }
    let tiny = f64::from_bits(1);
    (f(tiny) <= 0.0).then_some(tiny)
}

/// Safeguarded Newton-bisection (`rtsafe` + wide-bracket geometric guard +
/// 2-ulp convergence probe) for a continuous function `f` crossing from
/// `<= 0` at `lo` to `>= 0` at `hi` (`lo < hi`) with derivative `df`.
/// Returns `(root, passes)`.
fn solve_bracket(
    f: impl Fn(f64) -> f64,
    df: impl Fn(f64) -> f64,
    mut lo: f64,
    mut hi: f64,
) -> (f64, u32) {
    let flo = f(lo);
    if flo == 0.0 {
        return (lo, 0);
    }
    let fhi = f(hi);
    if fhi == 0.0 {
        return (hi, 0);
    }
    // Check whether the smaller-|f| endpoint is already within 2 ulps of the
    // root (closes endpoint-adjacent wide brackets in 1 pass), else seed with
    // one Newton step on narrow brackets or the overflow-safe geometric mean on
    // wide positive brackets.
    let wide0 = lo > 0.0 && hi > 16.0 * lo;
    let mut t = f64::NAN;
    let (e, fe) = if flo.abs() < fhi.abs() {
        (lo, flo)
    } else {
        (hi, fhi)
    };
    let de = df(e);
    if de > 0.0 && de.is_finite() {
        let step = fe / de;
        let tol = 2.0 * f64::EPSILON * e.abs();
        if tol > 0.0 && step.abs() <= tol {
            let cand = e - (2.0 * tol).copysign(fe);
            if cand > lo && cand < hi {
                t = cand;
            }
        } else if !wide0 {
            let cand = e - step;
            if cand > lo && cand < hi {
                t = cand;
            }
        }
    }
    if !(t > lo && t < hi) {
        t = if wide0 {
            lo.sqrt() * hi.sqrt()
        } else {
            0.5 * (lo + hi)
        };
    }

    let mut dx_old = hi - lo;
    let mut dx = dx_old;
    let mut probed = false;
    let mut passes = 0u32;
    while passes < PROX_PASSES {
        passes += 1;
        let ft = f(t);
        if ft == 0.0 {
            return (t, passes);
        }
        if ft < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let mid = 0.5 * (lo + hi);
        if hi - lo <= 4.0 * f64::EPSILON * hi.abs().max(lo.abs()) || mid == lo || mid == hi {
            return (mid, passes);
        }
        let wide = lo > 0.0 && hi > 16.0 * lo;
        let d = df(t);
        if d > 0.0 && d.is_finite() {
            let step = ft / d;
            let tol = 2.0 * f64::EPSILON * t.abs();
            if !probed && tol > 0.0 && step.abs() <= tol {
                let probe = t - (2.0 * tol).copysign(ft);
                if probe > lo && probe < hi {
                    dx_old = dx;
                    dx = (probe - t).abs();
                    t = probe;
                    probed = true;
                    continue;
                }
                return (t, passes);
            }
            probed = false;
            let nxt = t - step;
            if wide {
                // On wide positive brackets, accept Newton only inside the middle
                // geometric half `(lo^(3/4) hi^(1/4), lo^(1/4) hi^(3/4))`, using
                // `sqrt` products so `lo * hi` never overflows or underflows.
                let sl = lo.sqrt();
                let sh = hi.sqrt();
                let gm = sl * sh;
                let sg = gm.sqrt();
                if nxt > sl * sg && nxt < sh * sg {
                    dx_old = dx;
                    dx = step.abs();
                    t = nxt;
                    continue;
                }
                dx_old = hi - lo;
                dx = dx_old;
                t = gm;
                continue;
            }
            if nxt > lo && nxt < hi && 2.0 * step.abs() < dx_old {
                dx_old = dx;
                dx = step.abs();
                t = nxt;
                continue;
            }
        } else {
            probed = false;
        }
        if wide {
            dx_old = hi - lo;
            dx = dx_old;
            t = lo.sqrt() * hi.sqrt();
        } else {
            dx_old = dx;
            dx = 0.5 * (hi - lo);
            t = mid;
        }
    }
    (0.5 * (lo + hi), passes)
}

/// `(Poisson, Identity)`: `Φ'(u) = u − η + c (1 − y / u) = 0`.
/// Closed-form quadratic for `y > 0`, exact `η − c` for `y = 0, η > c`, and
/// damped Fisher step `η / (1 + c / η)` inside `(0, η)` for `y = 0, 0 < η ≤ c`.
fn poisson_identity_root(eta: f64, c: f64, y: f64) -> Option<Root> {
    let a = eta - c;
    if y > 0.0 {
        let cy = c * y;
        let r = a.hypot(
            2.0 * if cy.is_finite() {
                cy.sqrt()
            } else {
                c.sqrt() * y.sqrt()
            },
        );
        let u = if a >= 0.0 {
            0.5 * (a + r)
        } else {
            let top = 2.0 * c * y;
            if top.is_finite() && (r - a).is_finite() {
                top / (r - a)
            } else {
                // The same over `c`, whose terms are at most a few: `−a <= c
                // + |η|`, and `η` is far under a `c` this large or beside it.
                let ac = eta / c - 1.0;
                2.0 * y / (ac.hypot(2.0 * (y / c).sqrt()) - ac)
            }
        };
        return pos_root(u, u, 0);
    }
    if a > 0.0 {
        pos_root(a, a, 0)
    } else if eta > 0.0 {
        // Exact 1-row damped Fisher step stays strictly inside `(0, η)`.
        let u = eta / (1.0 + c / eta);
        pos_root(u, u, 0)
    } else {
        None
    }
}

/// `(Poisson, Sqrt)`: `μ = u²`, `Φ'(u) = (1 + 2 c) u − η − 2 c y / u = 0`.
/// Closed-form quadratic for every `y ≥ 0` (`y = 0, η > 0` gives `η / (1 + 2c)`).
fn poisson_sqrt_root(eta: f64, c: f64, y: f64) -> Option<Root> {
    let big_a = 1.0 + 2.0 * c;
    if y > 0.0 {
        let under = 8.0 * big_a * c * y;
        if !(under.is_finite() && (4.0 * c * y).is_finite()) {
            // Divided through by `A = 1 + 2c`, `k = c / A` at most 1/2.
            let k = 1.0 / (1.0 / c + 2.0);
            let ea = eta / c * k;
            let r = ea.hypot((8.0 * k).sqrt() * y.sqrt());
            let u = if eta >= 0.0 {
                0.5 * (ea + r)
            } else {
                4.0 * k * (y / (r - ea))
            };
            return pos_root(u, u * u, 0);
        }
        let term = under.sqrt();
        let r = eta.hypot(term);
        let u = if eta >= 0.0 {
            0.5 * (eta + r) / big_a
        } else {
            4.0 * c * y / (r - eta)
        };
        return pos_root(u, u * u, 0);
    }
    if eta > 0.0 {
        let u = eta / big_a;
        pos_root(u, u * u, 0)
    } else {
        None
    }
}

/// Boundary `y = 0` helper for `(Binomial, Identity)`: solves
/// `u − η + c / (1 − u) = 0` on `(0, 1)`.
fn binomial_identity_zero(eta: f64, c: f64, in_domain: bool) -> Option<Root> {
    if eta > c {
        let d = (1.0 - eta).hypot(2.0 * c.sqrt());
        let u = 2.0 * (eta - c) / ((1.0 + eta) + d);
        return unit_root(u, 0);
    }
    if in_domain && eta > 0.0 && eta < 1.0 {
        // Exact damped Fisher step `η / (1 + c W(η))` stays in `(0, η)`.
        let u = eta / (1.0 + c / (eta * (1.0 - eta)));
        return unit_root(u, 0);
    }
    if eta >= 1.0 {
        // Out-of-domain high `η` met `y = 0` with large `c`: pull into `(0, 1)`
        // at the minimal-curvature midpoint so `G` never takes a boundary spike.
        return unit_root(0.5, 0);
    }
    None
}

/// `(Binomial, Identity)`: strictly convex on `(0, 1)`.
/// `Φ'(u) = u − η + c (u − y) / (u (1 − u)) = 0`.
fn binomial_identity_root(eta: f64, c: f64, y: f64, mean: Option<f64>) -> Option<Root> {
    if y <= 0.0 {
        return binomial_identity_zero(eta, c, mean.is_some());
    }
    if y >= 1.0 {
        let r = binomial_identity_zero(1.0 - eta, c, mean.is_some())?;
        return unit_root(1.0 - r.u, r.passes);
    }
    // Strictly interior target `0 < y < 1`: `P(u) = (u − η) u (1 − u) + c (u − y)`
    // crosses strictly from `P(0) = −c y < 0` to `P(1) = c (1 − y) > 0` with a
    // unique root inside `[max(0, min(η, y)), min(1, max(η, y))]`.
    if eta == y {
        return unit_root(y, 0);
    }
    let f = |u: f64| (u - eta) * u * (1.0 - u) + c * (u - y);
    let df = |u: f64| -3.0 * u * u + 2.0 * (1.0 + eta) * u + (c - eta);
    if eta >= 1.0 && (y >= 0.5 || f(0.5) < 0.0) {
        // Root lies in `(0.5, 1.0)`: reflect to `v = 1 - u` on `(0, v_hi]` so
        // `v_lo > 0` works identically to `eta <= 0` without precision loss.
        let ev = 1.0 - eta;
        let y1 = 1.0 - y;
        let v_hi = if y >= 0.5 { y1 } else { 0.5 };
        let fv = |v: f64| {
            let dy = if y >= 0.5 { v - y1 } else { (v - 1.0) + y };
            (v - ev) * v * (1.0 - v) + c * dy
        };
        let dfv = |v: f64| -3.0 * v * v + 2.0 * (1.0 + ev) * v + (c - ev);
        let d = (v_hi - ev) + c;
        let cand = if d.is_finite() {
            (c * y1) / d
        } else {
            let sc = (-ev).max(c);
            ((c / sc) * y1) / ((v_hi / sc - ev / sc) + c / sc)
        };
        let v_lo = pos_lower_bound(fv, 0.5 * cand)?;
        let (v, passes) = solve_bracket(fv, dfv, v_lo, v_hi);
        return unit_root(1.0 - v, passes);
    }
    let (lo, hi) = if eta <= 0.0 {
        let d = (y - eta) + c;
        let cand = if d.is_finite() {
            (c * y) / d
        } else {
            let sc = (-eta).max(c);
            ((c / sc) * y) / ((y / sc - eta / sc) + c / sc)
        };
        (pos_lower_bound(f, 0.5 * cand)?, y)
    } else if eta >= 1.0 {
        (y, 0.5)
    } else {
        (eta.min(y), eta.max(y))
    };
    let (u, passes) = solve_bracket(f, df, lo, hi);
    unit_root(u, passes)
}

/// Overflow- and cancellation-safe unit deviance `d(y, μ)` for the non-convex
/// identity families in [`pick_global_min`].
fn prox_unit_deviance(fam: &Family, y: f64, mu: f64) -> f64 {
    match fam.family {
        GlmFamily::Tweedie => {
            // Exact Inverse Gaussian (`p = 3`) unit deviance `(y - μ)² / (y μ²)`,
            // avoiding cancellation in `1/y + y/μ² - 2/μ` and `y μ²` underflow/overflow.
            let d = y - mu;
            ((d / mu) * (d / y)) / mu
        }
        GlmFamily::NegativeBinomial => {
            let a = fam.power;
            if y > 0.0 && a * y > 1.0 && a * mu > 1.0 {
                // `y ln(y/μ)` and the other term agree to a part in `α y`,
                // and what is left is a part in `(α y)²` of either. With
                // `ln((1 + αy)/(1 + αμ)) = L + ln(1 + t)`, `L = ln(y/μ)` and
                // `t = (μ − y)/(y (1 + αμ))`, the `y L` cancel exactly.
                let l = if (y - mu).abs() <= 0.5 * mu {
                    ((y - mu) / mu).ln_1p()
                } else {
                    let q = y / mu;
                    if q > 0.0 && q.is_finite() {
                        q.ln()
                    } else {
                        y.ln() - mu.ln()
                    }
                };
                let den = 1.0 + a * mu;
                let t = if den.is_finite() {
                    (mu - y) / den / y
                } else {
                    (mu - y) / mu / (a * y)
                };
                return 2.0 * (-l / a - (y + 1.0 / a) * t.ln_1p());
            }
            let xlogy = if y == 0.0 {
                0.0
            } else {
                let q = y / mu;
                let l = if q > 0.0 && q.is_finite() {
                    q.ln()
                } else {
                    y.ln() - mu.ln()
                };
                y * l
            };
            let num = 1.0 + a * y;
            let den = 1.0 + a * mu;
            let lr = if num.is_finite() && den.is_finite() {
                let r = num / den;
                if r > 0.0 && r.is_finite() {
                    r.ln()
                } else {
                    num.ln() - den.ln()
                }
            } else {
                let ln_num = if num.is_infinite() {
                    a.ln() + y.ln()
                } else {
                    num.ln()
                };
                let ln_den = if den.is_infinite() {
                    a.ln() + mu.ln()
                } else {
                    den.ln()
                };
                ln_num - ln_den
            };
            2.0 * (xlogy - (y + 1.0 / a) * lr)
        }
        _ => fam.unit_deviance(y, mu),
    }
}

/// Pick the global minimizer of `Φ(u) = ½ (u − η)² + ½ c d(y, u)` among at
/// most two local-minimum candidates `(u, passes)` on `(0, ∞)`.
fn pick_global_min(fam: &Family, eta: f64, c: f64, y: f64, cands: &[(f64, u32)]) -> Option<Root> {
    let mut best: Option<(f64, f64, u32)> = None;
    let mut any_overflow = false;
    for &(u, passes) in cands {
        if !(u > 0.0 && u.is_finite()) {
            continue;
        }
        let du = u - eta;
        let obj = 0.5 * du * du + 0.5 * c * prox_unit_deviance(fam, y, u);
        if !obj.is_finite() {
            any_overflow = true;
            continue;
        }
        if best.is_none_or(|(b_obj, _, _)| obj < b_obj) {
            best = Some((obj, u, passes));
        }
    }
    if best.is_some() && !any_overflow {
        return best.and_then(|(_, u, passes)| pos_root(u, u, passes));
    }
    // If either candidate overflowed raw `Φ(u)` (e.g. `η > 1e154`), compare
    // `Φ(u) / scale²` using overflow-free exponent scaling.
    let scale = eta.abs().max(y);
    let mut best_scaled: Option<(f64, f64, u32)> = None;
    for &(u, passes) in cands {
        if !(u > 0.0 && u.is_finite()) {
            continue;
        }
        let du = (u - eta) / scale;
        let pen = match fam.family {
            GlmFamily::Tweedie => {
                let d = (y - u).abs();
                0.5 * scaled_ratio(&[c, d, d], &[scale, scale, y, u, u])
            }
            _ => {
                let dev = prox_unit_deviance(fam, y, u);
                if dev.is_finite() {
                    0.5 * scaled_ratio(&[c, dev.max(0.0)], &[scale, scale])
                } else {
                    f64::INFINITY
                }
            }
        };
        let obj = 0.5 * du * du + pen;
        if best_scaled.is_none_or(|(b_obj, _, _)| obj < b_obj) {
            best_scaled = Some((obj, u, passes));
        }
    }
    best_scaled
        .or(best)
        .and_then(|(_, u, passes)| pos_root(u, u, passes))
}

/// Rescaled monotone rising solver for `(Gamma, Identity)` when `eta < y` and
/// naive `s = y` scaling underflows `ch` or overflows `eh`:
/// `(u − η) u² + c (u − y) = 0` has a unique root in `(max(0, η), y)`.
fn gamma_monotone_rescaled(eta: f64, c: f64, y: f64) -> Option<Root> {
    let b = c.cbrt() * y.cbrt();
    if eta > 0.0 && eta > 1e6 * b {
        return pos_root(eta, eta, 0);
    }
    let r_scale = if eta < 0.0 {
        b.min(scaled_ratio(&[c.sqrt(), y.sqrt()], &[(-eta).sqrt()]))
    } else {
        b
    };
    let s = y.min(eta.max(0.0) + 1.0625 * r_scale);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let m = s.max(-eta);
    let sm = s / m;
    let em = eta / m;
    let ch1 = scaled_ratio(&[c], &[m, s]);
    let cyh = scaled_ratio(&[c, y], &[m, s, s]);
    if ch1.is_infinite() || cyh.is_infinite() {
        return pos_root(y, y, 0);
    }
    let at_y = s == y;
    let f = |t: f64| {
        let rhs = if at_y { ch1 * (t - 1.0) } else { ch1 * t - cyh };
        (((sm * t - em) * t) * t) + rhs
    };
    let df = |t: f64| ((2.0 * (sm * t - em) + sm * t) * t) + ch1;
    let lo = if eta <= 0.0 {
        let cand = (0.25 * (r_scale / s)).max(0.25 * cyh.min(1.0)).min(0.25);
        pos_lower_bound(f, cand)?
    } else {
        eta / s
    };
    let (t, p) = solve_bracket(f, df, lo, 1.0);
    pos_root(s * t, s * t, p)
}

/// Rescaled monotone rising solver for `(NegativeBinomial, Identity)` when
/// `eta < y` and naive `s = y` scaling underflows `ch` or overflows `eh`:
/// `(u − η) u (1 + α u) + c (u − y) = 0` has a unique root in `(max(0, η), y)`.
fn nb_monotone_rescaled(alpha: f64, eta: f64, c: f64, y: f64) -> Option<Root> {
    let b_quad = c.sqrt() * y.sqrt();
    let b_cub = scaled_ratio(&[c.cbrt(), y.cbrt()], &[alpha.cbrt()]);
    let b = b_quad.min(b_cub);
    if eta > 0.0 && eta > 1e9 * b {
        return pos_root(eta, eta, 0);
    }
    let r_scale = if eta < 0.0 {
        let bn_lin = scaled_ratio(&[c, y], &[-eta]);
        let bn_quad = scaled_ratio(&[c.sqrt(), y.sqrt()], &[(-eta).sqrt(), alpha.sqrt()]);
        b.min(bn_lin).min(bn_quad)
    } else {
        b
    };
    let s = y.min(eta.max(0.0) + 1.0625 * r_scale);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let m = s.max(-eta);
    let sm = s / m;
    let em = eta / m;
    let as_p = alpha * s;
    let (b0, b1, ch1, cyh) = if as_p.is_infinite() {
        (
            0.0,
            1.0,
            scaled_ratio(&[c], &[m, s, alpha]),
            scaled_ratio(&[c, y], &[m, s, s, alpha]),
        )
    } else if as_p > 1.0 {
        (
            1.0 / as_p,
            1.0,
            scaled_ratio(&[c], &[m, as_p]),
            scaled_ratio(&[c, y], &[m, s, as_p]),
        )
    } else {
        (
            1.0,
            as_p,
            scaled_ratio(&[c], &[m]),
            scaled_ratio(&[c, y], &[m, s]),
        )
    };
    if ch1.is_infinite() || cyh.is_infinite() {
        return pos_root(y, y, 0);
    }
    let at_y = s == y;
    let f = |t: f64| {
        let rhs = if at_y { ch1 * (t - 1.0) } else { ch1 * t - cyh };
        (((sm * t - em) * t) * (b0 + b1 * t)) + rhs
    };
    let df = |t: f64| (sm * t - em) * (2.0 * b1 * t + b0) + sm * t * (b1 * t + b0) + ch1;
    let lo = if eta <= 0.0 {
        pos_lower_bound(f, (0.25 * (r_scale / s)).min(0.25))?
    } else {
        eta / s
    };
    let (t, p) = solve_bracket(f, df, lo, 1.0);
    pos_root(s * t, s * t, p)
}

/// Rescaled monotone rising solver for `(InverseGaussian, Identity)` when
/// `eta < y` and naive `s = y` scaling underflows `ch` or overflows `eh`:
/// `(u − η) u³ + c (u − y) = 0` has a unique root in `(max(0, η), y)`.
fn ig_monotone_rescaled(eta: f64, c: f64, y: f64) -> Option<Root> {
    let b = c.sqrt().sqrt() * y.sqrt().sqrt();
    if eta > 0.0 && eta > 1e5 * b {
        return pos_root(eta, eta, 0);
    }
    let r_scale = if eta < 0.0 {
        b.min(scaled_ratio(&[c.cbrt(), y.cbrt()], &[(-eta).cbrt()]))
    } else {
        b
    };
    let s = y.min(eta.max(0.0) + 1.0625 * r_scale);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let m = s.max(-eta);
    let sm = s / m;
    let em = eta / m;
    let ch1 = scaled_ratio(&[c], &[m, s, s]);
    let cyh = scaled_ratio(&[c, y], &[m, s, s, s]);
    if ch1.is_infinite() || cyh.is_infinite() {
        return pos_root(y, y, 0);
    }
    let at_y = s == y;
    let f = |t: f64| {
        let rhs = if at_y { ch1 * (t - 1.0) } else { ch1 * t - cyh };
        ((((sm * t - em) * t) * t) * t) + rhs
    };
    let df = |t: f64| (((3.0 * (sm * t - em) + sm * t) * t) * t) + ch1;
    let lo = if eta <= 0.0 {
        pos_lower_bound(f, (0.25 * (r_scale / s)).min(0.25))?
    } else {
        eta / s
    };
    let (t, p) = solve_bracket(f, df, lo, 1.0);
    pos_root(s * t, s * t, p)
}

/// Rescaled lower-branch solver for `(InverseGaussian, Identity)` on `[y, u_hi]`
/// (`u_hi <= r1 < 0.5 * eta`) when `t_lo = y / eta` underflows `t³` to `0.0` in
/// `u / eta` scale.
fn ig_lower_rescaled(eta: f64, c: f64, y: f64, u_hi: f64) -> Option<(f64, u32)> {
    let s1 = u_hi;
    if !(s1 > y && s1.is_finite()) {
        return Some((y, 0));
    }
    let se = s1 / eta;
    let ch1 = scaled_ratio(&[c], &[eta, s1, s1]);
    if ch1.is_infinite() {
        return Some((y, 0));
    }
    let yh1 = y / s1;
    let (a0, a1) = norm_pair(ch1);
    let f1 = |t: f64| a0 * ((((se * t - 1.0) * t) * t) * t) + a1 * (t - yh1);
    let df1 = |t: f64| a0 * (((4.0 * se * t - 3.0) * t) * t) + a1;
    if f1(1.0) < 0.0 {
        return None;
    }
    if f1(yh1) == 0.0 {
        return Some((y, 0));
    }
    let (t, p) = solve_bracket(f1, df1, yh1, 1.0);
    Some((s1 * t, p))
}

/// The lower of the two crossings for the identity families where `y / s`
/// underflows or keeps too few digits to start from: `u` is then so far below
/// `η` that `u − η` is `−η`, which leaves
///
/// ```text
/// α η u² − (c − η₁) u + c y = 0
/// ```
///
/// (`η₁ = η` for the negative binomial and 0 for the Gamma, whose `α` is 1),
/// and the crossing is its lesser root `2 c y / (b + √(b² − 4 α η c y))`, `b
/// = c − η₁`, read over `b`. `None` where there is no such crossing.
fn far_below_root(alpha: f64, eta: f64, c: f64, b: f64, y: f64) -> Option<f64> {
    if !(eta > 0.0 && b > 0.0) {
        return None;
    }
    let bend = 4.0 * scaled_ratio(&[alpha, eta, c, y], &[b, b]);
    (bend <= 1.0).then(|| y * (2.0 * (c / b) / (1.0 + (1.0 - bend).sqrt())))
}

/// Whether `y / s` is so small that `t = u / s` cannot hold the crossing
/// beside it: 0, or under `10^16` of the least normal double.
fn lost_in_scale(yh: f64) -> bool {
    yh < f64::MIN_POSITIVE * 1e16
}

/// `(Gamma, Identity)`: `P(u) = (u − η) u² + c (u − y)` (cubic, non-convex
/// when `η > 0` and `η² > 3 c`). Partitions `(0, max(η, y)]` into `≤ 3`
/// monotonic intervals and picks the global minimizer of `Φ`.
fn gamma_identity_root(fam: &Family, eta: f64, c: f64, y: f64) -> Option<Root> {
    if !y.is_finite() || y <= 0.0 {
        return None;
    }
    if eta == y {
        return pos_root(y, y, 0);
    }
    let s = eta.max(y);
    let eh = eta / s;
    let ch = (c / s) / s;
    if !eh.is_finite() || (eta < y && (ch < 1e-100 || eh < -1e100)) {
        return gamma_monotone_rescaled(eta, c, y);
    }
    if ch.is_infinite() {
        return pos_root(y, y, 0);
    }
    let yh = y / s;
    if eta > y && yh < f64::MIN_POSITIVE * 1e16 && ch >= 1.0 {
        // `3 c >= 3 eta^2 > eta^2` makes `P` strictly monotone and
        // `0 < (u* - y) / y < 4 * yh < 1e-290 << EPS`, avoiding subnormal `yh`.
        return pos_root(y, y, 0);
    }
    let (a0, a1) = norm_pair(ch);
    let f = |t: f64| a0 * (((t - eh) * t) * t) + a1 * (t - yh);
    let df = |t: f64| a0 * ((3.0 * t - 2.0 * eh) * t) + a1;
    let (t_lo, t_hi) = if eh <= 0.0 {
        // `t³ + (−eh) t² + ch t = ch`: each term `<= ch/4` guarantees `f(t_lo) <= -a1/4 < 0`;
        // any single term `>= 2 ch` guarantees `f(t_hi) >= a1 > 0`.
        let t1 = if ch > 0.0 {
            ch.cbrt() / 4.0_f64.cbrt()
        } else {
            0.0
        };
        let t2 = if eh < 0.0 {
            0.5 * (ch.sqrt() / (-eh).sqrt())
        } else {
            f64::INFINITY
        };
        let lo = pos_lower_bound(f, t1.min(t2).min(0.25))?;
        let h1 = (2.0 * ch).cbrt();
        let h2 = if eh < 0.0 {
            std::f64::consts::SQRT_2 * (ch.sqrt() / (-eh).sqrt())
        } else {
            f64::INFINITY
        };
        let hi_cand = h1.min(h2).min(1.0);
        let hi = if hi_cand < 1.0 && hi_cand > lo && f(hi_cand) >= 0.0 {
            hi_cand
        } else {
            1.0
        };
        (lo, hi)
    } else {
        (eh.min(yh), 1.0)
    };

    let low = lost_in_scale(yh)
        .then(|| far_below_root(1.0, eta, c, c, y))
        .flatten();
    let mut cands = [(0.0_f64, 0u32); 2];
    let mut n_cands = 0usize;
    let disc = eh * eh - 3.0 * ch;
    if eh > 0.0 && disc > 0.0 {
        let sd = disc.sqrt();
        let r2 = (eh + sd) / 3.0;
        let r1 = if r2 > 0.0 { ch / (3.0 * r2) } else { 0.0 };
        if lost_in_scale(yh) {
            if let Some(u) = low {
                cands[n_cands] = (u, 0);
                n_cands += 1;
            }
        } else if r1 > t_lo {
            let hi1 = r1.min(t_hi);
            if f(t_lo) <= 0.0 && f(hi1) >= 0.0 {
                let (t, p) = solve_bracket(f, df, t_lo, hi1);
                cands[n_cands] = (s * t, p);
                n_cands += 1;
            }
        }
        let lo2 = r2.max(t_lo);
        if lo2 < t_hi && f(lo2) <= 0.0 && f(t_hi) >= 0.0 {
            let (t, p) = solve_bracket(f, df, lo2, t_hi);
            cands[n_cands] = (s * t, p);
            n_cands += 1;
        }
    }
    if let Some(u) = low
        && n_cands == 0
    {
        return pos_root(u, u, 0);
    }
    if n_cands == 0 {
        let (t, p) = solve_bracket(f, df, t_lo, t_hi);
        cands[0] = (s * t, p);
        n_cands = 1;
    }
    if n_cands == 1 {
        let (u, p) = cands[0];
        return pos_root(u, u, p);
    }
    pick_global_min(fam, eta, c, y, &cands[..n_cands])
}

/// `(NegativeBinomial, Identity)`: `V(u) = u (1 + α u)`.
/// - At `y = 0`, `u` cancels leaving the quadratic `α u² + (1 − α η) u + (c − η) = 0`;
///   when `c ≥ η`, compares any interior local minimum against `Φ(0⁺) = ½ η²` and
///   falls back to the damped Fisher step inside `(0, η)` if `0⁺` wins.
/// - At `y > 0`, `P(u) = (u − η) u (1 + α u) + c (u − y)` is cubic; partitions
///   `(0, max(η, y)]` into `≤ 3` monotonic intervals and picks the global minimum.
fn nb_identity_root(fam: &Family, eta: f64, c: f64, y: f64) -> Option<Root> {
    let alpha = fam.power;
    if !(alpha > 0.0 && alpha.is_finite()) {
        return None;
    }
    if y <= 0.0 {
        let b = 1.0 - alpha * eta;
        if c < eta {
            let r = b.hypot(2.0 * (alpha * (eta - c)).sqrt());
            let u = if b >= 0.0 {
                2.0 * (eta - c) / (r + b)
            } else {
                (r - b) / (2.0 * alpha)
            };
            return pos_root(u, u, 0);
        }
        // `c >= eta`: check for an interior local minimum beating `Φ(0⁺)`.
        if alpha * eta > 1.0 {
            let disc = (1.0 + alpha * eta).powi(2) - 4.0 * alpha * c;
            if disc > 0.0 {
                let u2 = (alpha * eta - 1.0 + disc.sqrt()) / (2.0 * alpha);
                if u2 > 0.0 && u2.is_finite() {
                    let diff = 0.5 * u2 * (u2 - 2.0 * eta) + (c / alpha) * (alpha * u2).ln_1p();
                    if diff < 0.0 {
                        return pos_root(u2, u2, 0);
                    }
                }
            }
        }
        if eta > 0.0 {
            let u = eta / (1.0 + c / (eta * (1.0 + alpha * eta)));
            return pos_root(u, u, 0);
        }
        return None;
    }
    if eta == y {
        return pos_root(y, y, 0);
    }
    let s = eta.max(y);
    let eh = eta / s;
    let as_prod = alpha * s;
    let (b0, b1, ch) = if as_prod.is_infinite() {
        (0.0, 1.0, ((c / s) / s) / alpha)
    } else if as_prod > 1.0 {
        (1.0 / as_prod, 1.0, (c / s) / as_prod)
    } else {
        (1.0, as_prod, c / s)
    };
    if !eh.is_finite() || (eta < y && (ch < 1e-100 || eh < -1e100)) {
        return nb_monotone_rescaled(alpha, eta, c, y);
    }
    if ch.is_infinite() {
        return pos_root(y, y, 0);
    }
    let yh = y / s;
    let ay = alpha * y;
    if eta > y
        && yh < f64::MIN_POSITIVE * 1e16
        && ch >= 1.0
        && ay.is_finite()
        && scaled_ratio(&[eta, 1.0 + ay], &[c]) < 1e-20
    {
        // Strictly monotone rising on `(0, eta]` with `0 < (u* - y) / y < 4e-20 << EPS`,
        // avoiding subnormal/underflowed `yh = y / eta`.
        return pos_root(y, y, 0);
    }
    let (a0, a1) = norm_pair(ch);
    // Exact cubic coefficients for the Sterbenz-gated Horner form on
    // `t < 0.25 * eh` when `0.5 * eta <= c <= 2.0 * eta` (`c - eta` is exact),
    // shared with `df` and the critical-point quadratic `(qa, qb, qc)`.
    let ae = alpha * eta;
    let c2_raw = if !as_prod.is_infinite() && ae.is_finite() {
        if as_prod > 1.0 {
            (1.0 - ae) / as_prod
        } else {
            1.0 - ae
        }
    } else {
        b0 - b1 * eh
    };
    let in_cancel = eh > 0.0 && 0.5 * eta <= c && c <= 2.0 * eta;
    let c3 = a0 * b1;
    let c2 = a0 * c2_raw;
    let c1 = if in_cancel {
        let ce = c - eta;
        let c1_raw = if as_prod.is_infinite() {
            ((ce / s) / s) / alpha
        } else if as_prod > 1.0 {
            (ce / s) / as_prod
        } else {
            ce / s
        };
        a0 * c1_raw
    } else {
        a1 - a0 * b0 * eh
    };
    let c0 = a1 * yh;
    let f = |t: f64| {
        if in_cancel && t < 0.25 * eh {
            ((c3 * t + c2) * t + c1) * t - c0
        } else {
            a0 * (((t - eh) * t) * (b0 + b1 * t)) + a1 * (t - yh)
        }
    };
    let df = |t: f64| (3.0 * c3 * t + 2.0 * c2) * t + c1;
    let (t_lo, t_hi) = if eh <= 0.0 {
        // `b1 t³ + (b0 - b1 eh) t² + (ch - b0 eh) t = ch`.
        let t1 = if b1 > 0.0 && ch > 0.0 {
            ch.cbrt() / (4.0 * b1).cbrt()
        } else {
            f64::INFINITY
        };
        let c2_pos = b0 - b1 * eh;
        let t2 = if c2_pos > 0.0 {
            0.5 * (ch.sqrt() / c2_pos.sqrt())
        } else {
            f64::INFINITY
        };
        let lin_e = -b0 * eh;
        let t3 = if ch > 0.0 {
            0.25 / (1.0 + lin_e / ch)
        } else {
            0.0
        };
        let lo = pos_lower_bound(f, t1.min(t2).min(t3).min(0.25))?;
        let h1 = if b1 > 0.0 {
            ((2.0 * ch) / b1).cbrt()
        } else {
            f64::INFINITY
        };
        let h2 = if c2_pos > 0.0 {
            std::f64::consts::SQRT_2 * (ch.sqrt() / c2_pos.sqrt())
        } else {
            f64::INFINITY
        };
        let h3 = if ch > 0.0 {
            2.0 / (1.0 + lin_e / ch)
        } else {
            1.0
        };
        let hi_cand = h1.min(h2).min(h3).min(1.0);
        let hi = if hi_cand < 1.0 && hi_cand > lo && f(hi_cand) >= 0.0 {
            hi_cand
        } else {
            1.0
        };
        (lo, hi)
    } else {
        (eh.min(yh), 1.0)
    };

    let low = lost_in_scale(yh)
        .then(|| far_below_root(alpha, eta, c, c - eta, y))
        .flatten();
    let mut cands = [(0.0_f64, 0u32); 2];
    let mut n_cands = 0usize;
    let qa = 3.0 * c3;
    let qb = c2;
    let qc = c1;
    let disc = qb * qb - qa * qc;
    if disc > 0.0 && qa > 0.0 {
        let sd = disc.sqrt();
        if qc < 0.0 {
            let r2 = if qb <= 0.0 {
                (sd - qb) / qa
            } else {
                -qc / (sd + qb)
            };
            let lo2 = r2.max(t_lo);
            if lo2 <= t_hi && f(lo2) <= 0.0 && f(t_hi) >= 0.0 {
                let (t, p) = solve_bracket(f, df, lo2, t_hi);
                cands[0] = (s * t, p);
                n_cands = 1;
            }
        } else if qb < 0.0 {
            let r2 = (-qb + sd) / qa;
            let r1 = if r2 > 0.0 { qc / (qa * r2) } else { 0.0 };
            if lost_in_scale(yh) {
                if let Some(u) = low {
                    cands[n_cands] = (u, 0);
                    n_cands += 1;
                }
            } else if r1 > t_lo {
                let hi1 = r1.min(t_hi);
                if f(t_lo) <= 0.0 && f(hi1) >= 0.0 {
                    let (t, p) = solve_bracket(f, df, t_lo, hi1);
                    cands[n_cands] = (s * t, p);
                    n_cands += 1;
                }
            }
            let lo2 = r2.max(t_lo);
            if lo2 < t_hi && f(lo2) <= 0.0 && f(t_hi) >= 0.0 {
                let (t, p) = solve_bracket(f, df, lo2, t_hi);
                cands[n_cands] = (s * t, p);
                n_cands += 1;
            }
        }
    }
    if let Some(u) = low
        && n_cands == 0
    {
        return pos_root(u, u, 0);
    }
    if n_cands == 0 {
        let (t, p) = solve_bracket(f, df, t_lo, t_hi);
        cands[0] = (s * t, p);
        n_cands = 1;
    }
    if n_cands == 1 {
        let (u, p) = cands[0];
        return pos_root(u, u, p);
    }
    pick_global_min(fam, eta, c, y, &cands[..n_cands])
}

/// `(InverseGaussian, Identity)` (`Tweedie` at `p = 3`):
/// `P(u) = (u − η) u³ + c (u − y)` (quartic, non-convex when `η > 0` and
/// `4 c < η³`). `P''(u) = 6 u (2 u − η)` has one positive root `η / 2`, giving
/// exact brackets `(0, η / 2)` and `(η / 2, 3 η / 4)` for the two critical
/// points `r1 < r2` of `P`, partitioning `(0, max(η, y)]` into `≤ 3`
/// monotonic intervals.
fn ig_identity_root(fam: &Family, eta: f64, c: f64, y: f64) -> Option<Root> {
    if !y.is_finite() || y <= 0.0 {
        return None;
    }
    if eta == y {
        return pos_root(y, y, 0);
    }
    let s = eta.max(y);
    let eh = eta / s;
    let ch = ((c / s) / s) / s;
    if !eh.is_finite() || (eta < y && (ch < 1e-100 || eh < -1e100)) {
        return ig_monotone_rescaled(eta, c, y);
    }
    if ch.is_infinite() {
        return pos_root(y, y, 0);
    }
    let yh = y / s;
    let (a0, a1) = norm_pair(ch);
    let f = |t: f64| a0 * ((((t - eh) * t) * t) * t) + a1 * (t - yh);
    let df = |t: f64| a0 * (((4.0 * t - 3.0 * eh) * t) * t) + a1;
    let d2f = |t: f64| a0 * ((12.0 * t - 6.0 * eh) * t);
    let (t_lo, t_hi) = if eh <= 0.0 {
        // `t⁴ + (−eh) t³ + ch t = ch`.
        let t1 = if ch > 0.0 {
            (0.5 * ch.sqrt()).sqrt()
        } else {
            0.0
        };
        let t2 = if eh < 0.0 && ch > 0.0 {
            (ch.cbrt() / (-eh).cbrt()) / 4.0_f64.cbrt()
        } else {
            f64::INFINITY
        };
        let lo = pos_lower_bound(f, t1.min(t2).min(0.25))?;
        let h1 = if ch > 0.0 {
            (std::f64::consts::SQRT_2 * ch.sqrt()).sqrt()
        } else {
            1.0
        };
        let h2 = if eh < 0.0 && ch > 0.0 {
            2.0_f64.cbrt() * (ch.cbrt() / (-eh).cbrt())
        } else {
            f64::INFINITY
        };
        let hi_cand = h1.min(h2).min(1.0);
        let hi = if hi_cand < 1.0 && hi_cand > lo && f(hi_cand) >= 0.0 {
            hi_cand
        } else {
            1.0
        };
        (lo, hi)
    } else {
        (eh.min(yh), 1.0)
    };

    let mut cands = [(0.0_f64, 0u32); 2];
    let mut n_cands = 0usize;
    if eh > 0.0 {
        let t_infl = 0.5 * eh;
        if df(t_infl) < 0.0 {
            // `df` decreases strictly on `(0, t_infl)` from `a1 > 0` to `< 0`,
            // with `eh t² < (3 eh - 4 t) t² < 3 eh t²` bracketing `r1` inside
            // `[0.5 sqrt(ch/eh), min(sqrt(2 ch/eh), t_infl)]`.
            let r1 = if a1 > 0.0 {
                let neg_df = |t: f64| -df(t);
                let neg_d2f = |t: f64| -d2f(t);
                let ratio = ch.sqrt() / eh.sqrt();
                let r1_lo_cand = (0.5 * ratio).min(0.5 * t_infl);
                match pos_lower_bound(neg_df, r1_lo_cand) {
                    Some(r1_lo) => {
                        let r1_hi_cand = (std::f64::consts::SQRT_2 * ratio).min(t_infl);
                        let r1_hi = if r1_hi_cand < t_infl
                            && r1_hi_cand > r1_lo
                            && neg_df(r1_hi_cand) >= 0.0
                        {
                            r1_hi_cand
                        } else {
                            t_infl
                        };
                        solve_bracket(neg_df, neg_d2f, r1_lo, r1_hi).0
                    }
                    None => 0.0,
                }
            } else {
                0.0
            };
            // `df` increases strictly on `(t_infl, 0.75 * eh)` from `< 0` to `a1 > 0`.
            let (r2, _) = solve_bracket(df, d2f, t_infl, 0.75 * eh);
            if r1 > t_lo {
                let hi1 = r1.min(t_hi);
                let ft_lo = f(t_lo);
                if ft_lo <= 0.0 && f(hi1) >= 0.0 {
                    if ft_lo == 0.0 && yh < r1 {
                        if let Some(cand) = ig_lower_rescaled(eta, c, y, s * hi1) {
                            cands[n_cands] = cand;
                            n_cands += 1;
                        }
                    } else {
                        let (t, p) = solve_bracket(f, df, t_lo, hi1);
                        cands[n_cands] = (s * t, p);
                        n_cands += 1;
                    }
                }
            } else if a1 == 0.0 && eta > y {
                // `ch = c / eta^3` underflowed to `0.0`, dropping `r1` in `u / eta`
                // scale even though `y < r1_u ≈ sqrt(c / (3 eta))` can still hold a
                // lower local minimum that beats `u ≈ eta`.
                let u_r1 = scaled_ratio(&[c.sqrt()], &[3.0_f64.sqrt(), eta.sqrt()]);
                if u_r1 > y
                    && u_r1 < 0.5 * eta
                    && let Some(cand) = ig_lower_rescaled(eta, c, y, u_r1)
                {
                    cands[n_cands] = cand;
                    n_cands += 1;
                }
            }
            let lo2 = r2.max(t_lo);
            if lo2 < t_hi && f(lo2) <= 0.0 && f(t_hi) >= 0.0 {
                let (t, p) = solve_bracket(f, df, lo2, t_hi);
                cands[n_cands] = (s * t, p);
                n_cands += 1;
            }
        }
    }
    if n_cands == 0 {
        let (t, p) = solve_bracket(f, df, t_lo, t_hi);
        cands[0] = (s * t, p);
        n_cands = 1;
    }
    if n_cands == 1 {
        let (u, p) = cands[0];
        return pos_root(u, u, p);
    }
    pick_global_min(fam, eta, c, y, &cands[..n_cands])
}

#[cfg(test)]
#[path = "prox_fn_tests.rs"]
mod fn_tests;

#[cfg(test)]
#[path = "prox_ends_tests.rs"]
mod ends_tests;

#[cfg(test)]
#[path = "prox_bracket_tests.rs"]
mod bracket_tests;
#[cfg(test)]
#[path = "dm_prox_tests.rs"]
mod dm_tests;
