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
        while passes < PROX_PASSES {
            let next = u - (u - a - c * mu) / (1.0 + c * m * mu / u);
            if !(next > u && next.is_finite()) {
                break;
            }
            u = next;
            mu = u.powf(-m);
            passes += 1;
        }
        return root(u, mu, passes);
    }
    let hi = if a >= 0.0 {
        a + c * ms
    } else {
        (c / (s - a)).powf(1.0 / m)
    };
    // `u = μ^(1−p) = μ^(−1/m)`, at the start the bound itself.
    let e = -1.0 / m;
    let (mut u, mut mu) = (hi, hi.powf(-m));
    while passes < PROX_PASSES {
        let next = mu - (u - c * mu - a) / (e * u / mu - c);
        if !(next > mu && next.is_finite()) {
            break;
        }
        mu = next;
        u = mu.powf(e);
        passes += 1;
    }
    root(u, mu, passes)
}

#[inline]
fn pos_root(u: f64, mu: f64, passes: u32) -> Option<Root> {
    (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes })
}

#[inline]
fn unit_root(u: f64, passes: u32) -> Option<Root> {
    (u > 0.0 && u < 1.0 && u.is_finite()).then_some(Root { u, mu: u, passes })
}

/// Normalize `(1, ch)` into `(a0, a1)` summing to `1` without overflow when
/// `ch` is infinite.
#[inline]
fn norm_pair(ch: f64) -> (f64, f64) {
    if ch.is_infinite() {
        (0.0, 1.0)
    } else {
        let s = 1.0 + ch;
        (1.0 / s, ch / s)
    }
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
        let r = a.hypot(2.0 * (c * y).sqrt());
        let u = if a >= 0.0 {
            0.5 * (a + r)
        } else {
            2.0 * c * y / (r - a)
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
    if !big_a.is_finite() {
        return None;
    }
    if y > 0.0 {
        let term = (8.0 * big_a * c * y).sqrt();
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

/// Pick the global minimizer of `Φ(u) = ½ (u − η)² + ½ c d(y, u)` among at
/// most two local-minimum candidates `(u, passes)` on `(0, ∞)`.
fn pick_global_min(fam: &Family, eta: f64, c: f64, y: f64, cands: &[(f64, u32)]) -> Option<Root> {
    let mut best: Option<(f64, f64, u32)> = None;
    for &(u, passes) in cands {
        if !(u > 0.0 && u.is_finite()) {
            continue;
        }
        let obj = 0.5 * (u - eta) * (u - eta) + 0.5 * c * fam.unit_deviance(y, u);
        if !obj.is_finite() {
            continue;
        }
        if best.is_none_or(|(b_obj, _, _)| obj < b_obj) {
            best = Some((obj, u, passes));
        }
    }
    best.and_then(|(_, u, passes)| pos_root(u, u, passes))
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
    let yh = y / s;
    if !eh.is_finite() {
        return None;
    }
    let ch = (c / s) / s;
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

    let mut cands = [(0.0_f64, 0u32); 2];
    let mut n_cands = 0usize;
    let disc = eh * eh - 3.0 * ch;
    if eh > 0.0 && disc > 0.0 && ch.is_finite() {
        let sd = disc.sqrt();
        let r2 = (eh + sd) / 3.0;
        let r1 = if r2 > 0.0 { ch / (3.0 * r2) } else { 0.0 };
        if r1 > t_lo {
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
    let yh = y / s;
    if !eh.is_finite() {
        return None;
    }
    let as_prod = alpha * s;
    let (b0, b1, ch) = if as_prod.is_infinite() {
        (0.0, 1.0, ((c / s) / s) / alpha)
    } else if as_prod > 1.0 {
        (1.0 / as_prod, 1.0, (c / s) / as_prod)
    } else {
        (1.0, as_prod, c / s)
    };
    let (a0, a1) = norm_pair(ch);
    let f = |t: f64| a0 * (((t - eh) * t) * (b0 + b1 * t)) + a1 * (t - yh);
    let df = |t: f64| a0 * (((3.0 * b1 * t + 2.0 * (b0 - b1 * eh)) * t) - b0 * eh) + a1;
    let (t_lo, t_hi) = if eh <= 0.0 {
        // `b1 t³ + (b0 - b1 eh) t² + (ch - b0 eh) t = ch`.
        let t1 = if b1 > 0.0 && ch > 0.0 {
            ch.cbrt() / (4.0 * b1).cbrt()
        } else {
            f64::INFINITY
        };
        let c2 = b0 - b1 * eh;
        let t2 = if c2 > 0.0 {
            0.5 * (ch.sqrt() / c2.sqrt())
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
        let h2 = if c2 > 0.0 {
            std::f64::consts::SQRT_2 * (ch.sqrt() / c2.sqrt())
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

    let mut cands = [(0.0_f64, 0u32); 2];
    let mut n_cands = 0usize;
    let qa = 3.0 * a0 * b1;
    let qb = a0 * (b0 - b1 * eh);
    let qc = a1 - a0 * b0 * eh;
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
            if r1 > t_lo {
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
    let yh = y / s;
    if !eh.is_finite() {
        return None;
    }
    let ch = ((c / s) / s) / s;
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
    if eh > 0.0 && a0 > 0.0 {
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
