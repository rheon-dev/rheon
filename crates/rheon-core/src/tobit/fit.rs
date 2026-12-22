//! `tobit`'s arithmetic: one row's log-likelihood, score and information in
//! Olsen's parametrization, the batch fit of a buffer of rows by Newton's
//! method, and the leverages the adaptive refit reads (the module docs of
//! [`super`] state the equations).
//!
//! **Math library.** `Φ` is `crate::special::norm_cdf`, through the `libm`
//! crate's `erfc`, which the platform does not offer; `exp`, `ln` and
//! `ln_1p` are the platform's. A refit's stop and its commit are discrete
//! outcomes decided at a comparison, but each is read against a cut far
//! from the rounding (a Newton decrement of `1e-16` of the rows' weight, a
//! leverage of 1/16, a replay of 1/4), so a last-bit difference between
//! platforms moves none of them but on a stream built to sit at the cut.

use crate::refit_rule::{H_CUT, Leverage};
use crate::special::norm_cdf;

/// `1 / √(2π)`.
const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
/// `½ ln(2π)`.
const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

/// A buffered row's censoring, the number after its limit or target.
pub(super) const EXACT: f64 = 0.0;
/// At or below its left limit.
pub(super) const LEFT: f64 = -1.0;
/// At or above its right limit.
pub(super) const RIGHT: f64 = 1.0;
/// Between two finite ends of its own bracket, `t < t₂`.
pub(super) const INTERVAL: f64 = 2.0;

/// The most Newton passes a batch fit takes (`glm`'s refit's count).
pub(super) const PASSES: u32 = 100;

/// A batch fit has converged where its Newton decrement `S'H⁻¹S`, twice
/// the rise its next step predicts, is at most this share of its rows'
/// weight: the fit is then within about `√(1e-16 n)` of a standard error
/// of its optimum at `n` rows, `1e-6` of one at 10,000.
const DECREMENT: f64 = 1e-16;

/// The step halvings a pass may take before its step is at the rounding
/// floor (`glm`'s refit's).
const HALVINGS: u32 = 40;

/// Mills' ratio `R(z) = Φ(−z)/φ(z)` for `z ≥ 5`, by Laplace's continued
/// fraction (full double precision there, without overflow or underflow).
fn mills_ratio(z: f64) -> f64 {
    if z > 1e8 {
        return (1.0 - 1.0 / (z * z)) / z;
    }
    let mut cf = 0.0;
    for k in (1..=48).rev() {
        cf = f64::from(k) / (z + cf);
    }
    1.0 / (z + cf)
}

/// The standard normal density.
#[inline]
pub(super) fn density(a: f64) -> f64 {
    INV_SQRT_TAU * (-0.5 * a * a).exp()
}

/// The inverse Mills ratio `φ(a)/Φ(a)`, the score of `ln Φ` at `a`, to full
/// relative accuracy in both tails.
pub(super) fn inv_mills(a: f64) -> f64 {
    if a > -5.0 {
        density(a) / norm_cdf(a)
    } else {
        1.0 / mills_ratio(-a)
    }
}

/// `ln Φ(a)`, to full accuracy in both tails.
pub(super) fn ln_cdf(a: f64) -> f64 {
    if a > 0.0 {
        (-norm_cdf(-a)).ln_1p()
    } else if a > -5.0 {
        norm_cdf(a).ln()
    } else {
        -0.5 * a * a - HALF_LN_TAU + mills_ratio(-a).ln()
    }
}

/// `E[(a − Z)⁺] = a Φ(a) + φ(a)` for a standard normal `Z`, at least 0: the
/// mean a limit at `a` standard deviations adds to a variable clamped
/// there.
pub(super) fn excess(a: f64) -> f64 {
    let v = if a > -5.0 {
        a * norm_cdf(a) + density(a)
    } else {
        // `φ(a) (1 − |a| R(|a|))`, with no cancellation of `Φ(a)` against `φ`.
        density(a) * (1.0 - (-a) * mills_ratio(-a))
    };
    v.max(0.0)
}

/// One row's reading at a fit (the module docs of [`super`]): with `e =
/// θt − z'γ`, `ℓ` its log-likelihood (less `½ ln 2π` on an exact row),
/// `g` and `c` such that its score is `g w̃` (plus `alpha/θ` on `θ`) and
/// its information `c w̃w̃'` (plus `alpha/θ²` on `θ`), `w̃ = (z, −t)`. On a
/// row of a bracket `[t, t₂]` (`two`) its score is `g w̃ + g₂ w̃₂` and its
/// information `c w̃w̃' + c₂ w̃₂w̃₂' + c₁₂ (w̃w̃₂' + w̃₂w̃')`, `w̃₂ = (z, −t₂)`;
/// `g₂`, `c₂` and `c₁₂` are 0 on plain rows. A bracket too narrow to read
/// by its two ends (`mid`) is expanded to second order in its width `d` at
/// its midpoint (`w̃` built there, [`RowRead::at`]), splitting off an exact
/// `alpha ln θ` barrier so the remaining curvature `G_r` stays positive
/// semidefinite: `g₂` and `c₂` carry the remainder along `e_θ`, `c₁₂` the
/// cross-curvature `w̃ e_θ' + e_θ w̃'`, and `hm`, `ht` the closed-form
/// linearized score along `w̃` and `e_θ`. `None` where a number is not
/// finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RowRead {
    pub ll: f64,
    pub g: f64,
    pub c: f64,
    pub exact: bool,
    pub two: bool,
    pub mid: bool,
    pub alpha: f64,
    pub g2: f64,
    pub c2: f64,
    pub c12: f64,
    pub hm: f64,
    pub ht: f64,
}

impl RowRead {
    /// The `t` this reading's `w̃ = (z, −t)` is built at: a narrow bracket's
    /// midpoint, every other row's `t`.
    #[inline]
    pub fn at(&self, t: f64, t2: f64) -> f64 {
        if self.mid { midpoint(t, t2) } else { t }
    }
}

/// A bracket's midpoint, the one formula [`read_bracket`] and
/// [`RowRead::at`] share.
#[inline]
fn midpoint(t: f64, t2: f64) -> f64 {
    0.5 * (t + t2)
}

/// Where a bracket of width `d = θ(t₂ − t)` and midpoint `m` standard
/// deviations from the fit is read as the exact row at `m`: at `d √M` up to
/// this, `M = max(1, |m|)`. Read by its ends, its information is a
/// difference of terms of order `1/d²` that agree to order 1, so its error
/// is about `ε/d²`; read at `m`, its error is about `(d M)²/12`, the next
/// term of `P = φ(m) d (1 + (m² − 1) d²/24 + ...)`. The two are equal at
/// `d⁴M² = 12ε`, `d √M = (12ε)^¼ ≈ 2.3e-4`, where each is about `5e-9 M`:
/// a cut at `d M = 1e-4` instead leaves the two-end form's `ε/d²` at
/// `2e-8 M²`, 6e-5 at `|m| = 60`.
const NARROW: f64 = 2e-4;

/// [`RowRead`] of a row of censoring `kind` at its `t` (target or limit,
/// its offset taken off), at `zg = z'γ` and `θ`.
pub(super) fn read_row(zg: f64, theta: f64, t: f64, kind: f64) -> Option<RowRead> {
    let e = theta * t - zg;
    let one = |ll: f64, g: f64, c: f64, exact: bool| RowRead {
        ll,
        g,
        c,
        exact,
        two: false,
        mid: false,
        alpha: if exact { 1.0 } else { 0.0 },
        g2: 0.0,
        c2: 0.0,
        c12: 0.0,
        hm: 0.0,
        ht: 0.0,
    };
    let r = if kind == EXACT {
        one(theta.ln() - 0.5 * e * e, e, 1.0, true)
    } else if kind == LEFT {
        let lam = inv_mills(e);
        one(ln_cdf(e), -lam, curvature(e, lam), false)
    } else {
        let lam = inv_mills(-e);
        one(ln_cdf(-e), lam, curvature(-e, lam), false)
    };
    (r.ll.is_finite() && r.g.is_finite() && r.c.is_finite()).then_some(r)
}

/// [`read_row`] of a row of any kind: a bracket's (`INTERVAL`) by
/// [`read_bracket`] at its two ends, every other by [`read_row`] at `t`.
#[inline]
pub(super) fn read_any(zg: f64, theta: f64, t: f64, t2: f64, kind: f64) -> Option<RowRead> {
    if kind == INTERVAL {
        read_bracket(zg, theta, t, t2)
    } else {
        read_row(zg, theta, t, kind)
    }
}

/// A row known only to lie in `[t, t₂]`, `t < t₂` both finite: with `a =
/// θt − z'γ` and `b = θt₂ − z'γ`, `ℓ = ln(Φ(b) − Φ(a))`, concave in `ψ` (the
/// log of a log-concave density's mass over an interval is concave in its
/// ends, which are linear in `ψ`). With `P = Φ(b) − Φ(a)`, `r_a = φ(a)/P`
/// and `r_b = φ(b)/P`, `∂ℓ/∂a = −r_a` and `∂ℓ/∂b = r_b`, and as `∂a/∂ψ =
/// −w̃`, `∂b/∂ψ = −w̃₂`: `g = r_a`, `g₂ = −r_b`, `c = r_a² − a r_a`, `c₂ =
/// r_b² + b r_b`, `c₁₂ = −r_a r_b`. `P` is formed on the side of 0 away
/// from the bracket, as a complement there, so a bracket far in a tail does
/// not cancel: `P = Φ(b)(1 − Φ(a)/Φ(b))` for `b ≤ 0`, mirrored for `a ≥
/// 0`, and `Φ(b) − Φ(a)` across 0. The curvatures are held to a positive
/// semidefinite pair, as concavity has them, against their rounding.
///
/// A bracket narrow beside the noise is expanded at its midpoint: with
/// `d = θ(t₂ − t)` and `m = θ(t + t₂)/2 − z'γ`, `P = φ(m) d (1 + u + O(d⁴))`
/// where `u = (m² − 1) d² / 24`, so
/// `ℓ = ln d − m²/2 − ½ ln 2π + ln(1 + u)` (`s = 1 + u`) is continuous with
/// the two-end form to `O(d⁴)` across [`NARROW`] (`d √max(1, |m|) ≤`
/// [`NARROW`]), keeping its analytic score and negative Hessian to match.
/// For the sums form (`G̃`, `h`, `nₑ`) the curvature along `e_θ` is split
/// into an exact barrier `alpha / θ²` (added to `nₑ`) and a remainder `c₂`
/// chosen so `c c₂ ≥ c₁₂²`, keeping every row's contribution to `G̃` positive
/// semidefinite even for `|m| > 1`, while `hm` and `ht` hold the linearized
/// score in closed form without `O(m)` cancellation. `d` is formed from
/// `t₂ − t`, never as `b − a`, a difference of rounded ends.
///
/// The end nearer 0 of a bracket in a tail (`[lo, hi]`, `hi ≤ 0`) has
/// curvature `r_hi² + hi r_hi`, which cancels as `|hi|` grows; it is formed
/// as `(λ(hi)(hi + λ(hi)) + λ(hi)|hi| q)/(1 − q)²`, the one-sided row's
/// stable curvature beside a positive term. Every other curvature is a sum
/// of positive terms.
pub(super) fn read_bracket(zg: f64, theta: f64, t: f64, t2: f64) -> Option<RowRead> {
    if t.partial_cmp(&t2) != Some(std::cmp::Ordering::Less) {
        return None;
    }
    let width = theta * (t2 - t);
    let m = theta * midpoint(t, t2) - zg;
    if width * m.abs().max(1.0).sqrt() <= NARROW {
        let d2 = width * width;
        let ma = m.abs();
        let u = (ma - 1.0) * (ma + 1.0) * d2 / 24.0;
        let s = 1.0 + u;
        let s2 = s * s;
        let g = m * (1.0 - d2 / (12.0 * s));
        let c = 1.0 - d2 / (12.0 * s) + (m * m * d2 * d2) / (144.0 * s2);
        let r_mt = m * d2 / (6.0 * s2);
        let c12 = r_mt / theta;
        let need = (r_mt * r_mt) / c;
        let one_minus_rt = 2.0 * u * (1.0 - u) / s2;
        let da_raw = one_minus_rt + need;
        let (d_alpha, c2, ht) = if da_raw > 0.0 {
            (
                da_raw,
                need / (theta * theta),
                (2.0 * need - d2 / (6.0 * s2)) / theta,
            )
        } else {
            (
                0.0,
                -one_minus_rt / (theta * theta),
                (4.0 * u * u / s2 - m * r_mt) / theta,
            )
        };
        let alpha = 1.0 - d_alpha;
        let g2 = (d_alpha + 2.0 * u / s) / theta;
        let hm = r_mt * (1.0 - m * m * d2 / 24.0);
        let r = RowRead {
            ll: width.ln() - 0.5 * m * m - HALF_LN_TAU + u.ln_1p(),
            g,
            c,
            exact: false,
            two: false,
            mid: true,
            alpha,
            g2,
            c2,
            c12,
            hm,
            ht,
        };
        return [r.ll, r.g, r.c, r.alpha, r.g2, r.c2, r.c12, r.hm, r.ht]
            .iter()
            .all(|v| v.is_finite())
            .then_some(r);
    }
    // On brackets narrow beside 1, form `(a, b)` from `(m, width)` so `b − a`
    // keeps `theta * (t₂ − t)`'s precision rather than cancelling two rounded
    // end products `theta * t − zg` (which adds `O(ε |t|/d)` jitter to `ℓ`
    // just above `NARROW`).
    let (a, b) = if width <= 0.1 {
        (m - 0.5 * width, m + 0.5 * width)
    } else {
        (theta * t - zg, theta * t2 - zg)
    };
    // `ln P`, the ratios and the curvatures from the tail `[lo, hi]` with `hi
    // ≤ 0`, where `P = Φ(hi) (1 − q)`, `q = Φ(lo)/Φ(hi) = exp(ln Φ(lo) − ln
    // Φ(hi))`: `r_hi = λ(hi)/(1 − q)` and `r_lo = λ(lo) q/(1 − q)`; `c_lo =
    // r_lo² − lo r_lo`, and `c_hi` as above.
    let tail = |lo: f64, hi: f64| -> (f64, f64, f64, f64, f64) {
        let (llo, lhi) = (ln_cdf(lo), ln_cdf(hi));
        let d = llo - lhi;
        let one_q = -d.exp_m1();
        let q = d.exp();
        let lp = lhi + one_q.ln();
        let (lam_lo, lam_hi) = (inv_mills(lo), inv_mills(hi));
        let (r_lo, r_hi) = (lam_lo * q / one_q, lam_hi / one_q);
        let c_lo = r_lo * r_lo - lo * r_lo;
        let c_hi = (curvature(hi, lam_hi) - hi * lam_hi * q) / (one_q * one_q);
        (lp, r_lo, r_hi, c_lo, c_hi)
    };
    let (ll, ra, rb, c, c2) = if b <= 0.0 {
        tail(a, b)
    } else if a >= 0.0 {
        // `Φ(b) − Φ(a) = Φ(−a) − Φ(−b)`: the tail `[−b, −a]`, its ratios
        // and curvatures swapped (the density is even).
        let (lp, r_lo, r_hi, c_lo, c_hi) = tail(-b, -a);
        (lp, r_hi, r_lo, c_hi, c_lo)
    } else {
        let pr = norm_cdf(b) - norm_cdf(a);
        let (ra, rb) = (density(a) / pr, density(b) / pr);
        (pr.ln(), ra, rb, ra * ra - a * ra, rb * rb + b * rb)
    };
    let c = c.max(0.0);
    let c2 = c2.max(0.0);
    let cap = (c * c2).sqrt();
    // Ends that round to one double leave a curvature infinite beside one of
    // 0: no reading, and no bound to hold `c₁₂` to (`clamp` panics on it).
    if cap.is_nan() {
        return None;
    }
    let c12 = (-ra * rb).clamp(-cap, cap);
    let r = RowRead {
        ll,
        g: ra,
        c,
        exact: false,
        two: true,
        mid: false,
        alpha: 0.0,
        g2: -rb,
        c2,
        c12,
        hm: 0.0,
        ht: 0.0,
    };
    [r.ll, r.g, r.c, r.g2, r.c2, r.c12]
        .iter()
        .all(|v| v.is_finite())
        .then_some(r)
}

/// `λ(a)(a + λ(a))`, `−d²ln Φ/da²`, in `(0, 1)`: where `a` is far below 0
/// formed as `(1 − zR)/R²` (`z = −a`, `λ = 1/R`) so the sum does not cancel.
fn curvature(a: f64, lam: f64) -> f64 {
    let c = if a > -5.0 {
        lam * (a + lam)
    } else {
        let z = -a;
        let r = mills_ratio(z);
        (1.0 - z * r) / (r * r)
    };
    c.clamp(0.0, 1.0)
}

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
pub(super) fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// The design: `z = [1, x]` (or `x`), `p` numbers, and `ψ = (γ, θ)`, `p + 1`.
/// `two` where some target's rows are brackets, whose buffered rows carry
/// a second end.
#[derive(Debug, Clone, Copy)]
pub(super) struct Design {
    pub nf: usize,
    pub icpt: bool,
    pub two: bool,
}

impl Design {
    /// `p`, the linear predictor's coefficients.
    pub fn p(&self) -> usize {
        self.nf + usize::from(self.icpt)
    }

    /// `p + 1`, with `θ`.
    pub fn np(&self) -> usize {
        self.p() + 1
    }

    /// A buffered row's numbers: its features, `t` (and, under `two`, a
    /// bracket's second end `t₂`, `t` again on any other row), its
    /// censoring and its weight decayed to now.
    pub fn width(&self) -> usize {
        self.nf + 3 + usize::from(self.two)
    }

    /// A buffered row's features, `t`, `t₂`, censoring and weight.
    #[inline]
    pub fn parts<'a>(&self, row: &'a [f64]) -> (&'a [f64], f64, f64, f64, f64) {
        let w = self.width();
        let t = row[self.nf];
        let t2 = if self.two { row[self.nf + 1] } else { t };
        (&row[..self.nf], t, t2, row[w - 2], row[w - 1])
    }

    /// `w̃ = (z, −t)` of features `x` into `w` (`p + 1` numbers).
    #[inline]
    pub fn tilde(&self, x: &[f64], t: f64, w: &mut [f64]) {
        let off = usize::from(self.icpt);
        if off == 1 {
            w[0] = 1.0;
        }
        w[off..off + self.nf].copy_from_slice(&x[..self.nf]);
        w[self.p()] = -t;
    }

    /// `z'γ` of features `x` at `ψ`.
    #[inline]
    pub fn zg(&self, x: &[f64], psi: &[f64]) -> f64 {
        let off = usize::from(self.icpt);
        let mut s = if off == 1 { psi[0] } else { 0.0 };
        for (b, xi) in psi[off..off + self.nf].iter().zip(x) {
            s += b * xi;
        }
        s
    }
}

/// A sliding buffer's frozen rows: `G̃_f`, packed lower, `h_f` and `n_f`
/// ([`sums`]), which stand for their log-likelihood as `h_f'ψ − ½ ψ'G̃_f ψ +
/// n_f ln θ` beside the rows held: exactly for the exact rows, to second
/// order at the fit that froze them for the censored ones.
#[derive(Debug, Clone, Copy)]
pub(super) struct Frozen<'a> {
    pub gram: &'a [f64],
    pub score: &'a [f64],
    pub exact: f64,
}

/// The scratch a fit works in.
#[derive(Debug, Clone, Default)]
pub(super) struct Work {
    pub w: Vec<f64>,
    pub w2: Vec<f64>,
    pub grad: Vec<f64>,
    pub info: Vec<f64>,
    pub d: Vec<f64>,
    pub trial: Vec<f64>,
    /// The diagonal of the information the rows would carry were each
    /// seen exactly ([`evaluate`]), the yardstick of [`informed`].
    pub yard: Vec<f64>,
}

impl Work {
    pub fn ensure(&mut self, np: usize) {
        let packed = np * (np + 1) / 2;
        self.w.resize(np, 0.0);
        self.w2.resize(np, 0.0);
        self.grad.resize(np, 0.0);
        self.info.resize(packed, 0.0);
        self.d.resize(np, 0.0);
        self.trial.resize(np, 0.0);
        self.yard.resize(np, 0.0);
    }
}

/// The log-likelihood of the rows held and the frozen rows at `psi`, and
/// with `deriv` its gradient into `wk.grad`, its information (minus its
/// Hessian) into `wk.info` and into `wk.yard` the diagonal of the
/// information the rows would carry were each seen exactly, at its target
/// or a bracket's midpoint (`Σ v w̃_m w̃_m' + (Σ v/θ²) e_θe_θ'`, the frozen
/// rows' own information beside it); `None` where `θ` is not above 0 or a
/// number is not finite.
pub(super) fn evaluate(
    d: &Design,
    rows: &[f64],
    decay: f64,
    frozen: Option<Frozen<'_>>,
    psi: &[f64],
    deriv: bool,
    wk: &mut Work,
) -> Option<f64> {
    let np = d.np();
    let p = d.p();
    let theta = psi[p];
    if !(theta > 0.0 && theta.is_finite()) {
        return None;
    }
    wk.ensure(np);
    if deriv {
        wk.grad.fill(0.0);
        wk.info.fill(0.0);
        wk.yard.fill(0.0);
    }
    let mut f = 0.0;
    for row in rows.chunks_exact(d.width()) {
        let (x, t, t2, kind, raw_v) = d.parts(row);
        let v = raw_v * decay;
        if v == 0.0 {
            continue;
        }
        let r = read_any(d.zg(x, psi), theta, t, t2, kind)?;
        f += v * r.ll;
        if deriv {
            d.tilde(x, r.at(t, t2), &mut wk.w);
            let (gv, cv) = (v * r.g, v * r.c);
            for i in 0..np {
                wk.grad[i] += gv * wk.w[i];
                let ci = cv * wk.w[i];
                for m in 0..=i {
                    wk.info[at(i, m)] += ci * wk.w[m];
                }
            }
            if r.two {
                d.tilde(x, t2, &mut wk.w2);
                pair(np, &r, v, &wk.w, &wk.w2, &mut wk.grad, &mut wk.info);
            } else if r.mid {
                wk.grad[p] += v * r.g2;
                let c12v = v * r.c12;
                for i in 0..p {
                    wk.info[at(p, i)] += c12v * wk.w[i];
                }
                wk.info[at(p, p)] += 2.0 * c12v * wk.w[p] + v * r.c2;
            }
            if r.alpha > 0.0 {
                let av = v * r.alpha;
                wk.grad[p] += av / theta;
                wk.info[at(p, p)] += av / (theta * theta);
            }
            // `w̃_m = (z, −(t + t₂)/2)`: `z` is `w̃`'s, whichever end it was built at.
            for i in 0..p {
                wk.yard[i] += v * wk.w[i] * wk.w[i];
            }
            let mid = midpoint(t, t2);
            wk.yard[p] += v * (mid * mid + 1.0 / (theta * theta));
        }
    }
    if let Some(fz) = frozen {
        // `h_f'ψ − ½ ψ'G̃_f ψ + n_f ln θ`, its gradient `h_f − G̃_f ψ + (n_f/θ)
        // e_θ` and its information `G̃_f + (n_f/θ²) e_θe_θ'`.
        f += fz.exact * theta.ln();
        if deriv {
            wk.grad[p] += fz.exact / theta;
            wk.info[at(p, p)] += fz.exact / (theta * theta);
            wk.yard[p] += fz.exact / (theta * theta);
        }
        for i in 0..np {
            let mut gi = 0.0;
            for (m, pm) in psi.iter().enumerate().take(np) {
                let g = fz.gram[if m <= i { at(i, m) } else { at(m, i) }];
                gi += g * pm;
            }
            f += fz.score[i] * psi[i] - 0.5 * psi[i] * gi;
            if deriv {
                wk.grad[i] += fz.score[i] - gi;
                for m in 0..=i {
                    wk.info[at(i, m)] += fz.gram[at(i, m)];
                }
                wk.yard[i] += fz.gram[at(i, i)];
            }
        }
    }
    (f.is_finite() && (!deriv || wk.grad.iter().chain(&wk.info).all(|v| v.is_finite())))
        .then_some(f)
}

/// The rows' sums at the fit `b` (the module docs of [`super`], *The
/// recursion*), added to `gram` (packed lower) and `score`: `G̃ += v c_i(b)
/// w̃w̃'` on every row, `h += v (s_i(b) + c_i(b) w̃ w̃'b)` on a censored one;
/// the exact rows' weight `Σ v` and all the rows' are returned. A row whose
/// reading is not finite adds nothing.
pub(super) fn sums(
    d: &Design,
    rows: &[f64],
    decay: f64,
    b: &[f64],
    gram: &mut [f64],
    score: &mut [f64],
    w: &mut [f64],
) -> (f64, f64) {
    let np = d.np();
    let theta = b[d.p()];
    let (mut exact, mut all) = (0.0, 0.0);
    for row in rows.chunks_exact(d.width()) {
        let (x, t, t2, kind, raw_v) = d.parts(row);
        let v = raw_v * decay;
        if v == 0.0 {
            continue;
        }
        let Some(r) = read_any(d.zg(x, b), theta, t, t2, kind) else {
            continue;
        };
        d.tilde(x, r.at(t, t2), &mut w[..np]);
        if r.two {
            let (w1, w2) = w.split_at_mut(np);
            d.tilde(x, t2, &mut w2[..np]);
            add_row(np, &r, v, b, w1, &w2[..np], gram, score);
        } else {
            add_row(np, &r, v, b, &w[..np], &[], gram, score);
        }
        if r.alpha > 0.0 {
            exact += v * r.alpha;
        }
        all += v;
    }
    (exact, all)
}

/// The largest of `m` and every `|v|`, a NaN among them passed over.
pub(super) fn max_abs(v: &[f64], m: f64) -> f64 {
    v.iter()
        .fold(m, |m, x| if x.abs() > m { x.abs() } else { m })
}

/// One row's terms in the sums, read at `psi`, of weight `v` and `w̃` in
/// `w`: `G̃ += v c w̃w̃'`, and on a censored row `h += v (g + c w̃'ψ) w̃`. On
/// a bracket's row (`r.two`, `w̃₂` in `w2`) its information `I_r` is added
/// to `G̃` and `v (s_r + I_r ψ)` to `h`, `s_r` its score.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn add_row(
    np: usize,
    r: &RowRead,
    v: f64,
    psi: &[f64],
    w: &[f64],
    w2: &[f64],
    gram: &mut [f64],
    score: &mut [f64],
) {
    let cv = v * r.c;
    for i in 0..np {
        let ci = cv * w[i];
        for m in 0..=i {
            gram[at(i, m)] += ci * w[m];
        }
    }
    if r.mid {
        let p = np - 1;
        let c12v = v * r.c12;
        for m in 0..p {
            gram[at(p, m)] += c12v * w[m];
        }
        gram[at(p, p)] += 2.0 * c12v * w[p] + v * r.c2;
        let hmv = v * r.hm;
        for (s, wi) in score.iter_mut().zip(w) {
            *s += hmv * wi;
        }
        score[p] += v * r.ht;
    } else if !r.exact {
        let wpsi: f64 = w.iter().zip(psi).map(|(a, b)| a * b).sum();
        if r.two {
            let w2psi: f64 = w2.iter().zip(psi).map(|(a, b)| a * b).sum();
            // `I_r ψ` along `w̃` and `w̃₂`, with the score's own parts.
            let (ha, hb) = (
                v * (r.g + r.c * wpsi + r.c12 * w2psi),
                v * (r.g2 + r.c2 * w2psi + r.c12 * wpsi),
            );
            for i in 0..np {
                score[i] += ha * w[i] + hb * w2[i];
            }
            let (c2v, c12v) = (v * r.c2, v * r.c12);
            for i in 0..np {
                for m in 0..=i {
                    gram[at(i, m)] += c2v * w2[i] * w2[m] + c12v * (w[i] * w2[m] + w2[i] * w[m]);
                }
            }
        } else {
            let hv = v * (r.g + r.c * wpsi);
            for (s, wi) in score.iter_mut().zip(w) {
                *s += hv * wi;
            }
        }
    }
}

/// A bracket's row's second end in a gradient and an information (packed
/// lower): `g₂ w̃₂` and `c₂ w̃₂w̃₂' + c₁₂ (w̃w̃₂' + w̃₂w̃')`, at weight `v`.
fn pair(np: usize, r: &RowRead, v: f64, w: &[f64], w2: &[f64], grad: &mut [f64], info: &mut [f64]) {
    let (g2v, c2v, c12v) = (v * r.g2, v * r.c2, v * r.c12);
    for i in 0..np {
        grad[i] += g2v * w2[i];
        for m in 0..=i {
            info[at(i, m)] += c2v * w2[i] * w2[m] + c12v * (w[i] * w2[m] + w2[i] * w[m]);
        }
    }
}

/// The maximum of `h'ψ − ½ ψ'G̃ψ + n ln θ` given the factor `l` of `G̃`, into
/// `psi`: with `a = G̃⁻¹h` and `b = G̃⁻¹e_θ`, `θ` the positive root of `θ² −
/// a_θ θ − n b_θ = 0` and `ψ = a + (n/θ) b`. `θ` is the last number, so with
/// `y = L⁻¹h`, `a_θ = y_θ/L_θθ` and `b_θ = 1/L_θθ²`, and `ψ = L'⁻¹(y + (n/θ)
/// e_θ/L_θθ)`: one forward and one back pass, as one solve. `false`, and
/// `psi` untouched, where there is no positive root (no exact row and `a_θ ≤
/// 0`: the censored rows alone put the maximum at `θ = 0`) or a number is
/// not finite. `y` is scratch of `np` numbers.
pub(super) fn root(
    l: &[f64],
    np: usize,
    h: &[f64],
    n: f64,
    y: &mut [f64],
    psi: &mut [f64],
) -> bool {
    let p = np - 1;
    y.copy_from_slice(h);
    chol_fwd_in(l, np, y);
    let lpp = l[at(p, p)];
    let (at_, bt) = (y[p] / lpp, 1.0 / lpp / lpp);
    let disc = (at_ * at_ + 4.0 * n * bt).sqrt();
    // The root without cancellation on either sign of `a_θ`.
    let theta = if at_ >= 0.0 {
        0.5 * (at_ + disc)
    } else {
        2.0 * n * bt / (disc - at_)
    };
    if !(theta > 0.0 && theta.is_finite()) {
        return false;
    }
    y[p] += n / theta / lpp;
    chol_back_in(l, np, y);
    if !y.iter().all(|v| v.is_finite()) {
        return false;
    }
    psi.copy_from_slice(y);
    psi[p] = theta;
    true
}

/// Forward and back substitution on the factor `l` of `k` numbers: `b`
/// solved in place.
pub(super) fn chol_solve_in(l: &[f64], k: usize, b: &mut [f64]) {
    chol_fwd_in(l, k, b);
    chol_back_in(l, k, b);
}

/// The forward substitution of [`chol_solve_in`] alone: `b` replaced by
/// `L⁻¹ b`.
pub(super) fn chol_fwd_in(l: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        let mut s = b[i];
        for m in 0..i {
            s -= l[at(i, m)] * b[m];
        }
        b[i] = s / l[at(i, i)];
    }
}

/// The back substitution of [`chol_solve_in`] alone: `b` replaced by
/// `L'⁻¹ b`.
pub(super) fn chol_back_in(l: &[f64], k: usize, b: &mut [f64]) {
    for i in (0..k).rev() {
        let mut s = b[i];
        for m in i + 1..k {
            s -= l[at(m, i)] * b[m];
        }
        b[i] = s / l[at(i, i)];
    }
}

/// Factor the information `a` (packed lower, `k` numbers) into `l`, with no
/// pivot below `1e-12` of its own diagonal: each coefficient keeps that share
/// of its information that the ones before it do not explain. `false`
/// where it fails, so the rows do not identify the fit.
pub(super) fn factor(a: &[f64], k: usize, l: &mut Vec<f64>) -> bool {
    crate::expectile::chol_factor_floor::<true>(a, k, l)
}

/// The share of the information the rows would carry were each seen
/// exactly ([`Work::yard`]) below which a fit's pivot says the rows carry
/// none: `√ε`, `2^-26`. A row's curvature in `e` is 1 seen exactly and a
/// normal tail's past its limit or inside a bracket, `e φ(e)` and less, so
/// the rows' information falls under this share only where nearly all of
/// their weight is some six standard deviations deep: a likelihood that
/// still rises as `σ → 0`. Read against the pivot's own diagonal alone the
/// information is scale-free, and one of size `1e-15` of the rows' passed;
/// the one-pass recursion's first row after it then outweighed it by
/// `1e15` and solved its sums at pivots of `3e-12`, where a last-bit
/// difference in the platform's `exp` moved `ψ` by `1e-4`. At this share
/// the recursion's sums keep a pivot of about `√ε` at the least, and its
/// solve half its digits.
const INFORMED: f64 = 1.490_116_119_384_765_6e-8;

/// Whether every pivot of the factor `l` of a fit's information is at least
/// [`INFORMED`] of the same coefficient's information were each row seen
/// exactly (`yard`): its rows carry information that the coefficients
/// before it do not explain.
fn informed(l: &[f64], yard: &[f64], np: usize) -> bool {
    (0..np).all(|i| {
        let piv = l[at(i, i)];
        piv * piv >= INFORMED * yard[i]
    })
}

/// What a batch fit of the rows came to.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Fit {
    /// The maximum, its information (packed lower) and the passes it took.
    Converged {
        psi: Vec<f64>,
        info: Vec<f64>,
        passes: u32,
    },
    /// The information at some pass had no factor: the rows do not
    /// identify `ψ` (too few rows, a feature constant over them or
    /// collinear with the others).
    NotIdentified,
    /// The passes ran out, or a step reached the rounding floor, with the
    /// decrement above its cut: the likelihood still rises, as where every
    /// row is censored on one side and it has no maximum.
    NotConverged,
}

/// The start of a batch fit: `θ = 1/s` and the intercept `m/s`, `m` and
/// `s` the weighted mean and spread of the rows' `t` (the other slopes 0);
/// `s` of 1 where the rows have no spread.
fn start(d: &Design, rows: &[f64], decay: f64) -> Vec<f64> {
    let (mut w, mut m, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in rows.chunks_exact(d.width()) {
        // A bracket's midpoint stands for its value.
        let (_, t1, t2, _, raw_v) = d.parts(row);
        let v = raw_v * decay;
        let t = 0.5 * (t1 + t2);
        if v > 0.0 {
            w += v;
            let dlt = t - m;
            m += dlt * v / w;
            s2 += v * dlt * (t - m);
        }
    }
    let s = if w > 0.0 { (s2 / w).sqrt() } else { 0.0 };
    let s = if s > 0.0 && s.is_finite() { s } else { 1.0 };
    let mut psi = vec![0.0; d.np()];
    if d.icpt && m.is_finite() {
        psi[0] = m / s;
    }
    psi[d.p()] = 1.0 / s;
    psi
}

/// The batch fit of the rows held, beside the frozen rows' quadratic: the
/// maximum of their weighted log-likelihood by Newton's method with step
/// halving, which the likelihood's concavity in `(γ, θ)` makes converge
/// from any start where a maximum exists. `scale` is the rows' weight, the
/// decrement's yardstick.
pub(super) fn fit(
    d: &Design,
    rows: &[f64],
    decay: f64,
    frozen: Option<Frozen<'_>>,
    scale: f64,
    wk: &mut Work,
) -> Fit {
    let np = d.np();
    let p = d.p();
    let mut psi = start(d, rows, decay);
    let tol = DECREMENT * scale;
    let mut l = Vec::new();
    for pass in 1..=PASSES {
        let Some(f) = evaluate(d, rows, decay, frozen, &psi, true, wk) else {
            return Fit::NotConverged;
        };
        if !factor(&wk.info, np, &mut l) || !informed(&l, &wk.yard, np) {
            // Where the start's information factored and a later pass's
            // does not, the passes have run to where the rows carry no
            // information: the likelihood rises toward a maximum at
            // infinity, as where every row is censored on one side, or
            // every row sits deep inside its bracket or past its limit
            // (`σ → 0` through rows a line threads), where the score
            // fades with the information and the decrement alone would
            // read the fit as converged.
            return if pass == 1 {
                Fit::NotIdentified
            } else {
                Fit::NotConverged
            };
        }
        wk.d.copy_from_slice(&wk.grad);
        chol_solve_in(&l, np, &mut wk.d);
        let dec: f64 = wk.d.iter().zip(&wk.grad).map(|(a, b)| a * b).sum();
        if !dec.is_finite() {
            return Fit::NotConverged;
        }
        if dec <= tol {
            return Fit::Converged {
                psi,
                info: wk.info.clone(),
                passes: pass,
            };
        }
        // Halve the step until `θ` stays above 0 and the likelihood does not
        // fall, read with room for its own rounding.
        let slack = 64.0 * f64::EPSILON * (f.abs() + scale);
        let mut alpha = 1.0;
        let mut moved = false;
        let step = wk.d.clone();
        for _ in 0..=HALVINGS {
            for (i, t) in wk.trial.iter_mut().enumerate() {
                *t = psi[i] + alpha * step[i];
            }
            if wk.trial[p] > 0.0 {
                let trial = wk.trial.clone();
                if let Some(ft) = evaluate(d, rows, decay, frozen, &trial, false, wk)
                    && ft >= f - slack
                {
                    psi = trial;
                    moved = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !moved {
            return Fit::NotConverged;
        }
    }
    Fit::NotConverged
}

/// The leverages of the rows held at the fit `psi`, of information `info`
/// (the frozen rows' with theirs; [`crate::refit_rule`] reads them): `h_i =
/// v_i tr(I_i I⁻¹)`, `v_i c_i w̃'I⁻¹w̃` and on an exact row `v_i [I⁻¹]_θθ/θ²`
/// more, their sum the fit's degrees of freedom, and the rows' Kish count.
/// `None` where `info` has no factor or the weights sum to nothing.
pub(super) fn leverage(
    d: &Design,
    rows: &[f64],
    decay: f64,
    psi: &[f64],
    info: &[f64],
    wk: &mut Work,
) -> Option<Leverage> {
    let np = d.np();
    let p = d.p();
    let mut l = Vec::new();
    if !factor(info, np, &mut l) {
        return None;
    }
    wk.ensure(np);
    let theta = psi[p];
    // `[I⁻¹]_θθ = 1/L_θθ²`: the last row of `L⁻¹` is `e_θ/L_θθ` alone.
    let lpp = l[at(p, p)];
    let inv_tt = 1.0 / (lpp * lpp);
    let (mut s, mut s2) = (0.0_f64, 0.0_f64);
    let (mut h_max, mut edf, mut hi_count) = (0.0_f64, 0.0_f64, 0usize);
    for row in rows.chunks_exact(d.width()) {
        let (x, t, t2, kind, raw_v) = d.parts(row);
        let v = raw_v * decay;
        s += v;
        s2 += v * v;
        if v <= 0.0 {
            continue;
        }
        let Some(r) = read_any(d.zg(x, psi), theta, t, t2, kind) else {
            continue;
        };
        d.tilde(x, r.at(t, t2), &mut wk.w);
        chol_fwd_in(&l, np, &mut wk.w);
        let quad: f64 = wk.w.iter().map(|u| u * u).sum();
        let mut h = v * r.c * quad;
        if r.two {
            // `tr(I_r I⁻¹)` with `u = L⁻¹w̃`, `u₂ = L⁻¹w̃₂`: `c u'u + c₂ u₂'u₂ +
            // 2 c₁₂ u'u₂`.
            d.tilde(x, t2, &mut wk.w2);
            chol_fwd_in(&l, np, &mut wk.w2);
            let q2: f64 = wk.w2.iter().map(|u| u * u).sum();
            let q12: f64 = wk.w.iter().zip(&wk.w2).map(|(a, b)| a * b).sum();
            h += v * (r.c2 * q2 + 2.0 * r.c12 * q12);
        } else if r.mid {
            h += v * (2.0 * r.c12 * wk.w[p] / lpp + r.c2 * inv_tt);
        }
        if r.alpha > 0.0 {
            h += v * r.alpha * inv_tt / (theta * theta);
        }
        let h = h.min(1.0);
        h_max = h_max.max(h);
        edf += h;
        if h > 0.5 * H_CUT {
            hi_count += 1;
        }
    }
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    Some(Leverage {
        h_max,
        edf,
        hi_count,
        n_kish: if s2 > 0.0 { s * s / s2 } else { 0.0 },
    })
}

/// The mean of a variable clamped to `[lo, hi]` whose latent value is
/// normal of mean `mu` and spread `sigma`, and the chance it is clamped:
/// `E[y] = μ + σ G((L − μ)/σ) − σ G((μ − U)/σ)` with `G` [`excess`], and
/// `P = Φ((L − μ)/σ) + Φ((μ − U)/σ)`. A side without a limit adds nothing.
pub(super) fn censored(mu: f64, sigma: f64, lo: Option<f64>, hi: Option<f64>) -> (f64, f64) {
    let (mut mean, mut prob) = (mu, 0.0);
    if let Some(l) = lo {
        let a = (l - mu) / sigma;
        mean += sigma * excess(a);
        prob += norm_cdf(a);
    }
    if let Some(u) = hi {
        let b = (mu - u) / sigma;
        mean -= sigma * excess(b);
        prob += norm_cdf(b);
    }
    (mean, prob.min(1.0))
}
