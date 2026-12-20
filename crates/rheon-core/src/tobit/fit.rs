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
/// `g` and `c` such that its score is `g w̃` (plus `1/θ` on `θ` for an
/// exact row) and its information `c w̃w̃'` (plus `1/θ²` on `θ`), `w̃ =
/// (z, −t)`. `None` where a number is not finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RowRead {
    pub ll: f64,
    pub g: f64,
    pub c: f64,
    pub exact: bool,
}

/// [`RowRead`] of a row of censoring `kind` at its `t` (target or limit,
/// its offset taken off), at `zg = z'γ` and `θ`.
pub(super) fn read_row(zg: f64, theta: f64, t: f64, kind: f64) -> Option<RowRead> {
    let e = theta * t - zg;
    let r = if kind == EXACT {
        RowRead {
            ll: theta.ln() - 0.5 * e * e,
            g: e,
            c: 1.0,
            exact: true,
        }
    } else if kind == LEFT {
        let lam = inv_mills(e);
        RowRead {
            ll: ln_cdf(e),
            g: -lam,
            c: curvature(e, lam),
            exact: false,
        }
    } else {
        let lam = inv_mills(-e);
        RowRead {
            ll: ln_cdf(-e),
            g: lam,
            c: curvature(-e, lam),
            exact: false,
        }
    };
    (r.ll.is_finite() && r.g.is_finite() && r.c.is_finite()).then_some(r)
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
#[derive(Debug, Clone, Copy)]
pub(super) struct Design {
    pub nf: usize,
    pub icpt: bool,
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

    /// A buffered row's numbers: its features, `t`, its censoring and its
    /// weight decayed to now.
    pub fn width(&self) -> usize {
        self.nf + 3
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
    pub grad: Vec<f64>,
    pub info: Vec<f64>,
    pub d: Vec<f64>,
    pub trial: Vec<f64>,
}

impl Work {
    pub fn ensure(&mut self, np: usize) {
        let packed = np * (np + 1) / 2;
        self.w.resize(np, 0.0);
        self.grad.resize(np, 0.0);
        self.info.resize(packed, 0.0);
        self.d.resize(np, 0.0);
        self.trial.resize(np, 0.0);
    }
}

/// The log-likelihood of the rows held and the frozen rows at `psi`, and
/// with `deriv` its gradient into `wk.grad` and its information (minus its
/// Hessian) into `wk.info`; `None` where `θ` is not above 0 or a number is
/// not finite.
pub(super) fn evaluate(
    d: &Design,
    rows: &[f64],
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
    }
    let mut f = 0.0;
    for row in rows.chunks_exact(d.width()) {
        let (x, t, kind, v) = (&row[..d.nf], row[d.nf], row[d.nf + 1], row[d.nf + 2]);
        if v == 0.0 {
            continue;
        }
        let r = read_row(d.zg(x, psi), theta, t, kind)?;
        f += v * r.ll;
        if deriv {
            d.tilde(x, t, &mut wk.w);
            let (gv, cv) = (v * r.g, v * r.c);
            for i in 0..np {
                wk.grad[i] += gv * wk.w[i];
                let ci = cv * wk.w[i];
                for m in 0..=i {
                    wk.info[at(i, m)] += ci * wk.w[m];
                }
            }
            if r.exact {
                wk.grad[p] += v / theta;
                wk.info[at(p, p)] += v / (theta * theta);
            }
        }
    }
    if let Some(fz) = frozen {
        // `h_f'ψ − ½ ψ'G̃_f ψ + n_f ln θ`, its gradient `h_f − G̃_f ψ + (n_f/θ)
        // e_θ` and its information `G̃_f + (n_f/θ²) e_θe_θ'`.
        f += fz.exact * theta.ln();
        if deriv {
            wk.grad[p] += fz.exact / theta;
            wk.info[at(p, p)] += fz.exact / (theta * theta);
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
    b: &[f64],
    gram: &mut [f64],
    score: &mut [f64],
    w: &mut [f64],
) -> (f64, f64) {
    let np = d.np();
    let theta = b[d.p()];
    let (mut exact, mut all) = (0.0, 0.0);
    for row in rows.chunks_exact(d.width()) {
        let (x, t, kind, v) = (&row[..d.nf], row[d.nf], row[d.nf + 1], row[d.nf + 2]);
        if v == 0.0 {
            continue;
        }
        let Some(r) = read_row(d.zg(x, b), theta, t, kind) else {
            continue;
        };
        d.tilde(x, t, w);
        add_row(np, &r, v, b, w, gram, score);
        if r.exact {
            exact += v;
        }
        all += v;
    }
    (exact, all)
}

/// One row's terms in the sums, read at `psi`, of weight `v` and `w̃` in
/// `w`: `G̃ += v c w̃w̃'`, and on a censored row `h += v (g + c w̃'ψ) w̃`.
#[inline]
pub(super) fn add_row(
    np: usize,
    r: &RowRead,
    v: f64,
    psi: &[f64],
    w: &[f64],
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
    if !r.exact {
        let wpsi: f64 = w.iter().zip(psi).map(|(a, b)| a * b).sum();
        let hv = v * (r.g + r.c * wpsi);
        for (s, wi) in score.iter_mut().zip(w) {
            *s += hv * wi;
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
fn start(d: &Design, rows: &[f64]) -> Vec<f64> {
    let (mut w, mut m, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in rows.chunks_exact(d.width()) {
        let (t, v) = (row[d.nf], row[d.nf + 2]);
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
    frozen: Option<Frozen<'_>>,
    scale: f64,
    wk: &mut Work,
) -> Fit {
    let np = d.np();
    let p = d.p();
    let mut psi = start(d, rows);
    let tol = DECREMENT * scale;
    let mut l = Vec::new();
    for pass in 1..=PASSES {
        let Some(f) = evaluate(d, rows, frozen, &psi, true, wk) else {
            return Fit::NotConverged;
        };
        if !factor(&wk.info, np, &mut l) {
            // Where the start's information factored and a later pass's
            // does not, the passes have run to where the rows carry no
            // information: the likelihood rises toward a maximum at
            // infinity, as where every row is censored on one side.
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
                if let Some(ft) = evaluate(d, rows, frozen, &trial, false, wk)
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
    let inv_tt = 1.0 / (l[at(p, p)] * l[at(p, p)]);
    let (mut s, mut s2) = (0.0_f64, 0.0_f64);
    let (mut h_max, mut edf, mut hi_count) = (0.0_f64, 0.0_f64, 0usize);
    for row in rows.chunks_exact(d.width()) {
        let (x, t, kind, v) = (&row[..d.nf], row[d.nf], row[d.nf + 1], row[d.nf + 2]);
        s += v;
        s2 += v * v;
        if v <= 0.0 {
            continue;
        }
        let Some(r) = read_row(d.zg(x, psi), theta, t, kind) else {
            continue;
        };
        d.tilde(x, t, &mut wk.w);
        for i in 0..np {
            let mut acc = wk.w[i];
            for m in 0..i {
                acc -= l[at(i, m)] * wk.w[m];
            }
            wk.w[i] = acc / l[at(i, i)];
        }
        let quad: f64 = wk.w.iter().map(|u| u * u).sum();
        let mut h = v * r.c * quad;
        if r.exact {
            h += v * inv_tt / (theta * theta);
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
