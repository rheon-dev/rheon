//! `tobit`'s serving gate: Fisher-equivalent sample count `n_eff,gate` and
//! expected predictive Tobit KL `2 R_Tobit` under exact `2 × 2` covariance of
//! `(z'γ, ln θ)` (the module docs of [`super`], *The gate*).

use super::fit::{self, at};
use super::{GATE_BUFS, Tobit, ordered};
use crate::special::norm_cdf;

/// Positive half of the 12-point Gauss-Legendre rule on `[-1, 1]`.
#[allow(clippy::excessive_precision)]
const GL12_X: [f64; 6] = [
    0.12523340851146894,
    0.3678314989981802,
    0.5873179542866175,
    0.7699026741943047,
    0.9041172563704748,
    0.9815606342467192,
];

#[allow(clippy::excessive_precision)]
const GL12_W: [f64; 6] = [
    0.24914704581340297,
    0.2334925365383549,
    0.2031674267230659,
    0.16007832854334636,
    0.10693932599531876,
    0.04717533638651128,
];

/// 5-point probabilists' Gauss-Hermite nodes and standard-normal weights.
#[allow(clippy::excessive_precision)]
const GH5_X: [f64; 5] = [
    -2.8569700138728056,
    -1.355626179974266,
    0.0,
    1.355626179974266,
    2.8569700138728056,
];

#[allow(clippy::excessive_precision)]
const GH5_W: [f64; 5] = [
    0.011257411327720686,
    0.22207592200561257,
    0.5333333333333334,
    0.22207592200561257,
    0.011257411327720686,
];

/// 7-point probabilists' Gauss-Hermite nodes and standard-normal weights, used
/// when `s_{ln θ} > 0.3` for `< 1e-4` accuracy at large scale uncertainty.
#[allow(clippy::excessive_precision)]
const GH7_X: [f64; 7] = [
    -3.750439717725742,
    -2.3667594107345415,
    -1.1544053947399682,
    0.0,
    1.1544053947399682,
    2.3667594107345415,
    3.750439717725742,
];

#[allow(clippy::excessive_precision)]
const GH7_W: [f64; 7] = [
    0.0005482688559722177,
    0.03075712396758649,
    0.24012317860501264,
    0.4571428571428572,
    0.24012317860501264,
    0.03075712396758649,
    0.0005482688559722177,
];

/// The gate's stream-level bound `q / (n_eff,gate − q − 1)` from the Cholesky
/// factor `l` of `G̃`:
///
/// ```text
/// n_eff,gate = min(W² / Q,  θ² piv_p² / (2 u)),   piv_p² = L_pp² + nₑ / θ²,   u = Q / W
/// ```
///
/// When `nₑ == 0` (no exact weight), requires `(L⁻¹ score)_p > 0` so sums with
/// no positive-`θ` maximum cannot spoof `n_eff,gate` through a stale `θ`.
fn bound_from_factor(t: &Tobit, j: usize, l: &[f64], scratch: &mut Vec<f64>) -> f64 {
    let d = t.cfg.design();
    let (np, p) = (d.np(), d.p());
    let q = np as f64;
    let (w, w2) = (t.w_target[j], t.w2[j]);
    if !(w > 0.0 && w.is_finite() && w2 > 0.0 && w2.is_finite()) {
        return f64::INFINITY;
    }
    let u = w2 / w;
    if !(u > 0.0 && u.is_finite()) {
        return f64::INFINITY;
    }
    let theta = t.psi[j][p];
    if !(theta > 0.0 && theta.is_finite()) {
        return f64::INFINITY;
    }
    if t.exact[j] == 0.0 {
        scratch.clear();
        scratch.extend_from_slice(&t.score[j]);
        fit::chol_fwd_in(l, np, scratch);
        if !(scratch[p] > 0.0 && scratch[p].is_finite()) {
            return f64::INFINITY;
        }
    }
    let lpp = l[at(p, p)];
    let piv_p2 = lpp * lpp + t.exact[j] / (theta * theta);
    let n_kish = w * w / w2;
    let n_fisher = (theta * theta * piv_p2) / (2.0 * u);
    let n_eff = n_kish.min(n_fisher);
    if n_eff.is_finite() && n_eff > q + 1.0 {
        q / (n_eff - q - 1.0)
    } else {
        f64::INFINITY
    }
}

/// Exact `2 × 2` row parameters `(s_c, s_d, a_p, e_lo, e_hi)` from the Cholesky
/// factor `l` of `G̃`, in one size-`p` forward solve `L_{0..p, 0..p} u_γ = z`:
///
/// ```text
/// θ = θ̂ e^δ,   δ ~ N(0, s_d²),   s_d = √u / (θ̂ piv_p)
/// η_γ = η̂_γ − θ̂ c_p (e^δ − 1) + ε,   ε ~ N(0, s_c²),   s_c = √u ‖u_γ‖
/// a_p = η̂_γ + θ̂ c_p,   c_p = L_{p, 0..p} · u_γ
/// ```
///
/// `None` if any derived scale is non-finite or non-positive.
struct RowParams {
    s_c: f64,
    s_d: f64,
    a_p: f64,
    e_lo: Option<f64>,
    e_hi: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn row_params(
    t: &Tobit,
    j: usize,
    l: &[f64],
    f: &[f64],
    o: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    scratch: &mut Vec<f64>,
) -> Option<RowParams> {
    let d = t.cfg.design();
    let p = d.p();
    let psi = &t.psi[j];
    let theta = psi[p];
    let (w, w2) = (t.w_target[j], t.w2[j]);
    if !(w > 0.0
        && w.is_finite()
        && w2 >= 0.0
        && w2.is_finite()
        && theta > 0.0
        && theta.is_finite())
    {
        return None;
    }
    let u = w2 / w;
    if !(u >= 0.0 && u.is_finite()) {
        return None;
    }
    scratch.clear();
    if d.icpt {
        scratch.push(1.0);
    }
    scratch.extend_from_slice(&f[..d.nf]);
    fit::chol_fwd_in(l, p, scratch);
    let mut norm2 = 0.0;
    let mut c_p = 0.0;
    for (m, &um) in scratch.iter().enumerate() {
        norm2 += um * um;
        c_p += l[at(p, m)] * um;
    }
    let lpp = l[at(p, p)];
    let piv_p = (lpp * lpp + t.exact[j] / (theta * theta)).sqrt();
    if !(piv_p > 0.0 && piv_p.is_finite() && norm2.is_finite() && c_p.is_finite()) {
        return None;
    }
    let sqrt_u = u.sqrt();
    let s_c = sqrt_u * norm2.sqrt();
    let s_d = sqrt_u / (theta * piv_p);
    let zg = d.zg(f, psi);
    let a_p = zg + theta * c_p;
    if !(s_c.is_finite() && s_d.is_finite() && zg.is_finite() && a_p.is_finite()) {
        return None;
    }
    let e_lo = lo.map(|lim| theta * (lim - o) - zg);
    let e_hi = hi.map(|lim| theta * (lim - o) - zg);
    if e_lo.is_some_and(|v| !v.is_finite()) || e_hi.is_some_and(|v| !v.is_finite()) {
        return None;
    }
    Some(RowParams {
        s_c,
        s_d,
        a_p,
        e_lo,
        e_hi,
    })
}

/// Exact closed-form `2 R_uncensored = 2 E[KL(N(μ, σ²) || N(μ̂, σ̂²))]`.
/// By the Data-Processing Inequality (`Y = clamp(Y*, L, U)` is a deterministic
/// map of `Y*`), this is a universal exact upper bound on `2 R_Tobit` for any
/// censoring limits `[L, U]`, and equals `2 R_Tobit` identically when both
/// limits are absent (and reduces to `u a' I⁻¹ a` as `s_d → 0`).
pub(super) fn two_r_uncensored(s_c: f64, s_d: f64, a_p: f64) -> f64 {
    if !(s_c.is_finite() && s_d.is_finite() && a_p.is_finite()) {
        return f64::INFINITY;
    }
    let d2 = s_d * s_d;
    if d2 == 0.0 {
        let r = s_c * s_c;
        return if r.is_finite() { r } else { f64::INFINITY };
    }
    let e2 = (2.0 * d2).exp_m1();
    let quad_ap = if d2 < 1e-4 {
        d2 * (1.0 + d2 * (1.75 + d2 * (31.0 / 24.0)))
    } else {
        (e2 - 2.0 * (0.5 * d2).exp_m1()).max(0.0)
    };
    let r = e2 + a_p * a_p * quad_ap + (2.0 * d2).exp() * s_c * s_c;
    if r.is_finite() { r } else { f64::INFINITY }
}

/// Exact closed-form Tobit KL divergence `KL(p_ψ || p_{ψ̂})` at `(δ, ε)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn kl_point(
    delta: f64,
    r: f64,
    r_inv: f64,
    em1: f64,
    em1_neg: f64,
    eps: f64,
    e_lo_hat: Option<f64>,
    e_hi_hat: Option<f64>,
    a_p: f64,
    ln_pl_hat: f64,
    ln_pu_hat: f64,
) -> f64 {
    let shift = em1_neg * a_p + r_inv * eps;
    let e_lo = e_lo_hat.map(|e| r * e + em1 * a_p - eps);
    let e_hi = e_hi_hat.map(|e| r * e + em1 * a_p - eps);

    let p_l = e_lo.map_or(0.0, norm_cdf);
    let p_u = e_hi.map_or(0.0, |e| norm_cdf(-e));
    // Cancellation-free exact-region probability `P(L < Y* < U)`.
    let p_e = match (e_lo, e_hi) {
        (None, None) => 1.0,
        (Some(el), None) => norm_cdf(-el),
        (None, Some(eu)) => norm_cdf(eu),
        (Some(el), Some(eu)) => {
            if el > 0.0 {
                (norm_cdf(-el) - norm_cdf(-eu)).max(0.0)
            } else if eu < 0.0 {
                (norm_cdf(eu) - norm_cdf(el)).max(0.0)
            } else {
                (1.0 - p_l - p_u).max(0.0)
            }
        }
    };

    let mut kl = 0.0;
    if let Some(el) = e_lo
        && p_l > 0.0
    {
        kl += p_l * (fit::ln_cdf(el) - ln_pl_hat);
    }
    if let Some(eu) = e_hi
        && p_u > 0.0
    {
        kl += p_u * (fit::ln_cdf(-eu) - ln_pu_hat);
    }
    if p_e > 1e-15 {
        let phi_l = e_lo.map_or(0.0, fit::density);
        let phi_u = e_hi.map_or(0.0, fit::density);
        let m1 = phi_l - phi_u;
        let m2 = p_e + e_lo.map_or(0.0, |el| el * phi_l) - e_hi.map_or(0.0, |eu| eu * phi_u);
        kl += p_e * (delta + 0.5 * shift * shift)
            + r_inv * shift * m1
            + 0.5 * (r_inv * r_inv - 1.0) * m2;
    }
    if kl.is_finite() {
        kl.max(0.0)
    } else {
        f64::INFINITY
    }
}

/// Conditional expectation `E_ε[KL(p_{ψ(δ, ε)} || p_{ψ̂})]` at fixed `δ` via
/// panel 12-point Gauss-Legendre on `ξ = ε / s_c ∈ [-8, 8]`, split at `0` and
/// at the censoring transition regions `(b_L ± 3)/s_c`, `(b_U ± 3)/s_c` with
/// zero heap allocations.
fn inner_gl12(
    delta: f64,
    s_c: f64,
    a_p: f64,
    e_lo_hat: Option<f64>,
    e_hi_hat: Option<f64>,
    ln_pl_hat: f64,
    ln_pu_hat: f64,
) -> f64 {
    let r = delta.exp();
    let r_inv = (-delta).exp();
    if !(r > 0.0 && r.is_finite() && r_inv > 0.0 && r_inv.is_finite()) {
        return f64::INFINITY;
    }
    let em1 = delta.exp_m1();
    let em1_neg = (-delta).exp_m1();
    if s_c <= 1e-12 {
        return kl_point(
            delta, r, r_inv, em1, em1_neg, 0.0, e_lo_hat, e_hi_hat, a_p, ln_pl_hat, ln_pu_hat,
        );
    }
    let mut pts = [0.0_f64; 9];
    pts[0] = -8.0;
    pts[1] = 0.0;
    pts[2] = 8.0;
    let mut len = 3usize;
    let mut push_anchor = |b: f64| {
        for off in [-3.0_f64, 0.0, 3.0] {
            let z = (b + off) / s_c;
            if z > -8.0 && z < 8.0 && len < pts.len() {
                pts[len] = z;
                len += 1;
            }
        }
    };
    if let Some(el) = e_lo_hat {
        push_anchor(r * el + em1 * a_p);
    }
    if let Some(eu) = e_hi_hat {
        push_anchor(r * eu + em1 * a_p);
    }
    pts[..len].sort_unstable_by(f64::total_cmp);

    let mut total = 0.0;
    let mut a = pts[0];
    for &b in &pts[1..len] {
        if b - a <= 1e-9 {
            continue;
        }
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let mut acc = 0.0;
        for (&gx, &gw) in GL12_X.iter().zip(&GL12_W) {
            let dx = half * gx;
            for xi in [mid - dx, mid + dx] {
                let w_pdf = fit::density(xi);
                if w_pdf > 0.0 {
                    let v = kl_point(
                        delta,
                        r,
                        r_inv,
                        em1,
                        em1_neg,
                        s_c * xi,
                        e_lo_hat,
                        e_hi_hat,
                        a_p,
                        ln_pl_hat,
                        ln_pu_hat,
                    );
                    if !v.is_finite() {
                        return f64::INFINITY;
                    }
                    acc += gw * w_pdf * v;
                }
            }
        }
        total += half * acc;
        a = b;
    }
    if total.is_finite() {
        total
    } else {
        f64::INFINITY
    }
}

/// Exact `2 R_Tobit = 2 E_{δ, ε}[KL(p_ψ || p_{ψ̂})]` via closed form when
/// uncensored, 1-pt `δ = 0` when `s_d ≤ 1e-4`, 5-pt GH when `s_d ≤ 0.3`, and
/// 7-pt GH when `s_d > 0.3`, crossed with panel 12-pt GL on `ε`.
pub(super) fn two_r_tobit(
    s_c: f64,
    s_d: f64,
    a_p: f64,
    e_lo_hat: Option<f64>,
    e_hi_hat: Option<f64>,
) -> f64 {
    if e_lo_hat.is_none() && e_hi_hat.is_none() {
        return two_r_uncensored(s_c, s_d, a_p);
    }
    let ln_pl_hat = e_lo_hat.map_or(0.0, fit::ln_cdf);
    let ln_pu_hat = e_hi_hat.map_or(0.0, |e| fit::ln_cdf(-e));
    if s_d <= 1e-4 {
        let v = inner_gl12(0.0, s_c, a_p, e_lo_hat, e_hi_hat, ln_pl_hat, ln_pu_hat);
        return if v.is_finite() {
            2.0 * v
        } else {
            f64::INFINITY
        };
    }
    let (nodes, weights): (&[f64], &[f64]) = if s_d <= 0.3 {
        (&GH5_X, &GH5_W)
    } else {
        (&GH7_X, &GH7_W)
    };
    let mut total = 0.0;
    for (&xj, &wj) in nodes.iter().zip(weights) {
        let v = inner_gl12(s_d * xj, s_c, a_p, e_lo_hat, e_hi_hat, ln_pl_hat, ln_pu_hat);
        if !v.is_finite() {
            return f64::INFINITY;
        }
        total += wj * v;
    }
    let out = 2.0 * total;
    if out.is_finite() { out } else { f64::INFINITY }
}

/// The gate's stream-level bound `q / (n_eff,gate − q − 1)` for target `j`
/// (infinite where `G̃` has no factor, weights are zero, or `n_eff,gate ≤ q + 1`).
pub(super) fn gate_bound(t: &Tobit, j: usize) -> f64 {
    let np = t.cfg.design().np();
    crate::scratch::lend(&GATE_BUFS, |b| {
        let (own, scratch) = (&mut b.l, &mut b.a);
        let l: &[f64] = if t.work.fac_ok.get(j).copied().unwrap_or(false) {
            &t.work.fac[j]
        } else if fit::factor(&t.gram[j], np, own) {
            own
        } else {
            return f64::INFINITY;
        };
        bound_from_factor(t, j, l, scratch)
    })
}

/// The gate's exact row statistic `2 R_Tobit` for target `j` at `(f, o, lo, hi)`.
/// Returns `NaN` when the row's limits are unordered (`!ordered(lo, hi)`), and
/// `∞` where `G̃` has no factor or the uncertainty diverges.
pub(super) fn gate_row(
    t: &Tobit,
    j: usize,
    f: &[f64],
    o: f64,
    lo: Option<f64>,
    hi: Option<f64>,
) -> f64 {
    if !ordered(lo, hi) {
        return f64::NAN;
    }
    let np = t.cfg.design().np();
    crate::scratch::lend(&GATE_BUFS, |b| {
        let (own, scratch) = (&mut b.l, &mut b.a);
        let l: &[f64] = if t.work.fac_ok.get(j).copied().unwrap_or(false) {
            &t.work.fac[j]
        } else if fit::factor(&t.gram[j], np, own) {
            own
        } else {
            return f64::INFINITY;
        };
        let Some(rp) = row_params(t, j, l, f, o, lo, hi, scratch) else {
            return f64::INFINITY;
        };
        two_r_tobit(rp.s_c, rp.s_d, rp.a_p, rp.e_lo, rp.e_hi)
    })
}

/// The combined gate ratio `√(1 + max(gate_bound, 2 R_Tobit))` for
/// [`crate::OnlineModel::error_inflation_gate_into`] at `limit`, sharing a
/// single Cholesky factor and short-circuiting exact quadrature whenever the
/// exact Data-Processing Inequality upper bound `2 R_uncensored` certifies the
/// outcome (`upper ≤ bound` or `√(1 + upper) < limit`).
pub(super) fn gate_combined(
    t: &Tobit,
    j: usize,
    f: &[f64],
    o: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    limit: f64,
) -> f64 {
    if !ordered(lo, hi) {
        return f64::NAN;
    }
    let np = t.cfg.design().np();
    crate::scratch::lend(&GATE_BUFS, |b| {
        let (own, scratch) = (&mut b.l, &mut b.a);
        let l: &[f64] = if t.work.fac_ok.get(j).copied().unwrap_or(false) {
            &t.work.fac[j]
        } else if fit::factor(&t.gram[j], np, own) {
            own
        } else {
            return f64::INFINITY;
        };
        let bound = bound_from_factor(t, j, l, scratch);
        if bound.is_infinite() {
            return f64::INFINITY;
        }
        let Some(rp) = row_params(t, j, l, f, o, lo, hi, scratch) else {
            return f64::INFINITY;
        };
        let upper = two_r_uncensored(rp.s_c, rp.s_d, rp.a_p);
        // DPI guarantees `0 ≤ 2 R_Tobit ≤ upper`:
        //  1) if `upper ≤ bound`, `max(bound, 2 R_Tobit) == bound` identically;
        //  2) otherwise `upper > bound`, so if `√(1 + upper) < limit`, then
        //     `√(1 + max(bound, 2 R_Tobit)) ≤ √(1 + upper) < limit`, certifying
        //     the strict pass condition without quadrature.
        if upper <= bound {
            return (1.0 + bound).sqrt();
        }
        let r_upper = (1.0 + upper).sqrt();
        if r_upper < limit {
            return r_upper;
        }
        let row = two_r_tobit(rp.s_c, rp.s_d, rp.a_p, rp.e_lo, rp.e_hi);
        (1.0 + bound.max(row)).sqrt()
    })
}

#[cfg(test)]
#[path = "gate_tests.rs"]
mod gate_tests;
