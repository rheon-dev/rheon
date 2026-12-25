//! The batch start: the likelihood of the buffered rows for each form, its
//! admissible set, its starting grid, and the fit the optimizer makes of
//! them (`optim::maximize`).
//!
//! Each objective is the row-weighted log-likelihood of the buffer, the
//! filter started at the backcast, with its gradient and Gauss-Newton
//! matrix from the same sensitivity recursion the online step carries. The
//! Gaussian forms' matrix is the expected information `½ Σ w ∂ln s ∂ln sᵀ`,
//! the t forms' the outer product of the whole score (BHHH).

use super::dist::{self, LAM_LIM, NU_HI, NU_LO};
use super::filter::{Filter, figarch_weights};
use super::linalg::{HalfSpaces, chol_solve, pivots_clear};
use super::math;
use super::optim::{Eval, Fit, decrement_in, maximize};
use super::{GarchDist, GarchVol, MAX_K};

/// The stationarity margin: the persistence is held at most `1 − 10⁻⁴`.
pub(super) const MARGIN: f64 = 1e-4;
/// `ω`'s floor, as a fraction of the series' mean square.
pub(super) const OMEGA_FLOOR_FRAC: f64 = 1e-6;
/// FIGARCH's `d` is held at most `1 − 10⁻⁴`.
pub(super) const D_MAX: f64 = 1.0 - 1e-4;
/// The rows `arch`'s backcast reads, and its decay.
const BACKCAST_ROWS: usize = 75;
const BACKCAST_DECAY: f64 = 0.94;
const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// `arch`'s backcast: the `0.94^i`-weighted mean of the first 75 squared
/// residuals (fewer where the buffer holds fewer), weights normalized.
pub(super) fn backcast(rows: &[[f64; 2]]) -> f64 {
    let (mut num, mut den, mut w) = (0.0, 0.0, 1.0);
    for r in rows.iter().take(BACKCAST_ROWS) {
        num += r[0] * r[0] * w;
        den += w;
        w *= BACKCAST_DECAY;
    }
    num / den
}

/// The buffer's weighted mean square, `Σ w e² / Σ w`: the start's variance
/// level, and the long-run level EGARCH's upper bound reads in its fit
/// ([`Filter::predict`]).
pub(super) fn mean_square(rows: &[[f64; 2]]) -> f64 {
    let wsum: f64 = rows.iter().map(|r| r[1]).sum();
    rows.iter().map(|r| r[1] * r[0] * r[0]).sum::<f64>() / wsum
}

/// The level EGARCH's upper bound reads over the buffer, its mean square;
/// none for the other processes, whose filters do not read it.
fn bound_level(vol: GarchVol, rows: &[[f64; 2]]) -> f64 {
    if vol == GarchVol::Egarch {
        mean_square(rows)
    } else {
        0.0
    }
}

/// GARCH(1,1)'s set, `θ = (ω, α, β)`: `ω ≥ floor`, `α, β ≥ 0`,
/// `α + β ≤ 1 − 10⁻⁴`.
pub(super) fn garch_set(floor: f64) -> HalfSpaces {
    HalfSpaces {
        a: vec![
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
            0.0, -1.0, -1.0,
        ],
        b: vec![floor, 0.0, 0.0, -(1.0 - MARGIN)],
        n: 3,
    }
}

/// GJR's set, `θ = (ω, α, γ, β)`, `arch`'s: `ω ≥ floor`, `α ≥ 0`,
/// `α + γ ≥ 0`, `β ≥ 0`, `α + γ/2 + β ≤ 1 − 10⁻⁴`.
pub(super) fn gjr_set(floor: f64) -> HalfSpaces {
    HalfSpaces {
        a: vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 1.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.0, -1.0, -0.5, -1.0,
        ],
        b: vec![floor, 0.0, 0.0, 0.0, -(1.0 - MARGIN)],
        n: 4,
    }
}

/// FIGARCH's set, `θ = (ω, φ, d, β)`, `arch`'s with `d ≤ 1 − 10⁻⁴`: `ω ≥
/// floor`, `φ ≥ 0`, `0 ≤ d ≤ 1 − 10⁻⁴`, `2φ + d ≤ 1`, `0 ≤ β ≤ φ + d`. They
/// keep every weight `λ_j ≥ 0`.
pub(super) fn figarch_set(floor: f64) -> HalfSpaces {
    HalfSpaces {
        a: vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, -1.0, 0.0, //
            0.0, -2.0, -1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.0, 1.0, 1.0, -1.0,
        ],
        b: vec![floor, 0.0, 0.0, -D_MAX, -1.0, 0.0, 0.0],
        n: 4,
    }
}

/// Whether `θ`, its `ω`, `d` and `β` in their ranges, is in [`figarch_set`]
/// where the weights' signs turn on it: `φ ≥ 0`, `2φ + d ≤ 1` and `β ≤ φ +
/// d`, each to the `10⁻¹²` a projection leaves.
fn figarch_held(theta: &[f64]) -> bool {
    let (phi, d, beta) = (theta[1], theta[2], theta[3]);
    let out = (-phi).max(2.0 * phi + d - 1.0).max(beta - phi - d);
    out <= 1e-12
}

/// The variance-targeted GARCH(1,1)'s free `(α, β)`: `α, β ≥ 0`, `α + β ≤ 1
/// − 10⁻⁴`.
pub(super) fn ab_set() -> HalfSpaces {
    HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0, -1.0, -1.0],
        b: vec![0.0, 0.0, -(1.0 - MARGIN)],
        n: 2,
    }
}

/// EGARCH's box, the set its start's fit and every step are projected
/// onto, `θ = (ω, α, γ, β)`: `0 ≤ α ≤ 1`, `|γ| ≤ 1`, `0 ≤ β ≤ 1 − 10⁻⁴`;
/// `ω` free. The condition the filter needs, its running Lyapunov exponent
/// below 0, is [`super::guard`]'s. The news curve `α |z| + γ z` may dip
/// below 0 (a positive return lowering the variance, where `|γ| > α`), as
/// in Nelson's model and `arch`'s: the guard, not the box, keeps such a
/// filter contracting, and holding `α ≥ |γ|` as well put a fit of a
/// leverage-dominated series on that face for good (review 584, M3-5).
pub(super) fn egarch_set() -> HalfSpaces {
    HalfSpaces {
        a: vec![
            0.0, 1.0, 0.0, 0.0, //
            0.0, -1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, -1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.0, 0.0, 0.0, -1.0,
        ],
        b: vec![0.0, -1.0, -1.0, -1.0, 0.0, -(1.0 - MARGIN)],
        n: 4,
    }
}

/// Whether EGARCH's start may fit `theta` on its rows, beyond the set: the
/// guard's part that reads the data, its filter contracting on the
/// standardized residuals the filter at `theta` gives the rows
/// ([`super::guard`]).
pub(super) fn egarch_start_admits(
    theta: &[f64],
    rows: &[[f64; 2]],
    xs: &[f64],
    q: usize,
    bc: f64,
) -> bool {
    let k = 4 + q;
    let mut f = Filter::new(GarchVol::Egarch, k, 0, bc);
    let mut counts = vec![0.0; super::guard::BINS];
    let mut dl = [0.0; MAX_K];
    let dl = &mut dl[..k];
    let level = mean_square(rows);
    for (i, r) in rows.iter().enumerate() {
        let s = f.predict(GarchVol::Egarch, theta, &xs[i * q..(i + 1) * q], dl, level);
        counts[super::guard::bin(r[0] / s.sqrt())] += r[1];
        f.push(GarchVol::Egarch, r[0], s, dl);
    }
    super::guard::admits(theta, &counts)
}

/// The set of a process's `θ`, its `ω` at least `floor` (none for EGARCH),
/// with `q` inputs' `π` after the process's parameters: `π ≥ 0` under
/// GARCH and GJR, which with `x ≥ 0` keeps the variance positive, and free
/// under EGARCH, whose input enters the log-variance. The `π` rows come
/// after the process's, which alone decide whether a fit is on a bound
/// ([`process_set`]): `π = 0` is where an input that explains nothing sits.
pub(super) fn set_of(vol: GarchVol, q: usize, floor: f64) -> HalfSpaces {
    let base = process_set(vol, floor);
    if q == 0 {
        return base;
    }
    let n = base.n + q;
    let mut a = Vec::with_capacity((base.b.len() + q) * n);
    for row in base.a.chunks(base.n) {
        a.extend_from_slice(row);
        a.extend(std::iter::repeat_n(0.0, q));
    }
    let mut b = base.b;
    if vol != GarchVol::Egarch {
        for i in 0..q {
            a.extend((0..n).map(|j| if j == base.n + i { 1.0 } else { 0.0 }));
            b.push(0.0);
        }
    }
    HalfSpaces { a, b, n }
}

/// The set of a process's own parameters, without inputs.
pub(super) fn process_set(vol: GarchVol, floor: f64) -> HalfSpaces {
    match vol {
        GarchVol::Gjr => gjr_set(floor),
        GarchVol::Egarch => egarch_set(),
        GarchVol::Figarch => figarch_set(floor),
        _ => garch_set(floor),
    }
}

/// The shape onto `ν ∈ [2.05, 300]`, `|λ| ≤ 0.99`.
pub(super) fn clip_shape(shape: &mut [f64]) {
    shape[0] = shape[0].clamp(NU_LO, NU_HI);
    if shape.len() > 1 {
        shape[1] = shape[1].clamp(-LAM_LIM, LAM_LIM);
    }
}

/// Gaussian QML kurtosis variance-inflation factor for the start gates
/// (Bollerslev and Wooldridge 1992; review 2026-12-11, VOL-02):
/// `c_z = max(1, (κ̂_z − 1) / 2)` where
/// `κ̂_z = (Σ w ẑ⁴ / Σ w) / (Σ w ẑ² / Σ w)²` at the fitted standardized
/// residuals `ẑ² = y² / s`. Under conditionally i.i.d. innovations with
/// kurtosis `κ`, the Gaussian QML score variance is `(κ − 1) / 2` times
/// the expected information, so expected-Fisher gate SEs multiply by `√c_z`
/// and the quasi-LR statistic divides by at least `c_z`. The floor of `1`
/// prevents light-tailed or finite-sample downward fluctuations from
/// relaxing the Gaussian gate. Scaling every weight by a power of two leaves
/// `c_z` unchanged to the bit.
pub(super) fn qml_kurtosis_scale(w_sum: f64, z2_sum: f64, z4_sum: f64) -> f64 {
    if !(w_sum > 0.0 && w_sum.is_finite() && z2_sum > 0.0 && z2_sum.is_finite()) {
        return 1.0;
    }
    let m2 = z2_sum / w_sum;
    if !(m2 > 0.0 && m2.is_finite()) {
        return 1.0;
    }
    let m4 = z4_sum / w_sum;
    let kappa = (m4 / m2) / m2;
    if kappa.is_nan() {
        1.0
    } else {
        (0.5 * (kappa - 1.0)).max(1.0)
    }
}

/// Kent (1982) / Satterthwaite (1946) QML likelihood-ratio variance factor
/// on the `r = p − start` tested dynamics parameters (`start = 1` when `ω`
/// is a free nuisance parameter under constant variance; `start = 0` under
/// variance targeting):
/// `c_satt = max(1, tr(M²) / tr(M))` where
/// `M = (H_kish⁻¹)_{ψψ}⁻¹ (H_kish⁻¹ J_kish H_kish⁻¹)_{ψψ}`.
///
/// Under conditionally i.i.d. innovations with kurtosis `κ`, `M → c_z I_r`
/// so `c_satt → c_z = (κ − 1) / 2`. When a Gaussian QML fit overfits nearby
/// heavy-tailed outliers (e.g. i.i.d. `t(3)`), `(z² − 1)` correlates with
/// `∂ln s / ∂ψ`, inflating the dominant eigenvalue of `M` beyond `c_z`;
/// Satterthwaite's moment-matched scale `Σλᵢ² / Σλᵢ` captures that inflation
/// on the tested subspace without penalizing genuine high-`α` Gaussian GARCH
/// or exogenous variance jumps (`GARCH-X`). Normalized by `√(H_kish)_{ii}`
/// for exact scale invariance under return/feature rescaling and bit-identity
/// under power-of-two weight scaling.
pub(super) fn kent_satterthwaite_scale(
    h: &[f64],
    j_kish: &[f64],
    p: usize,
    start: usize,
    scale: f64,
) -> f64 {
    if !(scale > 0.0 && scale.is_finite())
        || start >= p
        || h.len() != p * p
        || j_kish.len() != p * p
    {
        return 1.0;
    }
    let mut diag = vec![0.0; p];
    for i in 0..p {
        let d = h[i * p + i] * scale;
        if !(d > 0.0 && d.is_finite()) {
            return 1.0;
        }
        diag[i] = d.sqrt();
    }
    let mut h_c = vec![0.0; p * p];
    let mut j_c = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            let inv_d = 1.0 / (diag[i] * diag[j]);
            let hv = (h[i * p + j] * scale) * inv_d;
            let jv = j_kish[i * p + j] * inv_d;
            if !(hv.is_finite() && jv.is_finite()) {
                return 1.0;
            }
            h_c[i * p + j] = hv;
            j_c[i * p + j] = jv;
        }
    }
    let mut h_inv = vec![0.0; p * p];
    let mut rhs = vec![0.0; p];
    for col in 0..p {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let Some(x) = chol_solve(&h_c, p, &rhs) else {
            return 1.0;
        };
        for row in 0..p {
            if !x[row].is_finite() {
                return 1.0;
            }
            h_inv[row * p + col] = x[row];
        }
    }
    let mut tmp = vec![0.0; p * p];
    for i in 0..p {
        for k in 0..p {
            let a = h_inv[i * p + k];
            for j in 0..p {
                tmp[i * p + j] += a * j_c[k * p + j];
            }
        }
    }
    let r = p - start;
    let mut s_g = vec![0.0; r * r];
    let mut s_bw = vec![0.0; r * r];
    for a in 0..r {
        let ia = start + a;
        for b in 0..r {
            let ib = start + b;
            s_g[a * r + b] = h_inv[ia * p + ib];
            let mut sum = 0.0;
            for k in 0..p {
                sum += tmp[ia * p + k] * h_inv[k * p + ib];
            }
            if !sum.is_finite() {
                return 1.0;
            }
            s_bw[a * r + b] = sum;
        }
    }
    let mut m_d = vec![0.0; r * r];
    let mut col_rhs = vec![0.0; r];
    for col in 0..r {
        for row in 0..r {
            col_rhs[row] = s_bw[row * r + col];
        }
        let Some(x) = chol_solve(&s_g, r, &col_rhs) else {
            return 1.0;
        };
        for row in 0..r {
            if !x[row].is_finite() {
                return 1.0;
            }
            m_d[row * r + col] = x[row];
        }
    }
    let mut tr1 = 0.0;
    let mut tr2 = 0.0;
    for a in 0..r {
        tr1 += m_d[a * r + a];
        for b in 0..r {
            tr2 += m_d[a * r + b] * m_d[b * r + a];
        }
    }
    if tr1 > 0.0 && tr1.is_finite() && tr2.is_finite() {
        (tr2 / tr1).max(1.0)
    } else {
        1.0
    }
}

/// The buffer's weighted log-likelihood under a GARCH, GJR or EGARCH `θ`
/// (all `k` parameters, the last `q` the inputs' `π`, the rows' inputs `xs`
/// in order, `q` a row), with the shape `shape` (empty: normal), its
/// gradient in `(θ, shape)` and its matrix. When `m == 0 && grad`, also
/// returns the fitted standardized-residual QML kurtosis factor
/// [`qml_kurtosis_scale`] and (when `kish_scale > 0`) the Kish-scaled
/// Bollerslev-Wooldridge score outer product `J = Σ (scale · w_t)² g_t g_tᵀ`.
#[allow(clippy::too_many_arguments)]
fn likelihood_eval(
    vol: GarchVol,
    dist: GarchDist,
    k: usize,
    q: usize,
    rows: &[[f64; 2]],
    xs: &[f64],
    bc: f64,
    x: &[f64],
    grad: bool,
    kish_scale: f64,
) -> (Eval, f64, Vec<f64>) {
    let m = x.len() - k;
    let p = k + m;
    let (theta, shape) = x.split_at(k);
    let (nu, lam) = match m {
        0 => (0.0, 0.0),
        1 => (shape[0], 0.0),
        _ => (shape[0], shape[1]),
    };
    if m > 0 && !((NU_LO..=NU_HI).contains(&nu) && lam.abs() < 1.0) {
        return (Eval::bad(p), 1.0, Vec::new());
    }
    let skew = dist == GarchDist::Skewt;
    let mut filter = Filter::new(vol, k, 0, bc);
    let mut dl = [0.0; MAX_K];
    let dl = &mut dl[..k];
    let mut e = Eval {
        f: 0.0,
        g: vec![0.0; p],
        h: vec![0.0; p * p],
    };
    let want_meat = m == 0 && grad && kish_scale > 0.0 && kish_scale.is_finite();
    let mut j_kish = if want_meat {
        vec![0.0; k * k]
    } else {
        Vec::new()
    };
    let mut row = [0.0; MAX_K + 2];
    let level = bound_level(vol, rows);
    let (mut w_sum, mut z2_sum, mut z4_sum) = (0.0, 0.0, 0.0);
    for (t, r) in rows.iter().enumerate() {
        let (y, w) = (r[0], r[1]);
        let s = filter.predict(vol, theta, &xs[t * q..(t + 1) * q], dl, level);
        if !(s > 0.0 && s.is_finite() && dl.iter().all(|d| d.is_finite())) {
            return (Eval::bad(p), 1.0, Vec::new());
        }
        if m == 0 {
            let z2 = y * y / s;
            e.f -= 0.5 * w * (LN_2PI + math::ln(s) + z2);
            if grad {
                w_sum += w;
                z2_sum += w * z2;
                z4_sum += w * (z2 * z2);
                let res = z2 - 1.0;
                if want_meat {
                    let wk = kish_scale * w;
                    let wk2 = wk * wk;
                    let s_fac = 0.5 * res;
                    for i in 0..k {
                        let gi = s_fac * dl[i];
                        e.g[i] += w * gi;
                        for j in 0..k {
                            e.h[i * p + j] += 0.5 * w * dl[i] * dl[j];
                            j_kish[i * k + j] += wk2 * gi * (s_fac * dl[j]);
                        }
                    }
                } else {
                    for i in 0..k {
                        e.g[i] += 0.5 * w * res * dl[i];
                        for j in 0..k {
                            e.h[i * p + j] += 0.5 * w * dl[i] * dl[j];
                        }
                    }
                }
            }
        } else {
            let z = y / s.sqrt();
            e.f += w * (dist::log_density(z, nu, lam) - 0.5 * math::ln(s));
            if grad {
                let (wt, s_nu, s_lam) = dist::scores(z, nu, lam, skew);
                for i in 0..k {
                    row[i] = 0.5 * wt * dl[i];
                }
                row[k] = s_nu;
                if m > 1 {
                    row[k + 1] = s_lam;
                }
                for i in 0..p {
                    e.g[i] += w * row[i];
                    for j in 0..p {
                        e.h[i * p + j] += w * row[i] * row[j];
                    }
                }
            }
        }
        filter.push(vol, y, s, dl);
    }
    if !e.f.is_finite() {
        return (Eval::bad(p), 1.0, Vec::new());
    }
    let c = if m == 0 && grad {
        qml_kurtosis_scale(w_sum, z2_sum, z4_sum)
    } else {
        1.0
    };
    (e, c, j_kish)
}

#[allow(clippy::too_many_arguments)]
fn likelihood(
    vol: GarchVol,
    dist: GarchDist,
    k: usize,
    q: usize,
    rows: &[[f64; 2]],
    xs: &[f64],
    bc: f64,
    x: &[f64],
    grad: bool,
) -> Eval {
    likelihood_eval(vol, dist, k, q, rows, xs, bc, x, grad, 0.0).0
}

/// The buffer's weighted Gaussian log-likelihood under FIGARCH's `θ`, its
/// weights read once and each row's lags past the buffer's start the
/// backcast, together with its fitted standardized-residual QML kurtosis
/// factor [`qml_kurtosis_scale`] and (when `grad && kish_scale > 0`) its
/// Kish-scaled Bollerslev-Wooldridge score outer product `J`.
fn figarch_likelihood_eval(
    rows: &[[f64; 2]],
    bc: f64,
    m: usize,
    theta: &[f64],
    grad: bool,
    kish_scale: f64,
) -> (Eval, f64, Vec<f64>) {
    if !(theta[0] > 0.0 && (0.0..1.0).contains(&theta[3]) && (0.0..1.0).contains(&theta[2])) {
        return (Eval::bad(4), 1.0, Vec::new());
    }
    // weights, and the tail sums past each lag the buffer reaches
    let mut wts = vec![[0.0; 4]; m + 2];
    // At a point the set holds every weight is at least 0, so one below it is
    // the rounding of 0 and is read as 0, as the filter reads it, where the
    // largest square makes it a part of a variance, which is `ω` at least.
    // Under `10⁻¹⁰` of that it moves the likelihood by less than the
    // decrement a fit stops at (`10⁻⁶` nats) over the rows a buffer holds,
    // and stays as it is: a fit on the face `β = φ + d` keeps its bits. The
    // slopes beside it stay too: they are the one-sided ones into the set.
    // Off the set a weight is truly below 0 and stays: `optim::curvature`
    // probes there, and needs the function its slopes are of.
    let largest = rows.iter().fold(bc, |v, r| v.max(r[0] * r[0]));
    let held = figarch_held(theta);
    figarch_weights(theta, m, grad, |j, lam, lp, ld, lb| {
        let lam = if held && -lam * largest > 1e-10 * theta[0] {
            0.0
        } else {
            lam
        };
        wts[j] = [lam, lp, ld, lb];
    });
    let mut tail = vec![[0.0; 4]; m + 2];
    for j in (1..=m).rev() {
        for c in 0..4 {
            tail[j][c] = tail[j + 1][c] + wts[j][c];
        }
    }
    let one_b = 1.0 - theta[3];
    let w0 = theta[0] / one_b;
    let mut e = Eval {
        f: 0.0,
        g: vec![0.0; 4],
        h: vec![0.0; 16],
    };
    let want_meat = grad && kish_scale > 0.0 && kish_scale.is_finite();
    let mut j_kish = if want_meat { vec![0.0; 16] } else { Vec::new() };
    let (mut w_sum, mut z2_sum, mut z4_sum) = (0.0, 0.0, 0.0);
    for (t, r) in rows.iter().enumerate() {
        let reach = t.min(m);
        let mut acc = [0.0; 4];
        for (j, wj) in wts.iter().enumerate().take(reach + 1).skip(1) {
            let x = rows[t - j][0] * rows[t - j][0];
            for c in 0..4 {
                acc[c] += wj[c] * x;
            }
        }
        for c in 0..4 {
            acc[c] += bc * tail[reach + 1][c];
        }
        let h = w0 + acc[0];
        if !(h > 0.0 && h.is_finite()) {
            return (Eval::bad(4), 1.0, Vec::new());
        }
        let (y2, w) = (r[0] * r[0], r[1]);
        let z2 = y2 / h;
        e.f -= 0.5 * w * (LN_2PI + math::ln(h) + z2);
        if grad {
            w_sum += w;
            z2_sum += w * z2;
            z4_sum += w * (z2 * z2);
            let dl = [
                1.0 / one_b / h,
                acc[1] / h,
                acc[2] / h,
                (acc[3] + w0 / one_b) / h,
            ];
            let res = z2 - 1.0;
            if want_meat {
                let wk = kish_scale * w;
                let wk2 = wk * wk;
                let s_fac = 0.5 * res;
                for i in 0..4 {
                    let gi = s_fac * dl[i];
                    e.g[i] += w * gi;
                    for j in 0..4 {
                        e.h[i * 4 + j] += 0.5 * w * dl[i] * dl[j];
                        j_kish[i * 4 + j] += wk2 * gi * (s_fac * dl[j]);
                    }
                }
            } else {
                for i in 0..4 {
                    e.g[i] += 0.5 * w * res * dl[i];
                    for j in 0..4 {
                        e.h[i * 4 + j] += 0.5 * w * dl[i] * dl[j];
                    }
                }
            }
        }
    }
    if !e.f.is_finite() {
        return (Eval::bad(4), 1.0, Vec::new());
    }
    let c = if grad {
        qml_kurtosis_scale(w_sum, z2_sum, z4_sum)
    } else {
        1.0
    };
    (e, c, j_kish)
}

fn figarch_likelihood(rows: &[[f64; 2]], bc: f64, m: usize, theta: &[f64], grad: bool) -> Eval {
    figarch_likelihood_eval(rows, bc, m, theta, grad, 0.0).0
}

/// The variance-targeted likelihood in the free `φ`, `ω = v (1 − c·φ)`:
/// the chain rule takes the full gradient `g` to `g_φ − v c g_ω`.
#[allow(clippy::too_many_arguments)]
fn targeted_eval(
    vol: GarchVol,
    rows: &[[f64; 2]],
    bc: f64,
    v: f64,
    c: &[f64],
    phi: &[f64],
    grad: bool,
    kish_scale: f64,
) -> (Eval, f64, Vec<f64>) {
    let q = phi.len();
    let k = q + 1;
    let mut theta = vec![v * (1.0 - c.iter().zip(phi).map(|(c, p)| c * p).sum::<f64>())];
    theta.extend_from_slice(phi);
    let (full, qml_scale, full_j) = likelihood_eval(
        vol,
        GarchDist::Normal,
        k,
        0,
        rows,
        &[],
        bc,
        &theta,
        grad,
        kish_scale,
    );
    if !full.f.is_finite() {
        return (Eval::bad(q), 1.0, Vec::new());
    }
    // J (k × q): ∂θ/∂φ, first row −v c, then the identity
    let jac = |i: usize, j: usize| {
        if i == 0 {
            -v * c[j]
        } else if i - 1 == j {
            1.0
        } else {
            0.0
        }
    };
    let mut e = Eval {
        f: full.f,
        g: vec![0.0; q],
        h: vec![0.0; q * q],
    };
    let mut j_out = if full_j.is_empty() {
        Vec::new()
    } else {
        vec![0.0; q * q]
    };
    for a in 0..q {
        for i in 0..k {
            e.g[a] += jac(i, a) * full.g[i];
            for b in 0..q {
                for j in 0..k {
                    let ji = jac(i, a);
                    let jj = jac(j, b);
                    e.h[a * q + b] += ji * full.h[i * k + j] * jj;
                    if !j_out.is_empty() {
                        j_out[a * q + b] += ji * full_j[i * k + j] * jj;
                    }
                }
            }
        }
    }
    (e, qml_scale, j_out)
}

fn targeted(
    vol: GarchVol,
    rows: &[[f64; 2]],
    bc: f64,
    v: f64,
    c: &[f64],
    phi: &[f64],
    grad: bool,
) -> Eval {
    targeted_eval(vol, rows, bc, v, c, phi, grad, 0.0).0
}

/// GARCH-type starting grid at mean square `v`: `α` in `{0.02, 0.05, 0.1}`,
/// GJR's `γ` in `{0, 0.1}`, the persistence in `{0.8, 0.95, 0.98}`, `ω`
/// from the variance target.
fn garch_grid(gjr: bool, v: f64) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for a in [0.02, 0.05, 0.1] {
        for g in if gjr { &[0.0, 0.1][..] } else { &[0.0][..] } {
            for p in [0.8, 0.95, 0.98] {
                let b = p - a - 0.5 * g;
                let mut th = vec![v * (1.0 - p), a];
                if gjr {
                    th.push(*g);
                }
                th.push(b);
                out.push(th);
            }
        }
    }
    out
}

/// The Newton decrement under which a start's fit is at its optimum, in
/// nats of the likelihood with the rows' weights scaled to Kish's count
/// ([`kish_scale`]). At an optimum the decrement is the rounding's: on
/// realistic series of 500 to 2,000 rows it was at most `1.6·10⁻¹²` where
/// the iteration stopped for want of an ascent, median `5·10⁻²⁵`; where
/// such a stop was not an optimum it was `0.07` nats or more. A cut six
/// orders above the one and five below the other is decided by no last bit.
pub(super) const SOUND_DECREMENT: f64 = 1e-6;

/// The level a start's likelihood-ratio test holds over all its tries
/// together: a start opens once and the recursion runs for good, so a
/// level read afresh at each try would open on a stream with no process
/// with chance `1 − (1 − α)^tries`, near 1 over a long wait (review X1-6:
/// 0.07 by a million rows for one target at the default cap). The level
/// is spent over the tries ([`crate::special::spent_level`]).
pub(super) const START_LEVEL: f64 = 1e-3;

/// The likelihood-ratio statistic's degrees of freedom: the parameters a
/// form's process adds to one constant variance. `α = β = 0` for
/// GARCH(1,1), free or variance-targeted, 2; `α = γ = β = 0` for GJR and
/// EGARCH, 3; for FIGARCH `d = 0` and `φ = β` are two equations, but they
/// leave its four parameters one variance, `ω/(1 − β)`, the rest a
/// direction along which nothing changes, so 4 − 1 = 3, as GJR's; and with
/// `q` inputs each `π = 0` adds one more. A t's shape is in both models and
/// adds none.
pub(super) fn restrictions(vol: GarchVol, q: usize) -> usize {
    q + match vol {
        GarchVol::Garch => 2,
        GarchVol::Gjr | GarchVol::Egarch | GarchVol::Figarch => 3,
    }
}

/// The likelihood-ratio statistic the `j`-th try of a start (from 1) must
/// reach before its fit is stepped from: χ² of [`restrictions`] at the
/// try's share of [`START_LEVEL`], `α / (j (j + 1))`. For GARCH(1,1) 15.2
/// at the first try, 17.4 at the second, 23.2 at the tenth and 41.4 at the
/// thousandth; a GARCH(1,1) at ordinary parameters offers hundreds at one
/// buffer, so the price falls on processes at the edge of detection late
/// in a long wait.
pub(super) fn lr_cut(vol: GarchVol, q: usize, j: u32) -> f64 {
    let r = restrictions(vol, q) as f64;
    crate::special::chi2_isf(crate::special::spent_level(START_LEVEL, j), r)
}

/// χ²₁ at 0.999, `(Φ⁻¹(0.9995))²`, the localization cuts' 1-df quantile.
/// Held by its survival function `erfc(√(x/2)) = 0.001` in the tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const CHI2_1_999: f64 = 10.827_566_170_662_733;

/// The largest asymptotic standard error on a unit-width `[0, 1)` parameter
/// domain a start may step from:
/// `1 / (2 Φ⁻¹(0.9995)) = 1 / (2 √χ²₁(0.999)) ≈ 0.15195`. At `garch`'s own
/// `α = 0.001` test level, a two-sided 99.9% confidence interval
/// `θ̂ ± z_{0.9995} SE(θ̂)` spans the entire unit domain `[0, 1)` whenever
/// `SE` exceeds this cut — equivalently, the sample cannot distinguish the
/// domain's two ends from its midpoint with symmetric error `α/2 = 0.0005`.
/// Parameters on width-2 domains (`γ` in GJR/EGARCH, `λ ∈ (−1, 1)` in
/// skew-t) scale by `½` to the same unit width (`SE ≤ 2 · PARAM_SE_CUT`).
pub(super) const PARAM_SE_CUT: f64 = 0.151_951_356_363_333_54;

/// Alias of [`PARAM_SE_CUT`] for FIGARCH's fractional differencing order
/// `d ∈ [0, 1)`.
pub(super) const FIGARCH_D_SE_CUT: f64 = PARAM_SE_CUT;

/// Relative expected Fisher SE ceiling on the positive variance intercept
/// `ω > 0`: `1 / Φ⁻¹(0.90) ≈ 0.7803`, so `SE(ln ω) = SE(ω) / ω ≤ 1 / Φ⁻¹(0.90)`,
/// equivalently the one-sided 90% Wald positivity test `ω / SE(ω) ≥ Φ⁻¹(0.90)`
/// separating `ω > 0` from the degenerate `ω = 0` boundary. Scale-invariant
/// under return rescaling `y → c y`.
pub(super) const OMEGA_REL_SE_CUT: f64 = 0.780_304_146_072_378_9;

/// Relative expected Fisher SE ceiling on the mean-reversion rate `1 − P > 0`
/// (`SE(ln(1 − P)) = SE(P) / (1 − P) ≤ 2`, i.e. `1 − P ≥ ½ SE(P)`), holding
/// GARCH/GJR starts away from the non-stationary IGARCH boundary `P = 1`.
pub(super) const MEAN_REV_REL_SE_CUT: f64 = 2.0;

/// Relative expected Fisher SE ceiling on shock feedback (`α` for GARCH and
/// variance-targeted GARCH, `α + γ/2` for GJR) when `q == 0`:
/// `1 / Φ⁻¹(0.99) ≈ 0.4299` (one-sided 1% Wald test
/// `feedback / SE(feedback) ≥ Φ⁻¹(0.99)` separating shock feedback from 0,
/// where `β` loses identification and online BHHH curvature stalls).
pub(super) const FEEDBACK_REL_SE_CUT: f64 = 0.429_858_324_783_993_3;

/// Adaptive RPEM handoff cuts (when neither `warm_rows` nor `warm_span` is
/// explicitly given): after the batch start, the online estimator takes
/// one-step recursive prediction-error updates with no subsequent batch refit.
/// Requiring half the standard error (4× the Fisher information) on dynamics
/// and structural rates keeps the initial Hessian inside the quadratic basin
/// of the log-likelihood while letting lower-persistence / high-signal series
/// start earlier than 2,000 rows and weak-signal series double past 2,000:
/// - unit-domain dynamics: `SE ≤ PARAM_SE_CUT / 2 = 1 / (4 √χ²₁(0.999)) ≈ 0.076`
///   (99.9% CI spans at most half the domain);
/// - Student-t / skew-t shape (online BHHH): `SE ≤ PARAM_SE_CUT / 3 ≈ 0.051`;
/// - positive intercept: `SE(ln ω) ≤ OMEGA_REL_SE_CUT / 2 = 1 / (2 Φ⁻¹(0.90)) ≈ 0.390`
///   (and `1 / Φ⁻¹(0.975) ≈ 0.510` for FIGARCH);
/// - shock feedback: `SE(ln fb) ≤ FEEDBACK_REL_SE_CUT / 2 = 1 / (2 Φ⁻¹(0.99)) ≈ 0.215`
///   (including EGARCH `α`);
/// - stationarity: `SE(ln(1 − P)) ≤ 1 / Φ⁻¹(0.975) ≈ 0.510` (two-sided 95% CI
///   strictly inside `P < 1`, including EGARCH `1 − β`).
pub(super) const ADAPTIVE_PARAM_SE_CUT: f64 = 0.5 * PARAM_SE_CUT;
pub(super) const ADAPTIVE_SHAPE_SE_CUT: f64 = PARAM_SE_CUT / 3.0;
pub(super) const ADAPTIVE_OMEGA_REL_SE_CUT: f64 = 0.5 * OMEGA_REL_SE_CUT;
pub(super) const ADAPTIVE_FEEDBACK_REL_SE_CUT: f64 = 0.5 * FEEDBACK_REL_SE_CUT;
pub(super) const ADAPTIVE_MEAN_REV_REL_SE_CUT: f64 = 1.0 / 1.959_963_984_540_054;

/// The asymptotic standard error of a linear combination `cᵀ θ` from a `p × p`
/// (row-major) Fisher information matrix `h` at Kish's scale
/// `scale = Σw / Σw²`: `√(cᵀ (scale · H)⁻¹ c)`. Scaling every weight by a
/// power of two leaves `scale · H` unchanged to the bit. Returns `∞` when
/// `scale · H` is not positive definite or the variance is not positive and
/// finite.
fn fisher_lin_se(h: &[f64], p: usize, scale: f64, c: &[f64]) -> f64 {
    if !(scale > 0.0 && scale.is_finite()) || c.len() != p {
        return f64::INFINITY;
    }
    let scaled: Vec<f64> = h.iter().map(|&v| v * scale).collect();
    chol_solve(&scaled, p, c)
        .map(|x| c.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>())
        .filter(|&v| v > 0.0 && v.is_finite())
        .map_or(f64::INFINITY, f64::sqrt)
}

/// The asymptotic standard error of coordinate `idx` from a `p × p`
/// (row-major) Fisher information matrix `h` at Kish's scale
/// `scale = Σw / Σw²`: `√((scale · H)⁻¹_{idx, idx})`. Scaling every weight
/// by a power of two leaves `scale · H` unchanged to the bit. Returns `∞`
/// when `scale · H` is not positive definite or the entry is not positive
/// and finite.
pub(super) fn fisher_se(h: &[f64], p: usize, scale: f64, idx: usize) -> f64 {
    if idx >= p {
        return f64::INFINITY;
    }
    let mut e = vec![0.0; p];
    e[idx] = 1.0;
    fisher_lin_se(h, p, scale, &e)
}

/// The asymptotic standard error of FIGARCH's `d` (index 2 of `(ω, φ, d,
/// β)`) from the start's expected Gaussian Fisher information `h` (4 × 4,
/// row-major) at Kish's scale `scale = Σw / Σw²`: `√((scale · H)⁻¹₂₂)`
/// where the rows tell the four apart (their pivots clear
/// [`PIVOT_FLOOR`], [`collinear`]).
///
/// At `φ = β = ψ` the polynomials `1 − φL` and `1 − βL` cancel: the
/// variance's slopes satisfy `∂β = ω/(1 − ψ) ∂ω − ∂φ`, and `H` is singular
/// in a direction of `(ω, φ, β)` alone. `H⁻¹₂₂` is
///
/// ```text
/// 1 / (H₂₂ − bᵀ N⁻¹ b),   N = H over (ω, φ, β),   b = H₂ over them
/// ```
///
/// the reciprocal of the information in `d` that the other three do not
/// carry, which such a direction has no part in: `b` is in `N`'s range, and
/// any three slopes that span it give the same number. So with a pivot at or
/// under the floor the three are eliminated largest pivot first, each in its
/// own unit, a direction at or under the floor is left out, and `d`'s error
/// is what remains to it, `∞` where that is at or under the floor as well.
///
/// Near `φ = β` the direction can hold a little of `d`. With `p` its pivot,
/// its coupling to `d` is at most `√(p r)`, `r` what remains to `d`, so a
/// step of `δ` along it, in `β` say, moves `d` by at most `√(p H₃₃/(r H₂₂))
/// δ`. `φ` and `β` stay in `[0, 1)`: under the floor that is of the order of
/// `10⁻⁵`, where the whole inverse lets the step go to `∞`. An exact
/// cancellation leaves a pivot of the rounding's, whose sign once decided
/// between this error and `∞`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn figarch_d_se(h: &[f64], scale: f64) -> f64 {
    let Some(mut c) = unit_diagonal(h, 4, 4) else {
        return f64::INFINITY;
    };
    if pivots_clear(&c, 4, PIVOT_FLOOR) {
        return fisher_se(h, 4, scale, 2);
    }
    let mut left = vec![0, 1, 3];
    while let Some((at, &i)) = left
        .iter()
        .enumerate()
        .filter(|(_, i)| c[**i * 5] > PIVOT_FLOOR)
        .max_by(|a, b| c[a.1 * 5].total_cmp(&c[b.1 * 5]))
    {
        let pivot = c[i * 5];
        left.swap_remove(at);
        let row: [f64; 4] = std::array::from_fn(|j| c[i * 4 + j]);
        for &a in left.iter().chain(&[2]) {
            for &b in left.iter().chain(&[2]) {
                c[a * 4 + b] -= row[a] * row[b] / pivot;
            }
        }
    }
    let own = c[10];
    let se = (1.0 / (own * (h[10] * scale))).sqrt();
    if own > PIVOT_FLOOR && se > 0.0 && se.is_finite() {
        se
    } else {
        f64::INFINITY
    }
}

/// Whether FIGARCH's `d` is identified by the start: its asymptotic
/// standard error at Kish's count is finite and at most
/// [`FIGARCH_D_SE_CUT`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn figarch_d_identified(se_d: f64) -> bool {
    se_d <= FIGARCH_D_SE_CUT
}

/// Expected Fisher information matrix `(k + 1) × (k + 1)` in `(θ, ν)` for a
/// Student-t GARCH or GJR process at `theta` (`k` variance parameters, `ν`
/// at `theta[k]`), using the exact per-observation Student-t Fisher block
/// [`dist::student_t_fisher_block`] over the sensitivity recursion `∂ln s/∂θ`.
/// `None` if the variance path or sensitivities leave finite positive values.
#[allow(clippy::too_many_arguments)]
fn student_t_expected_info(
    vol: GarchVol,
    k: usize,
    q: usize,
    rows: &[[f64; 2]],
    xs: &[f64],
    bc: f64,
    theta: &[f64],
) -> Option<Vec<f64>> {
    let nu = theta[k];
    if !(NU_LO..=NU_HI).contains(&nu) {
        return None;
    }
    let (i_ss, i_sn, i_nn) = dist::student_t_fisher_block(nu);
    if !(i_ss > 0.0 && i_nn > 0.0 && i_ss.is_finite() && i_sn.is_finite() && i_nn.is_finite()) {
        return None;
    }
    let p = k + 1;
    let mut h = vec![0.0; p * p];
    let mut filter = Filter::new(vol, k, 0, bc);
    let mut dl = [0.0; MAX_K];
    let dl = &mut dl[..k];
    let vth = &theta[..k];
    let mut w_sum = 0.0;
    for (t, r) in rows.iter().enumerate() {
        let (y, w) = (r[0], r[1]);
        let s = filter.predict(vol, vth, &xs[t * q..(t + 1) * q], dl, 0.0);
        if !(s > 0.0 && s.is_finite() && dl.iter().all(|d| d.is_finite())) {
            return None;
        }
        w_sum += w;
        for i in 0..k {
            let wi = w * dl[i];
            for j in 0..k {
                h[i * p + j] += i_ss * wi * dl[j];
            }
            let c = i_sn * wi;
            h[i * p + k] += c;
            h[k * p + i] += c;
        }
        filter.push(vol, y, s, dl);
    }
    h[k * p + k] = i_nn * w_sum;
    h.iter().all(|v| v.is_finite()).then_some(h)
}

/// Whether the dimensionless dynamics (and shape, for a t / skewed t) of a
/// non-FIGARCH start fit are localized inside their domains at `α = 0.001`
/// ([`PARAM_SE_CUT`]), with non-degenerate shock feedback when `q == 0`.
///
/// - Without exogenous inputs (`q == 0`), a fit with zero shock feedback
///   (`α = 0` for GARCH/EGARCH, `α + γ/2 = 0` for GJR) has `β` unidentified
///   in stationarity (any positive curvature comes only from deterministic
///   decay of the initial backcast) and is withheld.
/// - Every dimensionless variance dynamics parameter must satisfy
///   `SE ≤ width · PARAM_SE_CUT` from the expected Fisher information at
///   Kish's count: `α, β ∈ [0, 1)` and GJR's `γ` (width 1), and EGARCH's
///   `γ ∈ [−1, 1]` (width 2).
/// - For Student-t and skewed t, the tail index `u = 2/ν ∈ (0, 1)` (width
///   1, finite information `3/8` per row even at Gaussian `u = 0`) must
///   satisfy `SE(2/ν) = (2/ν²) SE(ν) ≤ PARAM_SE_CUT` from the exact
///   expected Student-t Fisher block; for skewed t, `λ ∈ (−1, 1)` (width 2)
///   must also satisfy `SE(λ) ≤ 2 · PARAM_SE_CUT` from the full BHHH matrix.
#[allow(clippy::too_many_arguments)]
pub(super) fn params_se_identified(
    vol: GarchVol,
    dist: GarchDist,
    targeted: bool,
    adaptive: bool,
    k: usize,
    q: usize,
    rows: &[[f64; 2]],
    xs: &[f64],
    bc: f64,
    theta: &[f64],
    eval_h: &[f64],
    scale: f64,
    qml_scale: f64,
    floor: f64,
) -> bool {
    // Under Gaussian QML (`dist == Normal`), expected-Fisher gate SEs multiply
    // by `√c_z` (`c_z = max(1, (κ̂_z − 1)/2)`), equivalent to dividing Kish's
    // information scale by `c_z` (review 2026-12-11, VOL-02). Student-t and
    // skew-t carry the tail directly in their likelihood (`se_scale == scale`).
    let se_scale = if dist == GarchDist::Normal {
        scale / qml_scale
    } else {
        scale
    };
    // A bound the set holds at every step is no hypothesis the rows must
    // reject: on it a relative test of its distance has no answer at any
    // number of rows, and is not read (review 584, M3-2). The persistence
    // at its margin `1 − 10⁻⁴`, and `ω` at its floor.
    let on_margin = |mean_rev: f64| mean_rev <= MARGIN * (1.0 + 1e-9);
    let on_floor = |om: f64| om <= floor * (1.0 + 1e-9);
    let param_cut = if adaptive {
        ADAPTIVE_PARAM_SE_CUT
    } else {
        PARAM_SE_CUT
    };
    let shape_cut = if adaptive {
        ADAPTIVE_SHAPE_SE_CUT
    } else {
        PARAM_SE_CUT
    };
    let omega_cut = if adaptive {
        ADAPTIVE_OMEGA_REL_SE_CUT
    } else {
        OMEGA_REL_SE_CUT
    };
    let fb_cut = if adaptive {
        ADAPTIVE_FEEDBACK_REL_SE_CUT
    } else {
        FEEDBACK_REL_SE_CUT
    };
    let mr_cut = if adaptive {
        ADAPTIVE_MEAN_REV_REL_SE_CUT
    } else {
        MEAN_REV_REL_SE_CUT
    };
    if targeted {
        // theta is [omega, alpha, beta]; eval_h is 2×2 in (alpha, beta).
        // Under variance targeting, ω = v̄ (1 − P), so SE(ln ω) = SE(ln(1 − P))
        // uses omega_cut, matching the free processes' ω separation cut.
        // Because eval_h treats v̄ as fixed, also bound the sample variance
        // target's own ARMA(1,1) long-run relative SE (Bollerslev 1986;
        // Francq-Horváth-Zakoïan 2011): r_t² − v̄ = ((1 − β L)/(1 − P L))(r_t² − s_t),
        // requiring SE(ln v̄) ≤ 2 · PARAM_SE_CUT = 1 / Φ⁻¹(0.9995) (99.9% CI
        // for v̄ within a factor of e on either side). `u2_sum / w_sum` already
        // reflects the empirical fourth moment, so `n_kish` uses unscaled `scale`.
        let (om, a, b) = (theta[0], theta[1], theta[2]);
        let se_a = fisher_se(eval_h, 2, se_scale, 0);
        let se_b = fisher_se(eval_h, 2, se_scale, 1);
        let se_p = fisher_lin_se(eval_h, 2, se_scale, &[1.0, 1.0]);
        let mean_rev = 1.0 - a - b;
        if !(a > 0.0
            && mean_rev > 0.0
            && se_a <= param_cut
            && se_b <= param_cut
            && se_a <= fb_cut * a
            && (on_margin(mean_rev) || se_p <= omega_cut * mean_rev))
        {
            return false;
        }
        let v = om / mean_rev;
        if !(v > 0.0 && v.is_finite()) {
            return false;
        }
        let inv_v = 1.0 / v;
        let mut filter = Filter::new(vol, 3, 0, bc);
        let mut dl = [0.0; 3];
        let (mut w_sum, mut u2_sum) = (0.0, 0.0);
        for r in rows {
            let (y, w) = (r[0], r[1]);
            let s = filter.predict(vol, &theta[..3], &[], &mut dl, 0.0);
            if !(s > 0.0 && s.is_finite()) {
                return false;
            }
            let diff = (y * y) * inv_v - s * inv_v;
            w_sum += w;
            u2_sum += w * diff * diff;
            filter.push(vol, y, s, &dl);
        }
        let n_kish = scale * w_sum;
        if !(n_kish > 0.0 && n_kish.is_finite() && u2_sum.is_finite()) {
            return false;
        }
        let rel_u2 = (u2_sum / w_sum).max(2.0);
        let se_ln_v = ((1.0 - b) / mean_rev) * (rel_u2 / n_kish).sqrt();
        return se_ln_v.is_finite() && se_ln_v <= 2.0 * PARAM_SE_CUT;
    }
    if q == 0 {
        let feedback = match vol {
            GarchVol::Garch | GarchVol::Egarch => theta[1] > 0.0,
            GarchVol::Gjr => theta[1] + 0.5 * theta[2] > 0.0,
            GarchVol::Figarch => true,
        };
        if !feedback {
            return false;
        }
    }
    let check_vol = |h: &[f64], p: usize| -> bool {
        let dyn_ok = match vol {
            GarchVol::Garch => {
                fisher_se(h, p, se_scale, 1) <= param_cut
                    && fisher_se(h, p, se_scale, 2) <= param_cut
            }
            GarchVol::Gjr => {
                fisher_se(h, p, se_scale, 1) <= param_cut
                    && fisher_se(h, p, se_scale, 2) <= param_cut
                    && fisher_se(h, p, se_scale, 3) <= param_cut
            }
            GarchVol::Egarch => {
                fisher_se(h, p, se_scale, 1) <= param_cut
                    && 0.5 * fisher_se(h, p, se_scale, 2) <= param_cut
                    && fisher_se(h, p, se_scale, 3) <= param_cut
            }
            GarchVol::Figarch => fisher_se(h, p, se_scale, 2) <= param_cut,
        };
        if !dyn_ok {
            return false;
        }
        // Without exogenous inputs, hold GARCH and GJR away from the
        // non-stationary IGARCH boundary (ω = 0, P = 1) and the zero-feedback
        // ridge (α = 0 / α + γ/2 = 0); for adaptive RPEM starts, also require
        // EGARCH's shock feedback `α` and log-variance mean reversion `1 − β`
        // to clear the same relative-SE handoff cuts.
        if q == 0 && matches!(vol, GarchVol::Garch | GarchVol::Gjr) {
            let om = theta[0];
            let se_om = fisher_se(h, p, se_scale, 0);
            if !om.is_finite()
                || om <= 0.0
                || !se_om.is_finite()
                || (!on_floor(om) && se_om > omega_cut * om)
            {
                return false;
            }
            let mut cf = vec![0.0; p];
            let mut cp = vec![0.0; p];
            let (fb, pers) = if vol == GarchVol::Garch {
                cf[1] = 1.0;
                cp[1] = 1.0;
                cp[2] = 1.0;
                (theta[1], theta[1] + theta[2])
            } else {
                cf[1] = 1.0;
                cf[2] = 0.5;
                cp[1] = 1.0;
                cp[2] = 0.5;
                cp[3] = 1.0;
                (
                    theta[1] + 0.5 * theta[2],
                    theta[1] + 0.5 * theta[2] + theta[3],
                )
            };
            let se_fb = fisher_lin_se(h, p, se_scale, &cf);
            if !fb.is_finite() || fb <= 0.0 || !se_fb.is_finite() || se_fb > fb_cut * fb {
                return false;
            }
            let mean_rev = 1.0 - pers;
            let se_p = fisher_lin_se(h, p, se_scale, &cp);
            if !mean_rev.is_finite()
                || mean_rev <= 0.0
                || !se_p.is_finite()
                || (!on_margin(mean_rev) && se_p > mr_cut * mean_rev)
            {
                return false;
            }
        } else if adaptive && q == 0 && vol == GarchVol::Egarch {
            let fb = theta[1];
            let se_fb = fisher_se(h, p, se_scale, 1);
            if !fb.is_finite() || fb <= 0.0 || !se_fb.is_finite() || se_fb > fb_cut * fb {
                return false;
            }
            let mean_rev = 1.0 - theta[3];
            let se_b = fisher_se(h, p, se_scale, 3);
            if !mean_rev.is_finite()
                || mean_rev <= 0.0
                || !se_b.is_finite()
                || (!on_margin(mean_rev) && se_b > mr_cut * mean_rev)
            {
                return false;
            }
        }
        true
    };
    match dist {
        GarchDist::Normal => check_vol(eval_h, k),
        GarchDist::T | GarchDist::Skewt => {
            let Some(h_exp) = student_t_expected_info(vol, k, q, rows, xs, bc, theta) else {
                return false;
            };
            let nu = theta[k];
            let se_u = (2.0 / (nu * nu)) * fisher_se(&h_exp, k + 1, scale, k);
            if !(check_vol(&h_exp, k + 1) && se_u <= shape_cut) {
                return false;
            }
            if dist == GarchDist::Skewt {
                let se_lam = fisher_se(eval_h, k + 2, scale, k + 1);
                if !se_lam.is_finite() || 0.5 * se_lam > shape_cut {
                    return false;
                }
            }
            true
        }
    }
}

/// Whether the `j`-th try's rows identify its process: its
/// likelihood-ratio statistic at least [`lr_cut`] (not a number does not).
pub(super) fn identified(vol: GarchVol, q: usize, lr: f64, j: u32) -> bool {
    lr >= lr_cut(vol, q, j)
}

/// The floor of the relative pivot rule ([`pivots_clear`]) the start's
/// information is read under, as `hawkes` reads its `G`: a pivot of the
/// information in the variance equation's parameters, scaled to a unit
/// diagonal, at or under `10⁻¹⁰` of its largest diagonal entry (a condition
/// number over `10¹⁰`) leaves the inputs not identified. An input constant
/// over the start's rows is collinear with `ω` (its sensitivity is the same
/// recursion driven by a constant, so it is `x` times `ω`'s), and two
/// inputs that move together are collinear with each other. Exactly
/// collinear, the pivot is the rounding's (`10⁻¹⁶` to `10⁻¹⁵` over 2,000
/// rows); the floor sits five orders above that.
pub(super) const PIVOT_FLOOR: f64 = 1e-10;

/// `h`'s leading `k × k` block (of `p × p`, row-major) scaled to a unit
/// diagonal, each parameter read in its own unit; `None` where a diagonal
/// entry is not positive and finite.
fn unit_diagonal(h: &[f64], p: usize, k: usize) -> Option<Vec<f64>> {
    let d: Vec<f64> = (0..k).map(|i| h[i * p + i]).collect();
    if !d.iter().all(|v| *v > 0.0 && v.is_finite()) {
        return None;
    }
    let mut c = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            // The product of two entries can leave the doubles where neither
            // does: `ω`'s goes as the weight over the variance squared.
            let dd = d[i] * d[j];
            let unit = if dd.is_normal() {
                dd.sqrt()
            } else {
                d[i].sqrt() * d[j].sqrt()
            };
            c[i * k + j] = h[i * p + j] / unit;
        }
    }
    Some(c)
}

/// Whether the start's information in its first `k` parameters, `h` of
/// `p × p` (row-major), scaled to a unit diagonal, fails the relative pivot
/// rule at [`PIVOT_FLOOR`], or has a diagonal entry that is not positive.
/// Each parameter is read in its own unit, so the units of the returns and
/// of each input decide nothing.
pub(super) fn collinear(h: &[f64], p: usize, k: usize) -> bool {
    unit_diagonal(h, p, k).is_none_or(|c| !pivots_clear(&c, k, PIVOT_FLOOR))
}

/// `Σw / Σw²` over the buffer: the factor that takes its weighted
/// log-likelihood to the scale of Kish's count of rows, `(Σw)²/Σw²`, so a
/// statistic read from it does not move when every weight is scaled, and
/// at unit weights is the plain one. A weighted score's variance is `Σw²`
/// times a row's, not `Σw`, so this is the factor under which twice the
/// gain is χ² under the null.
pub(super) fn kish_scale(rows: &[[f64; 2]]) -> f64 {
    let (w, w2) = rows
        .iter()
        .fold((0.0, 0.0), |(a, b), r| (a + r[1], b + r[1] * r[1]));
    w / w2
}

/// The start's fit: the full `θ` (with the shape for a t); whether it is one
/// to step from -- at its optimum by the Newton decrement inside the
/// process's set, which an optimum on a face of the set meets as one inside
/// it does, and its null's fit at its own ([`Null`]); and its
/// likelihood-ratio statistic against constant variance, `2 (f − f₀)` at
/// Kish's scale.
pub(super) struct StartFit {
    pub theta: Vec<f64>,
    pub sound: bool,
    pub lr: f64,
    /// Inputs the start's rows do not tell apart from `ω` or from each
    /// other ([`collinear`]); false without inputs.
    pub collinear: bool,
    /// FIGARCH's asymptotic standard error of `d` at Kish's count
    /// ([`figarch_d_se`]); `None` for the other processes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub d_se: Option<f64>,
    /// Whether the start's dimensionless dynamics (and shape, for a t /
    /// skewed t) are localized inside their domains at `α = 0.001`
    /// ([`localized`], [`fisher_cov`]).
    pub se_ok: bool,
    /// Gaussian QML likelihood-ratio factor `max(c_z, c_satt)` dividing `lr`
    /// (`1.0` for `dist = "t"` and `"skewt"`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub lr_scale: f64,
    /// Gaussian QML fitted standardized-residual kurtosis factor
    /// `c_z = max(1, (κ̂_z − 1) / 2)` scaling expected-Fisher gate SEs by `√c_z`
    /// (`1.0` for `dist = "t"` and `"skewt"`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub qml_scale: f64,
}

impl StartFit {
    /// `in_set` gives the decrement inside the set
    /// ([`super::optim::decrement_in`]), read only where the fit's own
    /// decrement, which is never less, is past the cut.
    pub(super) fn of(
        fit: Fit,
        theta: Vec<f64>,
        in_set: &dyn Fn(&Fit) -> f64,
        null: Null,
        scale: f64,
    ) -> Self {
        // the null's soundness as the alternative's: a statistic read from
        // a null short of its optimum is not stepped from
        let sound = null.sound
            && (fit.decrement * scale <= SOUND_DECREMENT
                || in_set(&fit) * scale <= SOUND_DECREMENT);
        Self {
            theta,
            sound,
            lr: 2.0 * (fit.f - null.f) * scale,
            collinear: false,
            d_se: None,
            se_ok: true,
            lr_scale: 1.0,
            qml_scale: 1.0,
        }
    }
}

/// A point onto `set` in the metric `m`: the step a decrement inside the set
/// reads ([`super::optim::decrement_in`]). The set is the process's, with a
/// t's shape held to its range (`ν` in `[NU_LO, NU_HI]`, `λ` within
/// `LAM_LIM`) beside it ([`with_shape`]); a point the metric leaves a hair
/// outside by rounding is pushed back in the Euclidean metric.
fn in_metric(set: &HalfSpaces, x: &[f64], m: &[f64]) -> Vec<f64> {
    let y = set.project_metric(x, m).unwrap_or_else(|| set.project(x));
    if set.holds(&y, 1e-12) {
        y
    } else {
        set.project(&y)
    }
}

/// `set` over a form's process, widened by `m` shape coordinates held to
/// their range, the box [`clip_shape`] clips to.
fn with_shape(set: &HalfSpaces, m: usize) -> HalfSpaces {
    let n = set.n + m;
    let mut a = Vec::with_capacity((set.b.len() + 2 * m) * n);
    for row in set.a.chunks(set.n) {
        a.extend_from_slice(row);
        a.extend(std::iter::repeat_n(0.0, m));
    }
    let mut b = set.b.clone();
    let range = [(NU_LO, NU_HI), (-LAM_LIM, LAM_LIM)];
    for (j, &(lo, hi)) in range.iter().enumerate().take(m) {
        for (sign, bound) in [(1.0, lo), (-1.0, -hi)] {
            let mut row = vec![0.0; n];
            row[set.n + j] = sign;
            a.extend(row);
            b.push(bound);
        }
    }
    HalfSpaces { a, b, n }
}

/// The null model's fit: its maximized log-likelihood, and whether it is at
/// its optimum by the same rule the alternative's is held to
/// ([`SOUND_DECREMENT`] at Kish's count, inside the null's own set). A null
/// stopped short understates `f₀` and overstates the likelihood-ratio
/// statistic, the direction that would start a fit on a difference the
/// optimizer left (review 584, M3-9).
#[derive(Debug, Clone, Copy)]
pub(super) struct Null {
    pub f: f64,
    pub sound: bool,
}

/// The buffer's log-likelihood under constant variance, maximized: the
/// normal's at the mean square `v`, `−½ Σw (ln 2π + ln v + 1)`, in closed
/// form, an optimum by construction; with a t, over the variance and the
/// shape, by [`maximize`] from `v` and the start's shapes, at its optimum
/// where its decrement inside `ω ≥ floor` and the shape's range is at most
/// [`SOUND_DECREMENT`] at Kish's count (`scale`). Not a number where no
/// point has a finite likelihood.
fn constant_variance(
    dist: GarchDist,
    rows: &[[f64; 2]],
    bc: f64,
    v: f64,
    floor: f64,
    scale: f64,
) -> Null {
    let m = dist.shape_len();
    if m == 0 {
        let w: f64 = rows.iter().map(|r| r[1]).sum();
        return Null {
            f: -0.5 * w * (LN_2PI + math::ln(v) + 1.0),
            sound: true,
        };
    }
    // GARCH(1,1) at α = β = 0: every row's variance is ω
    let q = 1 + m;
    let obj = |x: &[f64], grad: bool| {
        let mut th = vec![x[0], 0.0, 0.0];
        th.extend_from_slice(&x[1..]);
        let full = likelihood(GarchVol::Garch, dist, 3, 0, rows, &[], bc, &th, grad);
        if !full.f.is_finite() {
            return Eval::bad(q);
        }
        let at = |i: usize| if i == 0 { 0 } else { i + 2 };
        let mut e = Eval {
            f: full.f,
            g: (0..q).map(|i| full.g[at(i)]).collect(),
            h: vec![0.0; q * q],
        };
        for i in 0..q {
            for j in 0..q {
                e.h[i * q + j] = full.h[at(i) * (3 + m) + at(j)];
            }
        }
        e
    };
    let proj = |x: &[f64]| {
        let mut y = x.to_vec();
        y[0] = y[0].max(floor);
        clip_shape(&mut y[1..]);
        y
    };
    let grid: Vec<Vec<f64>> = start_shapes(dist)
        .iter()
        .map(|s| std::iter::once(v).chain(s[..m].iter().copied()).collect())
        .collect();
    let mut units = vec![1.0; q];
    units[0] = v;
    let set = with_shape(
        &HalfSpaces {
            a: vec![1.0],
            b: vec![floor],
            n: 1,
        },
        m,
    );
    let Some(fit) = maximize(&obj, &proj, &grid, &units, Some(&set)) else {
        return Null {
            f: f64::NAN,
            sound: false,
        };
    };
    let sound = fit.decrement * scale <= SOUND_DECREMENT
        || decrement_in(&obj, &fit.theta, &units, &|x, mm| in_metric(&set, x, mm)) * scale
            <= SOUND_DECREMENT;
    Null { f: fit.f, sound }
}

/// The shapes the start's grid tries for a t: `ν` 5 and 10, and `(ν, λ) =
/// (7, −0.2)` for a skewed t.
fn start_shapes(dist: GarchDist) -> &'static [[f64; 2]] {
    match dist {
        GarchDist::Normal => &[],
        GarchDist::T => &[[5.0, 0.0], [10.0, 0.0]],
        GarchDist::Skewt => &[[5.0, 0.0], [10.0, 0.0], [7.0, -0.2]],
    }
}

/// The fit of the buffer for a form, the variance level at `v` (the
/// buffer's weighted mean square). `None` when no grid point has a finite
/// likelihood.
/// `xs` holds the rows' inputs, `xs.len() / rows.len()` a row.
#[allow(clippy::too_many_arguments)]
pub(super) fn fit(
    vol: GarchVol,
    dist: GarchDist,
    targeted: bool,
    adaptive: bool,
    trunc: usize,
    rows: &[[f64; 2]],
    xs: &[f64],
    bc: f64,
    v: f64,
) -> Option<StartFit> {
    let q = xs.len().checked_div(rows.len()).unwrap_or(0);
    let floor = OMEGA_FLOOR_FRAC * v;
    let scale = kish_scale(rows);
    let f0 = constant_variance(dist, rows, bc, v, floor, scale);
    if targeted {
        // the variance-targeted GARCH(1,1): (α, β), ω = v (1 − α − β)
        let grid: Vec<Vec<f64>> = [0.01, 0.05, 0.1, 0.2]
            .iter()
            .flat_map(|&a| [0.5, 0.7, 0.9, 0.98].map(|p| vec![a, p - a]))
            .collect();
        let obj = |x: &[f64], g: bool| self::targeted(vol, rows, bc, v, &[1.0, 1.0], x, g);
        let set = ab_set();
        let proj = |x: &[f64]| set.project(x);
        let fit = maximize(&obj, &proj, &grid, &[1.0, 1.0], Some(&set))?;
        let (a, b) = (fit.theta[0], fit.theta[1]);
        let in_set =
            |f: &Fit| decrement_in(&obj, &f.theta, &[1.0, 1.0], &|x, m| in_metric(&set, x, m));
        let theta = vec![v * (1.0 - a - b), a, b];
        let mut got = StartFit::of(fit, theta, &in_set, f0, scale);
        let (info, qml_scale, j_kish) =
            self::targeted_eval(vol, rows, bc, v, &[1.0, 1.0], &[a, b], true, scale);
        let qml_scale = if info.f.is_finite() { qml_scale } else { 1.0 };
        let lr_scale = if info.f.is_finite() {
            qml_scale.max(kent_satterthwaite_scale(&info.h, &j_kish, 2, 0, scale))
        } else {
            1.0
        };
        got.lr_scale = lr_scale;
        got.qml_scale = qml_scale;
        got.lr /= lr_scale;
        got.se_ok = info.f.is_finite()
            && params_se_identified(
                vol,
                dist,
                true,
                adaptive,
                3,
                0,
                rows,
                &[],
                bc,
                &got.theta,
                &info.h,
                scale,
                qml_scale,
                floor,
            );
        return Some(got);
    }
    match vol {
        GarchVol::Egarch => {
            let k = 4 + q;
            let set = set_of(vol, q, 0.0);
            let lv = math::ln(v);
            let mut grid = Vec::new();
            for a in [0.05, 0.1, 0.2] {
                for g in [-0.1, 0.0] {
                    for b in [0.8, 0.95, 0.98] {
                        grid.push(vec![lv * (1.0 - b), a, g, b]);
                    }
                }
            }
            let (grid, units) = with_inputs(vol, grid, &[1.0; 4], rows, xs, q);
            let obj = |x: &[f64], g: bool| {
                if !egarch_start_admits(x, rows, xs, q, bc) {
                    return Eval::bad(k);
                }
                likelihood(vol, dist, k, q, rows, xs, bc, x, g)
            };
            let proj = |x: &[f64]| set.project(x);
            let fit = maximize(&obj, &proj, &grid, &units, Some(&set))?;
            let in_set =
                |f: &Fit| decrement_in(&obj, &f.theta, &units, &|x, m| in_metric(&set, x, m));
            let theta = fit.theta.clone();
            let mut got = StartFit::of(fit, theta, &in_set, f0, scale);
            let (info, qml_scale, j_kish) =
                likelihood_eval(vol, dist, k, q, rows, xs, bc, &got.theta, true, scale);
            let qml_scale = if info.f.is_finite() { qml_scale } else { 1.0 };
            let lr_scale = if info.f.is_finite() {
                qml_scale.max(kent_satterthwaite_scale(&info.h, &j_kish, k, 1, scale))
            } else {
                1.0
            };
            got.lr_scale = lr_scale;
            got.qml_scale = qml_scale;
            got.lr /= lr_scale;
            got.collinear =
                q > 0 && (!info.f.is_finite() || collinear(&info.h, got.theta.len(), k));
            got.se_ok = info.f.is_finite()
                && params_se_identified(
                    vol, dist, false, adaptive, k, q, rows, xs, bc, &got.theta, &info.h, scale,
                    qml_scale, floor,
                );
            Some(got)
        }
        GarchVol::Figarch => {
            let set = figarch_set(floor);
            let mut grid = Vec::new();
            for d in [0.2, 0.5, 0.7] {
                for pr in [0.2, 0.5, 0.8] {
                    let phi = (1.0 - d) / 2.0 * pr;
                    for br in [0.1, 0.5, 0.9] {
                        let beta = (d + phi) * br;
                        let mut sum = 0.0;
                        figarch_weights(&[0.0, phi, d, beta], trunc, false, |_, l, _, _, _| {
                            sum += l
                        });
                        grid.push(vec![(1.0 - beta) * v * (1.0 - sum), phi, d, beta]);
                    }
                }
            }
            let obj = |x: &[f64], g: bool| figarch_likelihood(rows, bc, trunc, x, g);
            let proj = |x: &[f64]| set.project(x);
            let units = [v, 1.0, 1.0, 1.0];
            let fit = maximize(&obj, &proj, &grid, &units, Some(&set))?;
            let in_set =
                |f: &Fit| decrement_in(&obj, &f.theta, &units, &|x, m| in_metric(&set, x, m));
            let theta = fit.theta.clone();
            let mut got = StartFit::of(fit, theta, &in_set, f0, scale);
            let (info, qml_scale, j_kish) =
                figarch_likelihood_eval(rows, bc, trunc, &got.theta, true, scale);
            let qml_scale = if info.f.is_finite() { qml_scale } else { 1.0 };
            let lr_scale = if info.f.is_finite() {
                qml_scale.max(kent_satterthwaite_scale(&info.h, &j_kish, 4, 1, scale))
            } else {
                1.0
            };
            let se_scale = scale / qml_scale;
            got.lr_scale = lr_scale;
            got.qml_scale = qml_scale;
            got.lr /= lr_scale;
            let (se_d, se_om, se_phi, se_beta) = if info.f.is_finite() {
                (
                    figarch_d_se(&info.h, se_scale),
                    fisher_se(&info.h, 4, se_scale, 0),
                    fisher_se(&info.h, 4, se_scale, 1),
                    fisher_se(&info.h, 4, se_scale, 3),
                )
            } else {
                (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY)
            };
            let om = got.theta[0];
            // `ω` on its floor: a bound the set holds at every step, no
            // Wald test of it (review 584, M3-2)
            let on_floor = om <= floor * (1.0 + 1e-9);
            got.d_se = Some(se_d);
            got.se_ok = if adaptive {
                se_d <= ADAPTIVE_PARAM_SE_CUT
                    && se_phi <= PARAM_SE_CUT
                    && se_beta <= PARAM_SE_CUT
                    && om.is_finite()
                    && om > 0.0
                    && (on_floor || se_om <= ADAPTIVE_MEAN_REV_REL_SE_CUT * om)
            } else {
                figarch_d_identified(se_d)
                    && om.is_finite()
                    && om > 0.0
                    && (on_floor || se_om <= OMEGA_REL_SE_CUT * om)
            };
            Some(got)
        }
        _ => {
            // GARCH and GJR, normal or with a t: every parameter free
            let gjr = vol == GarchVol::Gjr;
            let vk = if gjr { 4 } else { 3 };
            let k = vk + q;
            let set = set_of(vol, q, floor);
            let shapes = start_shapes(dist);
            let m = dist.shape_len();
            let mut grid = Vec::new();
            let mut head = vec![1.0; vk];
            head[0] = v;
            let (with, units_k) = with_inputs(vol, garch_grid(gjr, v), &head, rows, xs, q);
            for th in with {
                if m == 0 {
                    grid.push(th);
                } else {
                    for s in shapes {
                        let mut x = th.clone();
                        x.extend_from_slice(&s[..m]);
                        grid.push(x);
                    }
                }
            }
            let obj = |x: &[f64], g: bool| likelihood(vol, dist, k, q, rows, xs, bc, x, g);
            let proj = |x: &[f64]| {
                let mut out = set.project(&x[..k]);
                let mut shape = x[k..].to_vec();
                if m > 0 {
                    clip_shape(&mut shape);
                }
                out.extend(shape);
                out
            };
            let mut units = units_k;
            units.resize(k + m, 1.0);
            let full = with_shape(&set, m);
            let fit = maximize(&obj, &proj, &grid, &units, Some(&full))?;
            let in_set =
                |f: &Fit| decrement_in(&obj, &f.theta, &units, &|x, mm| in_metric(&full, x, mm));
            let theta = fit.theta.clone();
            let mut got = StartFit::of(fit, theta, &in_set, f0, scale);
            let (info, qml_scale, j_kish) =
                likelihood_eval(vol, dist, k, q, rows, xs, bc, &got.theta, true, scale);
            let qml_scale = if dist == GarchDist::Normal && info.f.is_finite() {
                qml_scale
            } else {
                1.0
            };
            let lr_scale = if dist == GarchDist::Normal && info.f.is_finite() {
                qml_scale.max(kent_satterthwaite_scale(&info.h, &j_kish, k, 1, scale))
            } else {
                1.0
            };
            got.lr_scale = lr_scale;
            got.qml_scale = qml_scale;
            if dist == GarchDist::Normal {
                got.lr /= lr_scale;
            }
            got.collinear =
                q > 0 && (!info.f.is_finite() || collinear(&info.h, got.theta.len(), k));
            got.se_ok = info.f.is_finite()
                && params_se_identified(
                    vol, dist, false, adaptive, k, q, rows, xs, bc, &got.theta, &info.h, scale,
                    qml_scale, floor,
                );
            Some(got)
        }
    }
}

/// The start's grid with `q` inputs: each point with every `π` at 0, and
/// beside it one with a share of the level moved onto the inputs, half of
/// `ω` under GARCH and GJR (`π_i x̄_i = ω/(2q)`, where `x̄_i`, the weighted
/// mean of the input over the rows, is above 0), and `0.05` of the
/// log-variance under EGARCH (`π_i x̄_i = 0.05/q`, `x̄_i` the mean of `|x|`).
/// With the parameters' units, `head` the process's: an input's is the
/// level over its mean, as `ω`'s is the level. Without inputs, the grid
/// and the units as they are.
fn with_inputs(
    vol: GarchVol,
    grid: Vec<Vec<f64>>,
    head: &[f64],
    rows: &[[f64; 2]],
    xs: &[f64],
    q: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut units = head.to_vec();
    if q == 0 {
        return (grid, units);
    }
    let egarch = vol == GarchVol::Egarch;
    let wsum: f64 = rows.iter().map(|r| r[1]).sum();
    let mean: Vec<f64> = (0..q)
        .map(|i| {
            rows.iter()
                .enumerate()
                .map(|(t, r)| r[1] * xs[t * q + i].abs())
                .sum::<f64>()
                / wsum
        })
        .collect();
    let level = if egarch { 1.0 } else { head[0] };
    units.extend(mean.iter().map(|m| {
        if *m > 0.0 && m.is_finite() {
            level / m
        } else {
            level
        }
    }));
    let mut out = Vec::with_capacity(2 * grid.len());
    for th in grid {
        let mut zero = th.clone();
        zero.extend(std::iter::repeat_n(0.0, q));
        out.push(zero);
        let share = if egarch { 0.05 } else { 0.5 * th[0] };
        if mean.iter().all(|m| *m > 0.0 && m.is_finite()) {
            let mut moved = th;
            moved[0] -= share;
            moved.extend(mean.iter().map(|m| share / (q as f64 * m)));
            out.push(moved);
        }
    }
    (out, units)
}

#[cfg(test)]
mod fit_mutant_tests {
    use super::*;

    #[test]
    fn fisher_lin_se_withholds_zero_variance() {
        // Zero contrast vector gives `c^T H^{-1} c == 0.0`: must return `+inf`,
        // not `0.0` (`v > 0.0`, not `>= 0.0`).
        assert!(fisher_lin_se(&[1.0], 1, 1.0, &[0.0]).is_infinite());
    }
}

#[cfg(test)]
#[path = "fit_tests_o.rs"]
mod tests_o;

#[cfg(test)]
#[path = "start_units_tests.rs"]
mod start_units_tests;

#[cfg(test)]
#[path = "start_d_tests.rs"]
mod start_d_tests;

#[cfg(test)]
#[path = "start_probe_tests.rs"]
mod start_probe_tests;

#[cfg(test)]
#[path = "unit_diagonal_tests.rs"]
mod unit_diagonal_tests;

#[cfg(test)]
#[path = "held_weight_tests.rs"]
mod held_weight_tests;

#[cfg(test)]
#[path = "d_error_zero_tests.rs"]
mod d_error_zero_tests;
