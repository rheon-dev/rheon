//! The Kalman filter of [`super::DynamicFactor`] at given parameters, its
//! observation collapsed to the factors' `r` dimensions (Jungbacker and
//! Koopman 2015): a row of `n` series updates the state through the `r x r`
//! information `C = Λ_Oᵀ H_O⁻¹ Λ_O` and the `r`-vector `u = Λ_Oᵀ H_O⁻¹ v`
//! of the series `O` it observes, never an `n x n` matrix.
//!
//! The state is `α_t = [f_t, f_{t−1}, …, f_{t−p}]`, `m = r (p + 1)`: one
//! lag beyond the VAR's `p`, so that the factors' lag-one cross moment the
//! transition's M-step reads is a block of the filtered covariance itself.
//! Its transition is the companion `T` (`f_t = A [f_{t−1}; …; f_{t−p}] +
//! η_t`, the rest shifted down one block) and the factors' innovation
//! covariance is the identity (statsmodels' `DynamicFactor` identifies the
//! factors the same way).
//!
//! The row's log-density, which only the start reads, takes its logarithms
//! from the pure-Rust `libm` crate: the start's EM stops where the
//! log-likelihood moves by under a fraction of itself and its test accepts at
//! a level, comparisons at the rounding that decide a discrete
//! outcome, so a last-bit difference between platforms' `ln` could stop EM
//! an iteration apart or start the model a row apart. The online rows form no
//! density and call no logarithm.

use super::lin;

/// The model's dimensions: `n` series, `r` factors, `p` lags, the state's
/// `m = r (p + 1)`, and `q = r + 1` with an intercept (`[1, f]`), `r`
/// without.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub n: usize,
    pub r: usize,
    pub p: usize,
    pub m: usize,
    pub q: usize,
    pub intercept: bool,
}

impl Shape {
    pub fn new(n: usize, r: usize, p: usize, intercept: bool) -> Self {
        Self {
            n,
            r,
            p,
            m: r * (p + 1),
            q: r + usize::from(intercept),
            intercept,
        }
    }

    /// The VAR's regressors, `r p`.
    pub fn rp(&self) -> usize {
        self.r * self.p
    }
}

/// The parameters the filter runs at: loadings `Λ` (`n x r`, row-major),
/// intercepts `μ` (`n`, zeros without an intercept), the idiosyncratic
/// variances `σ²` (`n`) and the factors' VAR `A = [A_1, …, A_p]` (`r x r
/// p`, row-major).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Params {
    pub lam: Vec<f64>,
    pub mu: Vec<f64>,
    pub s2: Vec<f64>,
    pub tr: Vec<f64>,
}

impl Params {
    pub fn shaped(&self, s: &Shape) -> bool {
        self.lam.len() == s.n * s.r
            && self.mu.len() == s.n
            && self.s2.len() == s.n
            && self.tr.len() == s.r * s.rp()
    }
}

/// The filter's working space, kept by the thread between rows and no part
/// of the state.
#[derive(Debug, Clone, Default)]
pub struct Work {
    pub a_pred: Vec<f64>,
    pub p_pred: Vec<f64>,
    tp: Vec<f64>,
    c: Vec<f64>,
    u: Vec<f64>,
    l: Vec<f64>,
    pinv: Vec<f64>,
    s: Vec<f64>,
    sinv: Vec<f64>,
    g: Vec<f64>,
    d: Vec<f64>,
    gd: Vec<f64>,
    gsu: Vec<f64>,
    pff: Vec<f64>,
    pcol: Vec<f64>,
    su: Vec<f64>,
}

/// `T a`: the factors' VAR on the first `r p` coordinates, then the shift.
pub fn transit_mean(s: &Shape, tr: &[f64], a: &[f64], out: &mut Vec<f64>) {
    let (r, rp, m) = (s.r, s.rp(), s.m);
    out.clear();
    out.resize(m, 0.0);
    for i in 0..r {
        out[i] = (0..rp).map(|j| tr[i * rp + j] * a[j]).sum();
    }
    out[r..m].copy_from_slice(&a[..rp]);
}

/// `T P Tᵀ + Q`, `Q` the identity on the first block.
pub fn transit_cov(s: &Shape, tr: &[f64], p: &[f64], tp: &mut Vec<f64>, out: &mut Vec<f64>) {
    let (r, rp, m) = (s.r, s.rp(), s.m);
    // `B = T P`: rows `0..r` are `A P[0..rp, :]`, the rest `P[0..rp, :]`.
    tp.clear();
    tp.resize(m * m, 0.0);
    for i in 0..r {
        for k in 0..rp {
            let v = tr[i * rp + k];
            if v == 0.0 {
                continue;
            }
            for j in 0..m {
                tp[i * m + j] += v * p[k * m + j];
            }
        }
    }
    tp[r * m..].copy_from_slice(&p[..rp * m]);
    // `B Tᵀ`: columns `0..r` are `B[:, 0..rp] Aᵀ`, the rest `B[:, 0..rp]`.
    out.clear();
    out.resize(m * m, 0.0);
    for i in 0..m {
        for j in 0..r {
            out[i * m + j] = (0..rp).map(|k| tp[i * m + k] * tr[j * rp + k]).sum();
        }
        for j in r..m {
            out[i * m + j] = tp[i * m + j - r];
        }
    }
    for j in 0..r {
        out[j * m + j] += 1.0;
    }
    lin::symmetrize(out, m);
}

/// The time update into `w.a_pred`, `w.p_pred`.
pub fn predict(s: &Shape, prm: &Params, a: &[f64], p: &[f64], w: &mut Work) {
    transit_mean(s, &prm.tr, a, &mut w.a_pred);
    let mut out = std::mem::take(&mut w.p_pred);
    transit_cov(s, &prm.tr, p, &mut w.tp, &mut out);
    w.p_pred = out;
}

/// Each series' prediction from the predicted state: `ŷ_i = μ_i + λ_iᵀ
/// a⁻_f`.
pub fn forecast(s: &Shape, prm: &Params, a_pred: &[f64], out: &mut [f64]) {
    for (i, o) in out.iter_mut().enumerate().take(s.n) {
        let lam = &prm.lam[i * s.r..(i + 1) * s.r];
        *o = prm.mu[i] + lam.iter().zip(a_pred).map(|(l, f)| l * f).sum::<f64>();
    }
}

/// The measurement update of the predicted pair in `w` by the observed
/// series of `y` (NaN where a series is not observed), written into `a` and
/// `p`; with `density`, the row's Gaussian log-density of the observed
/// series given the rows before (0 without), `None` where the update could
/// not be formed (a covariance
/// not definite), when the state is left at the prediction. With no series
/// observed the state is the prediction and the density 0.
///
/// ```text
/// v = y_O − μ_O − Λ_O a⁻_f,   C = Λ_Oᵀ H_O⁻¹ Λ_O,   u = Λ_Oᵀ H_O⁻¹ v
/// S = P⁻_ff⁻¹ + C,            G = P⁻_{·f} P⁻_ff⁻¹
/// a = a⁻ + G S⁻¹ u,           P = P⁻ − G (P⁻_ff − S⁻¹) Gᵀ
/// log p = −½ (|O| ln 2π + Σ ln σ²_i + ln|P⁻_ff| + ln|S| + Σ v_i²/σ²_i − uᵀ S⁻¹ u)
/// ```
///
/// which is the update by the collapsed observation `C⁻¹ u` with noise `C⁻¹`
/// written without inverting `C`, singular where fewer than `r` series are
/// observed. `P⁻_ff ≥ I` (the innovation's identity), so its factor exists.
pub fn update(
    s: &Shape,
    prm: &Params,
    y: &[f64],
    w: &mut Work,
    a: &mut Vec<f64>,
    p: &mut Vec<f64>,
    density: bool,
) -> Option<f64> {
    let (n, r, m) = (s.n, s.r, s.m);
    a.clear();
    a.extend_from_slice(&w.a_pred);
    p.clear();
    p.extend_from_slice(&w.p_pred);
    w.c.clear();
    w.c.resize(r * r, 0.0);
    w.u.clear();
    w.u.resize(r, 0.0);
    let (mut n_obs, mut log_s2, mut quad) = (0usize, 0.0, 0.0);
    for (i, &yi) in y.iter().enumerate().take(n) {
        let s2 = prm.s2[i];
        if yi.is_nan() || !lin::gt(s2, 0.0) {
            continue;
        }
        let lam = &prm.lam[i * r..(i + 1) * r];
        let v = yi - prm.mu[i] - lam.iter().zip(&w.a_pred).map(|(l, f)| l * f).sum::<f64>();
        n_obs += 1;
        if density {
            log_s2 += libm::log(s2);
        }
        quad += v * v / s2;
        for j in 0..r {
            let lj = lam[j] / s2;
            w.u[j] += lj * v;
            for (c, l) in w.c[j * r..(j + 1) * r].iter_mut().zip(lam) {
                *c += lj * l;
            }
        }
    }
    if n_obs == 0 {
        return Some(0.0);
    }
    // P⁻_{·f}, m x r, its first block P⁻_ff.
    w.pcol.clear();
    for i in 0..m {
        w.pcol.extend_from_slice(&w.p_pred[i * m..i * m + r]);
    }
    w.pff.clear();
    w.pff.extend_from_slice(&w.pcol[..r * r]);
    if !lin::chol(&w.pff, r, &mut w.l) {
        return None;
    }
    let logdet_pff = if density {
        lin::chol_logdet(&w.l, r)
    } else {
        0.0
    };
    lin::chol_inverse(&w.l, r, &mut w.pinv);
    w.s.clear();
    w.s.extend(w.pinv.iter().zip(&w.c).map(|(a, b)| a + b));
    if !lin::chol(&w.s, r, &mut w.l) {
        return None;
    }
    let logdet_s = if density {
        lin::chol_logdet(&w.l, r)
    } else {
        0.0
    };
    lin::chol_inverse(&w.l, r, &mut w.sinv);
    // G = P⁻_{·f} P⁻_ff⁻¹, m x r.
    lin::mul(&w.pcol, &w.pinv, m, r, r, &mut w.g);
    // a += G S⁻¹ u.
    w.su.clone_from(&w.u);
    lin::chol_solve(&w.l, r, &mut w.su);
    lin::mul(&w.g, &w.su, m, r, 1, &mut w.gsu);
    for (ai, d) in a.iter_mut().zip(&w.gsu) {
        *ai += d;
    }
    let uq: f64 = w.u.iter().zip(&w.su).map(|(a, b)| a * b).sum();
    // Current-factor block: P_ff = S⁻¹ directly (avoids P⁻_ff − (P⁻_ff − S⁻¹) cancellation).
    for i in 0..r {
        for j in 0..r {
            p[i * m + j] = w.sinv[i * r + j];
        }
    }
    // Lag-by-current cross block: P_{lag,f} = G_lag S⁻¹ (and symmetric transpose).
    for i in r..m {
        for j in 0..r {
            let v: f64 = (0..r).map(|k| w.g[i * r + k] * w.sinv[k * r + j]).sum();
            p[i * m + j] = v;
            p[j * m + i] = v;
        }
    }
    // Lag-by-lag block: P_{lag,lag} −= G_lag (P⁻_ff − S⁻¹) G_lagᵀ.
    w.d.clear();
    w.d.extend(w.pff.iter().zip(&w.sinv).map(|(a, b)| a - b));
    lin::mul(&w.g, &w.d, m, r, r, &mut w.gd);
    for i in r..m {
        for j in r..m {
            let v: f64 = (0..r).map(|k| w.gd[i * r + k] * w.g[j * r + k]).sum();
            p[i * m + j] -= v;
        }
    }
    lin::symmetrize(p, m);
    if !density {
        return Some(0.0);
    }
    let ln2pi = libm::log(2.0 * std::f64::consts::PI);
    Some(-0.5 * (n_obs as f64 * ln2pi + log_s2 + logdet_pff + logdet_s + quad - uq))
}

/// Whether the VAR `tr` is stable, every root of its companion `T_c`
/// inside the unit circle: `T_c` squared until a power's Frobenius norm is
/// below 1, which bounds the spectral radius below 1 (`ρ ≤ ‖T_c^k‖^{1/k}`).
/// A power past `10¹⁵⁰`, or none below 1 by `T_c^{2^64}`, is not stable: a
/// unit root's powers stay at 1 or grow as a polynomial. A row's online
/// M-step reads it, so it is the cheap half of [`stationary`]'s doubling,
/// `log₂` of the roots' distance from the circle squarings of `r p` square.
pub fn stable(s: &Shape, tr: &[f64], mm: &mut Vec<f64>, t1: &mut Vec<f64>) -> bool {
    let (r, rp) = (s.r, s.rp());
    mm.clear();
    mm.resize(rp * rp, 0.0);
    for i in 0..r {
        mm[i * rp..(i + 1) * rp].copy_from_slice(&tr[i * rp..(i + 1) * rp]);
    }
    for i in r..rp {
        mm[i * rp + i - r] = 1.0;
    }
    for _ in 0..64 {
        let norm2: f64 = mm.iter().map(|v| v * v).sum();
        if !norm2.is_finite() || norm2 > 1e300 {
            return false;
        }
        if norm2 < 1.0 {
            return true;
        }
        lin::mul(mm, mm, rp, rp, rp, t1);
        std::mem::swap(mm, t1);
    }
    false
}

/// The stationary covariance of `α_t` under the VAR `tr` with identity
/// innovations: `X = T_c X T_cᵀ + Q` for the VAR's companion state `x_t =
/// [f_t … f_{t−p+1}]` by doubling (`X ← X + M X Mᵀ`, `M ← M²`), then `α_t`'s
/// own, `[[A X Aᵀ + I, A X], [X Aᵀ, X]]`. `None` for a VAR that is not
/// stationary: the doubling does not settle.
pub fn stationary(s: &Shape, tr: &[f64]) -> Option<Vec<f64>> {
    let (r, rp, m) = (s.r, s.rp(), s.m);
    // The companion `T_c` (rp x rp).
    let mut mm = vec![0.0; rp * rp];
    for i in 0..r {
        mm[i * rp..(i + 1) * rp].copy_from_slice(&tr[i * rp..(i + 1) * rp]);
    }
    for i in r..rp {
        mm[i * rp + i - r] = 1.0;
    }
    let mut x = vec![0.0; rp * rp];
    for j in 0..r {
        x[j * rp + j] = 1.0;
    }
    let (mut t1, mut t2) = (Vec::new(), Vec::new());
    let mut settled = false;
    for _ in 0..64 {
        lin::mul(&mm, &x, rp, rp, rp, &mut t1);
        lin::mul_t(&t1, &mm, rp, rp, rp, &mut t2);
        let scale = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let step = t2.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        // Each variance on its own scale. Both matrices are covariances, so
        // what a doubling adds between two of the state is no more than the
        // geometric mean of what it adds to each.
        settled = (0..rp).all(|i| t2[i * rp + i] <= 1e-17 * x[i * rp + i]);
        for (xi, d) in x.iter_mut().zip(&t2) {
            *xi += d;
        }
        if !scale.is_finite() || !step.is_finite() || scale > 1e150 {
            return None;
        }
        if settled {
            break;
        }
        lin::mul(&mm, &mm, rp, rp, rp, &mut t1);
        std::mem::swap(&mut mm, &mut t1);
    }
    if !settled {
        return None;
    }
    lin::symmetrize(&mut x, rp);
    // α's covariance from x_{t−1}'s: f_t = A x_{t−1} + η, the rest x_{t−1}.
    let mut ax = Vec::new();
    lin::mul(tr, &x, r, rp, rp, &mut ax);
    let mut axa = Vec::new();
    lin::mul_t(&ax, tr, r, rp, r, &mut axa);
    let mut out = vec![0.0; m * m];
    for i in 0..r {
        for j in 0..r {
            out[i * m + j] = axa[i * r + j] + if i == j { 1.0 } else { 0.0 };
        }
        for j in 0..rp {
            out[i * m + r + j] = ax[i * rp + j];
            out[(r + j) * m + i] = ax[i * rp + j];
        }
    }
    for i in 0..rp {
        for j in 0..rp {
            out[(r + i) * m + r + j] = x[i * rp + j];
        }
    }
    lin::symmetrize(&mut out, m);
    Some(out)
}

/// The covariance the filter starts from, and returns to at a break: the
/// stationary one, or for a VAR that is not stationary the identity, as if
/// every factor and lag started from one innovation.
pub fn start_cov(s: &Shape, tr: &[f64]) -> Vec<f64> {
    stationary(s, tr).unwrap_or_else(|| {
        let mut p = vec![0.0; s.m * s.m];
        for j in 0..s.m {
            p[j * s.m + j] = 1.0;
        }
        p
    })
}

#[cfg(test)]
mod stationary_tests;
