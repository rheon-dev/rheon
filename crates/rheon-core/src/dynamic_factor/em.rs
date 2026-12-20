//! The EM statistics of [`super::DynamicFactor`] and the M-step that reads
//! them: the decayed sums of the complete-data sufficient statistics, each
//! row's expectation taken under the parameters it was filtered at, and the
//! parameters that maximize the expected complete-data likelihood they
//! define.
//!
//! ```text
//! V   ← λ V + w                                   (aa's corner)
//! S   ← λ S + w E[z zᵀ],   z = [1, α_t]           ((m + 1)², aa)
//! V_i ← λ V_i + w,  Y_i ← λ Y_i + w y_i E[[1, f_t]],  Q_i ← λ Q_i + w y_i²   observed i
//! ```
//!
//! and the M-step, with `S_f`, `S_ff` the factors' sum and second moments
//! (the `f_t` row and block of `S`), `S_fx` and `S_xx` the blocks of `f_t`
//! against `x_t = [f_{t−1} … f_{t−p}]` and of `x_t` against itself, and
//! `ρ_i = V_i / V`:
//!
//! ```text
//! μ_i = Y_i,1 / V_i                                         the series' mean
//! c_i = Y_i,f − μ_i ρ_i S_f                                 Σ (y_i − μ_i) E[f_t]
//! λ_i = (ρ_i S_ff)⁻¹ c_i
//! σ²_i = (Q_i / V_i − μ_i²) − λ_i · c_i / V_i,   at least 10⁻⁸ of the series' variance
//! A   = S_fx S_xx⁻¹
//! Q   = (S_ff − A S_fxᵀ) / V,   C Cᵀ = Q,   then  λ_i ← Cᵀ λ_i,  A_l ← C⁻¹ A_l C
//! ```
//!
//! The last line is the parameter expansion (Liu, Rubin and Wu 1998): `Q`
//! estimated as if free and the factors rotated back to `Q = I`, an exact
//! change of coordinates that leaves the likelihood where it was. With `Q`
//! held at `I` instead, the factors' scale can move only through `Λ`, and EM
//! crept: on 8 series, 2 factors and 1,280 rows of independent series it
//! stopped by its tolerance 214 nats below the independent model the factor
//! model nests.
//!
//! The intercept is each series' mean, as `DynamicFactorMQ` takes it when
//! it standardizes, not estimated with the loadings: a regression on `[1,
//! f_t]` lets a persistent factor carry a level that the intercepts offset,
//! a ridge of the likelihood EM climbs along without end. Measured on the
//! same 8 series with factors, the joint form stopped with a factor at a
//! level near 10 and its VAR's root near 1, and the common component 5.5
//! times its own size from the true one.
//!
//! `S_f` and `S_ff` are the factors' moments over every row, scaled to
//! series `i`'s weight: one Gram for every series where each series' own
//! rows would keep `n` of them. It is exact for a series observed on every
//! row, and for one whose gaps are independent of the factors.

use super::filter::{Params, Shape};
use super::lin;
use serde::{Deserialize, Serialize};

/// The floor of an idiosyncratic variance, as a share of the series'
/// variance: EM drives the variance of a series the factors explain
/// exactly toward 0 (a Heywood case), where the filter would read the
/// series as exact and the next row's update would divide by it.
pub const VARIANCE_FLOOR: f64 = 1e-8;

/// The decayed sums the M-step reads.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Stats {
    /// `S`, `(m + 1)²`: the Gram of `[1, α_t]`, its corner the weight `V`.
    pub aa: Vec<f64>,
    /// `V_i`: each series' weight of the rows it was observed on.
    pub vi: Vec<f64>,
    /// `Y_i`, `n x q`: `y_i` against `[1, f_t]` (`f_t` alone without an
    /// intercept).
    pub yz: Vec<f64>,
    /// `Q_i`: `y_i²`.
    pub yy: Vec<f64>,
}

impl Stats {
    pub fn new(s: &Shape) -> Self {
        Self {
            aa: vec![0.0; (s.m + 1) * (s.m + 1)],
            vi: vec![0.0; s.n],
            yz: vec![0.0; s.n * s.q],
            yy: vec![0.0; s.n],
        }
    }

    pub fn shaped(&self, s: &Shape) -> bool {
        self.aa.len() == (s.m + 1) * (s.m + 1)
            && self.vi.len() == s.n
            && self.yz.len() == s.n * s.q
            && self.yy.len() == s.n
    }

    /// Every sum times `lam`.
    pub fn decay(&mut self, lam: f64) {
        if lam == 1.0 {
            return;
        }
        for v in self
            .aa
            .iter_mut()
            .chain(self.vi.iter_mut())
            .chain(self.yz.iter_mut())
            .chain(self.yy.iter_mut())
        {
            *v *= lam;
        }
    }

    /// Add one row at weight `w`: its series `y` (NaN where not observed)
    /// and the state's mean `a` and covariance `p` given the rows the
    /// expectation reads.
    pub fn add(&mut self, s: &Shape, w: f64, y: &[f64], a: &[f64], p: &[f64]) {
        let (m, r, q) = (s.m, s.r, s.q);
        let k = m + 1;
        self.aa[0] += w;
        for j in 0..m {
            self.aa[j + 1] += w * a[j];
            self.aa[(j + 1) * k] += w * a[j];
            for i in 0..m {
                self.aa[(i + 1) * k + j + 1] += w * (a[i] * a[j] + p[i * m + j]);
            }
        }
        for (i, &yi) in y.iter().enumerate() {
            if yi.is_nan() {
                continue;
            }
            self.vi[i] += w;
            self.yy[i] += w * yi * yi;
            let row = &mut self.yz[i * q..(i + 1) * q];
            let off = usize::from(s.intercept);
            if s.intercept {
                row[0] += w * yi;
            }
            for j in 0..r {
                row[off + j] += w * yi * a[j];
            }
        }
    }

    /// The M-step into `prm`, all of it or none, in the parameter-expanded
    /// form: the factors' innovation covariance `Q` estimated with the rest,
    /// then the factors rotated back to `Q = I`. Returns the rotation, `C`
    /// with `C Cᵀ = Q` (lower triangular, `r x r`), which the caller applies
    /// to every sum and mean kept in the factors' coordinates
    /// ([`Rotation`]); `None`, `prm` untouched, where `G`, `S_xx` or `Q` is
    /// not definite by the pivot rule, or no weight has been learned.
    pub fn mstep(&self, s: &Shape, prm: &mut Params) -> Option<Vec<f64>> {
        let (n, r, m, q, rp) = (s.n, s.r, s.m, s.q, s.rp());
        let k = m + 1;
        let v = self.aa[0];
        if !lin::gt(v, 0.0) {
            return None;
        }
        // G = S_ff, the factors' second moments about 0.
        let mut g = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                g[i * r + j] = self.aa[(1 + i) * k + 1 + j];
            }
        }
        let mut lg = Vec::new();
        if !lin::chol(&g, r, &mut lg) {
            return None;
        }
        let mut sxx = vec![0.0; rp * rp];
        for i in 0..rp {
            for j in 0..rp {
                sxx[i * rp + j] = self.aa[(1 + r + i) * k + 1 + r + j];
            }
        }
        let mut lx = Vec::new();
        if !lin::chol(&sxx, rp, &mut lx) {
            return None;
        }
        // A = S_fx S_xx⁻¹, a row at a time: A_iᵀ = S_xx⁻¹ S_fx,iᵀ.
        let mut tr = vec![0.0; r * rp];
        for i in 0..r {
            let row = &mut tr[i * rp..(i + 1) * rp];
            let at = (1 + i) * k + 1 + r;
            row.copy_from_slice(&self.aa[at..at + rp]);
            lin::chol_solve(&lx, rp, row);
        }
        // Q = (S_ff − A S_fxᵀ) / V.
        let mut qm = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                let fit: f64 = (0..rp)
                    .map(|l| tr[i * rp + l] * self.aa[(1 + j) * k + 1 + r + l])
                    .sum();
                qm[i * r + j] = (self.aa[(1 + i) * k + 1 + j] - fit) / v;
            }
        }
        lin::symmetrize(&mut qm, r);
        let mut c = Vec::new();
        if !lin::chol(&qm, r, &mut c) {
            return None;
        }
        let rot = Rotation::new(&c, r);
        let mut lam = prm.lam.clone();
        let mut mu = prm.mu.clone();
        let mut s2 = prm.s2.clone();
        let mut coef = vec![0.0; r];
        for i in 0..n {
            let vi = self.vi[i];
            if !lin::gt(vi, 0.0) {
                continue;
            }
            let yz = &self.yz[i * q..(i + 1) * q];
            let mean = if s.intercept { yz[0] / vi } else { 0.0 };
            // Σ (y_i − ȳ_i) f over the series' rows, the factors' sum read
            // from every row's and scaled to the series' weight.
            let share = vi / v;
            for j in 0..r {
                coef[j] = yz[q - r + j] - mean * share * self.aa[1 + j];
            }
            let cross = coef.clone();
            lin::chol_solve(&lg, r, &mut coef);
            coef.iter_mut().for_each(|c| *c /= share);
            let fit: f64 = coef.iter().zip(&cross).map(|(c, y)| c * y).sum();
            let total = self.yy[i] / vi - mean * mean;
            let resid = total - fit / vi;
            mu[i] = mean;
            // λ in the rotated factors: λᵀ C.
            for j in 0..r {
                lam[i * r + j] = (j..r).map(|l| coef[l] * c[l * r + j]).sum();
            }
            s2[i] = if total > 0.0 {
                resid.max(VARIANCE_FLOOR * total)
            } else {
                0.0
            };
        }
        // A_l in the rotated factors: C⁻¹ A_l C.
        let mut blk = vec![0.0; r * r];
        for l in 0..s.p {
            for i in 0..r {
                for j in 0..r {
                    blk[i * r + j] = (j..r).map(|u| tr[i * rp + l * r + u] * c[u * r + j]).sum();
                }
            }
            rot.left(&mut blk, r, r, 0, 1);
            for i in 0..r {
                tr[i * rp + l * r..i * rp + (l + 1) * r].copy_from_slice(&blk[i * r..(i + 1) * r]);
            }
        }
        prm.lam = lam;
        prm.mu = mu;
        prm.s2 = s2;
        prm.tr = tr;
        Some(c)
    }

    /// The sums in the factors rotated by `rot` (`f ← C⁻¹ f`).
    pub fn rotate(&mut self, s: &Shape, rot: &Rotation) {
        let k = s.m + 1;
        rot.left(&mut self.aa, k, k, 1, s.p + 1);
        rot.right(&mut self.aa, k, k, 1, s.p + 1);
        rot.right(&mut self.yz, s.n, s.q, s.q - s.r, 1);
    }
}

/// A change of the factors' coordinates, `f ← C⁻¹ f` for `C` lower
/// triangular, applied block by block to a matrix's rows or columns.
pub struct Rotation {
    r: usize,
    /// `C⁻¹`, lower triangular.
    inv: Vec<f64>,
    /// `C`.
    c: Vec<f64>,
}

impl Rotation {
    pub fn new(c: &[f64], r: usize) -> Self {
        let mut inv = vec![0.0; r * r];
        for j in 0..r {
            // Column j of C⁻¹: C x = e_j by forward substitution.
            for i in j..r {
                let mut v = if i == j { 1.0 } else { 0.0 };
                for l in j..i {
                    v -= c[i * r + l] * inv[l * r + j];
                }
                inv[i * r + j] = v / c[i * r + i];
            }
        }
        Self {
            r,
            inv,
            c: c.to_vec(),
        }
    }

    fn apply(m: &[f64], r: usize, x: &mut [f64], tmp: &mut [f64]) {
        for i in 0..r {
            tmp[i] = (0..=i).map(|l| m[i * r + l] * x[l]).sum();
        }
        x[..r].copy_from_slice(&tmp[..r]);
    }

    fn apply_t(m: &[f64], r: usize, x: &mut [f64], tmp: &mut [f64]) {
        for i in 0..r {
            tmp[i] = (i..r).map(|l| m[l * r + i] * x[l]).sum();
        }
        x[..r].copy_from_slice(&tmp[..r]);
    }

    /// `D X` for `D` the block diagonal of `blocks` copies of `C⁻¹` on rows
    /// `off..off + blocks r` of `x` (`rows x cols`).
    pub fn left(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        debug_assert!(off + blocks * r <= rows);
        let (mut col, mut tmp) = (vec![0.0; r], vec![0.0; r]);
        for j in 0..cols {
            for b in 0..blocks {
                let base = off + b * r;
                for i in 0..r {
                    col[i] = x[(base + i) * cols + j];
                }
                Self::apply(&self.inv, r, &mut col, &mut tmp);
                for i in 0..r {
                    x[(base + i) * cols + j] = col[i];
                }
            }
        }
    }

    /// `X Dᵀ`: each row's segments at columns `off..` by `C⁻¹`.
    pub fn right(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        let mut tmp = vec![0.0; r];
        for i in 0..rows {
            for b in 0..blocks {
                let base = i * cols + off + b * r;
                Self::apply(&self.inv, r, &mut x[base..base + r], &mut tmp);
            }
        }
    }

    /// `X D⁻¹`: each row's segments at columns `off..` by `Cᵀ`.
    pub fn right_inv(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        let mut tmp = vec![0.0; r];
        for i in 0..rows {
            for b in 0..blocks {
                let base = i * cols + off + b * r;
                Self::apply_t(&self.c, r, &mut x[base..base + r], &mut tmp);
            }
        }
    }
}
