//! Packed row-major lower-triangular linear algebra and ALD-KRLS state.
//!
//! In ALD mode, the dictionary `D` holds `m <= max_atoms` atoms and its kernel
//! matrix is kept as its exact lower-triangular Cholesky factor `L_D`
//! (`K_D = L_D L_D^T`). For every row `x`, `z = L_D^{-1} k(D, x)` is both the
//! ALD projection and the whitened feature vector `psi(x)`:
//!
//! - `delta = k(x, x) - ||z||^2`: admit when `m < max_atoms`, `k(x, x) > 0`,
//!   `delta > max(ald_threshold, ALD_PIVOT_FLOOR) * k(x, x)`, and `delta` stands
//!   above its own rounding (*The residual's rounding*, below).
//! - Extending `L_D` appends `[z^T, sqrt(delta)]` in `O(m)` with no `1/delta`
//!   division.
//! - Under Engel's projection approximation for past rows, their new coordinate
//!   is identically zero (`psi'_s = [psi_s; 0]`), so the whitened Gram `S` (or
//!   its Cholesky factor `L_s`) simply appends a zero row/col (plus `sqrt(r)`
//!   on the diagonal of `L_s`), with no `1/(r * delta)` division.
//! - Without decay (`!decays()`), `mat` keeps the lower-triangular Cholesky
//!   factor `L_s` of `S + r I` and `rhs` keeps `u = L_s^{-1} c`, updated in
//!   `O(m^2)` per row via orthogonal Givens rotations for both `fit_intercept =
//!   false` and `fit_intercept = true` (using the exact weighted Welford
//!   positive rank-1 factor `W_old * w / W_new`).
//! - With decay (`decays()`), `mat` keeps the whitened Gram `S` (sum scale)
//!   and `rhs` keeps `c`, decayed by `lam` each row and solved by packed
//!   Cholesky of `S + r I` (`O(m^3 / 3)`), and that solve is judged by the
//!   library's digit limit ([`super::digits`]): past it, or a finite system
//!   that does not factor, the prediction is withheld as `ill_conditioned`.
//!
//! **The residual's rounding.** `delta` is a Schur complement of the
//! dictionary's kernel matrix bordered by the row, `[−a; 1]ᵀ K [−a; 1]` with
//! `a = L_D⁻ᵀ z`, and the factorization's backward error, `|ΔK_ij| ≤ γ
//! √(k_ii k_jj)`, moves it by up to `γ λ²`, `λ = √k(x, x) + Σ_j |a_j|
//! √k(d_j, d_j)` (Cauchy–Schwarz). A row whose weight lies along a weak
//! pivot inherits that pivot's relative error, about `u` over the pivot, so
//! a fixed floor on `delta / k(x, x)` does not keep it out: a linear kernel
//! in two features with a second atom of relative pivot `1e-12` admitted a
//! third atom in a space of rank 2. So a row is admitted only where also
//! `delta > max(64, m + 8) ε λ²`, one back-substitution (`m²/2`) on a row
//! that passes the rest; a row that fails is learned by its projection, as
//! any row not admitted is. At the default threshold, `1e-3`, no admission
//! moves: over seven kernels and dimensions of 1,500 rows each, the least
//! `delta` over its bound was `2.9e7`.

use crate::own_size::{Resized, TakenOut};
use serde::{Deserialize, Serialize};

use crate::comp;

use super::KrlsCfg;
use super::digits::carries_no_digit;
use super::kernel::KernelEval;

/// Numerical floor on the relative ALD residual `delta / k(x, x)` so even
/// `ald_threshold = 0.0` never admits rank-deficient rounding residuals.
pub const ALD_PIVOT_FLOOR: f64 = 1e-12;

/// Number of entries in a packed lower-triangular `m x m` matrix.
#[inline]
pub(super) const fn tri_len(m: usize) -> usize {
    m * (m + 1) / 2
}

/// Starting index of row `i` in a packed row-major lower-triangular matrix.
#[inline]
pub(super) const fn tri_row(i: usize) -> usize {
    i * (i + 1) / 2
}

/// Forward substitution `L z = b` for a packed row-major lower-triangular
/// `m x m` matrix `l`, writing `z` into `out`.
pub(super) fn forward_solve_lower(l: &[f64], m: usize, b: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.resize(m, 0.0);
    for i in 0..m {
        let row = &l[tri_row(i)..tri_row(i) + i + 1];
        let mut s = b[i];
        for (lij, zj) in row[..i].iter().zip(out[..i].iter()) {
            s -= lij * zj;
        }
        out[i] = s / row[i];
    }
}

/// Back substitution `L^T x = b` for a packed row-major lower-triangular
/// `m x m` matrix `l`, where `b` and `x` are stored in place in `x`.
pub(super) fn back_solve_lower_t_in_place(l: &[f64], m: usize, x: &mut [f64]) {
    for i in (0..m).rev() {
        let row = &l[tri_row(i)..tri_row(i) + i + 1];
        let xi = x[i] / row[i];
        x[i] = xi;
        for (xj, &lij) in x[..i].iter_mut().zip(row[..i].iter()) {
            *xj -= lij * xi;
        }
    }
}

/// Factor `S + ridge * I` (where `s` is packed row-major lower-triangular)
/// into its lower-triangular Cholesky factor `out_l`. Returns `false` if any
/// pivot is non-positive or non-finite.
pub(super) fn cholesky_lower_ridge(s: &[f64], ridge: f64, m: usize, out_l: &mut Vec<f64>) -> bool {
    out_l.clear();
    out_l.resize(tri_len(m), 0.0);
    for i in 0..m {
        let row_i = tri_row(i);
        for j in 0..i {
            let row_j = tri_row(j);
            let mut sum = s[row_i + j];
            for k in 0..j {
                sum -= out_l[row_i + k] * out_l[row_j + k];
            }
            out_l[row_i + j] = sum / out_l[row_j + j];
        }
        let mut diag = s[row_i + i] + ridge;
        for k in 0..i {
            let v = out_l[row_i + k];
            diag -= v * v;
        }
        if !(diag > 0.0 && diag.is_finite()) {
            return false;
        }
        out_l[row_i + i] = diag.sqrt();
    }
    true
}

/// Rank-1 Cholesky update of packed row-major lower-triangular `L` and
/// right-hand sides `u` (`T` targets, stored as `t * m + i`):
///
/// ```text
/// L' L'^T = L L^T + v v^T
/// L' u'_t = L u_t + v y_t
/// ```
///
/// Mutates `v` and `yv` in place as scratch. Uses orthogonal Givens rotations
/// (unconditionally stable, no subtraction from pivots).
pub(super) fn givens_rank1_update(
    l: &mut [f64],
    m: usize,
    v: &mut [f64],
    u: &mut [f64],
    yv: &mut [f64],
    n_targets: usize,
) {
    for i in 0..m {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let diag_idx = tri_row(i) + i;
        let lii = l[diag_idx];
        let sq = lii * lii + vi * vi;
        let mut rho = sq.sqrt();
        if !(sq >= f64::MIN_POSITIVE && sq.is_finite()) {
            rho = libm::hypot(lii, vi);
            if !(rho > 0.0 && rho.is_finite()) {
                continue;
            }
        }
        let c = lii / rho;
        let s = vi / rho;
        l[diag_idx] = rho;
        v[i] = 0.0;
        // A slice from `i + 1`, not `.skip(i + 1)`: `skip` on an enumerated
        // `take` lowers to an out-of-line `nth` once two functions share it,
        // which cost `krls` a quarter of its time (PLAN 788).
        for (off, vj) in v[i + 1..m].iter_mut().enumerate() {
            let idx = tri_row(i + 1 + off) + i;
            let a = l[idx];
            let b = *vj;
            l[idx] = c * a + s * b;
            *vj = c * b - s * a;
        }
        for (t, yvt) in yv.iter_mut().enumerate().take(n_targets) {
            let ui = u[t * m + i];
            let yb = *yvt;
            u[t * m + i] = c * ui + s * yb;
            *yvt = c * yb - s * ui;
        }
    }
}

/// [`givens_rank1_update`]'s inverse, `L Lᵀ − v vᵀ` and `L u_t − v yv_t`,
/// by hyperbolic rotations in the mixed form (Golub & Van Loan, 6.5.4), `v`
/// zero before `from`. Where a pivot is left within the rounding of the
/// `rows` rows the factor holds ([`crate::own_size::unresolved`]), or is no
/// number above 0, `l` and `u` are part-way.
#[allow(clippy::too_many_arguments)]
pub(super) fn hyperbolic_rank1_downdate(
    l: &mut [f64],
    m: usize,
    v: &mut [f64],
    u: &mut [f64],
    yv: &mut [f64],
    n_targets: usize,
    from: usize,
    rows: f64,
) -> TakenOut {
    for i in from..m {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let diag_idx = tri_row(i) + i;
        let lii = l[diag_idx];
        let sq = (lii - vi) * (lii + vi);
        if !(sq.is_finite() && lii > 0.0) {
            return TakenOut::Refused;
        }
        if crate::own_size::unresolved(sq, lii * lii, rows) {
            return TakenOut::Unresolved;
        }
        let rho = sq.sqrt();
        let (c, s) = (rho / lii, vi / lii);
        l[diag_idx] = rho;
        v[i] = 0.0;
        for (off, vj) in v[i + 1..m].iter_mut().enumerate() {
            let idx = tri_row(i + 1 + off) + i;
            let a = (l[idx] - s * *vj) / c;
            l[idx] = a;
            *vj = c * *vj - s * a;
        }
        for (t, yvt) in yv.iter_mut().enumerate().take(n_targets) {
            let ui = (u[t * m + i] - s * *yvt) / c;
            u[t * m + i] = ui;
            *yvt = c * *yvt - s * ui;
        }
    }
    TakenOut::Whole
}

/// Scratch buffers reused across rows in ALD mode so `step_into` allocates
/// nothing once the dictionary is full.
#[derive(Debug, Clone, Default)]
pub(super) struct AldScratch {
    pub kv: Vec<f64>,
    pub z: Vec<f64>,
    pub v: Vec<f64>,
    pub yv: Vec<f64>,
    pub chol: Vec<f64>,
    pub tmp: Vec<f64>,
}

fn default_one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

/// Serialized state of ALD-KRLS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct AldState {
    /// Atoms `D`, row-major `m x k`.
    pub atoms: Vec<f64>,
    /// Packed lower-triangular Cholesky factor `L_D` of `K_D`, length `m(m+1)/2`.
    pub l_d: Vec<f64>,
    /// Without decay: packed lower-triangular Cholesky `L_s` of `S + r I`.
    /// With decay: packed lower-triangular whitened Gram `S` (sum scale).
    pub mat: Vec<f64>,
    /// Without decay: `u = L_s^{-1} c`, flat `T x m` (target-major).
    /// With decay: whitened RHS `c` (sum scale), flat `T x m`.
    pub rhs: Vec<f64>,
    /// Compensated EW mean of `psi` (`hi` and `lo`, each length `m` when
    /// `fit_intercept`, empty otherwise).
    pub psi_bar: Vec<f64>,
    pub psi_bar_lo: Vec<f64>,
    /// Compensated EW mean of `y` (`hi` and `lo`, each length `T` when
    /// `fit_intercept`, empty otherwise).
    pub y_bar: Vec<f64>,
    pub y_bar_lo: Vec<f64>,
    /// Deferred decay factor accumulated across non-learning rows so `mat` and
    /// `rhs` remain consistent with the cached solution across save/restore
    /// until the next learned row arrives (`1.0` otherwise).
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub pending_decay: f64,
    /// Decayed weight of rows actually learned into this dictionary when
    /// automatic scale calibration ran before atom admission (`None` for
    /// explicit `gamma`, linear kernel, and pre-74 states, which read
    /// `Krls::w_target[0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_learned: Option<f64>,
    /// The learned rows' mean weight `m = Σ λ^a w / Σ λ^a`
    /// ([`crate::own_size`]): the ridge is `r` pseudo-rows of that size, `r
    /// m`, so that a factor on every weight moves no fit. 1, and not
    /// written, while every weight has been 0 or 1, and in a state saved
    /// before it, which reads its history at 1.
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub unit: f64,
    /// Without decay, the mean weight the ridge the factor `L_s` holds was
    /// sized at, `r sized` ([`AldState::resize_ridge`]); 1 and not written
    /// otherwise.
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub sized: f64,
    /// Cached whitened solution `theta`, flat `T x m` (target-major). Never state.
    #[serde(skip)]
    pub theta: Vec<f64>,
    /// Cached intercept `b`, length `T` (zeros when `!fit_intercept`). Never state.
    #[serde(skip)]
    pub intercept: Vec<f64>,
    /// The last solve found no fit: `S + ridge·I` did not factor, or is
    /// past the limit at which a solve keeps a digit. Never state: a
    /// restore solves again.
    #[serde(skip)]
    pub unsolved: bool,
    /// The fit [`Self::unsolved`] names is withheld for its condition: a
    /// system past the limit, or a finite one that did not factor (not an
    /// overflow). Never state.
    #[serde(skip)]
    pub ill: bool,
}

/// What [`AldState::learn`] did with a row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Learned {
    Yes,
    /// Nothing changed: the row's terms overflow, or no atom stands.
    No,
    /// The old ridge left the rows held no digit to be kept by
    /// ([`AldState::resize_ridge`]): the caller starts again from an empty
    /// dictionary, with this row its first. The state is not to be read.
    StartAgain,
}

impl AldState {
    pub fn new(cfg: &KrlsCfg) -> Self {
        let t = cfg.n_targets;
        let (y_bar, y_bar_lo) = if cfg.fit_intercept {
            (vec![0.0; t], vec![0.0; t])
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            atoms: Vec::new(),
            l_d: Vec::new(),
            mat: Vec::new(),
            rhs: Vec::new(),
            psi_bar: Vec::new(),
            psi_bar_lo: Vec::new(),
            y_bar,
            y_bar_lo,
            pending_decay: 1.0,
            w_learned: None,
            unit: 1.0,
            sized: 1.0,
            theta: Vec::new(),
            intercept: vec![0.0; t],
            unsolved: false,
            ill: false,
        }
    }

    #[inline]
    pub fn n_atoms(&self, k: usize) -> usize {
        self.atoms.len() / k
    }

    /// Predict all targets into `pred` (length `T`) given `z = L_D^{-1} k(D, x)`.
    pub fn predict_from_z(
        &self,
        z: &[f64],
        w_target: &[f64],
        min_weight: f64,
        n_targets: usize,
        pred: &mut Vec<f64>,
    ) {
        let m = z.len();
        pred.clear();
        pred.resize(n_targets, f64::NAN);
        if m == 0 || self.unsolved || !z.iter().all(|v| v.is_finite()) {
            return;
        }
        for t in 0..n_targets {
            if w_target[t] >= min_weight {
                let th = &self.theta[t * m..(t + 1) * m];
                let mut dot = 0.0;
                for (&zi, &ti) in z.iter().zip(th) {
                    dot += zi * ti;
                }
                let val = self.intercept[t] + dot;
                if val.is_finite() {
                    pred[t] = val;
                }
            }
        }
    }

    /// Recompute `theta` and `intercept` from `(mat, rhs, psi_bar, y_bar)`.
    pub fn solve(&mut self, cfg: &KrlsCfg, chol_buf: &mut Vec<f64>, tmp_buf: &mut Vec<f64>) {
        let m = self.n_atoms(cfg.n_features);
        let t_cnt = cfg.n_targets;
        self.theta.clear();
        self.theta.resize(t_cnt * m, 0.0);
        self.intercept.clear();
        self.intercept.resize(t_cnt, 0.0);
        self.unsolved = false;
        self.ill = false;
        if m == 0 {
            return;
        }
        if !cfg.decays() {
            // `mat` is `L_s`, `rhs` is `u = L_s^{-1} c`: `L_s^T theta = u`.
            self.theta.copy_from_slice(&self.rhs);
            for t in 0..t_cnt {
                back_solve_lower_t_in_place(&self.mat, m, &mut self.theta[t * m..(t + 1) * m]);
            }
        } else if cholesky_lower_ridge(&self.mat, cfg.ridge * self.unit, m, chol_buf) {
            // Judged first: the system's diagonal as the factorization
            // formed it, `S_ii + ridge`, beside the long way's work.
            tmp_buf.clear();
            tmp_buf.resize(4 * m, 0.0);
            let (a, work) = tmp_buf.split_at_mut(m);
            for (i, ai) in a.iter_mut().enumerate() {
                *ai = self.mat[tri_row(i) + i] + cfg.ridge * self.unit;
            }
            if carries_no_digit(chol_buf, a, work) {
                // Past the limit: no fit, as for a system that does not
                // factor, the zeros left in `theta`.
                self.unsolved = true;
                self.ill = true;
            } else {
                // `mat` is `S`, `rhs` is `c`: solve `L L^T theta = c`.
                for t in 0..t_cnt {
                    forward_solve_lower(chol_buf, m, &self.rhs[t * m..(t + 1) * m], tmp_buf);
                    back_solve_lower_t_in_place(chol_buf, m, tmp_buf);
                    self.theta[t * m..(t + 1) * m].copy_from_slice(tmp_buf);
                }
            }
        } else {
            // `S + ridge·I` did not factor (with a positive ridge, an
            // overflow): no fit, so the prediction is withheld, where the
            // zeros it was cleared to read the intercept as a fit with no
            // reason (review 584 M19-17). A finite system that does not
            // factor is past the limit, its condition the reason (task 677).
            self.unsolved = true;
            self.ill = cfg.ridge.is_finite() && self.mat.iter().all(|v| v.is_finite());
        }
        if cfg.fit_intercept {
            for t in 0..t_cnt {
                let th = &self.theta[t * m..(t + 1) * m];
                let mut dot = 0.0;
                for ((&hi, &lo), &ti) in self
                    .psi_bar
                    .iter()
                    .zip(self.psi_bar_lo.iter())
                    .zip(th.iter())
                {
                    dot += (hi + lo) * ti;
                }
                self.intercept[t] = (self.y_bar[t] + self.y_bar_lo[t]) - dot;
            }
        }
    }

    /// Defer decay across a null-target, zero-weight, or overflow-guarded row
    /// when `decays()` is true, leaving `(mat, rhs, theta, intercept)` unchanged
    /// until the next learned row arrives so save/restore reproduces the cached
    /// prediction to the bit. Never divides by `lam`; cleanly handles `lam == 0`
    /// and subnormals.
    pub fn decay_only(&mut self, cfg: &KrlsCfg, lam: f64) {
        if !cfg.decays() || lam == 1.0 {
            return;
        }
        self.pending_decay *= lam;
    }

    /// Learn one row `(x, y)` of positive weight `w` (its own times `late`,
    /// where it is learned late) with decay `lam` (and
    /// precomputed `z = L_D^{-1} k(D, x)`, `knn = k(x, x)` in `sc`).
    #[allow(clippy::too_many_arguments)]
    pub fn learn(
        &mut self,
        cfg: &KrlsCfg,
        kern: KernelEval<'_>,
        x: &[f64],
        y: &[Option<f64>],
        w: f64,
        late: Option<f64>,
        lam: f64,
        w_old_learned: f64,
        sc: &mut AldScratch,
    ) -> Learned {
        let k = cfg.n_features;
        let t_cnt = cfg.n_targets;
        let mut m = self.n_atoms(k);
        let knn = kern.eval_self(x);
        if !(knn.is_finite() && knn >= 0.0) {
            return Learned::No;
        }
        if !sc.z.iter().all(|v| v.is_finite()) {
            return Learned::No;
        }
        let z_norm2: f64 = sc.z.iter().map(|v| v * v).sum();
        if !z_norm2.is_finite() {
            return Learned::No;
        }
        let delta = knn - z_norm2;
        let thresh = cfg.ald_threshold_or_default().max(ALD_PIVOT_FLOOR);
        let admit = m < cfg.max_atoms_or_default()
            && knn > 0.0
            && delta > thresh * knn
            && self.clears_rounding(kern, k, knn, delta, &sc.z, &mut sc.tmp);

        // Check finiteness of the whitened vector and update factor before
        // mutating any state (protects against overflow at INPUT_BOUND under
        // high-degree polynomial kernels).
        let sqrt_delta = if admit { delta.sqrt() } else { 0.0 };
        if admit && !(sqrt_delta > 0.0 && sqrt_delta.is_finite()) {
            return Learned::No;
        }

        // Build `psi` in `sc.v` (length `m_new`).
        let m_new = m + usize::from(admit);
        if m_new == 0 {
            // Cannot learn before any atom exists (e.g. `linear` kernel at x = 0).
            return Learned::No;
        }
        sc.v.clear();
        sc.v.extend_from_slice(&sc.z);
        if admit {
            sc.v.push(sqrt_delta);
        }

        // Verify that the update terms stay finite before mutating state.
        let w_decayed = lam * w_old_learned;
        let w_new = w_decayed + w;
        if !(w_new > 0.0 && w_new.is_finite()) {
            return Learned::No;
        }
        let max_psi = sc.v.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let max_y = y
            .iter()
            .filter_map(|o| *o)
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !(w * max_psi * max_psi).is_finite() || !(w * max_psi * max_y).is_finite() {
            return Learned::No;
        }

        // Commit admission to `D`, `L_D`, `mat`, `rhs`, `psi_bar`.
        if admit {
            self.atoms.extend_from_slice(x);
            self.l_d.extend_from_slice(&sc.z);
            self.l_d.push(sqrt_delta);

            // Pad `mat` with one new row of length `m + 1`:
            // undecayed `L_s` gets `[0, ..., 0, sqrt(ridge)]`;
            // decayed `S` gets `[0, ..., 0, 0]`.
            self.mat.resize(tri_len(m_new), 0.0);
            if !cfg.decays() {
                if m == 0 {
                    // The first atom: the ridge sized at the row's own
                    // weight outright, nothing yet held at another.
                    self.sized = crate::own_size::next(self.unit, w_decayed, w, late);
                }
                self.mat[tri_row(m) + m] = (cfg.ridge * self.sized).sqrt();
            }

            // Pad `rhs` (stored target-major `T x m`) from `T x m` to `T x (m + 1)`.
            let mut new_rhs = vec![0.0; t_cnt * m_new];
            for t in 0..t_cnt {
                new_rhs[t * m_new..t * m_new + m].copy_from_slice(&self.rhs[t * m..(t + 1) * m]);
            }
            self.rhs = new_rhs;

            if cfg.fit_intercept {
                self.psi_bar.push(0.0);
                self.psi_bar_lo.push(0.0);
            }
            m = m_new;
        }

        // Apply the update to `(mat, rhs)` and (if `fit_intercept`) compensated means.
        let eff_lam = if cfg.decays() {
            let d = lam * self.pending_decay;
            self.pending_decay = 1.0;
            d
        } else {
            1.0
        };
        if cfg.fit_intercept {
            let a = w_decayed / w_new;
            let b = w / w_new;
            let alpha_w = a * w;

            // Replace `sc.v` with `dpsi = psi - psi_bar`, and build `dy = y - y_bar` in `sc.yv`.
            sc.yv.clear();
            for (t, yj) in y.iter().enumerate().take(t_cnt) {
                let yv = yj.expect("all targets present");
                sc.yv.push(comp::dev(yv, self.y_bar[t], self.y_bar_lo[t]));
            }
            for i in 0..m {
                let pi = sc.v[i];
                let d = comp::dev(pi, self.psi_bar[i], self.psi_bar_lo[i]);
                comp::step_toward(&mut self.psi_bar[i], &mut self.psi_bar_lo[i], pi, d, a, b);
                sc.v[i] = d;
            }
            for (t, yj) in y.iter().enumerate().take(t_cnt) {
                let yv = yj.expect("all targets present");
                let dy = sc.yv[t];
                comp::step_toward(&mut self.y_bar[t], &mut self.y_bar_lo[t], yv, dy, a, b);
            }

            if !cfg.decays() {
                // Positive rank-1 Givens update with `sqrt(alpha_w) * [dpsi, dy]`.
                if alpha_w > 0.0 {
                    let s_w = alpha_w.sqrt();
                    for v in &mut sc.v {
                        *v *= s_w;
                    }
                    for v in &mut sc.yv {
                        *v *= s_w;
                    }
                    givens_rank1_update(
                        &mut self.mat,
                        m,
                        &mut sc.v,
                        &mut self.rhs,
                        &mut sc.yv,
                        t_cnt,
                    );
                }
            } else {
                // Decayed sum-scale centered Gram: `S = eff_lam * S + alpha_w * dpsi dpsi^T`,
                // `c = eff_lam * c + alpha_w * dpsi dy^T`.
                for i in 0..m {
                    let row = &mut self.mat[tri_row(i)..tri_row(i) + i + 1];
                    let a_di = alpha_w * sc.v[i];
                    for (entry, &dj) in row.iter_mut().zip(&sc.v[..=i]) {
                        *entry = eff_lam * *entry + a_di * dj;
                    }
                }
                for (t, &dy) in sc.yv.iter().enumerate().take(t_cnt) {
                    let a_dy = alpha_w * dy;
                    let c_t = &mut self.rhs[t * m..(t + 1) * m];
                    for (entry, &di) in c_t.iter_mut().zip(&sc.v) {
                        *entry = eff_lam * *entry + a_dy * di;
                    }
                }
            }
        } else if !cfg.decays() {
            // Undecayed, no intercept: Givens rank-1 update with `sqrt(w) * [psi, y]`.
            let sw = w.sqrt();
            for v in &mut sc.v {
                *v *= sw;
            }
            sc.yv.clear();
            for yj in y.iter().take(t_cnt) {
                sc.yv.push(sw * yj.expect("all targets present"));
            }
            givens_rank1_update(
                &mut self.mat,
                m,
                &mut sc.v,
                &mut self.rhs,
                &mut sc.yv,
                t_cnt,
            );
        } else {
            // Decayed, no intercept: `S = eff_lam * S + w * psi psi^T`, `c = eff_lam * c + w * psi y^T`.
            for i in 0..m {
                let row = &mut self.mat[tri_row(i)..tri_row(i) + i + 1];
                let w_pi = w * sc.v[i];
                for (entry, &pj) in row.iter_mut().zip(&sc.v[..=i]) {
                    *entry = eff_lam * *entry + w_pi * pj;
                }
            }
            for (t, yj) in y.iter().enumerate().take(t_cnt) {
                let w_y = w * yj.expect("all targets present");
                let c_t = &mut self.rhs[t * m..(t + 1) * m];
                for (entry, &pi) in c_t.iter_mut().zip(&sc.v) {
                    *entry = eff_lam * *entry + w_y * pi;
                }
            }
        }

        // The rows' mean weight with the row in it, and without decay the
        // factor's ridge re-sized to it where it is due.
        let own = crate::own_size::own(w, late);
        if own != self.unit {
            let count = w_decayed / self.unit;
            self.unit = crate::own_size::next(self.unit, w_decayed, w, late);
            if !cfg.decays() && self.unit != self.sized {
                let rows = w_new / self.unit;
                if crate::own_size::resize_due(cfg.ridge, 1.0, self.unit, self.sized, rows) {
                    let rows = crate::own_size::rows_of(count, w_new, own);
                    match self.resize_ridge(cfg, m, w_new, rows, own, &mut sc.v, &mut sc.yv) {
                        Resized::Moved => self.sized = self.unit,
                        Resized::Kept => {}
                        Resized::StartAgain => return Learned::StartAgain,
                    }
                }
            }
        }
        self.solve(cfg, &mut sc.chol, &mut sc.tmp);
        Learned::Yes
    }

    /// Without decay, the ridge in `L_s` moved from `r sized` to `r unit`:
    /// `r (unit − sized)` on each of the `m` atoms' diagonal, by `m` rows
    /// `√|·| e_i` rotated in (Givens) or out (hyperbolic, the mixed form of
    /// `rls`'s downdate), their right-hand sides 0. Where the old ridge hid
    /// the `rows` rows held, of weight `held` together, or a pivot is left
    /// within its own rounding, the fit is to start again, as `rls`'s does,
    /// from a ridge at `own`, the newest row's weight. A factor that is not
    /// finite, or a new ridge that would be no number, is left as it is.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resize_ridge(
        &mut self,
        cfg: &KrlsCfg,
        m: usize,
        held: f64,
        rows: f64,
        own: f64,
        v: &mut Vec<f64>,
        yv: &mut Vec<f64>,
    ) -> Resized {
        let t_cnt = cfg.n_targets;
        let d = cfg.ridge * (self.unit - self.sized);
        let root = d.abs().sqrt();
        if !(root > 0.0 && root.is_finite()) {
            return Resized::Kept;
        }
        if d > 0.0 {
            for i in 0..m {
                v.clear();
                v.resize(m, 0.0);
                v[i] = root;
                yv.clear();
                yv.resize(t_cnt, 0.0);
                givens_rank1_update(&mut self.mat, m, v, &mut self.rhs, yv, t_cnt);
            }
            return Resized::Moved;
        }
        let first = (cfg.ridge * own).sqrt();
        let again = if first > 0.0 && first.is_finite() {
            Resized::StartAgain
        } else {
            Resized::Kept
        };
        let pivots = (0..m).map(|i| self.mat[tri_row(i) + i]);
        if crate::own_size::hidden(held, rows, self.sized, cfg.ridge * self.sized, pivots) {
            return again;
        }
        let (mut l, mut u) = (self.mat.clone(), self.rhs.clone());
        for i in 0..m {
            v.clear();
            v.resize(m, 0.0);
            v[i] = root;
            yv.clear();
            yv.resize(t_cnt, 0.0);
            match hyperbolic_rank1_downdate(&mut l, m, v, &mut u, yv, t_cnt, i, rows) {
                TakenOut::Whole => {}
                TakenOut::Unresolved => return again,
                TakenOut::Refused => return Resized::Kept,
            }
        }
        self.mat = l;
        self.rhs = u;
        Resized::Moved
    }

    /// Whether a candidate's residual `delta` stands above its own rounding,
    /// `max(64, m + 8) ε λ²` (the module docs, *The residual's rounding*):
    /// `z = L_D⁻¹ k(D, x)` as the read formed it, `tmp` scratch. A bound that
    /// is not a number refuses.
    pub(super) fn clears_rounding(
        &self,
        kern: KernelEval<'_>,
        k: usize,
        knn: f64,
        delta: f64,
        z: &[f64],
        tmp: &mut Vec<f64>,
    ) -> bool {
        let m = z.len();
        tmp.clear();
        tmp.extend_from_slice(z);
        back_solve_lower_t_in_place(&self.l_d, m, tmp);
        let mut lam = knn.sqrt();
        for (j, aj) in tmp.iter().enumerate() {
            lam += aj.abs() * kern.eval_self(&self.atoms[j * k..(j + 1) * k]).sqrt();
        }
        let bound = (m as f64 + 8.0).max(64.0) * f64::EPSILON * lam * lam;
        delta > bound
    }

    /// Validate deserialized state shape and numerical invariants (`STATE-3`).
    pub fn has_shape(&self, cfg: &KrlsCfg) -> bool {
        let k = cfg.n_features;
        let t = cfg.n_targets;
        if !self.atoms.len().is_multiple_of(k) {
            return false;
        }
        let m = self.atoms.len() / k;
        if m > cfg.max_atoms_or_default() {
            return false;
        }
        let tri = tri_len(m);
        if self.l_d.len() != tri || self.mat.len() != tri || self.rhs.len() != t * m {
            return false;
        }
        if cfg.fit_intercept {
            if self.psi_bar.len() != m
                || self.psi_bar_lo.len() != m
                || self.y_bar.len() != t
                || self.y_bar_lo.len() != t
            {
                return false;
            }
        } else if !self.psi_bar.is_empty()
            || !self.psi_bar_lo.is_empty()
            || !self.y_bar.is_empty()
            || !self.y_bar_lo.is_empty()
        {
            return false;
        }
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(self.unit) || !positive(self.sized) {
            return false;
        }
        let all_finite = self.atoms.iter().all(|v| v.is_finite())
            && self.l_d.iter().all(|v| v.is_finite())
            && self.mat.iter().all(|v| v.is_finite())
            && self.rhs.iter().all(|v| v.is_finite())
            && self.psi_bar.iter().all(|v| v.is_finite())
            && self.psi_bar_lo.iter().all(|v| v.is_finite())
            && self.y_bar.iter().all(|v| v.is_finite())
            && self.y_bar_lo.iter().all(|v| v.is_finite())
            && self.pending_decay.is_finite()
            && (0.0..=1.0).contains(&self.pending_decay)
            && (cfg.decays() || self.pending_decay == 1.0)
            && self.w_learned.is_none_or(|w| w.is_finite() && w >= 0.0);
        if !all_finite {
            return false;
        }
        // Strictly positive Cholesky diagonals in `L_D` (and in `L_s` when undecayed).
        for i in 0..m {
            let d = tri_row(i) + i;
            if self.l_d[d] <= 0.0 {
                return false;
            }
            if !cfg.decays() && self.mat[d] <= 0.0 {
                return false;
            }
        }
        true
    }
}
