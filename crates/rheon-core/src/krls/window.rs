//! Sliding-window KRLS state with Givens-updated Cholesky factorization.
//!
//! Every learned row inside the window is an atom, and the system
//! `A = K_W + ridge * diag(1 / w)` is held as its packed row-major
//! lower-triangular Cholesky factor `L_W` (`A = L_W L_W^T`):
//!
//! - Dropping the oldest row removes row/col 0 via `A_11 = L_11 L_11^T +
//!   l_10 l_10^T`, a *positive* rank-1 Cholesky update computed by `W - 1`
//!   orthogonal Givens rotations (`O(W^2)`, unconditionally positive definite
//!   with zero subtraction drift).
//! - Adding a new row `(x, y, w)` solves `L_W z = k(X_W, x)`, computes
//!   `s = k(x, x) + ridge / w - ||z||^2 >= ridge / w > 0`, and appends
//!   `[z^T, sqrt(s)]` (`O(W^2 / 2)`). A pivot at or below `4 eps a`, `a =
//!   k(x, x) + ridge / w`, carries no digit and is stored as `max(ridge / w,
//!   4 eps a)`, its row `z` scaled to its own diagonal ([`super::digits`],
//!   *The floor*), so the row is kept.
//! - Each solve first judges whether the system keeps a digit (the ridge's
//!   certificate, else the long way, [`super::digits`]); past the limit the
//!   window predicts nothing and names `ill_conditioned`.
//! - Solving `L_W L_W^T v_y = y_W` gives `alpha = v_y` (without intercept),
//!   matches `sklearn.kernel_ridge.KernelRidge(alpha=ridge, sample_weight=w)`.
//!   With `fit_intercept = true`, solving `L_W L_W^T v_1 = 1` gives
//!   `b = (1^T v_y) / (1^T v_1)` and `alpha = v_y - v_1 b^T`, matching
//!   `Nystroem + Ridge(alpha=ridge, fit_intercept=True, sample_weight=w)`.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Stamp;

use super::KrlsCfg;
use super::ald::{back_solve_lower_t_in_place, forward_solve_lower, tri_len, tri_row};
use super::digits::{
    Counter, carries_no_digit, count, floored_pivot, kernel_rounding, ridge_certifies, row_ratio,
};
use super::kernel::KernelEval;

/// The least bound on the rows a `window_size` window can hold: its
/// state's `L_W` alone takes `4 w (w + 1)` bytes, so under a cap of `c`
/// bytes `w` is at most `√(c / 4)`, which at any cap to 64 MiB is at most
/// this. The certificate reads the bound as the most drops a held row has
/// seen ([`super::digits`]); a larger cap raises it ([`clock_rows_max`]).
const CLOCK_ROWS_MAX: usize = 1 << 12;

/// The most rows a `window_size` window holds under a cap of `cap` bytes:
/// `⌊√(cap / 4)⌋`, and never below [`CLOCK_ROWS_MAX`], so every
/// cap to 64 MiB reads the bound it always read (the verdict is the long
/// way's either way; the bound decides only which way runs).
pub(super) fn clock_rows_max(cap: u64) -> usize {
    let w = (cap / 4).isqrt();
    usize::try_from(w).unwrap_or(usize::MAX).max(CLOCK_ROWS_MAX)
}

/// A lower bound on the certificate's `ρ` over the rows held: the least
/// row ratio pushed since it was last made exact ([`WindowState::solve`]),
/// NaN where unknown (a state just read). Never state, and no part of the
/// window's equality: two windows of the same rows are the same window
/// whatever bound each has kept.
#[derive(Debug, Clone, Copy)]
pub(super) struct RatioBound(pub f64);

impl RatioBound {
    fn unknown() -> Self {
        Self(f64::NAN)
    }
}

impl PartialEq for RatioBound {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

/// Scratch buffers reused across rows in sliding-window mode.
#[derive(Debug, Clone, Default)]
pub(super) struct WinScratch {
    pub kv: Vec<f64>,
    pub z: Vec<f64>,
    pub rhs: Vec<f64>,
    pub v1: Vec<f64>,
    pub drop_v: Vec<f64>,
    /// The rows' diagonals and the long way's working space.
    pub judge: Vec<f64>,
}

/// Serialized state of sliding-window KRLS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct WindowState {
    /// Window feature rows, oldest first, flat `len * k`.
    pub x: VecDeque<f64>,
    /// Window target rows, oldest first, flat `len * T`.
    pub y: VecDeque<f64>,
    /// Window positive row weights, oldest first, length `len`.
    pub w: VecDeque<f64>,
    /// Row stamps under `window_clock`, oldest first, length `len` (empty under
    /// `window_rows`).
    pub stamp: VecDeque<Stamp>,
    /// Packed row-major lower-triangular Cholesky factor `L_W` of
    /// `K_W + ridge * sized * diag(1 / w)`, length `len * (len + 1) / 2`.
    pub l_w: Vec<f64>,
    /// The mean weight the ridge in `L_W` was sized at: the ridge is `r`
    /// pseudo-rows of the window's mean weight `m = Σ w / len`, so that a
    /// factor on every weight moves no fit, held lazily ([`Self::solve`]).
    /// 1, and not written, while every weight has been 0 or 1, and in a
    /// state saved before it.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub sized: f64,
    /// Cached dual coefficients `alpha`, flat `T x len` (target-major). Never state.
    #[serde(skip)]
    pub alpha: Vec<f64>,
    /// Cached intercept `b`, length `T` (zeros when `!fit_intercept`). Never state.
    #[serde(skip)]
    pub intercept: Vec<f64>,
    /// The last solve found the system past the limit at which a solve
    /// keeps a digit ([`super::digits`]): the window predicts nothing.
    /// Never state: a restore solves again.
    #[serde(skip)]
    pub past: bool,
    /// A lower bound on the certificate's ratio over the rows held.
    #[serde(skip, default = "RatioBound::unknown")]
    pub ratio: RatioBound,
}

impl WindowState {
    pub fn new(n_targets: usize) -> Self {
        Self {
            x: VecDeque::new(),
            y: VecDeque::new(),
            w: VecDeque::new(),
            stamp: VecDeque::new(),
            l_w: Vec::new(),
            sized: 1.0,
            alpha: Vec::new(),
            intercept: vec![0.0; n_targets],
            past: false,
            ratio: RatioBound(f64::INFINITY),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.w.len()
    }

    /// Exact sum of weights currently inside the window.
    #[inline]
    pub fn weight_sum(&self) -> f64 {
        self.w.iter().copied().sum()
    }

    /// Count how many rows have left the clock window at `now` (read-only,
    /// used to check `HeldCap` atomically before any mutation). Every row,
    /// not the leading ones alone: under a label clock a row learned late
    /// sits behind rows younger than it (PLAN 670), and leaves by its own
    /// time.
    pub fn expired_count(&self, cfg: &KrlsCfg, now: Stamp) -> usize {
        let Some(span) = cfg.window_clock else {
            return 0;
        };
        self.stamp
            .iter()
            .filter(|&&s| cfg.closed.has_left(now, s, span))
            .count()
    }

    /// Drop every row that has left the clock window at `now`
    /// ([`Self::expired_count`]), each by [`Self::drop_at`].
    pub fn drop_expired(
        &mut self,
        cfg: &KrlsCfg,
        now: Stamp,
        k: usize,
        n_targets: usize,
        drop_v: &mut Vec<f64>,
    ) {
        let Some(span) = cfg.window_clock else {
            return;
        };
        // Oldest first, as the rows came: a stream in order drops its
        // leading rows by the rotations it always took.
        let mut i = 0;
        while i < self.stamp.len() {
            if cfg.closed.has_left(now, self.stamp[i], span) {
                self.drop_at(i, k, n_targets, drop_v);
            } else {
                i += 1;
            }
        }
    }

    /// Predict all targets into `pred` (length `T`) at feature vector `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_into(
        &self,
        kern: KernelEval<'_>,
        x: &[f64],
        w_target: &[f64],
        min_weight: f64,
        k: usize,
        n_targets: usize,
        kv_buf: &mut Vec<f64>,
        pred: &mut Vec<f64>,
    ) {
        let len = self.len();
        pred.clear();
        pred.resize(n_targets, f64::NAN);
        if len == 0 || self.past {
            return;
        }
        kern.eval_deque(&self.x, len, k, x, kv_buf);
        if !kv_buf.iter().all(|v| v.is_finite()) {
            return;
        }
        for t in 0..n_targets {
            if w_target[t] >= min_weight {
                let al = &self.alpha[t * len..(t + 1) * len];
                let mut dot = 0.0;
                for (&kvi, &ai) in kv_buf.iter().zip(al) {
                    dot += kvi * ai;
                }
                let val = self.intercept[t] + dot;
                if val.is_finite() {
                    pred[t] = val;
                }
            }
        }
    }

    /// Drop the oldest row from the ring ([`Self::drop_at`] at 0).
    pub fn drop_oldest(&mut self, k: usize, n_targets: usize, drop_v: &mut Vec<f64>) {
        self.drop_at(0, k, n_targets, drop_v);
    }

    /// Drop row `at` and update `L_W` by orthogonal Givens rotations: the
    /// rows before it keep theirs; the rows after it lose their column `at`,
    /// `l`, and their block takes it back, `L_22 L_22^T + l l^T`.
    pub fn drop_at(&mut self, at: usize, k: usize, n_targets: usize, drop_v: &mut Vec<f64>) {
        let m = self.len();
        if at >= m {
            return;
        }
        self.x.drain(at * k..(at + 1) * k);
        self.y.drain(at * n_targets..(at + 1) * n_targets);
        self.w.remove(at);
        if at < self.stamp.len() {
            self.stamp.remove(at);
        }
        let nm = m - 1;
        if nm == 0 {
            self.l_w.clear();
            self.ratio = RatioBound(f64::INFINITY);
            return;
        }
        // Extract column `at` of rows `at+1..m` into `drop_v`, and compact
        // each of those rows in place, without it, one row up.
        drop_v.clear();
        drop_v.reserve(nm - at);
        for i in at..nm {
            let old_row = tri_row(i + 1);
            drop_v.push(self.l_w[old_row + at]);
            let dst = tri_row(i);
            self.l_w.copy_within(old_row..old_row + at, dst);
            self.l_w
                .copy_within(old_row + at + 1..old_row + i + 2, dst + at);
        }
        self.l_w.truncate(tri_len(nm));

        // Positive rank-1 Cholesky update of the trailing block:
        // `L_22 <- chol(L_22 L_22^T + drop_v drop_v^T)`.
        for i in at..nm {
            let vi = drop_v[i - at];
            if vi == 0.0 {
                continue;
            }
            let diag_idx = tri_row(i) + i;
            let lii = self.l_w[diag_idx];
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
            self.l_w[diag_idx] = rho;
            for j in i + 1..nm {
                let idx = tri_row(j) + i;
                let a = self.l_w[idx];
                let b = drop_v[j - at];
                self.l_w[idx] = c * a + s * b;
                drop_v[j - at] = c * b - s * a;
            }
        }
    }

    /// Add one learned row `(x, y, w)` (and optional `stamp`) to the window.
    /// Returns `false` if the kernel evaluation or Schur complement overflows.
    #[allow(clippy::too_many_arguments)]
    pub fn push_row(
        &mut self,
        cfg: &KrlsCfg,
        kern: KernelEval<'_>,
        x: &[f64],
        y: &[Option<f64>],
        w: f64,
        stamp: Option<Stamp>,
        sc: &mut WinScratch,
    ) -> bool {
        let t_cnt = cfg.n_targets;
        let m = self.len();
        // An empty window holds no ridge: the first row's is sized at its
        // own weight, the window's mean with it in.
        let sized = if m == 0 { w } else { self.sized };
        let Some(ratio) = self.factor_row(cfg, kern, x, m, w, sized, sc) else {
            return false;
        };
        self.sized = sized;

        // Commit row to `L_W` and ring buffers.
        self.l_w.extend_from_slice(&sc.z);
        self.x.extend(x.iter().copied());
        for yj in y.iter().take(t_cnt) {
            self.y.push_back(yj.expect("all targets present"));
        }
        self.w.push_back(w);
        if let Some(st) = stamp {
            self.stamp.push_back(st);
        }
        // An unknown bound stays unknown (`f64::min` would drop the NaN).
        if !self.ratio.0.is_nan() {
            self.ratio.0 = self.ratio.0.min(ratio);
        }
        true
    }

    /// The row of `L_W` a row `x` of weight `w` adds after the first `m`
    /// rows of `l_w`, at the ridge `r sized / w`, into `sc.z` (its
    /// diagonal last), and the row's certificate ratio: `None` where the
    /// kernel evaluation or the Schur complement overflows.
    #[allow(clippy::too_many_arguments)]
    fn factor_row(
        &self,
        cfg: &KrlsCfg,
        kern: KernelEval<'_>,
        x: &[f64],
        m: usize,
        w: f64,
        sized: f64,
        sc: &mut WinScratch,
    ) -> Option<f64> {
        let k = cfg.n_features;
        let knn = kern.eval_self(x);
        let reg = cfg.ridge * sized / w;
        if !(knn.is_finite() && reg.is_finite()) {
            return None;
        }
        kern.eval_deque(&self.x, m, k, x, &mut sc.kv);
        if !sc.kv.iter().all(|v| v.is_finite()) {
            return None;
        }
        forward_solve_lower(&self.l_w, m, &sc.kv, &mut sc.z);
        if !sc.z.iter().all(|v| v.is_finite()) {
            return None;
        }
        let z_norm2: f64 = sc.z.iter().map(|v| v * v).sum();
        let s = (knn - z_norm2) + reg;
        // Not a number, or an overflow: the row is not learned.
        if !s.is_finite() {
            return None;
        }
        // A pivot at the rounding of its diagonal is floored, not dropped,
        // and its row held to its own diagonal.
        let a = knn + reg;
        let s = floored_pivot(s, reg, a, z_norm2, &mut sc.z);
        let diag = s.sqrt();
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        sc.z.push(diag);
        Some(row_ratio(reg, a))
    }

    /// The ridge in `L_W` re-sized to the window's mean weight `m = Σ w /
    /// len` where the one it holds, `r sized`, is off it by more than
    /// [`crate::own_size::resize_due`] allows (the window does not decay):
    /// `L_W` factored again, row by row, at `r m / w`. Each diagonal moves,
    /// so the `len` rank-1 changes cost what the factor's own build does.
    /// A row the build cannot factor leaves the old one in place.
    fn resize_ridge(&mut self, cfg: &KrlsCfg, kern: KernelEval<'_>, sc: &mut WinScratch) {
        let len = self.len();
        if len == 0 {
            return;
        }
        let total = self.weight_sum();
        let m = total / len as f64;
        if !(m.is_finite() && m > 0.0)
            || m == self.sized
            || !crate::own_size::resize_due(cfg.ridge, 1.0, m, self.sized, len as f64)
        {
            return;
        }
        let k = cfg.n_features;
        let old = std::mem::take(&mut self.l_w);
        let mut least = f64::INFINITY;
        let mut row = Vec::with_capacity(k);
        for i in 0..len {
            row.clear();
            row.extend(self.x.range(i * k..(i + 1) * k).copied());
            match self.factor_row(cfg, kern, &row, i, self.w[i], m, sc) {
                Some(ratio) => {
                    least = least.min(ratio);
                    self.l_w.extend_from_slice(&sc.z);
                }
                None => {
                    self.l_w = old;
                    return;
                }
            }
        }
        self.sized = m;
        self.ratio = RatioBound(least);
    }

    /// Recompute cached dual weights `alpha` and `intercept` from `(L_W, y)`.
    pub fn solve(&mut self, cfg: &KrlsCfg, kern: KernelEval<'_>, sc: &mut WinScratch) {
        let m = self.len();
        let t_cnt = cfg.n_targets;
        self.alpha.clear();
        self.alpha.resize(t_cnt * m, 0.0);
        self.intercept.clear();
        self.intercept.resize(t_cnt, 0.0);
        self.past = false;
        if m == 0 {
            return;
        }
        self.resize_ridge(cfg, kern, sc);
        self.past = self.judge(cfg, kern, sc);
        if self.past {
            return;
        }
        for t in 0..t_cnt {
            sc.rhs.clear();
            sc.rhs.reserve(m);
            for i in 0..m {
                sc.rhs.push(self.y[i * t_cnt + t]);
            }
            forward_solve_lower(&self.l_w, m, &sc.rhs, &mut sc.z);
            back_solve_lower_t_in_place(&self.l_w, m, &mut sc.z);
            self.alpha[t * m..(t + 1) * m].copy_from_slice(&sc.z);
        }
        if cfg.fit_intercept {
            sc.rhs.clear();
            sc.rhs.resize(m, 1.0);
            forward_solve_lower(&self.l_w, m, &sc.rhs, &mut sc.v1);
            back_solve_lower_t_in_place(&self.l_w, m, &mut sc.v1);
            let denom: f64 = sc.v1.iter().copied().sum();
            if denom > 0.0 && denom.is_finite() {
                for t in 0..t_cnt {
                    let al = &mut self.alpha[t * m..(t + 1) * m];
                    let num: f64 = al.iter().copied().sum();
                    let b = num / denom;
                    self.intercept[t] = b;
                    for (ai, &v1i) in al.iter_mut().zip(&sc.v1) {
                        *ai -= v1i * b;
                    }
                }
            }
        }
    }

    /// Whether the window's system is past the limit at which a solve keeps
    /// a digit ([`super::digits`]): the ridge's certificate on the kept
    /// bound, then on the exact one, then the long way. The certificate
    /// decides only where the long way would decide the same, and a kept
    /// bound is at most the exact one, so the verdict is a function of the
    /// rows held whichever ran.
    fn judge(&mut self, cfg: &KrlsCfg, kern: KernelEval<'_>, sc: &mut WinScratch) -> bool {
        let m = self.len();
        let k = cfg.n_features;
        let rows_max = cfg.window_rows.unwrap_or_else(|| clock_rows_max(cfg.cap()));
        let c_k = kernel_rounding(kern, k);
        if ridge_certifies(self.ratio.0, m, rows_max, c_k) {
            count(Counter::Certified);
            return false;
        }
        // The rows' diagonals as each push formed them, and the exact bound.
        sc.judge.clear();
        sc.judge.resize(4 * m, 0.0);
        let (a, work) = sc.judge.split_at_mut(m);
        let mut least = f64::INFINITY;
        for (j, aj) in a.iter_mut().enumerate() {
            let knn = kern.eval_self_iter(self.x.range(j * k..(j + 1) * k).copied());
            let reg = cfg.ridge * self.sized / self.w[j];
            *aj = knn + reg;
            least = least.min(row_ratio(reg, *aj));
        }
        self.ratio = RatioBound(least);
        if ridge_certifies(least, m, rows_max, c_k) {
            count(Counter::Certified);
            return false;
        }
        carries_no_digit(&self.l_w, a, work)
    }

    /// Validate deserialized state shape and numerical invariants (`STATE-3`).
    pub fn has_shape(&self, cfg: &KrlsCfg) -> bool {
        let k = cfg.n_features;
        let t = cfg.n_targets;
        let m = self.w.len();
        if cfg.window_rows.is_some_and(|cap| m > cap) {
            return false;
        }
        let expected_stamps = if cfg.window_clock.is_some() { m } else { 0 };
        if self.x.len() != m * k
            || self.y.len() != m * t
            || self.stamp.len() != expected_stamps
            || self.l_w.len() != tri_len(m)
        {
            return false;
        }
        if !self.x.iter().all(|v| v.is_finite())
            || !self.y.iter().all(|v| v.is_finite())
            || !self.w.iter().all(|v| v.is_finite() && *v > 0.0)
            || !self.l_w.iter().all(|v| v.is_finite())
            || !(self.sized.is_finite() && self.sized > 0.0)
        {
            return false;
        }
        for i in 0..m {
            if self.l_w[tri_row(i) + i] <= 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod clock_rows_tests {
    use super::{CLOCK_ROWS_MAX, clock_rows_max};

    /// The bound is the old constant at every cap to 64 MiB, and past it
    /// covers every window the cap can hold: `4 w (w + 1) <= cap` gives
    /// `w <= bound` (PLAN 700).
    #[test]
    fn the_clock_windows_row_bound_follows_the_cap() {
        assert_eq!(clock_rows_max(256 << 10), CLOCK_ROWS_MAX);
        assert_eq!(clock_rows_max(64 << 20), CLOCK_ROWS_MAX);
        assert!(clock_rows_max((64 << 20) + 4 * 8193) > CLOCK_ROWS_MAX);
        for cap in [(64u64 << 20) + 1, 1 << 30, 1 << 40, u64::MAX] {
            let w = clock_rows_max(cap) as u64;
            assert!(w >= CLOCK_ROWS_MAX as u64);
            // One more row than the bound would pass the cap.
            let next = u128::from(w) + 1;
            assert!(4 * next * (next + 1) > u128::from(cap), "{cap}");
        }
    }
}
