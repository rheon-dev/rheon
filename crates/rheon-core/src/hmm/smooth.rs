//! Fixed-lag smoothing for [`super::Hmm`]: a ring of the last `L` learned
//! rows, each with its scaled emission likelihoods `f_s`, the filter's own
//! posterior after it `α_s`, and, under `tvtp`, the transition matrix it
//! read `Π_s`, beside their clock labels.
//!
//! On row `t`, once `L` seeded learned rows are held in the ring, with `Π_t`
//! the matrix the row reads and `f_t` its scaled likelihoods:
//!
//! ```text
//! α_{t-L}   the filter's posterior after row t-L, as it computed it
//! β_t       = 1
//! β_{s-1}   ∝ Π_s · (f_s ⊙ β_s),   s = t, t-1, …, t-L+1
//! γ_{t-L|t} ∝ α_{t-L} ⊙ β_{t-L}
//! ```
//!
//! Each backward step reads the matrix its own row had. Under `tvtp` that
//! is the row's `Π(z_s)`, kept in the ring: the matrix is the model there,
//! and the current row's read for every step was off by up to the whole
//! probability (review 584, M2-1). With counts the matrix every step reads
//! is the current one, which is the learned estimate of a parameter that
//! drifts. The forward anchor is the posterior the filter itself computed,
//! in logs, so it carries every row's evidence; re-deriving it from scaled
//! likelihoods underflowed to 0 where the filter's logs did not, and a
//! failed step kept a stale anchor (M2-8).
//!
//! At fixed parameters (`params = ""` / `learn = false`) this agrees with
//! batch forward-backward (`hmmlearn.predict_proba(X[:t+1])[t-L]`, each row
//! with its own matrix under `tvtp`) to double round-off, holding
//! [`HmmSmoother::bytes`] a group. Zero-weight rows leave the ring
//! untouched; `clear_lags` clears it.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::ClockValue;

/// Persisted state of `hmm`'s fixed-lag smoother.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct HmmSmoother {
    lag: usize,
    /// Scaled emission likelihoods `exp(ln f_s - max ln f_s)` of the last
    /// `<= lag` seeded learned rows, oldest first.
    fring: VecDeque<Vec<f64>>,
    /// The filter's posterior after each row of `fring`.
    posts: VecDeque<Vec<f64>>,
    /// Under `tvtp`, the transition matrix each row of `fring` read, `K*K`
    /// row-major; empty otherwise.
    pis: VecDeque<Vec<f64>>,
    /// Whether the ring keeps each row's matrix (`tvtp`).
    tvtp: bool,
    /// Clock labels of the rows in `fring`, oldest first.
    labels: VecDeque<Option<ClockValue>>,
    /// Clock label handed for the next stepped row (`OnlineModel::label_next`).
    next_label: Option<ClockValue>,
    /// Monotone fallback counter when no `ClockValue` is handed.
    row_index: u64,
    /// Whether the most recent `step_into` emitted a smoothed row (ephemeral).
    #[serde(skip)]
    last_valid: bool,
    /// The clock label of the row emitted by the most recent `step_into`
    /// (ephemeral).
    #[serde(skip)]
    last_emitted: Option<ClockValue>,
}

impl PartialEq for HmmSmoother {
    fn eq(&self, other: &Self) -> bool {
        self.lag == other.lag
            && self.fring == other.fring
            && self.posts == other.posts
            && self.pis == other.pis
            && self.tvtp == other.tvtp
            && self.labels == other.labels
            && self.next_label == other.next_label
            && self.row_index == other.row_index
    }
}

impl std::fmt::Debug for HmmSmoother {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HmmSmoother")
            .field("lag", &self.lag)
            .field("fring", &self.fring)
            .field("posts", &self.posts)
            .field("pis", &self.pis)
            .field("tvtp", &self.tvtp)
            .field("labels", &self.labels)
            .field("next_label", &self.next_label)
            .field("row_index", &self.row_index)
            .finish()
    }
}

impl HmmSmoother {
    /// Bytes held by one group's smoother for `k` states and lag `lag`:
    /// `8·k·(2·lag + 2)` for the likelihoods and posteriors in the ring and
    /// the backward pass's two vectors, `16·lag` for the clock labels, and
    /// under `tvtp` `8·k²·lag` for each row's matrix.
    pub(crate) fn bytes(k: usize, lag: usize, tvtp: bool) -> u64 {
        let (k, lag) = (k as u64, lag as u64);
        let state = 8u64
            .saturating_mul(k)
            .saturating_mul(lag.saturating_mul(2).saturating_add(2));
        let stamps = 16u64.saturating_mul(lag);
        let pis = if tvtp {
            8u64.saturating_mul(k.saturating_mul(k)).saturating_mul(lag)
        } else {
            0
        };
        state.saturating_add(stamps).saturating_add(pis)
    }

    pub(super) fn new(lag: usize, tvtp: bool) -> Self {
        Self {
            lag,
            fring: VecDeque::with_capacity(lag),
            posts: VecDeque::with_capacity(lag),
            pis: VecDeque::new(),
            tvtp,
            labels: VecDeque::with_capacity(lag),
            next_label: None,
            row_index: 0,
            last_valid: false,
            last_emitted: None,
        }
    }

    pub(super) fn label_next(&mut self, label: ClockValue) {
        self.next_label = Some(label);
    }

    /// Compute `γ_{t-L | t}` into `out[..k]` without mutating the ring.
    /// Returns `true` when the ring is full (`len == lag`) and the smoothed
    /// posterior is finite; writes `NaN` and returns `false` otherwise.
    pub(super) fn read(&self, pi: &[f64], f_cur: &[f64], out: &mut [f64]) -> bool {
        let k = out.len();
        if self.fring.len() < self.lag {
            out.fill(f64::NAN);
            return false;
        }
        let alpha = &self.posts[0];
        let mut beta = vec![1.0; k];
        let mut next = vec![0.0; k];
        if !Self::backward_step(pi, f_cur, &beta, &mut next) {
            out.fill(f64::NAN);
            return false;
        }
        std::mem::swap(&mut beta, &mut next);
        for s in (1..self.fring.len()).rev() {
            let pi_s = if self.tvtp { &self.pis[s][..] } else { pi };
            if !Self::backward_step(pi_s, &self.fring[s], &beta, &mut next) {
                out.fill(f64::NAN);
                return false;
            }
            std::mem::swap(&mut beta, &mut next);
        }
        let mut sum = 0.0;
        for i in 0..k {
            let v = alpha[i] * beta[i];
            out[i] = v;
            sum += v;
        }
        if !(sum > 0.0 && sum.is_finite()) {
            out.fill(f64::NAN);
            return false;
        }
        for v in out.iter_mut() {
            *v /= sum;
        }
        true
    }

    /// Fold a learned, seeded row into the ring: its matrix `pi`, scaled
    /// likelihoods `f_cur` and the filter's posterior after it `post`; and
    /// record whether this row emitted a smoothed posterior, `emitted_ok`
    /// (its read gave one), and for which clock label.
    pub(super) fn advance(&mut self, pi: &[f64], f_cur: &[f64], post: &[f64], emitted_ok: bool) {
        let lbl = self
            .next_label
            .take()
            .unwrap_or(ClockValue::F64(self.row_index as f64));
        self.row_index += 1;
        if self.fring.len() == self.lag {
            self.fring.pop_front();
            self.posts.pop_front();
            self.pis.pop_front();
            let out_lbl = self.labels.pop_front().flatten();
            self.last_valid = emitted_ok;
            self.last_emitted = if emitted_ok { out_lbl } else { None };
        } else {
            self.last_valid = false;
            self.last_emitted = None;
        }
        self.fring.push_back(f_cur.to_vec());
        self.posts.push_back(post.to_vec());
        if self.tvtp {
            self.pis.push_back(pi.to_vec());
        }
        self.labels.push_back(Some(lbl));
    }

    /// A zero-weight row: leave the ring untouched, drop any handed label, and
    /// record the peeked label if the row emitted a smoothed reading.
    pub(super) fn zero_weight(&mut self, emitted_ok: bool) {
        self.next_label = None;
        if emitted_ok && self.fring.len() == self.lag {
            self.last_valid = true;
            self.last_emitted = self.labels.front().copied().flatten();
        } else {
            self.last_valid = false;
            self.last_emitted = None;
        }
    }

    /// A failed or unseeded row: leave the ring untouched and emit nothing.
    pub(super) fn discard_row(&mut self) {
        self.next_label = None;
        self.last_valid = false;
        self.last_emitted = None;
    }

    /// Clear the ring on a clock reset or `clear_lags`: the next `lag`
    /// learned rows fill it again, the first of them anchored at the
    /// filter's posterior after it.
    pub(super) fn clear(&mut self) {
        self.fring.clear();
        self.posts.clear();
        self.pis.clear();
        self.labels.clear();
        self.next_label = None;
        self.last_valid = false;
        self.last_emitted = None;
    }

    /// Populate [`crate::Smoothed`] for the bank's `smoothed_for` column.
    pub(super) fn fill_smoothed(&self, out: &mut crate::Smoothed) {
        out.emitted.clear();
        out.label.clear();
        out.held.clear();
        out.coef.clear();
        out.var.clear();
        out.emitted.push(self.last_valid);
        out.label.push(self.last_emitted);
        out.held.push(crate::SMOOTH_STOOD);
    }

    pub(super) fn is_valid(&self, k: usize, expected_lag: usize, tvtp: bool) -> bool {
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        let n = self.fring.len();
        self.lag == expected_lag
            && self.lag >= 1
            && self.tvtp == tvtp
            && n <= self.lag
            && self.labels.len() == n
            && self.posts.len() == n
            && self.pis.len() == if tvtp { n } else { 0 }
            && self
                .fring
                .iter()
                .all(|f| f.len() == k && f.iter().copied().all(non_neg))
            && self.posts.iter().all(|p| {
                p.len() == k && p.iter().copied().all(non_neg) && p.iter().sum::<f64>() > 0.0
            })
            && self
                .pis
                .iter()
                .all(|p| p.len() == k * k && p.iter().copied().all(non_neg))
    }

    /// `out ∝ pi · (f ⊙ beta)`.
    fn backward_step(pi: &[f64], f: &[f64], beta: &[f64], out: &mut [f64]) -> bool {
        let k = beta.len();
        let mut sum = 0.0;
        for i in 0..k {
            let row = &pi[i * k..(i + 1) * k];
            let mut acc = 0.0;
            for j in 0..k {
                acc += row[j] * f[j] * beta[j];
            }
            out[i] = acc;
            sum += acc;
        }
        if !(sum > 0.0 && sum.is_finite()) {
            return false;
        }
        for v in out.iter_mut() {
            *v /= sum;
        }
        true
    }
}
