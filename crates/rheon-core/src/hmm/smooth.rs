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

use crate::{ClockValue, SMOOTH_STOOD, SmoothedRow, Stamp};

/// The span form (`smooth_span = Δ`): for each learned row `n`, the
/// smoothed posterior `γ_{n | rows before the clock reached p(n) + Δ}`.
///
/// The ring then holds every seeded learned row of the last `Δ` of clock,
/// its stamp beside it. On the first row of positive weight at least `Δ`
/// past `p(n)` (decided on the stamps, [`Stamp::cmp_span`]), before that row
/// is read, the rows whose span it closes take their values from one
/// backward pass from the newest learned row `t`:
///
/// ```text
/// β_t       = 1
/// β_{s-1}   ∝ Π_s · (f_s ⊙ β_s),   s = t, t-1, …, n+1
/// γ_n       ∝ α_n ⊙ β_n
/// ```
///
/// `Π_s` is the row's own matrix under `tvtp`, else the one the newest row
/// read, as the rows form reads its row's for every step. So on a row
/// clock `smooth_span = D` is `smooth_lag = D - 1` to the bit, carried a
/// row later. A break that clears the ring (`clear_lags`) first closes
/// every row still open, with what the ring holds: none is dropped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct HmmSpan {
    /// `Δ`, in clock units.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub(super) span: f64,
    /// The stamps of the ring's rows, oldest first.
    stamps: VecDeque<Stamp>,
    /// The matrix the newest row read, `K*K`; empty before one is learned.
    last_pi: Vec<f64>,
    /// Values closed and not yet taken, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    closed: Vec<SmoothedRow>,
    /// `Δ` in exact integer nanoseconds on a temporal clock (derived from the
    /// spec, not persisted).
    #[serde(skip)]
    span_ns: Option<i128>,
}

impl PartialEq for HmmSpan {
    fn eq(&self, other: &Self) -> bool {
        self.span.to_bits() == other.span.to_bits()
            && self.stamps == other.stamps
            && self.last_pi == other.last_pi
            && self.closed == other.closed
    }
}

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
    /// Under `smooth_span`, the span form (the lag is then 0). Written only
    /// then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    span: Option<Box<HmmSpan>>,
    /// Reusable backward-pass scratch vectors (`beta`, `next`), ephemeral.
    #[serde(skip)]
    beta: Vec<f64>,
    #[serde(skip)]
    next: Vec<f64>,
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
            && self.span == other.span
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
            .field("span", &self.span)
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
            span: None,
            beta: Vec::new(),
            next: Vec::new(),
        }
    }

    /// A smoother of the span form, `span` clock units (no lag).
    pub(super) fn new_span(span: f64, tvtp: bool) -> Self {
        let mut s = Self::new(0, tvtp);
        s.span = Some(Box::new(HmmSpan {
            span,
            stamps: VecDeque::new(),
            last_pi: Vec::new(),
            closed: Vec::new(),
            span_ns: None,
        }));
        s
    }

    /// `Δ`, under the span form.
    pub(super) fn span(&self) -> Option<f64> {
        self.span.as_ref().map(|s| s.span)
    }

    /// `Δ` in exact integer nanoseconds on a temporal clock.
    pub(super) fn span_ns(&self) -> Option<i128> {
        self.span.as_ref().and_then(|s| s.span_ns)
    }

    /// Set `Δ` in exact integer nanoseconds for temporal clocks.
    pub(super) fn set_span_ns(&mut self, ns: Option<i128>) {
        if let Some(sp) = self.span.as_deref_mut() {
            sp.span_ns = ns;
        }
    }

    /// The bytes the span form holds with `rows` rows in its ring, for `k`
    /// states: each row's likelihoods, posterior, label and stamp (and its
    /// matrix under `tvtp`), the newest row's matrix and the pass's two
    /// vectors.
    pub(super) fn span_bytes(k: usize, rows: usize, tvtp: bool) -> u64 {
        let (k, rows) = (k as u64, rows as u64);
        let per = 16u64
            .saturating_mul(k)
            .saturating_add(40)
            .saturating_add(if tvtp { 8u64.saturating_mul(k * k) } else { 0 });
        rows.saturating_mul(per)
            .saturating_add(8u64.saturating_mul(k * k))
            .saturating_add(16u64.saturating_mul(k))
    }

    /// The rows the span form's ring holds.
    pub(super) fn span_rows(&self) -> Option<usize> {
        self.span.as_ref().map(|s| s.stamps.len())
    }

    /// Close every row whose stamp `now` is at least `len` (or `len_ns` on a
    /// temporal clock) past, oldest first, each with its value from one
    /// backward pass.
    pub(super) fn close(&mut self, now: Stamp, len: f64, len_ns: Option<i128>) {
        let Some(sp) = self.span.as_ref() else {
            return;
        };
        let count = sp
            .stamps
            .iter()
            .take_while(|&&st| now.cmp_span_ns(st, len, len_ns) != std::cmp::Ordering::Less)
            .count();
        self.close_first(count);
    }

    /// Close every row still open in the span ring (e.g. before a reset).
    pub(super) fn close_all(&mut self) {
        self.close_first(self.fring.len());
    }

    /// Prepend previously closed values ahead of any already waiting.
    pub(super) fn push_closed(&mut self, mut rows: Vec<SmoothedRow>) {
        if rows.is_empty() {
            return;
        }
        if let Some(sp) = self.span.as_deref_mut() {
            rows.append(&mut sp.closed);
            sp.closed = rows;
        }
    }

    /// Close the ring's oldest `count` rows.
    #[inline(never)]
    fn close_first(&mut self, count: usize) {
        let n = self.fring.len();
        let count = count.min(n);
        if count == 0 {
            return;
        }
        let Some(sp) = self.span.as_deref_mut() else {
            return;
        };
        let k = self.posts.front().map_or(0, Vec::len);
        self.beta.clear();
        self.beta.resize(k, 1.0);
        self.next.resize(k, 0.0);
        let mut ok = true;
        let tvtp = self.tvtp;
        let last_pi = &sp.last_pi[..];
        if tvtp {
            for s in (count..n).rev() {
                if ok
                    && !Self::backward_step(
                        &self.pis[s],
                        &self.fring[s],
                        &self.beta,
                        &mut self.next,
                    )
                {
                    ok = false;
                }
                std::mem::swap(&mut self.beta, &mut self.next);
            }
        } else {
            for s in (count..n).rev() {
                if ok && !Self::backward_step(last_pi, &self.fring[s], &self.beta, &mut self.next) {
                    ok = false;
                }
                std::mem::swap(&mut self.beta, &mut self.next);
            }
        }
        let start = sp.closed.len();
        sp.closed.reserve(count);
        for s in (0..count).rev() {
            let alpha = &self.posts[s];
            let mut coef = Vec::with_capacity(k);
            let mut sum = 0.0;
            for (&a, &b) in alpha.iter().zip(&self.beta) {
                let v = a * b;
                coef.push(v);
                sum += v;
            }
            if !(ok && sum > 0.0 && sum.is_finite()) {
                coef.fill(f64::NAN);
            } else {
                for v in &mut coef {
                    *v /= sum;
                }
            }
            let label = self.labels[s].unwrap_or(ClockValue::F64(f64::NAN));
            sp.closed.push(SmoothedRow {
                target: 0,
                label,
                held: SMOOTH_STOOD,
                coef,
                var: Vec::new(),
            });
            if s == 0 {
                break;
            }
            let pi_s = if tvtp { &self.pis[s][..] } else { last_pi };
            if ok && !Self::backward_step(pi_s, &self.fring[s], &self.beta, &mut self.next) {
                ok = false;
            }
            std::mem::swap(&mut self.beta, &mut self.next);
        }
        if count > 1 {
            sp.closed[start..].reverse();
        }
        self.labels.drain(..count);
        self.fring.drain(..count);
        self.posts.drain(..count);
        if tvtp {
            self.pis.drain(..count);
        }
        sp.stamps.drain(..count);
    }

    /// The values closed and not yet taken, appended to `out`; `false`
    /// without the span form.
    pub(super) fn take_closed(&mut self, out: &mut Vec<SmoothedRow>) -> bool {
        match self.span.as_deref_mut() {
            Some(sp) => {
                out.append(&mut sp.closed);
                true
            }
            None => false,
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
        if self.span.is_some() || self.fring.len() < self.lag {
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
    pub(super) fn advance(
        &mut self,
        pi: &[f64],
        f_cur: &[f64],
        post: &[f64],
        emitted_ok: bool,
        stamp: Option<Stamp>,
    ) {
        let lbl = self
            .next_label
            .take()
            .unwrap_or(ClockValue::F64(self.row_index as f64));
        if let Some(sp) = self.span.as_deref_mut() {
            sp.stamps
                .push_back(stamp.unwrap_or(Stamp::from(self.row_index as f64)));
            sp.last_pi.clear();
            sp.last_pi.extend_from_slice(pi);
        }
        self.row_index += 1;
        if self.span.is_some() {
            self.last_valid = false;
            self.last_emitted = None;
        } else if self.fring.len() == self.lag {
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
        if emitted_ok && self.span.is_none() && self.fring.len() == self.lag {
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
        // The span form closes every row still open first, with what the
        // ring holds.
        self.close_first(self.fring.len());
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
        let span_ok = match self.span.as_deref() {
            None => self.lag >= 1,
            Some(sp) => {
                self.lag == 0
                    && sp.span > 0.0
                    && sp.span.is_finite()
                    && sp.stamps.len() == n
                    && sp.stamps.iter().all(|s| s.is_finite())
                    && (sp.last_pi.len() == k * k || (n == 0 && sp.last_pi.is_empty()))
                    && sp.closed.iter().all(|r| r.coef.len() == k)
            }
        };
        self.lag == expected_lag
            && span_ok
            && (self.span.is_some() || n <= self.lag)
            && self.tvtp == tvtp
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

#[cfg(test)]
#[path = "smooth/ae_tests.rs"]
mod ae_tests;
#[cfg(test)]
mod mutant_tests;
