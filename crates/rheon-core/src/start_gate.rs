//! The start gate: `rls`'s and a linear-Gaussian `kalman`'s noise gate under
//! the bound, which withholds a fit until the rows since its start have
//! pinned it, and then stays open.
//!
//! **What it asks.** A fit of `e` coefficients from `n` rows of equal weight
//! predicts a row it has not seen with an estimation variance of `e / (n -
//! e - 1)` of the noise ([`crate::bound_ratio`]), so the gate opens at the
//! first row where
//!
//! ```text
//! sqrt(1 + e / (N - e - 1)) < max_error_inflation        (√2: N > 2 e + 1)
//! ```
//!
//! with `N` the rows learned since the fit started,
//!
//! ```text
//! N = Σ min(1, w / w̄)        w̄ the decayed mean weight, the row's own in it
//! ```
//!
//! not aged by the decay. Read at the size of the fit's own memory, the
//! bound of a short memory is a constant of the spec: a filter that keeps
//! 14 rows' worth of 20 coefficients is never let out, though its settled
//! error is about the noise's and no further row changes it. A start gate
//! withholds only what more rows cure: the rows on which a fit still
//! carries its start. What a settled fit's own memory costs it is the
//! spec's choice, and the statistic the model reports once it is open.
//!
//! **Why a row counts at most once.** At weights of one size `N` is the
//! count of rows, and so is Kish's size `(Σw)²/Σw²`. At uneven ones Kish's
//! size of the whole history is held down for good by one early heavy row:
//! a first row of weight 100 before rows of weight 1 leaves it under 23
//! until row 390, and one of 10,000 until about row 38,000, long after the
//! decay has forgotten it. A row far heavier than the rest pins about one
//! direction, so it counts for one row, and a light one for its share of a
//! usual row. Kish's size of weights capped at `w̄` is at least `Σ min(w, w̄)
//! / w̄` (`Σ m² <= w̄ Σ m` for `m <= w̄`), so at a steady `w̄` the count claims
//! no more than the bound's own size of the rows so capped. `N` is free of
//! the weights' unit, as `w̄` moves with it.
//!
//! **Weights that rise.** `N` judges each row by the mean weight of its own
//! time. Rows of weight 1e-6 count one each while they are all there is, and
//! would still count so once rows of weight 1 have come and the fit is read
//! from those alone. So the size the gate reads is the smaller of the count
//! and the same capped weights at the mean weight now,
//!
//! ```text
//! n = min(N, M / w̄_now)        M = Σ min(w_j, w̄_j)
//! ```
//!
//! which is `N` at weights of one size, and at falling ones, where `M /
//! w̄_now` is the larger. 15 rows of weight 1e-6 before rows of weight 1 took
//! 10 features to an opening on 8 rows that counted; `M` starts the count
//! again from them, and waits until `w̄`, which the light rows hold down,
//! has come up.
//!
//! **The size of the rows the fit holds.** The start's size errs toward
//! withholding: weights that grow by a share `g` a row without end hold it
//! at about `1 / g` for good, where Kish's size of the rows the fit holds,
//! each at the weight its own decay leaves it, is
//!
//! ```text
//! n_held = s₁² / s₂        s₁ = Σ λ^age w,   s₂ = Σ λ^(2 age) w²
//! ```
//!
//! `(2 + g) / g` with no decay, about twice that. The bound holds at either
//! size: at `n_held` it is the bound of `ewridge`'s gate, read at the
//! weights the estimate is made with, and at the start's size it says what
//! the rows so far have cured. So the gate reads the larger,
//!
//! ```text
//! n = max(min(N, M / w̄_now), n_held)
//! ```
//!
//! and never opens later than a gate on `n_held` alone would. At equal
//! weights `n_held <= N`, equal with no decay, and the count decides;
//! `n_held` decides at weights that drift, up or down. Growth and decay together past about `1 / e` a row
//! hold both sizes at `2 e + 1` or under, and the gate never opens.
//!
//! **Latch.** Once open it stays open, whatever the weights or the clock do
//! after. It closes, and counts from 0, only where the fit itself starts
//! again: a reset, or a covariance sized afresh.
//!
//! **State.** Two numbers a gate, `N` and `M`, while closed, nothing once
//! open. `n_held` is the model's own to keep.

use serde::{Deserialize, Serialize};

/// The limit a gate opens under until it is told another
/// ([`crate::OnlineModel::set_inflation_limit`]): `√2`, estimation variance
/// at the noise's, a spec's own default.
fn default_limit() -> f64 {
    std::f64::consts::SQRT_2
}

/// What a closed gate has counted since its fit started (the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
struct Count(
    /// `N = Σ min(1, w / w̄)`.
    f64,
    /// `M = Σ min(w, w̄)`.
    f64,
);

/// A gate a fit (the module doc): a list of one a target of `kalman`, of
/// one for `rls`, whose targets learn the same rows. Empty, and not written,
/// where the model's gate reads another form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct StartGate {
    /// The count while the gate is closed; `None` once it has opened.
    rows: Vec<Option<Count>>,
    /// `max_error_inflation`, a setting and not state.
    #[serde(skip, default = "default_limit")]
    limit: f64,
}

impl Default for StartGate {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            limit: default_limit(),
        }
    }
}

impl StartGate {
    /// Whether the model has no start gate: the form is another.
    #[inline]
    pub(crate) fn is_off(&self) -> bool {
        self.rows.is_empty()
    }

    /// `n` closed gates that have counted nothing, or none. One already on
    /// goes on.
    pub(crate) fn set_on(&mut self, on: bool, n: usize) {
        if !on {
            self.rows = Vec::new();
        } else if self.is_off() {
            self.rows = vec![Some(Count::default()); n];
        }
    }

    /// The limit the gates open under.
    pub(crate) fn set_limit(&mut self, limit: f64) {
        self.limit = limit;
    }

    /// The limit the gates open under.
    pub(crate) fn limit(&self) -> f64 {
        self.limit
    }

    /// Whether a loaded list is whole: `n` gates, each open or at a count
    /// of at least 0.
    pub(crate) fn fits(&self, n: usize) -> bool {
        self.rows.len() == n
            && self
                .rows
                .iter()
                .flatten()
                .all(|Count(n, m)| [n, m].iter().all(|v| v.is_finite() && **v >= 0.0))
    }

    /// Whether gate `i` is closed.
    #[inline]
    pub(crate) fn is_closed(&self, i: usize) -> bool {
        matches!(self.rows.get(i), Some(Some(_)))
    }

    /// The size gate `i` reads while it is closed: the larger of the rows
    /// since the start ([`Self::counted`]) and `held`, Kish's size of the
    /// rows the fit holds.
    #[inline]
    pub(crate) fn size(&self, i: usize, mean: f64, held: f64) -> Option<f64> {
        let n = self.counted(i, mean)?;
        Some(if held > n { held } else { n })
    }

    /// The rows gate `i` has counted since the start while it is closed,
    /// `min(N, M / mean)`, at `mean`, the decayed mean weight now.
    #[inline]
    pub(crate) fn counted(&self, i: usize, mean: f64) -> Option<f64> {
        let Count(n, m) = self.rows.get(i).copied().flatten()?;
        let now = m / mean;
        // A mean lost to the doubles' ends leaves the count.
        Some(if now < n { now } else { n })
    }

    /// Whether any gate is closed.
    #[inline]
    pub(crate) fn any_closed(&self) -> bool {
        self.rows.iter().any(Option::is_some)
    }

    /// Count a row fit `i` learned at its own weight `w`, the decayed mean
    /// weight `mean` with the row in it.
    #[inline]
    pub(crate) fn count(&mut self, i: usize, w: f64, mean: f64) {
        if let Some(Some(Count(n, m))) = self.rows.get_mut(i) {
            let share = w / mean;
            // A mean lost to the doubles' ends leaves the row whole.
            *n += if share < 1.0 { share } else { 1.0 };
            *m += if w > mean { mean } else { w };
        }
    }

    /// Whether `e` determined coefficients open gate `i` at its size
    /// ([`Self::size`]).
    #[inline]
    pub(crate) fn opens(&self, i: usize, e: f64, mean: f64, held: f64) -> bool {
        self.size(i, mean, held)
            .is_some_and(|n| crate::bound_ratio(e, n) < self.limit)
    }

    pub(crate) fn open(&mut self, i: usize) {
        self.rows[i] = None;
    }

    /// Close gate `i` and count from 0: its fit starts again.
    pub(crate) fn restart(&mut self, i: usize) {
        if let Some(r) = self.rows.get_mut(i) {
            *r = Some(Count::default());
        }
    }

    /// The gate of a fit merged from shards of an undecayed stream: open
    /// where any shard's is, since that shard's rows alone pinned the fit
    /// and the others only add to them; else at the sum of their counts, each read at
    /// `mean`, the mean weight of all their rows. Summed as counts, a shard
    /// of rows a millionth of another's weight would count whole beside it,
    /// as those rows do at the head of one stream. The sum is exact before
    /// its one rounding, so every order of the shards gives the same bits.
    pub(crate) fn merged<'a>(
        shards: impl Iterator<Item = &'a StartGate> + Clone,
        mean: f64,
    ) -> Self {
        let mut out = shards.clone().next().cloned().unwrap_or_default();
        for (i, r) in out.rows.iter_mut().enumerate() {
            let mut sum = crate::exact::Expansion::new();
            let mut closed = true;
            for s in shards.clone() {
                match s.counted(i, mean) {
                    Some(n) => sum.add(n),
                    None => closed = false,
                }
            }
            *r = closed.then(|| Count(sum.value(), sum.value() * mean));
        }
        out
    }
}

#[cfg(test)]
#[path = "start_gate/mutant_tests.rs"]
mod mutant_tests;
