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
//! **Latch.** Once open it stays open, whatever the weights or the clock do
//! after. It closes, and counts from 0, only where the fit itself starts
//! again: a reset, or a covariance sized afresh.
//!
//! **State.** One number a fit while closed, nothing once open.

use serde::{Deserialize, Serialize};

/// The limit a gate opens under until it is told another
/// ([`crate::OnlineModel::set_inflation_limit`]): `√2`, estimation variance
/// at the noise's, a spec's own default.
fn default_limit() -> f64 {
    std::f64::consts::SQRT_2
}

/// A gate a fit (the module doc): a list of one a covariance of `kalman`,
/// of one for `rls`, whose targets learn the same rows. Empty, and not
/// written, where the model's gate reads another form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct StartGate {
    /// `N` while the gate is closed; `None` once it has opened.
    rows: Vec<Option<f64>>,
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
            self.rows = vec![Some(0.0); n];
        }
    }

    /// The limit the gates open under.
    pub(crate) fn set_limit(&mut self, limit: f64) {
        self.limit = limit;
    }

    /// Whether a loaded list is whole: `n` gates, each open or at a count
    /// of at least 0.
    pub(crate) fn fits(&self, n: usize) -> bool {
        self.rows.len() == n
            && self
                .rows
                .iter()
                .flatten()
                .all(|r| r.is_finite() && *r >= 0.0)
    }

    /// The rows gate `i` has counted, while it is closed.
    #[inline]
    pub(crate) fn closed(&self, i: usize) -> Option<f64> {
        self.rows.get(i).copied().flatten()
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
        if let Some(Some(n)) = self.rows.get_mut(i) {
            let share = w / mean;
            // A mean lost to the doubles' ends leaves the row whole.
            *n += if share < 1.0 { share } else { 1.0 };
        }
    }

    /// Whether `e` determined coefficients open gate `i` at its count.
    #[inline]
    pub(crate) fn opens(&self, i: usize, e: f64) -> bool {
        self.closed(i)
            .is_some_and(|n| crate::bound_ratio(e, n) < self.limit)
    }

    pub(crate) fn open(&mut self, i: usize) {
        self.rows[i] = None;
    }

    /// Close gate `i` and count from 0: its fit starts again.
    pub(crate) fn restart(&mut self, i: usize) {
        if let Some(r) = self.rows.get_mut(i) {
            *r = Some(0.0);
        }
    }

    /// The gate of a fit merged from shards of an undecayed stream: open
    /// where any shard's is, else at the sum of their counts. The sum is
    /// exact before its one rounding, so every order of the shards gives
    /// the same bits.
    pub(crate) fn merged<'a>(shards: impl Iterator<Item = &'a StartGate> + Clone) -> Self {
        let mut out = shards.clone().next().cloned().unwrap_or_default();
        for (i, r) in out.rows.iter_mut().enumerate() {
            *r = if shards.clone().any(|s| s.closed(i).is_none()) {
                None
            } else {
                let mut sum = crate::exact::Expansion::new();
                for s in shards.clone() {
                    sum.add(s.closed(i).unwrap_or(0.0));
                }
                Some(sum.value())
            };
        }
        out
    }
}
