//! The Huber refit: each target's first rows refit to convergence, once,
//! for `huber` ([`crate::Robust`]) and `sgd(loss = "huber")` ([`crate::Sgd`])
//! (docs/HUBER.md §3; docs/PLAN.md task 277). `quantile`'s refit, the
//! smoothed check loss's in place of IRLS, reads its buffers and rebuilds
//! its scale here too (`robust::quantile_refit`, task 278, D-Q2).
//!
//! **Why.** A stream weights each row once, by its residual against the fit
//! before it. Over the first rows that fit is close to least squares, so a
//! share of outliers pulls it, and the residual scale `s` learns the pulled
//! fit's residuals: a scale several times the noise's. The cut `δs` is then
//! wide, the outliers keep entering at nearly full weight, and the fit stays
//! where they pulled it -- *captured*. Without decay it stays for good: the
//! early rows keep their share of the sums, and the scale its memory of
//! them. Measured on `y = 1000 + 2x + 0.5ε` with +50 on a share of the rows
//! with `x > 0`, 20,000 rows, no decay, 40 seeds: 6, 13 and 25 of 40 streams
//! ended more than 0.05 in slope from statsmodels' converged `RLM` at 10%,
//! 12.5% and 20% outliers, the worst by 0.19, 0.43 and 4.3, while the
//! median stream was within 0.002.
//!
//! **What.** Each target keeps its first `refit_rows` learned rows (a row
//! of positive weight with its target), and between them the rows that only
//! aged its sums, as runs of their factors, in a [`RefitBuf`]: at most
//! [`REFIT_RUNS_PER_ROW`] runs a learned row of the count, past which the
//! target gives its refit up and keeps its one-pass fit, so a buffer is
//! bounded however sparse its target. On the row the count is reached, after
//! the row's own prediction and update, the buffered rows are refit by
//! iteratively reweighted least squares to convergence:
//!
//! ```text
//! v_i = w_i · Π_{l > i} λ_l                 the row's raw weight, decayed to now
//! v_i'                                      the same by the scale's factors
//! r_i = y_i − z_i'β                         against the last pass's fit
//! s   = wmedian(|r|; v') / Φ⁻¹(3/4)         (or √(Σ v' r² / Σ v') under "rms")
//! u_i = min(1, δs / |r_i|)
//! β   = argmin Σ v_i u_i (y_i − z_i'β)²      the model's own solve
//! ```
//!
//! until no buffered row's fitted value `z_i'β` moves by more than
//! [`REFIT_TOL`] of the pass's scale `s` (past the rounding of the fitted
//! values, [`REFIT_ROUNDING`]), or [`REFIT_PASSES`] passes ([`converged`]
//! says why the rule is in those units). That is statsmodels' `RLM` loop with the
//! MAD's scale (`scale_est = "mad"`, centred at 0), weighted by the decay.
//! Then the residual scale is rebuilt from the converged fit's residuals
//! `y_i − z_i'β`, at the rows' raw weights and aged on the scale's own
//! clock as the stream aged it: a refit that keeps the scale the pulled
//! fit taught is pulled back within a few hundred rows. The buffer is then
//! freed and the stream goes on online, as before.
//!
//! **When, by default.** A spec that names no count refits adaptively
//! ([`crate::refit_rule`], the rule `glm` and `expectile` use): a first try
//! at `max(2k, 16)` learned rows (`k` the coefficients, intercept counted)
//! and one at each doubling, to the most rows the group's `max_state_bytes`
//! holds ([`adaptive_refit_cap_rows`]). Each try is the refit above, its
//! fit and scale handed to the stream; the buffer stays open, its rows
//! kept, until a try's rows determine the fit ([`try_settled`]):
//!
//! ```text
//! H     = Σ v_i z_i z_i'                     the rows' information
//! h_i   = ρ · v_i z_i' H⁻¹ z_i               a row's leverage, at the fit's variance
//! ρ     = E_v[ψ(r)²] / (s · E_v[ψ'(r)])²     Huber's (1981) for the M-estimate;
//!         τ(1 − τ) / (f σ)²                   the quantile's, f the density at it
//! n_K   = (Σ v_i)² / Σ v_i² / ρ               the rows' Kish count, in the same units
//! ```
//!
//! settled where `max h_i ≤ 1/16`, or at most one row in 20 has `h_i` above
//! 1/32, and `n_K ≥ 16 Σ h_i / ρ`, and the rows before the last try and
//! those since, fit apart, agree within chance ([`crate::refit_agree`]:
//! outliers in the first rows alone leave a fit the leverages call settled)
//! -- or where the rows of the last try keep
//! under 7.5% of their weight (a decay has made the oldest rows' share
//! small), or at the room's last try. `ρ` is what a share of outliers
//! raises: with a fifth of the rows shifted by 50 noise scales it reads
//! about 1.4 at the converged fit (1.34 to 1.46 over 20 seeds of 2,000
//! rows, statsmodels' `RLM` as the fit), so the fit waits for about 1.4
//! times a clean stream's rows. A try that
//! does not converge waits for the next. Where the room holds fewer than
//! two rows a coefficient the default leaves the refit off (the bank says
//! so), as a refit of about as many rows as coefficients is the ridge's.
//!
//! The weight a model reports and gates on (`n_eff`, each target's own) is
//! the raw weights' and does not move (CLAUDE.md hard rule 8); the refit
//! fires on a count of learned rows, never at a chunk's end (rule 3); a row
//! of weight 0 is buffered as an ageing alone and does not count (rule 9).

use serde::{Deserialize, Serialize};

use crate::held_median::HeldMedian;
use crate::robust::{HuberScale, NORMAL_Q3};
use crate::{EwQuantile, SignedEwQuantile, SpdFactor};

/// A held row's `|e|` where the one-pass scale took none (the prediction
/// not finite, the target absent): below every `|e|`, so no read can take
/// it for one, and a number, so a state holding it compares equal to
/// itself, where a NaN would not.
pub(crate) const NOT_TAKEN: f64 = -1.0;

/// Sentinel for a missing signed residual in a `quantile` [`RefitBuf`]:
/// distinct from every finite signed residual (including `-1.0`) while
/// comparing equal to itself under `PartialEq`.
pub(crate) const SIGNED_NOT_TAKEN: f64 = f64::INFINITY;

/// The most IRLS passes a refit takes. A refit that takes them all has run
/// to its cap ([`RefitStatus::ran_to_cap`]) and is counted in the model's
/// `solve_failures`, as `kmeans`' and `hmm`'s seeding counts a Lloyd run
/// stopped at its cap (docs/PLAN.md task 278). Measured over 3,000 streams
/// of 50-500 rows, `y = 1 + 2x + 0.5e` with a level added to up to 45% of
/// the rows with `x > 0` (the tests' `slow_refit_stream`), `sgd`'s IRLS
/// at a cut of 1.345 without decay: 50 passes ran out on 149 (none below
/// 20% of the rows), 200 on 9 (all past 39%, beyond the breakdown); every
/// one converged on its own, the slowest in 897 passes (`huber`'s own: 127,
/// 8 and 428). Under the stop relative to `max|β|` that [`converged`]
/// replaced it was 142, 6 and 880 (task 278's follow-ups, 2026-10-26). A pass is one weighted solve of the buffer, so the cap costs only
/// where a refit does not converge: a spec with fewer rows than
/// coefficients, whose refit is the ridge's fit and never meets the rule,
/// pays 200 passes once a target (8.7 s at 1,000 features and 200 rows,
/// where 50 took 1.9 s).
pub const REFIT_PASSES: usize = 200;

/// The most rows a refit of the first rows buffers (a spec's
/// `huber_refit_rows`, `quantile_refit_rows`): 2^20. A buffer is held at
/// its full size from a target's first learned row, `(features + 4) · 8`
/// bytes a row and 48 more under the MAD, so the count sizes an allocation
/// before any row is seen: with `refit_budget = inf`, which bounds nothing,
/// `2^32 − 1` rows of one feature reserved 172 GB and aborted the process.
/// 2^20 rows are 40 MiB a target at one feature (88 under the MAD): the
/// default's bound, which the spec layer refuses more than by name where no
/// `max_state_bytes` is written, and lifts to what a written one holds
/// (PLAN 700).
pub const MAX_REFIT_ROWS: u32 = 1 << 20;

/// A refit has converged when no buffered row's fitted value moved by more
/// than this, relative to the pass's residual scale ([`converged`]).
pub const REFIT_TOL: f64 = 1e-10;

/// The move a converged pass may still make in a fitted value by rounding
/// alone: this times the fitted value's terms `Σ_j |z_ij β_j|` at its
/// largest ([`converged`]), a few hundred units in the last place of the
/// fitted values' level.
pub const REFIT_ROUNDING: f64 = 256.0 * f64::EPSILON;

/// The least of `marginal`'s default `bin_refit_rows`
/// ([`default_bin_refit_rows`]). Measured at 20% one-sided outliers over 40
/// seeds: 200 rows left 18 of 40 streams of 2,000 rows more than 0.05 in
/// slope from statsmodels' `RLM`, 500 left 10 and 1,000 left 3 (the user's
/// choice, 2026-10-25: "500").
pub const DEFAULT_REFIT_ROWS: u32 = 500;

/// The most features the default refit ran for before 2.2.0
/// ([`released_refit_rows`]).
pub const RELEASED_REFIT_MAX_FEATURES: usize = 100;

/// The default refit count releases before 2.2.0 resolved for `n_features`
/// features, which a bank saved by them keeps for the groups it meets
/// after its load: `max(500, 10 · n_features)` ([`DEFAULT_REFIT_ROWS`])
/// up to [`RELEASED_REFIT_MAX_FEATURES`], and 0 -- off -- past it.
pub fn released_refit_rows(n_features: usize) -> u32 {
    if n_features > RELEASED_REFIT_MAX_FEATURES {
        return 0;
    }
    DEFAULT_REFIT_ROWS.max(10 * n_features as u32)
}

/// The rows a default refit of the first rows may hold a target, for
/// `n_features` features and `n_targets` targets under a group's
/// `max_state_bytes` of `cap`: as many as fit their [`refit_reservation`],
/// the bytes a buffer can hold at most a row (its features, target,
/// weight and two factors, the MAD's `|e|` and tree node under `mad`, and
/// [`REFIT_RUNS_PER_ROW`] ageing runs), every target's together, and at
/// most [`MAX_REFIT_ROWS`].
pub fn adaptive_refit_cap_rows(n_features: usize, n_targets: usize, mad: bool, cap: u64) -> u32 {
    let row = refit_reservation(n_features, 1, mad) as u64;
    let rows = cap / row.saturating_mul(n_targets.max(1) as u64).max(1);
    u32::try_from(rows).unwrap_or(u32::MAX).min(MAX_REFIT_ROWS)
}

/// Whether a spec that names no count refits its first rows, adaptively
/// ([`crate::refit_rule`]): where the room [`adaptive_refit_cap_rows`] gives
/// holds at least two rows a coefficient, `k` with the intercept. Below
/// that the refit's last try would be of about as many rows as
/// coefficients, which the ridge, not the rows, decides. No feature count
/// turns it off: the room bounds both its bytes and its cost.
pub fn default_adaptive_refit(
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    mad: bool,
    cap: u64,
) -> bool {
    let k = (n_features + usize::from(fit_intercept)).max(1) as u64;
    u64::from(adaptive_refit_cap_rows(n_features, n_targets, mad, cap)) >= 2 * k
}

/// Whether an adaptive try of the refit hands its fit to the stream
/// ([`crate::refit_rule`]): the leverages of its rows at their decayed
/// weights `v_i`, read at the fit's own variance per row of information,
/// `rho` ([`m_rho`]), settle it; or the rows of the last try, `learned / 2`
/// of them where the first try was at `first` rows, keep at most
/// [`crate::refit_rule::DECAY_PLATEAU_KEPT`] of their weight, the fade
/// spread over the rows since that try (the row midway through them keeps
/// at least the square root of the last try's row's share). `cols` names
/// the features the fit reads (all where `None`), and `pen` each one's
/// penalty, read only where the rows cannot determine its slope. Where
/// the leverages settle it, the try's rows split at the last try must
/// agree too ([`crate::refit_agree`]), each half fit by `fit` on the rows
/// of the features in `cols`.
pub(crate) fn try_settled<F>(
    rows: &Rows<'_>,
    rho: f64,
    intercept: bool,
    cols: Option<&[usize]>,
    pen: &[f64],
    first: u32,
    fit: F,
) -> bool
where
    F: Fn(&Rows<'_>, &[f64], &[f64]) -> Option<crate::refit_agree::HalfFit>,
{
    let n = rows.len();
    if n == 0 || !(rho > 0.0 && rho.is_finite()) {
        return false;
    }
    let v = rows.decayed_weights();
    let learned = n as u32;
    if learned > first {
        let last = (learned / 2) as usize;
        let kept = v[last - 1] / rows.w(last - 1);
        // The fade must be spread over the rows since the last try
        // ([`crate::refit_rule::plateaued`]). After a gap the leverages and
        // the halves decide, as on any try.
        let mid = last + (n - last) / 2;
        let kept_mid = v[mid] / rows.w(mid);
        if crate::refit_rule::plateaued(kept, kept_mid) {
            return true;
        }
    }
    let z: Vec<f64> = match cols {
        Some(idx) => (0..n)
            .flat_map(|i| idx.iter().map(move |&t| rows.x(i)[t]))
            .collect(),
        None => (0..n).flat_map(|i| rows.x(i).iter().copied()).collect(),
    };
    let q = cols.map_or(rows.x(0).len(), <[usize]>::len);
    let settled =
        crate::refit_rule::leverage(n, q, intercept, |i| &z[i * q..(i + 1) * q], &v, pen, rho)
            .is_some_and(|lev| lev.settled(n));
    if !settled {
        return false;
    }
    match cols {
        Some(idx) => {
            let buf = rows.with_columns(idx);
            let sub = Rows::new(&buf, rows.ages, q);
            crate::refit_agree::halves_agree(&sub, intercept, first, fit)
        }
        None => crate::refit_agree::halves_agree(rows, intercept, first, fit),
    }
}

/// An M-estimate's variance per row of information in units of its scale
/// `s`, Huber's (1981, §7.6) `κ = E[ψ²] / (s E[ψ'])²`, the expectations over
/// the rows at their weights `v`: each row's `(ψ_i, ψ'_i)` from `psi`. For
/// least squares it is the residuals' mean square over `s²`, near 1; the
/// Huber estimate at a cut of 1.345 on normal noise reads 1.05, its 95%
/// efficiency; a share of wild rows, which `ψ` clips at the cut and `ψ'`
/// counts as 0, raises it -- at a fifth of the rows shifted by 50 scales
/// about 1.4 at the converged fit -- so the fit waits for that many times
/// the rows. Infinite where no row's `ψ'` is above 0, 1
/// without a scale (every residual 0: the rows fit exactly).
pub(crate) fn m_rho(r: &[f64], v: &[f64], s: Option<f64>, psi: impl Fn(f64) -> (f64, f64)) -> f64 {
    let Some(s) = s else {
        return 1.0;
    };
    let (mut sv, mut s2, mut s1) = (0.0, 0.0, 0.0);
    for (&ri, &vi) in r.iter().zip(v) {
        let (p, dp) = psi(ri);
        sv += vi;
        s2 += vi * p * p;
        s1 += vi * dp;
    }
    if s1.is_nan() || s1 <= 0.0 {
        return f64::INFINITY;
    }
    (s2 / sv) / (s * s1 / sv).powi(2)
}

/// The rows a bin's refit wants per bin of its widest feature
/// ([`default_bin_refit_rows`]; `marginal(bin_stat = "huber")`,
/// docs/PLAN.md task 278). A bin whose rows at the refit are mostly wild
/// has its M-location among them, rightly for those rows, and the stream's
/// next rows, clipped at the cut, bring it back only slowly. Measured with
/// spikes of 20 scales on 20% of the rows, no decay, 50 seeds, statsmodels'
/// M-location per bin as the oracle: at 12.5 rows a bin (16 bins, 200
/// rows) 6 streams kept a bin more than half a scale off at 20,000 rows,
/// at 15.6 (32 bins, 500 rows) 1, and at 31 (16 bins at 500, 32 at 1,000)
/// none, the worst 0.07.
pub const BIN_REFIT_ROWS_PER_BIN: usize = 30;

/// A `marginal(bin_stat = "huber")` spec's default `bin_refit_rows` for
/// features of at most `bins` bins: `max(500, 30 · bins)`, 500 at 16 bins.
pub fn default_bin_refit_rows(bins: usize) -> u32 {
    let per = bins.saturating_mul(BIN_REFIT_ROWS_PER_BIN);
    DEFAULT_REFIT_ROWS.max(u32::try_from(per).unwrap_or(u32::MAX))
}

/// The `cap` a buffer is handed under a refit over a span of the clock
/// (docs/PLAN.md task 538): no count fills it, so it is never held at a full
/// size ahead of its rows, and grows as they come; the span decides when it
/// runs ([`RefitBuf::span_due`]), and its bytes are checked against
/// the model's `max_state_bytes` as it grows ([`RefitBuf::held_bytes`]).
pub const OPEN: u32 = u32::MAX;

/// A buffer holds at most this many ageing runs per learned row its refit
/// waits for (`refit_rows`): past it the refit of that target is given up
/// ([`RefitBuf::age`]). Under a regular clock repeated ageings are one run,
/// so a target present on a few rows in many still fits; under an irregular
/// clock each ageing row is a run of its own, and a target present on fewer
/// than about one row in five gives up.
pub const REFIT_RUNS_PER_ROW: u32 = 4;

/// A run of more ageing rows than this is replayed as one decay by the
/// factor's power ([`pow_n`]), within rounding of the stream's own decays;
/// a shorter one decay by decay, to the bit.
const EXACT_RUN: u64 = 1 << 16;

/// How one target's refit stands ([`crate::Robust::refit_status`],
/// [`crate::Sgd::refit_status`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefitStatus {
    /// The learned rows it holds while it waits. Once it ran, `huber`'s and
    /// `sgd`'s refits keep that count, and `marginal`'s bins report 0, their
    /// rows freed.
    pub learned: u32,
    /// Whether the refit has run, or was given up.
    pub done: bool,
    /// The IRLS passes it took: [`REFIT_PASSES`] when it stopped at the cap
    /// without converging, 0 before it ran.
    pub passes: u32,
    /// Given up past the cap on ageing runs ([`REFIT_RUNS_PER_ROW`]).
    pub abandoned: bool,
    /// Ran, and no pass solved: the one-pass fit stands.
    pub failed: bool,
    /// Given up before it began, past its spec's `refit_budget`
    /// ([`refit_reservation`]).
    pub over_budget: bool,
    /// An adaptive refit that reached the room `max_state_bytes` gives it
    /// before its replay passed: the one-pass fit run since its last try
    /// was more than a quarter of a standard error from the try's batch fit
    /// ([`crate::refit_rule::replay`]). Latched; the refit then slides.
    pub at_room: bool,
}

/// Whether a refit that took `passes` passes ran to [`REFIT_PASSES`].
pub(crate) fn status_ran_to_cap(passes: u32) -> bool {
    passes as usize >= REFIT_PASSES
}

impl RefitStatus {
    /// Whether the refit took every one of its [`REFIT_PASSES`] passes: the
    /// rule unmet before the last, as scikit-learn reads an iteration count
    /// at its `max_iter`. Counted in the model's `solve_failures`.
    pub fn ran_to_cap(&self) -> bool {
        self.passes as usize >= REFIT_PASSES
    }
}

/// The bytes one target's refit buffer can hold at most: `refit_rows`
/// learned rows of `n_features + 4` numbers, and under the MAD (`mad`) six
/// more, the row's one-pass `|e|` (`RefitBuf`) and its node in the tree
/// the scale is read from (40 bytes, [`crate::held_median`]), and
/// [`REFIT_RUNS_PER_ROW`] ageing runs of 4 numbers a learned row, 8 bytes
/// each -- what a bank reserves against a spec's `refit_budget` for it,
/// its contents, not the allocator's slack. 0 when the refit is off.
pub fn refit_reservation(n_features: usize, refit_rows: u32, mad: bool) -> usize {
    let n = refit_rows as usize;
    8 * n * (n_features + 4 + 6 * usize::from(mad) + 4 * REFIT_RUNS_PER_ROW as usize)
}

/// One target's refit buffer, from the first row it learned: the learned
/// rows, `(features + 4)` numbers each -- the features, the target, the raw
/// weight, the row's decay factor and the scale's -- under the MAD each
/// row's one-pass `|e|` beside it (`resid`), and between them the
/// rows that only aged the target's sums (the target null, or no weight)
/// as runs of `(λ, λ_s, count, learned rows before it)`, a run lengthened
/// while its two factors repeat to the bit; the rows learned; whether the
/// refit has run (its rows then freed); and how it went: the IRLS passes it
/// took (the cap's number when it did not converge), or why it did not fit:
/// given up past the cap on runs (`abandoned`), or no pass solved
/// (`failed`).
///
/// **The MAD before the refit.** Under the MAD each learned row keeps the
/// `|e|` the one-pass scale would have taken from it, `|y − p|` against the
/// prediction made before the row ([`NOT_TAKEN`] where it would have
/// taken none, the prediction not finite), and while the refit waits the target's scale is
/// read from them exactly ([`Self::warm_scale`]): their weighted median at
/// the scale's weights to now over `Φ⁻¹(3/4)`, with no sketch between, and
/// no anchor to choose (the module docs), in `O(log n)` a row from a tree of
/// them that is not state ([`crate::held_median`]). A buffer saved before schema 65
/// holds no `|e|` (`resid` is `None`), and its model goes on reading the
/// sketch it fed, as that build did.
///
/// Read from a state through [`RefitBufFile`], which builds the tree from
/// the rows held, so no loader can leave a buffer without it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(from = "RefitBufFile")]
pub(crate) struct RefitBuf {
    rows: Vec<f64>,
    ages: Vec<f64>,
    learned: u32,
    done: bool,
    passes: u32,
    abandoned: bool,
    failed: bool,
    over_budget: bool,
    /// Each learned row's one-pass `|e|`, in the rows' order, under the
    /// MAD; `None` under the RMS, and in a buffer saved before schema 65.
    /// `default`, so a buffer written before it reads as `None`.
    resid: Option<Vec<f64>>,
    /// Under a refit over a span of the clock whose refit ran and found no
    /// residual scale (its rows fit to the rounding), the learned rows at
    /// which it is tried again: twice those it ran on (review 584 M19-8). 0
    /// for none.
    next_try: u32,
    /// Under a refit over a span of the clock, the stamp of the target's
    /// first learned row (task 538). Written only when set or when `signed`
    /// follows it (positional msgpack).
    first: Option<crate::Stamp>,
    /// Whether `resid` holds signed residuals (with [`SIGNED_NOT_TAKEN`] for
    /// missing, centered MAD warm scale) rather than unsigned `|e|` (with
    /// [`NOT_TAKEN`], MAD-about-0 warm scale). True for `quantile` buffers
    /// created in schema 76+; false for `huber`, `sgd`, and pre-76 `quantile`.
    signed: bool,
    /// The `|e|` (or signed `e` when `signed`) held, in a tree by size at the
    /// weights the scale's decays leave them, where the buffer keeps them:
    /// built from the rows, not state ([`Self::rebuild_median`], as the
    /// buffer is read).
    median: HeldMedian,
    /// Whether the rows, the `|e|` and the tree hold the room of the
    /// buffer's full size ([`Self::reserve_full`]): not state.
    reserved: Reserved,
}

impl Serialize for RefitBuf {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let has_signed = self.signed;
        let has_first = has_signed || self.first.is_some();
        let len = 10 + usize::from(has_first) + usize::from(has_signed);
        let mut st = serializer.serialize_struct("RefitBuf", len)?;
        st.serialize_field("rows", &self.rows)?;
        st.serialize_field("ages", &self.ages)?;
        st.serialize_field("learned", &self.learned)?;
        st.serialize_field("done", &self.done)?;
        st.serialize_field("passes", &self.passes)?;
        st.serialize_field("abandoned", &self.abandoned)?;
        st.serialize_field("failed", &self.failed)?;
        st.serialize_field("over_budget", &self.over_budget)?;
        st.serialize_field("resid", &self.resid)?;
        st.serialize_field("next_try", &self.next_try)?;
        if has_first {
            st.serialize_field("first", &self.first)?;
        }
        if has_signed {
            st.serialize_field("signed", &self.signed)?;
        }
        st.end()
    }
}

/// Whether a [`RefitBuf`]'s vectors hold the room of its full size, so its
/// learned rows ask once rather than on every row (task 345: three
/// reservations a row cost each learned row about 70 instructions natively). Never
/// read from a state file and never copied, since neither a file nor a
/// clone keeps a vector's spare room: a buffer read back or copied
/// reserves again on its next learned row (task 335, F6). Two buffers that
/// differ only here hold the same rows, so they are equal.
#[derive(Debug, Default)]
struct Reserved(bool);

impl Clone for Reserved {
    fn clone(&self) -> Self {
        Self(false)
    }
}

impl PartialEq for Reserved {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A [`RefitBuf`] as a state file holds it: every field but the tree,
/// which is built from the rows as the buffer is read (task 335, F9: a
/// loader that forgot to build it panicked on the buffer's next row).
#[derive(Deserialize)]
struct RefitBufFile {
    rows: Vec<f64>,
    ages: Vec<f64>,
    learned: u32,
    done: bool,
    passes: u32,
    abandoned: bool,
    failed: bool,
    over_budget: bool,
    #[serde(default)]
    resid: Option<Vec<f64>>,
    #[serde(default)]
    next_try: u32,
    #[serde(default)]
    first: Option<crate::Stamp>,
    #[serde(default)]
    signed: bool,
}

impl From<RefitBufFile> for RefitBuf {
    /// The buffer and its tree. A buffer whose rows are not `learned` rows
    /// of one width with an `|e|` each, or whose scale's factors are not
    /// each in `[0, 1]`, holds no tree; the configuration's check refuses
    /// it ([`RefitBuf::fits`]) before any row reads one.
    fn from(f: RefitBufFile) -> Self {
        let mut b = Self {
            rows: f.rows,
            ages: f.ages,
            learned: f.learned,
            done: f.done,
            passes: f.passes,
            abandoned: f.abandoned,
            failed: f.failed,
            over_budget: f.over_budget,
            resid: f.resid,
            next_try: f.next_try,
            first: f.first,
            signed: f.signed,
            median: HeldMedian::new(1),
            reserved: Reserved(false),
        };
        let n = b.learned as usize;
        let width = (n > 0 && b.rows.len().is_multiple_of(n))
            .then(|| (b.rows.len() / n).checked_sub(4))
            .flatten();
        let shaped =
            b.resid.as_ref().is_some_and(|r| r.len() == n) && b.ages.len().is_multiple_of(4);
        let factor = |f: f64| (0.0..=1.0).contains(&f);
        if let (Some(nf), true) = (width, shaped)
            && b.rows.chunks_exact(nf + 4).all(|r| factor(r[nf + 3]))
            && b.ages.as_chunks::<4>().0.iter().all(|a| factor(a[1]))
        {
            b.rebuild_median(nf);
        }
        b
    }
}

/// What a buffer held, taken from it ([`RefitBuf::take`]): the learned
/// rows, the ageing runs between them, and each row's one-pass `|e|` where
/// the buffer kept it.
pub(crate) struct Taken {
    pub rows: Vec<f64>,
    pub ages: Vec<f64>,
    pub resid: Option<Vec<f64>>,
    pub signed: bool,
}

impl Taken {
    /// Target's MAD sketch `q` built from the one-pass `|e|` the buffer
    /// held, where it kept them: what a target whose refit never runs --
    /// given up, abandoned, failed, or left to the warm-up's least squares
    /// -- goes on with online, by the rule the refit rebuilds it by
    /// ([`one_pass_sketch`]). Nothing where the buffer kept no `|e|`, its
    /// sketch having taken every row as it came, or where the target keeps
    /// no sketch (`q` is `None`). The one rule `huber`, `quantile` and
    /// `sgd(loss="huber")` share, `nf` their features.
    pub(crate) fn rebuild_sketch(&self, q: Option<&mut EwQuantile>, nf: usize) {
        if !self.signed
            && let (Some(e), Some(q)) = (self.resid.as_deref(), q)
        {
            let rows = Rows::new(&self.rows, &self.ages, nf);
            *q = one_pass_sketch(&rows, e, q);
        }
    }

    /// Target's signed residual sketch `q` built from the signed one-pass
    /// residuals the buffer held (`self.signed == true`).
    pub(crate) fn rebuild_signed_sketch(&self, q: Option<&mut SignedEwQuantile>, nf: usize) {
        if self.signed
            && let (Some(e), Some(q)) = (self.resid.as_deref(), q)
        {
            let rows = Rows::new(&self.rows, &self.ages, nf);
            *q = one_pass_signed_sketch(&rows, e, q);
        }
    }
}

/// Every target's refit given up before it begins, past the spec's
/// `refit_budget`, and each target whose buffer held its rows' `|e|` given
/// the sketch built from them ([`Taken::rebuild_sketch`]): `refit` and
/// `mad` a model's per-target buffers and sketches, `nf` its features.
pub(crate) fn give_up_over_budget(refit: &mut [RefitBuf], mad: &mut [EwQuantile], nf: usize) {
    for (j, b) in refit.iter_mut().enumerate() {
        if let Some(t) = b.give_up_over_budget() {
            t.rebuild_sketch(mad.get_mut(j), nf);
        }
    }
}

impl RefitBuf {
    /// A buffer that keeps no `|e|`: the RMS's.
    pub(crate) fn new() -> Self {
        Self {
            rows: Vec::new(),
            ages: Vec::new(),
            learned: 0,
            done: false,
            passes: 0,
            abandoned: false,
            failed: false,
            over_budget: false,
            resid: None,
            next_try: 0,
            first: None,
            signed: false,
            median: HeldMedian::new(1),
            reserved: Reserved(false),
        }
    }

    /// A buffer that keeps each learned row's one-pass `|e|`: the MAD's.
    pub(crate) fn keeping_resid() -> Self {
        Self {
            resid: Some(Vec::new()),
            ..Self::new()
        }
    }

    /// A buffer that keeps each learned row's signed one-pass residual `e`
    /// for centered MAD scale (`quantile`).
    pub(crate) fn keeping_signed_resid() -> Self {
        Self {
            resid: Some(Vec::new()),
            signed: true,
            ..Self::new()
        }
    }

    /// One per target when the refit is on (`refit_rows > 0`), none off;
    /// each keeping its rows' `|e|` under the MAD (`mad`).
    pub(crate) fn per_target(refit_rows: u32, n: usize, mad: bool) -> Vec<Self> {
        Self::per_target_signed(refit_rows, n, mad, false)
    }

    /// Like [`Self::per_target`], storing signed residuals when `signed && mad`.
    pub(crate) fn per_target_signed(
        refit_rows: u32,
        n: usize,
        mad: bool,
        signed: bool,
    ) -> Vec<Self> {
        if refit_rows == 0 {
            Vec::new()
        } else if mad && signed {
            vec![Self::keeping_signed_resid(); n]
        } else if mad {
            vec![Self::keeping_resid(); n]
        } else {
            vec![Self::new(); n]
        }
    }

    /// Whether this buffer stores signed residuals (centered MAD scale).
    pub(crate) fn is_signed(&self) -> bool {
        self.signed
    }

    /// The sizes `|e|` a buffer of a state saved before the signed ones holds,
    /// each given the sign of its row's residual `r` at the fit that stands:
    /// the rows learned since then are held with theirs.
    pub(crate) fn sign_sizes(&mut self, r: impl Fn(&[f64], f64) -> f64, nf: usize) {
        let rows = Rows::new(&self.rows, &self.ages, nf);
        let Some(e) = self.resid.as_mut().filter(|_| !self.signed) else {
            return;
        };
        for (i, e) in e.iter_mut().enumerate() {
            *e = if *e == NOT_TAKEN {
                SIGNED_NOT_TAKEN
            } else {
                e.copysign(r(rows.x(i), rows.y(i)))
            };
        }
        self.signed = true;
        self.rebuild_median(nf);
    }

    /// The same buffer as a build before the signed residuals held it.
    #[cfg(test)]
    pub(crate) fn as_sizes(&mut self, nf: usize) {
        self.signed = false;
        for e in self.resid.iter_mut().flatten() {
            *e = if *e == SIGNED_NOT_TAKEN {
                NOT_TAKEN
            } else {
                e.abs()
            };
        }
        self.rebuild_median(nf);
    }

    /// Whether the target's MAD is read from this buffer's `|e|`, not from
    /// its sketch: the buffer keeps them and the refit has not run
    /// ([`Self::warm_scale`]). The sketch takes no row while it is.
    pub(crate) fn reads_resid(&self) -> bool {
        !self.done && self.resid.is_some()
    }

    /// The target's MAD (unsigned `|e|` for `huber`, centered `|e - med(e)|`
    /// when `signed`) scale before its refit, where the buffer keeps its rows'
    /// one-pass residuals ([`Self::reads_resid`]).
    pub(crate) fn warm_scale(&self) -> Option<Option<f64>> {
        if !self.reads_resid() {
            return None;
        }
        let s = if self.signed {
            self.median
                .centered_mad(0)
                .map_or(f64::NAN, |m| m / NORMAL_Q3)
        } else {
            self.median.median(0).map_or(f64::NAN, |m| m / NORMAL_Q3)
        };
        Some((s > 0.0 && s.is_finite()).then_some(s))
    }

    /// The tree of the residuals held, built again from the rows and runs in
    /// their order, each decay as the stream took it: what a restored
    /// buffer reads from, the weights the live buffer reached, to the bit.
    fn rebuild_median(&mut self, nf: usize) {
        self.median = HeldMedian::new(1);
        let Some(e) = self.resid.as_deref().filter(|_| !self.done) else {
            return;
        };
        let rows = Rows::new(&self.rows, &self.ages, nf);
        for ev in rows.events_iter() {
            match ev {
                Event::Age { lam_s, count, .. } => {
                    self.median.begin_run();
                    self.median.run(lam_s, count);
                }
                Event::Row(i) => {
                    self.median.decay(rows.lam_s(i));
                    if self.signed {
                        self.median.insert_signed(0, e[i], rows.w(i));
                    } else {
                        self.median.insert(0, e[i], rows.w(i));
                    }
                }
            }
        }
    }

    /// Whether the buffer still takes rows.
    pub(crate) fn open(&self) -> bool {
        !self.done
    }

    /// How the refit stands.
    pub(crate) fn status(&self) -> RefitStatus {
        RefitStatus {
            learned: self.learned,
            done: self.done,
            passes: self.passes,
            abandoned: self.abandoned,
            failed: self.failed,
            over_budget: self.over_budget,
            at_room: false,
        }
    }

    /// Give the refit up before it begins, past the spec's `refit_budget`:
    /// done, empty, and marked, and what it held handed back, for the
    /// target's sketch to be built from ([`one_pass_sketch`]). A buffer
    /// already done is left as it is, and hands back nothing.
    pub(crate) fn give_up_over_budget(&mut self) -> Option<Taken> {
        if self.done {
            return None;
        }
        self.over_budget = true;
        Some(self.take())
    }

    /// Mark the refit as one that no pass solved.
    /// Give the refit up: marked [`RefitStatus`]'s abandoned, as a target
    /// gone quiet past its runs is ([`Self::age`]); the caller takes what
    /// it held.
    pub(crate) fn abandon(&mut self) {
        self.abandoned = true;
    }

    pub(crate) fn fail(&mut self) {
        self.failed = true;
    }

    /// Record the IRLS passes the refit took.
    pub(crate) fn ran(&mut self, passes: u32) {
        self.passes = passes;
    }

    /// The numbers it holds.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.rows.len() + self.ages.len()
    }

    /// The ageing runs it holds.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> usize {
        self.ages.len() / 4
    }

    /// A learned row whose one-pass scale took no `|e|`
    /// ([`Self::learn_scored`] at [`NOT_TAKEN`]).
    #[cfg(test)]
    pub(crate) fn learn(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        lam: f64,
        lam_s: f64,
        cap: u32,
    ) -> bool {
        self.learn_scored(x, y, NOT_TAKEN, w, lam, lam_s, cap)
    }

    /// A learned row, `e` the `|e|` the one-pass scale would take from it
    /// (anything but a finite number at least 0: none), kept where the
    /// buffer keeps them, [`NOT_TAKEN`] for none:
    /// `true` on the row that fills the buffer to `cap`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn learn_scored(
        &mut self,
        x: &[f64],
        y: f64,
        e: f64,
        w: f64,
        lam: f64,
        lam_s: f64,
        cap: u32,
    ) -> bool {
        if self.done {
            return false;
        }
        // Held at its full size from the first row, so it never grows past
        // what a bank reserves for it ([`refit_reservation`]); and from the
        // first row after a restore or a copy, whose vectors hold only their
        // rows (task 335, F6). A flag a row on every other.
        if !self.reserved.0 && cap != OPEN {
            // Under the adaptive refit, to its next try's rows: the room
            // grows with the tries, never ahead of them.
            let room = if self.next_try > 0 {
                self.next_try
            } else {
                cap
            };
            self.reserve_full(x.len(), room as usize);
        }
        self.rows.extend_from_slice(x);
        self.rows.extend_from_slice(&[y, w, lam, lam_s]);
        if let Some(r) = self.resid.as_mut() {
            let e = if self.signed {
                if e.is_finite() { e } else { SIGNED_NOT_TAKEN }
            } else if e >= 0.0 && e.is_finite() {
                e
            } else {
                NOT_TAKEN
            };
            r.push(e);
            self.median.decay(lam_s);
            if self.signed {
                self.median.insert_signed(0, e, w);
            } else {
                self.median.insert(0, e, w);
            }
        }
        self.learned += 1;
        self.learned >= cap || (self.next_try > 0 && self.learned == self.next_try)
    }

    /// The refit tried at `first` learned rows and at each doubling after,
    /// up to the count it fills at ([`crate::refit_rule`]): set on a buffer
    /// that has learned nothing, its next try being then at `first`. A
    /// `first` at or past the count leaves the count's single refit.
    pub(crate) fn adapt(&mut self, first: u32, cap: u32) {
        if !self.done && self.learned == 0 && first < cap {
            self.next_try = first;
        }
    }

    /// Whether the refit tries again at a later count, its span having run
    /// (a span refit whose scale was not yet identified).
    pub(crate) fn retrying(&self) -> bool {
        !self.done && self.next_try > 0
    }

    /// A span's refit that found no scale: the rows taken for it handed
    /// back, the buffer open again, its `|e|` the try's residuals `absr`
    /// (so the scale read while it waits is the try's), and the next try at
    /// twice the rows.
    pub(crate) fn reopen(&mut self, t: Taken, absr: &[f64], nf: usize, cap: u32) {
        self.reopen_as(t, absr, nf, cap, self.signed);
    }

    pub(crate) fn reopen_as(&mut self, t: Taken, resid: &[f64], nf: usize, cap: u32, signed: bool) {
        self.rows = t.rows;
        self.ages = t.ages;
        self.signed = signed && t.resid.is_some();
        self.resid = t.resid.map(|_| resid.to_vec());
        self.done = false;
        // The passes reported are the last refit's, the one that frees the
        // buffer; a try's are counted in the model's failures where they
        // ran to the cap.
        self.passes = 0;
        let next = self.learned.saturating_mul(2);
        self.next_try = if next < cap { next } else { 0 };
        self.reserved.0 = false;
        self.rebuild_median(nf);
    }

    /// Room for the buffer's full size, `cap` rows of `nf` features (and
    /// their `|e|` and tree nodes where it keeps them), in each vector that
    /// has less: a buffer's first learned row, and its first after a
    /// restore or a copy.
    #[cold]
    #[inline(never)]
    fn reserve_full(&mut self, nf: usize, cap: usize) {
        let full = cap * (nf + 4);
        self.rows
            .reserve_exact(full.saturating_sub(self.rows.len()));
        if let Some(r) = self.resid.as_mut() {
            r.reserve_exact(cap.saturating_sub(r.len()));
            self.median.reserve_to(1, cap);
        }
        self.reserved.0 = true;
    }

    /// A row that only aged the target's sums, once a row has been learned
    /// (before that the sums are empty, and ageing them is nothing): the
    /// last run lengthened when it follows the same learned row with the
    /// same two factors, to the bit, or a new run. Past
    /// [`REFIT_RUNS_PER_ROW`] runs a row of `cap` the target's refit is given
    /// up: the buffer freed, marked [`Self::abandoned`], and what it held
    /// handed back, for the target's sketch to be built from
    /// ([`one_pass_sketch`]).
    /// The bytes [`Self::age`] would add at `lam` and `lam_s`: a run of 32
    /// where the row does not join the last run, nothing where it does or
    /// the buffer takes nothing. What a refit over a span of the clock
    /// checks against its cap before the row ages it (review 2026-11-23,
    /// REG-2).
    /// Under a refit over a span of the clock ([`OPEN`]), which is where it
    /// is read, a row that follows the same learned row folds into the
    /// open run ([`Self::age`]) and adds nothing.
    pub(crate) fn age_bytes(&self, lam: f64, lam_s: f64) -> u64 {
        let _ = (lam, lam_s);
        if self.done || self.learned == 0 {
            return 0;
        }
        let n = self.ages.len();
        let joins = n >= 4 && self.ages[n - 1] == f64::from(self.learned);
        if joins { 0 } else { 32 }
    }

    pub(crate) fn age(&mut self, lam: f64, lam_s: f64, cap: u32) -> Option<Taken> {
        if self.done || self.learned == 0 {
            return None;
        }
        let before = f64::from(self.learned);
        let n = self.ages.len();
        if n >= 4 {
            let last = &mut self.ages[n - 4..];
            if last[3] == before
                && last[0].to_bits() == lam.to_bits()
                && last[1].to_bits() == lam_s.to_bits()
            {
                last[2] += 1.0;
                if self.resid.is_some() {
                    self.median.run(lam_s, last[2] as u64);
                }
                return None;
            }
            // Under a refit over a span of the clock the replay needs only
            // the decay across the gap between two learned rows: consecutive
            // ageing rows fold into the open run's product, in stream order,
            // so the buffer grows with the learned rows and not with the
            // rows between them (review 584 M19-2: an irregular clock gave
            // each ageing row its own run, and a sparse target filled the
            // cap with runs).
            if cap == OPEN && last[3] == before {
                let lam_run = pow_n(last[0], last[2] as u64) * lam;
                let lam_s_run = pow_n(last[1], last[2] as u64) * lam_s;
                last[0] = lam_run;
                last[1] = lam_s_run;
                last[2] = 1.0;
                if self.resid.is_some() {
                    self.median.run(lam_s_run, 1);
                }
                return None;
            }
        }
        self.ages.extend_from_slice(&[lam, lam_s, 1.0, before]);
        if self.resid.is_some() {
            self.median.begin_run();
            self.median.run(lam_s, 1);
        }
        if self.ages.len() / 4 > (REFIT_RUNS_PER_ROW as usize).saturating_mul(cap as usize) {
            self.abandoned = true;
            return Some(self.take());
        }
        None
    }

    /// Under a refit over a span of the clock, whether it has run its span
    /// at the row stamped `now` with at least `least` rows learned
    /// ([`crate::clock_span::start_due`]); its first stamp is its first
    /// learned row's.
    pub(crate) fn span_due(&mut self, now: crate::Stamp, span: f64, least: usize) -> bool {
        !self.done
            && crate::clock_span::start_due(
                &mut self.first,
                now,
                span,
                self.learned as usize,
                least,
            )
    }

    /// Under a refit over a span of the clock, whether the span has closed at
    /// a row stamped `now` that only ages the target: the span is a
    /// statement about the clock, so it closes on the first row past it,
    /// learned or not. Its first stamp is its first learned row's; none
    /// before.
    pub(crate) fn span_passed(&self, now: crate::Stamp, span: f64) -> bool {
        !self.done
            && self
                .first
                .is_some_and(|first| crate::clock_span::span_reached(now, first, span))
    }

    /// The rows held, of `nf` features.
    pub(crate) fn rows(&self, nf: usize) -> Rows<'_> {
        Rows::new(&self.rows, &self.ages, nf)
    }

    /// The rows learned since the buffer opened.
    pub(crate) fn learned(&self) -> usize {
        self.learned as usize
    }

    /// Whether the buffer holds any learned rows or ageing runs.
    pub(crate) fn has_held(&self) -> bool {
        !self.rows.is_empty() || !self.ages.is_empty()
    }

    /// The bytes the buffer holds: its rows and runs, 8 each, and under the
    /// MAD each row's `|e|` and its node in the tree, as
    /// [`refit_reservation`] counts them; and its first stamp.
    pub(crate) fn held_bytes(&self) -> u64 {
        let e = self.resid.as_ref().map_or(0, Vec::len);
        (self.rows.len() as u64)
            .saturating_add(self.ages.len() as u64)
            .saturating_mul(8)
            .saturating_add((e as u64).saturating_mul(48))
            .saturating_add(std::mem::size_of::<Option<crate::Stamp>>() as u64)
    }

    /// The rows, runs and `|e|`, taken: the buffer is done and holds none
    /// from here (its `|e|`, where it kept them, an empty list).
    pub(crate) fn take(&mut self) -> Taken {
        self.done = true;
        self.next_try = 0;
        // No tree, and no allocation for one.
        self.median = HeldMedian::new(0);
        self.reserved.0 = false;
        Taken {
            rows: std::mem::take(&mut self.rows),
            ages: std::mem::take(&mut self.ages),
            resid: self.resid.as_mut().map(std::mem::take),
            signed: self.signed,
        }
    }

    /// Whether a restored buffer is one this configuration writes (unsigned `|e|`).
    pub(crate) fn fits(&self, nf: usize, cap: u32, mad: bool) -> bool {
        self.fits_signed(nf, cap, mad, false)
    }

    /// Whether a restored buffer is one this configuration writes, optionally
    /// allowing `signed` residuals (`quantile` schema 76+).
    pub(crate) fn fits_signed(&self, nf: usize, cap: u32, mad: bool, allow_signed: bool) -> bool {
        if self.signed && !(allow_signed && mad && self.resid.is_some()) {
            return false;
        }
        let factor = |f: f64| (0.0..=1.0).contains(&f);
        let resid_fit = self.resid.as_ref().is_none_or(|r| {
            mad && r.len() == if self.done { 0 } else { self.learned as usize }
                && r.iter().all(|e| {
                    if self.signed {
                        e.is_finite() || *e == SIGNED_NOT_TAKEN
                    } else {
                        *e == NOT_TAKEN || (*e >= 0.0 && e.is_finite())
                    }
                })
        });
        if self.done {
            return self.rows.is_empty() && self.ages.is_empty() && resid_fit && self.next_try == 0;
        }
        // A try planned past the rows learned and before the cap.
        let tries_fit = self.next_try == 0 || (self.next_try > self.learned && self.next_try < cap);
        let stride = nf + 4;
        let rows_fit = (self.learned as usize).checked_mul(stride) == Some(self.rows.len())
            && self.learned < cap
            && self.rows.chunks_exact(stride).all(|r| {
                r[nf + 1] > 0.0 && r[nf + 1].is_finite() && factor(r[nf + 2]) && factor(r[nf + 3])
            });
        let mut last = 1.0;
        let ages_fit = self.ages.len().is_multiple_of(4)
            && self.ages.len() / 4 <= (REFIT_RUNS_PER_ROW as usize).saturating_mul(cap as usize)
            && self.ages.as_chunks::<4>().0.iter().all(|a| {
                let ok = factor(a[0])
                    && factor(a[1])
                    && a[2] >= 1.0
                    && a[2].fract() == 0.0
                    && a[3] >= last
                    && a[3] <= f64::from(self.learned);
                last = a[3];
                ok
            });
        rows_fit
            && ages_fit
            && resid_fit
            && tries_fit
            && !self.abandoned
            && !self.failed
            && !self.over_budget
            && self.passes == 0
    }
}

/// `x` to the power `n`, by squaring: no libm, so the same bits on every
/// platform (CLAUDE.md, no libm in the state); `x` itself at `n = 1`.
pub(crate) fn pow_n(x: f64, n: u64) -> f64 {
    let (mut base, mut n, mut out) = (x, n, 1.0);
    if n == 1 {
        return x;
    }
    while n > 0 {
        if n & 1 == 1 {
            out *= base;
        }
        base *= base;
        n >>= 1;
    }
    out
}

/// One step of a buffer's history, in order ([`Rows::events`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Event {
    /// A run of `count` rows that only aged the sums, each by `lam` (and
    /// the scale by `lam_s`).
    Age { lam: f64, lam_s: f64, count: u64 },
    /// Learned row `i`.
    Row(usize),
}

impl Event {
    /// Apply an ageing run's `count` decays by `lam` through `decay`: one by
    /// one up to [`EXACT_RUN`], as the stream applied them, and past it as
    /// one decay by `lam^count`.
    pub(crate) fn age_by(lam: f64, count: u64, mut decay: impl FnMut(f64)) {
        if count <= EXACT_RUN {
            for _ in 0..count {
                decay(lam);
            }
        } else {
            decay(pow_n(lam, count));
        }
    }

    /// [`Self::age_by`] for a caller that takes a run whole: `run(l, n)`
    /// stands for `n` decays by `l`, the same ones [`Self::age_by`] applies.
    pub(crate) fn age_run(lam: f64, count: u64, mut run: impl FnMut(f64, u64)) {
        if count <= EXACT_RUN {
            run(lam, count);
        } else {
            run(pow_n(lam, count), 1);
        }
    }
}

/// [`Rows::events_iter`]: the next learned row, after every ageing run
/// whose count of learned rows before it has been reached, and the runs
/// after the last row at the end.
pub(crate) struct Events<'r, 'a> {
    rows: &'r Rows<'a>,
    next_row: usize,
    next_run: usize,
}

impl Iterator for Events<'_, '_> {
    type Item = Event;

    fn next(&mut self) -> Option<Event> {
        let runs = self.rows.ages.as_chunks::<4>().0;
        let n = self.rows.len();
        // A run's last number is the learned rows before it.
        if let Some(a) = runs.get(self.next_run)
            && (self.next_row >= n || a[3] as usize <= self.next_row)
        {
            self.next_run += 1;
            return Some(Event::Age {
                lam: a[0],
                lam_s: a[1],
                count: a[2] as u64,
            });
        }
        (self.next_row < n).then(|| {
            self.next_row += 1;
            Event::Row(self.next_row - 1)
        })
    }
}

/// A refit buffer's rows and runs, read: learned row `i`'s features, target,
/// raw weight and factors, and the history in order ([`RefitBuf`]).
pub(crate) struct Rows<'a> {
    buf: &'a [f64],
    ages: &'a [f64],
    nf: usize,
    /// Each feature's largest `|x|` over the rows, read once
    /// ([`Self::col_max`]).
    col_max: std::cell::OnceCell<Vec<f64>>,
}

impl<'a> Rows<'a> {
    pub(crate) fn new(buf: &'a [f64], ages: &'a [f64], nf: usize) -> Self {
        Self {
            buf,
            ages,
            nf,
            col_max: std::cell::OnceCell::new(),
        }
    }

    /// Each feature's largest `|x|` over the rows (0 for none): what
    /// [`stops`] bounds a fitted value's terms by.
    pub(crate) fn col_max(&self) -> &[f64] {
        self.col_max.get_or_init(|| {
            let mut m = vec![0.0_f64; self.nf];
            for i in 0..self.len() {
                for (mj, &x) in m.iter_mut().zip(self.x(i)) {
                    *mj = mj.max(x.abs());
                }
            }
            m
        })
    }

    /// The buffer as it stood when it held its first `t` learned rows: those
    /// rows and the ageing runs before the last of them, so its weights are
    /// decayed to that row, as a try there read them.
    pub(crate) fn prefix(&self, t: usize) -> Rows<'a> {
        let t = t.min(self.len());
        let runs = self.ages.as_chunks::<4>().0;
        let keep = runs.iter().take_while(|a| (a[3] as usize) < t).count();
        Rows::new(
            &self.buf[..t * (self.nf + 4)],
            &self.ages[..4 * keep],
            self.nf,
        )
    }

    /// The learned rows `[lo, hi)` alone, without the history: a view whose
    /// features, targets and raw weights are these rows', for a fit that is
    /// handed its weights ([`crate::refit_agree`]'s halves). It holds no
    /// ageing runs and no rows after `hi`, so its own
    /// [`Self::decayed_weights`] are not the try's: a fit on it reads the
    /// weights the caller decayed over the whole buffer.
    pub(crate) fn range(&self, lo: usize, hi: usize) -> Rows<'a> {
        let s = self.nf + 4;
        let hi = hi.min(self.len());
        let lo = lo.min(hi);
        Rows::new(&self.buf[lo * s..hi * s], &[], self.nf)
    }

    /// The rows' buffer with each row's features cut to `cols`, in their
    /// order: a buffer of `cols.len()` features over the same runs.
    pub(crate) fn with_columns(&self, cols: &[usize]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.len() * (cols.len() + 4));
        for i in 0..self.len() {
            let r = self.row(i);
            out.extend(cols.iter().map(|&c| r[c]));
            out.extend_from_slice(&r[self.nf..]);
        }
        out
    }

    /// The learned rows.
    pub(crate) fn len(&self) -> usize {
        self.buf.len() / (self.nf + 4)
    }

    fn row(&self, i: usize) -> &'a [f64] {
        let s = self.nf + 4;
        &self.buf[i * s..(i + 1) * s]
    }

    pub(crate) fn x(&self, i: usize) -> &'a [f64] {
        &self.row(i)[..self.nf]
    }

    pub(crate) fn y(&self, i: usize) -> f64 {
        self.row(i)[self.nf]
    }

    pub(crate) fn w(&self, i: usize) -> f64 {
        self.row(i)[self.nf + 1]
    }

    pub(crate) fn lam(&self, i: usize) -> f64 {
        self.row(i)[self.nf + 2]
    }

    pub(crate) fn lam_s(&self, i: usize) -> f64 {
        self.row(i)[self.nf + 3]
    }

    /// [`Self::events`] one at a time, in the same order, allocating
    /// nothing: for a replay, which walks the history once a pass.
    pub(crate) fn events_iter(&self) -> Events<'_, 'a> {
        Events {
            rows: self,
            next_row: 0,
            next_run: 0,
        }
    }

    /// The history in the order the stream took it: each learned row after
    /// the ageing runs that came before it.
    pub(crate) fn events(&self) -> Vec<Event> {
        let mut out = Vec::with_capacity(self.len() + self.ages.len() / 4);
        let mut runs = self.ages.as_chunks::<4>().0.iter().peekable();
        for i in 0..self.len() {
            // A run's last number is the learned rows before it.
            while let Some(a) = runs.next_if(|a| a[3] as usize <= i) {
                out.push(Event::Age {
                    lam: a[0],
                    lam_s: a[1],
                    count: a[2] as u64,
                });
            }
            out.push(Event::Row(i));
        }
        for a in runs {
            out.push(Event::Age {
                lam: a[0],
                lam_s: a[1],
                count: a[2] as u64,
            });
        }
        out
    }

    /// Each learned row's raw weight decayed to the buffer's last row, the
    /// row the refit runs on, by the model's factors (`scale = false`) or
    /// the scale's (`true`): `v_i = w_i · Π_{after i} λ`.
    fn decayed(&self, scale: bool) -> Vec<f64> {
        let mut v = vec![0.0; self.len()];
        let mut at = self.len();
        self.newest_first(scale, |_, _, w| {
            at -= 1;
            v[at] = w;
        });
        v
    }

    /// `f(x, y, v)` of each learned row from the last back, `v` its raw weight
    /// decayed as [`Self::decayed_weights`] has it.
    pub(crate) fn each_decayed(&self, f: impl FnMut(&[f64], f64, f64)) {
        self.newest_first(false, f);
    }

    #[inline(always)]
    fn newest_first(&self, scale: bool, mut f: impl FnMut(&[f64], f64, f64)) {
        let (nf, mut age) = (self.nf, 1.0);
        // [`Self::events`] from the last back.
        let (runs, _) = self.ages.as_chunks::<4>();
        let mut left = runs.len();
        for (i, row) in self.buf.chunks_exact(nf + 4).enumerate().rev() {
            while left > 0 && runs[left - 1][3] as usize > i {
                left -= 1;
                age *= pow_n(runs[left][usize::from(scale)], runs[left][2] as u64);
            }
            let (x, rest) = row.split_at(nf);
            f(x, rest[0], rest[1] * age);
            age *= rest[2 + usize::from(scale)];
        }
    }

    /// The learned rows' weights decayed by the model's clock: the fit's.
    pub(crate) fn decayed_weights(&self) -> Vec<f64> {
        self.decayed(false)
    }

    /// The learned rows' weights decayed by the scale's clock
    /// (`huber_scale_decay`): the scale's, as the stream's scale holds them.
    pub(crate) fn scale_weights(&self) -> Vec<f64> {
        self.decayed(true)
    }
}

/// Huber's M-location of `y` at weights `v` and a fixed cut: the root of
/// `g(m) = Σ v_i ψ_c(y_i − m)`, `ψ_c(e) = max(−c, min(c, e))`, found
/// exactly rather than iterated ([`crate::Marginal`]'s bins, docs/PLAN.md
/// task 278). `y` is sorted ascending. `g` is continuous, non-increasing and
/// linear between the breakpoints `y_i ± c`, so a binary search over the
/// merged breakpoints finds the segment where it crosses a level, and the
/// root is on that segment's line `c·(C₊ − C₋) + Σ_in v_i y_i − Σ_in v_i ·
/// m`, with `C₊`, `C₋` the weight above and below the band and the sums over
/// the rows inside it. `g` at each breakpoint and the segment's sums are
/// formed afresh, every term of `g` clipped to the cut, so rows far beyond
/// the band leave no rounding of their own size in them; and the values are
/// taken from the middle row, so a target at `10⁶` with a spread of `10⁻²`
/// keeps its digits.
///
/// The roots are where `g` crosses `+τ` and `−τ`, `τ` a rounding's worth
/// of `c·Σv`: the root itself, to that rounding, where `g` falls through 0,
/// and an interval where `g` is 0 along a segment -- a bin of two rows
/// further apart than the band, one of them wild, or two clusters. Every
/// point of that interval fits the rows alike, and the one nearest
/// `toward` is taken: for a bin, its target's own location, as the stream
/// judges a bin's first row against it. So a bin of a clean row and a wild
/// one sits a cut from the clean row, where the middle of the interval would
/// sit halfway to the wild one, and the stream's next rows, clipped at the
/// cut, move it back only slowly. A cut that is not finite is the weighted
/// mean. `None` without a row of positive weight.
pub(crate) fn huber_location(y: &[f64], v: &[f64], cut: f64, toward: f64) -> Option<f64> {
    let rows: Vec<usize> = (0..y.len()).filter(|&i| v[i] > 0.0).collect();
    let mid = *rows.get(rows.len() / 2)?;
    let at = y[mid];
    let d = |i: usize| y[i] - at;
    let total: f64 = rows.iter().map(|&i| v[i]).sum();
    if !cut.is_finite() {
        let s: f64 = rows.iter().map(|&i| v[i] * d(i)).sum();
        return Some(at + s / total);
    }
    // `m` with `g(m) = level` on the line of the segment whose rows inside
    // the band are those of `guess`, the sums formed afresh; `None` where
    // no row is inside, `g` flat there.
    let line = |guess: f64, level: f64| -> Option<f64> {
        let (mut a, mut b, mut net) = (0.0, 0.0, 0.0);
        for &i in &rows {
            let e = d(i) - guess;
            if e > cut {
                net += v[i];
            } else if e < -cut {
                net -= v[i];
            } else {
                a += v[i];
                b += v[i] * d(i);
            }
        }
        (a > 0.0).then_some((cut * net + b - level) / a)
    };
    // The breakpoints, ascending: row `i` enters the band at `d_i − c` and
    // leaves it at `d_i + c`, both ascending in `i`.
    let n = rows.len();
    let mut points = Vec::with_capacity(2 * n);
    let (mut enter, mut leave) = (0usize, 0usize);
    while leave < n {
        let next_out = d(rows[leave]) + cut;
        match (enter < n).then(|| d(rows[enter]) - cut) {
            Some(e) if e <= next_out => {
                points.push(e);
                enter += 1;
            }
            _ => {
                points.push(next_out);
                leave += 1;
            }
        }
    }
    // `g` at a breakpoint, read afresh, each term clipped to the cut, so
    // its rounding is the cut's however far the rows lie: sums carried up
    // the breakpoints through the entries and exits of rows `1e16` away
    // rounded at a few units, where `g` is `c` a row, and read the root
    // `5e16` from a cluster whose band was `1e-3` wide (task 281).
    let g = |m: f64| -> f64 {
        rows.iter()
            .map(|&i| v[i] * (d(i) - m).clamp(-cut, cut))
            .sum()
    };
    // The least `m` with `g(m) <= level`: the first breakpoint at which `g`
    // is at most the level -- `g` does not rise, so a binary search -- and
    // on the segment before it the line through its rows. At the last
    // breakpoint `g` is `−c·Σv`, below any level here, unless a row's band
    // edges round to the row itself: its term is then 0 there, and `g` is
    // the other rows' alone, which can be above `−τ` when they weigh little.
    // The last breakpoint is then the root (task 281, mutants).
    let cross = |level: f64| -> f64 {
        let k = points.partition_point(|&x| g(x) > level);
        let Some(&x) = points.get(k) else {
            return points[points.len() - 1];
        };
        let prev = k.checked_sub(1).map_or(f64::NEG_INFINITY, |p| points[p]);
        let mid = if prev.is_finite() {
            0.5 * (prev + x)
        } else {
            x
        };
        // Flat along it, `g` above the level at its lower end and not at its
        // upper: a band narrower than the rounding of its row, `d_i ± c` one
        // double, where `g` steps down at an end -- at `prev` if the segment
        // is at most the level, at `x` if not.
        line(mid, level).map_or_else(
            || {
                if prev.is_finite() && g(mid) <= level {
                    prev
                } else {
                    x
                }
            },
            |m| m.clamp(prev, x),
        )
    };
    let tau = 64.0 * f64::EPSILON * cut * total;
    let (lo, hi) = (cross(tau), cross(-tau));
    let near = toward - at;
    Some(
        at + if near.is_nan() {
            0.5 * (lo + hi)
        } else {
            near.clamp(lo, hi.max(lo))
        },
    )
}

/// The target's own Huber M-location and MAD scale, refit jointly as
/// statsmodels' `RLM` with a constant column and `scale_est = "mad"` fits
/// them: from the weighted mean, each pass reads the scale
/// `s = wmedian(|y − m|; vs) / Φ⁻¹(3/4)` and moves `m` to the M-location at
/// the cut `δs` ([`huber_location`]), until `m` moves by no more than
/// [`REFIT_TOL`] of `s`, past the rounding of `m` ([`REFIT_ROUNDING`] of
/// `|m|`; [`converged`]'s rule for one coefficient), or [`REFIT_PASSES`]
/// passes. Each pass
/// solves the location exactly where `RLM` takes one reweighted step, so
/// the fixed point is `RLM`'s and is reached in fewer passes. `y` sorted
/// ascending; `v` the fit's weights and `vs` the scale's. Where a pass's
/// roots are an interval, the one nearest the last pass's location. The
/// location and the passes; `None` without a row of positive weight.
pub(crate) fn location_refit(y: &[f64], v: &[f64], vs: &[f64], delta: f64) -> Option<(f64, u32)> {
    let mut m = huber_location(y, v, f64::INFINITY, f64::NAN)?;
    let mut absr = vec![0.0; y.len()];
    let mut passes = 0u32;
    for _ in 0..REFIT_PASSES {
        passes += 1;
        for (a, &yi) in absr.iter_mut().zip(y) {
            *a = (yi - m).abs();
        }
        let Some(s) = scale_of(HuberScale::Mad, &absr, vs) else {
            // No spread to cut in: every weight 1, the mean, as the stream.
            break;
        };
        let next = huber_location(y, v, delta * s, m)?;
        let moved = (next - m).abs();
        m = next;
        if moved <= REFIT_TOL * s + REFIT_ROUNDING * m.abs() {
            break;
        }
    }
    Some((m, passes))
}

/// `β'z` for the augmented row `z = [1, x]` with an intercept, `x` without.
pub(crate) fn fitted(beta: &[f64], x: &[f64], intercept: bool) -> f64 {
    crate::solve::dot_aug(beta, x, intercept)
}

#[cfg(test)]
thread_local! {
    /// The weighted medians over unequal weights on this thread that the
    /// selection decided, and that fell back to the sorted walk: what a
    /// test reads to see which path ran, since both give the same value.
    pub(crate) static MEDIAN_PATHS: std::cell::Cell<[u32; 2]> =
        const { std::cell::Cell::new([0; 2]) };
}

/// Count a weighted median over unequal weights decided by the selection
/// (`0`) or by the sorted walk (`1`) in `MEDIAN_PATHS`; nothing outside
/// tests.
#[inline]
fn count_median(_path: usize) {
    #[cfg(test)]
    MEDIAN_PATHS.with(|c| {
        let mut v = c.get();
        v[_path] += 1;
        c.set(v);
    });
}

/// The weighted median of `a` at weights `v`: the smallest value at which
/// the cumulative weight reaches half the total, over the entries of
/// positive weight, both sums taken in the values' sorted order
/// ([`weighted_median_sorted`], the definition). NaN when there is none.
/// At an even count of equal weights that is the lower of the two middles,
/// where numpy and statsmodels take their mean: the two differ by half the
/// gap between the middle residuals, a few in 10,000 of the scale at 200
/// rows of normal noise.
///
/// It is found by selection, in linear expected time, not by a sort, and
/// it is the sorted walk's value to the bit:
///
/// - where every weight is the same, every partial sum is the same sum of
///   copies, in any order, so the walk's position is counted exactly and
///   that order statistic selected;
/// - otherwise a weighted selection proposes a value, and it stands only
///   where the weight below it and the weight up to it are each off half
///   the total by more than a margin past any rounding the sums can carry.
///   Each of them -- the selection's, and the walk's in sorted order -- is
///   a sum of nonnegative terms rounded at most `n + 192` times (the
///   entries, and three combinations in each of at most 64 partitions),
///   each rounding off by at most `u = ε/2` of the total, so the walk's
///   running sum and half its total are each within `(n + 192)·u` of the
///   true values, and the selection's within as much of those; the margin
///   is `8(n + 256)·u` of the total, more than the three together. Past
///   it, the walk crosses half at the same value. Anywhere closer -- a
///   mass at exactly half among unequal weights -- or on a total that is
///   not finite or is near the bottom of the range (where halving rounds),
///   the walk itself decides.
///
/// Equal values are one value to the bit, so how ties among them fall in
/// either order never changes the answer. At 2,500 rows on an M-series
/// core the sort took 24 µs; the selection takes 5 at equal weights and
/// 11 at decayed ones.
pub(crate) fn weighted_median(a: &[f64], v: &[f64]) -> f64 {
    let mut e = Vec::with_capacity(a.len());
    weighted_median_into(a, v, &mut e)
}

/// [`weighted_median`] reusing `e` as scratch so repeated passes inside a refit
/// perform zero per-pass heap allocations.
pub(crate) fn weighted_median_into(a: &[f64], v: &[f64], e: &mut Vec<(u64, f64)>) -> f64 {
    e.clear();
    e.reserve(a.len().saturating_sub(e.capacity()));
    let (mut total, mut equal) = (0.0, true);
    for (&x, &w) in a.iter().zip(v) {
        if w > 0.0 {
            equal &= e.first().is_none_or(|&(_, w0)| w == w0);
            total += w;
            e.push((total_key(x), w));
        }
    }
    let n = e.len();
    let Some(&(_, w0)) = e.first() else {
        return f64::NAN;
    };
    if equal {
        // `total` is the sum of `n` copies of `w0`, as the walk's is.
        let half = 0.5 * total;
        let (mut cum, mut m) = (w0, 0);
        while cum < half {
            m += 1;
            if m == n {
                return f64::NAN;
            }
            cum += w0;
        }
        let (_, &mut (key, _), _) = e.select_nth_unstable_by_key(m, |&(k, _)| k);
        return from_total_key(key);
    }
    if total.is_finite() && total >= 1e-200 {
        let half = 0.5 * total;
        let margin = 4.0 * (n + 256) as f64 * f64::EPSILON * total;
        if let Some(at) = weighted_select(e, half)
            && at.below < half - margin
            && at.upto >= half + margin
        {
            count_median(0);
            return from_total_key(at.key);
        }
    }
    count_median(1);
    weighted_median_sorted(a, v)
}

/// The weighted median by the sorted walk: the entries of positive weight
/// sorted by value, their total summed in that order, and the first value
/// whose running sum reaches half of it. [`weighted_median`]'s definition,
/// and its answer wherever its selection cannot be sure of the walk's.
pub(crate) fn weighted_median_sorted(a: &[f64], v: &[f64]) -> f64 {
    let mut idx: Vec<usize> = (0..a.len()).filter(|&i| v[i] > 0.0).collect();
    idx.sort_by(|&i, &j| a[i].total_cmp(&a[j]));
    let total: f64 = idx.iter().map(|&i| v[i]).sum();
    let mut cum = 0.0;
    for &i in &idx {
        cum += v[i];
        if cum >= 0.5 * total {
            return a[i];
        }
    }
    f64::NAN
}

/// Centered MAD residual scale `Q_0.5(|r - Q_0.5(r)|) / Phi^-1(3/4)` from
/// signed residuals `r` at weights `v` (shift-invariant, 50% breakdown point),
/// reusing `dev` and `scratch` across passes.
pub(crate) fn weighted_centered_mad_scale_into(
    r: &[f64],
    v: &[f64],
    dev: &mut Vec<f64>,
    scratch: &mut Vec<(u64, f64)>,
) -> Option<f64> {
    let med = weighted_median_into(r, v, scratch);
    if !med.is_finite() {
        return None;
    }
    dev.clear();
    dev.extend(r.iter().map(|&ri| (ri - med).abs()));
    let mad = weighted_median_into(dev, v, scratch);
    let s = mad / NORMAL_Q3;
    (s > 0.0 && s.is_finite()).then_some(s)
}

/// Residual scale for `quantile` from signed residuals `r` at weights `v`,
/// reusing `dev` and `scratch` across refit passes: centered MAD under
/// [`HuberScale::Mad`], weighted RMS under [`HuberScale::Rms`].
pub(crate) fn scale_of_quantile_into(
    kind: HuberScale,
    r: &[f64],
    v: &[f64],
    dev: &mut Vec<f64>,
    scratch: &mut Vec<(u64, f64)>,
) -> Option<f64> {
    match kind {
        HuberScale::Mad => weighted_centered_mad_scale_into(r, v, dev, scratch),
        HuberScale::Rms => {
            let (num, den) = r
                .iter()
                .zip(v)
                .filter(|(_, w)| **w > 0.0)
                .fold((0.0, 0.0), |(p, q), (&e, &w)| (p + w * e * e, q + w));
            let s = (num / den).sqrt();
            (s > 0.0 && s.is_finite()).then_some(s)
        }
    }
}

/// Residual scale for `quantile` from signed residuals `r` at weights `v`:
/// centered MAD under [`HuberScale::Mad`], weighted RMS under [`HuberScale::Rms`].
pub(crate) fn scale_of_quantile(kind: HuberScale, r: &[f64], v: &[f64]) -> Option<f64> {
    let mut dev = Vec::new();
    let mut scratch = Vec::new();
    scale_of_quantile_into(kind, r, v, &mut dev, &mut scratch)
}

/// Kish effective sample size `(sum v_i)^2 / (sum v_i^2)` over weights `v`
/// passing `keep`, normalized by `max v_i` to avoid square overflow/underflow.
pub(crate) fn kish_of_weights_where(v: &[f64], keep: impl Fn(usize) -> bool) -> f64 {
    let mut vmax = 0.0_f64;
    for (i, &vi) in v.iter().enumerate() {
        if keep(i) && vi > vmax && vi.is_finite() {
            vmax = vi;
        }
    }
    if vmax <= 0.0 {
        return 0.0;
    }
    let (mut s1, mut s2) = (0.0, 0.0);
    for (i, &vi) in v.iter().enumerate() {
        if keep(i) && vi > 0.0 && vi.is_finite() {
            let u = vi / vmax;
            s1 += u;
            s2 += u * u;
        }
    }
    if s2 > 0.0 && s2.is_finite() {
        s1 * (s1 / s2)
    } else {
        0.0
    }
}

/// Kish effective sample size `(sum v_i)^2 / (sum v_i^2)` over all positive
/// finite weights in `v`.
pub(crate) fn kish_of_weights(v: &[f64]) -> f64 {
    kish_of_weights_where(v, |_| true)
}

/// `x`'s place in [`f64::total_cmp`]'s order, as an unsigned integer
/// ordered the same: the magnitude bits of a negative flipped, as
/// `total_cmp` flips them, and the sign bit flipped to order the signed
/// result as unsigned.
fn total_key(x: f64) -> u64 {
    let b = x.to_bits();
    let neg = ((b as i64) >> 63) as u64;
    (b ^ (neg >> 1)) ^ (1 << 63)
}

/// The value whose [`total_key`] is `k`, to the bit.
fn from_total_key(k: u64) -> f64 {
    let b = k ^ (1 << 63);
    let neg = ((b as i64) >> 63) as u64;
    f64::from_bits(b ^ (neg >> 1))
}

/// The mean of the values `a` over the running weights `[from, to]` of the
/// `total`, the values sorted; `None` where none has weight.
///
/// A few of the values say about where those are. One pass sums what lies
/// below and keeps what lies between, and where the weights asked for are in
/// it, only that is selected from, in `e`, whose room is kept.
pub(crate) fn weighted_mean_between(
    e: &mut Vec<(u64, f64)>,
    a: &[f64],
    v: &[f64],
    total: f64,
    from: f64,
    to: f64,
) -> Option<f64> {
    const SAMPLE: usize = 16;
    // One zero: `-0` and `0` are one value.
    let entry = |(&x, &w): (&f64, &f64)| (total_key(x + 0.0), w);
    if a.len() > 4 * SAMPLE {
        let mut few = [(0, 0.0); SAMPLE];
        for (i, e) in few.iter_mut().enumerate() {
            let at = i * a.len() / SAMPLE;
            *e = entry((&a[at], &v[at]));
        }
        few.sort_unstable_by_key(|&(k, _)| k);
        let all: f64 = few.iter().map(|e| e.1).sum();
        // The sampled ranks' own error, about, either side.
        let wide = 0.15 * total;
        let rank = |at: f64| {
            let mut cum = 0.0;
            few.iter().position(|e| {
                cum += e.1 / all * total;
                cum >= at
            })
        };
        let low = if from > wide { rank(from - wide) } else { None };
        let low = low.map_or(f64::NEG_INFINITY, |i| from_total_key(few[i].0));
        let high = rank(to + wide).map_or(f64::INFINITY, |i| from_total_key(few[i].0));
        let (mut below, mut held) = (0.0, 0.0);
        e.clear();
        for (x, w) in a.iter().zip(v) {
            // Added on every row, as 0 where it is not below: which side the
            // next value is on is a coin's toss to a branch.
            below += if *x < low { *w } else { 0.0 };
            if *x >= low && *x <= high && *w > 0.0 {
                held += w;
                e.push(entry((x, w)));
            }
        }
        if below < from.max(f64::MIN_POSITIVE) && below + held >= to {
            return mean_between(e, from - below, to - below);
        }
    }
    let some = a.iter().zip(v).filter(|e| *e.1 > 0.0);
    e.clear();
    e.extend(some.map(entry));
    mean_between(e, from, to)
}

/// [`weighted_mean_between`] over `(key, weight)`, by selection.
fn mean_between(e: &mut [(u64, f64)], from: f64, to: f64) -> Option<f64> {
    let lo = select_or_sort(e, from)?;
    let first = from_total_key(lo.key);
    if lo.upto >= to {
        return Some(first);
    }
    // What is past the first value is past it in `e` too, and so on to the
    // last: only the rest is looked through.
    let rest = &mut e[lo.end..];
    let Some(hi) = select_or_sort(rest, to - lo.upto) else {
        return Some(first);
    };
    let part = (lo.upto - from).max(0.0);
    let (mut seen, mut sum) = (part, part * first);
    for &(k, w) in &rest[..hi.start] {
        seen += w;
        sum += w * from_total_key(k);
    }
    let part = (to - lo.upto - hi.below).clamp(0.0, hi.upto - hi.below);
    (seen, sum) = (seen + part, sum + part * from_total_key(hi.key));
    Some(if seen > 0.0 { sum / seen } else { first })
}

/// [`weighted_select`], or a sort where that finds no side to keep: the last
/// value where rounding leaves the whole weight under `target`. `None` where
/// there is none.
fn select_or_sort(e: &mut [(u64, f64)], target: f64) -> Option<Crossing> {
    weighted_select(e, target).or_else(|| {
        e.sort_unstable_by_key(|&(k, _)| k);
        let mut c: Option<Crossing> = None;
        for g in e.chunk_by(|a, b| a.0 == b.0) {
            let (below, start) = c.as_ref().map_or((0.0, 0), |c| (c.upto, c.end));
            let upto = below + g.iter().map(|&(_, w)| w).sum::<f64>();
            c = Some(Crossing {
                key: g[0].0,
                below,
                upto,
                start,
                end: start + g.len(),
            });
            if upto >= target {
                break;
            }
        }
        c
    })
}

/// Where a running weight reaches its target: the key, the weight below it
/// and the weight up to it, and the entries that hold it, every smaller key
/// before them and every larger one after.
struct Crossing {
    key: u64,
    below: f64,
    upto: f64,
    start: usize,
    end: usize,
}

/// The key at which a weighted selection over `e` (`(key, weight)`,
/// reordered in place) finds the running weight reaching `half`, with the
/// weight below that key and the weight up to it, as its own sums found
/// them: three-way partitions about a median of three, keeping the side
/// the crossing is on. `None` where those sums leave no side to keep, or
/// after 64 partitions (a run of poor pivots); the caller then sorts.
fn weighted_select(e: &mut [(u64, f64)], half: f64) -> Option<Crossing> {
    let (mut lo, mut hi) = (0, e.len());
    let mut below = 0.0;
    for _ in 0..64 {
        if lo >= hi {
            return None;
        }
        let s = &mut e[lo..hi];
        let last = s.len() - 1;
        let (p0, p1, p2) = (s[0].0, s[last / 2].0, s[last].0);
        let pivot = p0.max(p1).min(p0.min(p1).max(p2));
        let (mut lt, mut i, mut gt) = (0, 0, s.len());
        let (mut wl, mut we) = (0.0, 0.0);
        while i < gt {
            let k = s[i].0;
            if k < pivot {
                wl += s[i].1;
                s.swap(i, lt);
                lt += 1;
                i += 1;
            } else if k > pivot {
                gt -= 1;
                s.swap(i, gt);
            } else {
                we += s[i].1;
                i += 1;
            }
        }
        let (to, through) = (below + wl, below + wl + we);
        if to >= half {
            hi = lo + lt;
        } else if through >= half {
            return Some(Crossing {
                key: pivot,
                below: to,
                upto: through,
                start: lo + lt,
                end: lo + gt,
            });
        } else {
            below = through;
            lo += gt;
        }
    }
    None
}

/// The scale a pass draws its cut in, from the residuals' sizes at the
/// rows' decayed weights: the weighted median over [`NORMAL_Q3`] under the
/// MAD, the weighted root mean square under the RMS; `None` where it is
/// not finite and above 0 (no cut: every weight 1, the models' rule).
pub(crate) fn scale_of(kind: HuberScale, absr: &[f64], v: &[f64]) -> Option<f64> {
    let s = match kind {
        HuberScale::Mad => weighted_median(absr, v) / NORMAL_Q3,
        HuberScale::Rms => {
            let (num, den) = absr
                .iter()
                .zip(v)
                .filter(|(_, w)| **w > 0.0)
                .fold((0.0, 0.0), |(p, q), (&a, &w)| (p + w * a * a, q + w));
            (num / den).sqrt()
        }
    };
    (s > 0.0 && s.is_finite()).then_some(s)
}

/// Each row's Huber weight `min(1, δs/|r|)` into `u`, 1 where there is no
/// scale.
pub(crate) fn huber_weights(absr: &[f64], s: Option<f64>, delta: f64, u: &mut [f64]) {
    u.fill(1.0);
    let Some(s) = s else {
        return;
    };
    let cut = delta * s;
    // `cut / 0` is `inf`, so a residual of 0 keeps the weight 1.
    for (ui, &a) in u.iter_mut().zip(absr) {
        *ui = (cut / a).min(1.0);
    }
}

/// Whether a pass from `before` to `after` has converged: no buffered row's
/// fitted value moved by more than [`REFIT_TOL`] of the pass's residual
/// scale `s`, past the rounding of the fitted values,
///
/// ```text
/// max_i |z_i'(β' − β)|  ≤  REFIT_TOL · s  +  REFIT_ROUNDING · max_i Σ_j |z_ij β'_j|
/// ```
///
/// That is each coefficient against its own scale, in standardized units:
/// a slope moving by `Δβ_j` moves the fitted values by `Δβ_j` times its
/// feature's spread, and the rule holds that to a share of the residual
/// scale, the precision the rows give the fit; the intercept is held to the
/// same share of `s` directly. Nothing in it reads the target's level, so a
/// level added to every target stops the slopes where it would without it.
/// A rule relative to `max|β|` read the level through the intercept: at a
/// level of `1e3` a slope stopped once it moved by under `1e-7`, and its
/// error grew with the level. Nor does it read a coefficient that is
/// poorly determined: two near-collinear features trade weight along a
/// direction the fitted values do not see, and the rule waits only for the
/// fit. The second term is what rounding alone can leave moving: a fitted
/// value's terms are summed in floating point, and a few hundred units in
/// the last place of their size is a move no further pass removes. Without
/// a scale (`None`, every residual 0) the rule is that term alone; a pass
/// that moved nothing has converged. Every term scales with the target, so
/// a target scaled by a power of two takes the same passes and its fit is
/// the same fit scaled, to the bit.
pub(crate) fn converged(
    rows: &Rows<'_>,
    intercept: bool,
    before: Option<&[f64]>,
    after: &[f64],
    scale: Option<f64>,
) -> bool {
    let Some(before) = before else {
        return false;
    };
    stops(
        rows,
        intercept,
        before,
        after,
        REFIT_TOL * scale.unwrap_or(0.0),
        |_| true,
    )
}

/// [`converged`]'s rule over the rows `keep` takes, `floor` its first term
/// (`REFIT_TOL · s`): whether the largest move of their fitted values from
/// `before` to `after`, `max_i |z_i'(β' − β)|`, is at most `floor` plus
/// [`REFIT_ROUNDING`] times their largest fitted value's terms at `after`,
/// `max_i Σ_j |z_ij β'_j|`.
///
/// The terms are read only where the move alone does not decide. A move
/// within `floor` stops, whatever they are, as they are at least 0; and a
/// move past `floor` plus the rounding allowance of a bound on them does
/// not, the bound `|β'_0| + Σ_j |β'_j| · max_i |x_ij|` taken over every row
/// ([`Rows::col_max`]) in the terms' own order. Rounding is monotone: each
/// product `|β'_j x_ij|` rounds to at most `|β'_j| max|x_j|`'s, each sum of
/// smaller numbers in the same order to at most the larger's, so the
/// bound's allowance is at least the terms', and the rule decides as it
/// would read them, to the bit. Most passes are far from the stop and
/// read the rows once, not twice.
pub(crate) fn stops(
    rows: &Rows<'_>,
    intercept: bool,
    before: &[f64],
    after: &[f64],
    floor: f64,
    keep: impl Fn(usize) -> bool,
) -> bool {
    let step: Vec<f64> = after.iter().zip(before).map(|(q, p)| q - p).collect();
    let mut moved = 0.0_f64;
    for i in (0..rows.len()).filter(|&i| keep(i)) {
        moved = moved.max(fitted(&step, rows.x(i), intercept).abs());
    }
    if moved <= floor {
        return true;
    }
    let (head, slopes) = if intercept {
        (after[0].abs(), &after[1..])
    } else {
        (0.0, after)
    };
    let bound = slopes
        .iter()
        .zip(rows.col_max())
        .fold(head, |acc, (b, m)| acc + (b * m).abs());
    // A bound that is not a number (a coefficient NaN) decides nothing
    // here: the terms are read.
    if moved > floor + REFIT_ROUNDING * bound {
        return false;
    }
    let mut size = 0.0_f64;
    for i in (0..rows.len()).filter(|&i| keep(i)) {
        let terms = slopes
            .iter()
            .zip(rows.x(i))
            .fold(head, |acc, (b, xi)| acc + (b * xi).abs());
        size = size.max(terms);
    }
    moved <= floor + REFIT_ROUNDING * size
}

/// A pass's move from `before` to `after` read in full: the largest move of
/// a buffered row's fitted value, `max_i |z_i'(β' − β)|`, and the largest
/// fitted value's terms at `after`, `max_i Σ_j |z_ij β'_j|`, what that
/// move's rounding scales with ([`stops`] reads the second only where the
/// first does not decide).
pub(crate) fn pass_move(
    rows: &Rows<'_>,
    intercept: bool,
    before: &[f64],
    after: &[f64],
) -> (f64, f64) {
    let step: Vec<f64> = after.iter().zip(before).map(|(q, p)| q - p).collect();
    let (mut moved, mut size) = (0.0_f64, 0.0_f64);
    for i in 0..rows.len() {
        let x = rows.x(i);
        moved = moved.max(fitted(&step, x, intercept).abs());
        let (head, slopes) = if intercept {
            (after[0].abs(), &after[1..])
        } else {
            (0.0, after)
        };
        let terms = slopes
            .iter()
            .zip(x)
            .fold(head, |acc, (b, xi)| acc + (b * xi).abs());
        size = size.max(terms);
    }
    (moved, size)
}

/// The largest fitted value's terms over the rows, `max_i Σ_j |z_ij β_j|`:
/// what the rounding of a fitted value scales with ([`REFIT_ROUNDING`]).
pub(crate) fn fitted_terms(rows: &Rows<'_>, beta: &[f64], intercept: bool) -> f64 {
    let (head, slopes) = if intercept {
        (beta[0].abs(), &beta[1..])
    } else {
        (0.0, beta)
    };
    (0..rows.len())
        .map(|i| {
            slopes
                .iter()
                .zip(rows.x(i))
                .fold(head, |acc, (b, x)| acc + (b * x).abs())
        })
        .fold(0.0, f64::max)
}

/// A target's residual scale rebuilt for `quantile` from converged signed residuals.
pub(crate) struct RebuiltQuantile {
    pub sig2: f64,
    pub wsig: f64,
    pub iqr: Option<SignedEwQuantile>,
}

/// The anchors a signed sketch of `resid` at the weights `vs` takes on its
/// negative and its positive half: each half's own weighted median magnitude,
/// the other's where a half is empty, and 1 where neither has one.
pub(crate) fn side_anchors(resid: &[f64], vs: &[f64]) -> (f64, f64) {
    let held = || Vec::with_capacity(resid.len());
    let (mut neg_mags, mut neg_w) = (held(), held());
    let (mut pos_mags, mut pos_w) = (held(), held());
    for (&r, &w) in resid.iter().zip(vs) {
        if w > 0.0 {
            if r < 0.0 {
                neg_mags.push(-r);
                neg_w.push(w);
            } else if r > 0.0 {
                pos_mags.push(r);
                pos_w.push(w);
            }
        }
    }
    let valid = |a: f64| a.is_finite() && a >= f64::MIN_POSITIVE;
    let neg_med = weighted_median(&neg_mags, &neg_w);
    let pos_med = weighted_median(&pos_mags, &pos_w);
    let a_neg = if valid(neg_med) {
        neg_med
    } else if valid(pos_med) {
        pos_med
    } else {
        1.0
    };
    let a_pos = if valid(pos_med) {
        pos_med
    } else if valid(neg_med) {
        neg_med
    } else {
        1.0
    };
    (a_neg, a_pos)
}

/// A signed IQR sketch built from buffered signed residuals `resid`, anchored
/// on each sign half at that half's positive weighted median (falling back to
/// the opposite half's median when one half is empty, preserving scale
/// equivariance).
pub(crate) fn one_pass_signed_sketch(
    rows: &Rows<'_>,
    resid: &[f64],
    like: &SignedEwQuantile,
) -> SignedEwQuantile {
    let mut q = like.cleared();
    if q.is_anchored() {
        let mut vs = rows.scale_weights();
        for (vi, r) in vs.iter_mut().zip(resid) {
            if !r.is_finite() {
                *vi = 0.0;
            }
        }
        let (a_neg, a_pos) = side_anchors(resid, &vs);
        q.anchor_sides(a_neg, a_pos);
    }
    for e in rows.events_iter() {
        match e {
            Event::Age { lam_s, count, .. } => Event::age_by(lam_s, count, |l| q.age(l)),
            Event::Row(i) => {
                q.age(rows.lam_s(i));
                q.add(resid[i], rows.w(i));
            }
        }
    }
    q
}

/// Rebuild `quantile`'s EW variance and signed IQR sketch from converged signed
/// residuals `resid(i)`.
pub(crate) fn rebuild_quantile_scale(
    rows: &Rows<'_>,
    iqr: Option<&SignedEwQuantile>,
    resid: impl Fn(usize) -> f64,
) -> RebuiltQuantile {
    let iqr = iqr.map(|like| {
        let r: Vec<f64> = (0..rows.len()).map(&resid).collect();
        one_pass_signed_sketch(rows, &r, like)
    });
    let (mut sig2, mut wsig) = (0.0, 0.0);
    for e in rows.events() {
        match e {
            Event::Age { lam_s, count, .. } => Event::age_by(lam_s, count, |l| wsig *= l),
            Event::Row(i) => {
                wsig *= rows.lam_s(i);
                let (e, w) = (resid(i), rows.w(i));
                let ws_new = wsig + w;
                let next = (wsig * sig2 + w * e * e) / ws_new;
                if next.is_finite() {
                    sig2 = next;
                    wsig = ws_new;
                }
            }
        }
    }
    RebuiltQuantile { sig2, wsig, iqr }
}

/// A target's residual scale rebuilt from the converged fit's residuals.
pub(crate) struct Rebuilt {
    pub sig2: f64,
    pub wsig: f64,
    /// The MAD's sketch, `None` under the RMS.
    pub mad: Option<EwQuantile>,
}

/// The scale's weights of the learned rows ([`Rows::scale_weights`]), 0
/// for a row whose `|e|` the scale does not take: not a finite number at
/// least 0 ([`NOT_TAKEN`] where the one-pass scale took none).
pub(crate) fn counted_weights(rows: &Rows<'_>, absr: &[f64]) -> Vec<f64> {
    let mut v = rows.scale_weights();
    for (vi, e) in v.iter_mut().zip(absr) {
        if !(*e >= 0.0 && e.is_finite()) {
            *vi = 0.0;
        }
    }
    v
}

/// A MAD sketch of the learned rows' `|e|`, `absr`, at their raw weights,
/// aged on the scale's clock (`λ_s`) as the stream aged it, an ageing run's
/// rows one by one ([`Event::age_by`]): `like` cleared ([`EwQuantile::cleared`])
/// and, anchored, anchored at the `|e|`'s own weighted median at the
/// scale's weights, where that is a positive normal float, before it takes
/// any. The refit's rebuilt sketch, from the converged residuals
/// ([`rebuild_scale`]), and the sketch a target whose refit never runs goes
/// on with, from the one-pass `|e|` its buffer held: the same rule on the
/// rows held.
///
/// The median, not the first `|e|`: a sketch's reads are its anchor times
/// a bucket's representative, so they carry the anchor's relative
/// rounding, and a residual is rounded at the target's level, not at its
/// own size. A first residual of `2.3e-4` at a level of `1e6` was `2e-7`
/// off, and so was every band and cut drawn from the sketch after the
/// refit, where the stream's rounding is `1e-10` (task 278, qequiv). The
/// median is an order statistic of the `|e|` held, so it scales with them
/// to a single residual's rounding, rounding being monotone, to the bit by
/// a power of two. Without a median above 0 (half the weight on residuals
/// of 0) the sketch keeps the grid fixed at 1 (a sketch saved before
/// schema 65: awaits its first value, as that build did).
pub(crate) fn one_pass_sketch(rows: &Rows<'_>, absr: &[f64], like: &EwQuantile) -> EwQuantile {
    let mut q = like.cleared();
    if q.anchor().is_some() {
        q.anchor_at(weighted_median(absr, &counted_weights(rows, absr)));
    }
    for e in rows.events_iter() {
        match e {
            Event::Age { lam_s, count, .. } => Event::age_by(lam_s, count, |l| q.age(l)),
            Event::Row(i) => {
                q.age(rows.lam_s(i));
                q.add(absr[i], rows.w(i));
            }
        }
    }
    q
}

/// The residual scale rebuilt over the buffer from the residuals
/// `resid(i)` of the learned rows, at their raw weights, aged on the
/// scale's clock (`λ_s`) as the stream aged it, an ageing run's rows one by
/// one ([`Event::age_by`]): the EW mean of `e²` (`σ²` and its weight) and,
/// under the MAD -- `mad`, the target's sketch -- a fresh sketch of `|e|`
/// in its place ([`one_pass_sketch`]).
pub(crate) fn rebuild_scale(
    rows: &Rows<'_>,
    mad: Option<&EwQuantile>,
    resid: impl Fn(usize) -> f64,
) -> Rebuilt {
    let mad = mad.map(|like| {
        let absr: Vec<f64> = (0..rows.len()).map(|i| resid(i).abs()).collect();
        one_pass_sketch(rows, &absr, like)
    });
    let (mut sig2, mut wsig) = (0.0, 0.0);
    for e in rows.events() {
        match e {
            Event::Age { lam_s, count, .. } => Event::age_by(lam_s, count, |l| wsig *= l),
            Event::Row(i) => {
                wsig *= rows.lam_s(i);
                let (e, w) = (resid(i), rows.w(i));
                let ws_new = wsig + w;
                let next = (wsig * sig2 + w * e * e) / ws_new;
                if next.is_finite() {
                    sig2 = next;
                    wsig = ws_new;
                }
            }
        }
    }
    Rebuilt { sig2, wsig, mad }
}

/// Weighted least squares over the buffered rows at weights `wt`, in mean
/// form: with an intercept the centred Gram over the features, plus on its
/// diagonal each slope's `ridge` and its `penalty` over the total weight, and
/// the intercept `ȳ − m'β`; without one the raw Gram plus the same. `ridge`
/// is on the mean-form system, in the slope's own units (the caller scales
/// it by `s_j²` under a scaler, so that it is a ridge on the standardized
/// slope); `penalty` is a penalty's whole mass, `Σ_i c_i · l2_j`, which the
/// mean form divides by `Σ_i wt_i`. `None` without weight, or when the
/// factor fails at every jitter.
pub(crate) fn wls(
    rows: &Rows<'_>,
    wt: &[f64],
    intercept: bool,
    ridge: &[f64],
    penalty: &[f64],
) -> Option<Vec<f64>> {
    let nf = rows.nf;
    // Without weight, or with a weight that overflows, the means and
    // moments are `0/0` or `inf/inf`, and the fit's check below refuses it.
    let total: f64 = wt.iter().sum();
    let (mut mx, mut my) = (vec![0.0; nf], 0.0);
    if intercept {
        for (i, &w) in wt.iter().enumerate() {
            // A weight here is `>= 0`: a row of 0 adds nothing.
            if w == 0.0 {
                continue;
            }
            for (m, &x) in mx.iter_mut().zip(rows.x(i)) {
                *m += w * x;
            }
            my += w * rows.y(i);
        }
        mx.iter_mut().for_each(|m| *m /= total);
        my /= total;
    }
    let (mut a, mut b) = gram_lower(rows, wt, &mx, my);
    for p in 0..nf {
        b[p] /= total;
        for q in 0..=p {
            a[p * nf + q] /= total;
        }
        a[p * nf + p] += ridge[p] + penalty[p] / total;
    }
    let slopes = SpdFactor::of(&a, nf)?.solve(&b, nf, 1);
    let fit: Vec<f64> = if intercept {
        let b0 = my - mx.iter().zip(&slopes).map(|(m, s)| m * s).sum::<f64>();
        std::iter::once(b0).chain(slopes).collect()
    } else {
        slopes
    };
    fit.iter().all(|v| v.is_finite()).then_some(fit)
}

/// Rows a chunk of [`gram_lower`] centres at once.
const GRAM_CHUNK: usize = 64;

/// The lower triangle of `wls`'s Gram, `a_pq = Σ_i (w_i·d_ip)·d_iq` for
/// `q <= p`, row-major `nf × nf` with the strict upper triangle 0, and its
/// right-hand side `b_p = Σ_i (w_i·d_ip)·dy_i`: `d_i = x_i − m` the row
/// centred at `mx`, `dy_i = y_i − my`, over the rows of nonzero weight.
/// Neither is yet divided by the total weight.
///
/// The factor reads the lower triangle alone ([`SpdFactor::of`] copies it
/// over zeros), and nothing else reads `a`, so the upper triangle is not
/// built. Every entry is summed over the rows in their order, from 0, one
/// product `(w·d_p)·d_q` at a time, as a loop over the rows updating every
/// entry sums it, so the fit is that loop's to the bit, whichever of the
/// two forms takes it: up to 8 features [`gram_fixed`], past them
/// [`gram_blocked`]. Only the order of the work across entries differs.
fn gram_lower(rows: &Rows<'_>, wt: &[f64], mx: &[f64], my: f64) -> (Vec<f64>, Vec<f64>) {
    match rows.nf {
        1 => gram_fixed::<1>(rows, wt, mx, my),
        2 => gram_fixed::<2>(rows, wt, mx, my),
        3 => gram_fixed::<3>(rows, wt, mx, my),
        4 => gram_fixed::<4>(rows, wt, mx, my),
        5 => gram_fixed::<5>(rows, wt, mx, my),
        6 => gram_fixed::<6>(rows, wt, mx, my),
        7 => gram_fixed::<7>(rows, wt, mx, my),
        8 => gram_fixed::<8>(rows, wt, mx, my),
        _ => gram_blocked(rows, wt, mx, my),
    }
}

/// [`gram_lower`] at `NF` features, a width known when compiled: one pass
/// over the rows, every entry of the lower triangle and of the right-hand
/// side its own sum, held in registers across the rows. The same products
/// in the same order as the blocks, so the same sums to the bit; but only
/// the triangle's `NF(NF + 1)/2` of them a row, where the blocks take 16 a
/// 4 × 4 block on or below the diagonal over the padded width (at one
/// feature 16 where 1 is needed, at five 48 where 15 are). Measured on an
/// M-series core over 1,024 rows, half of them of weight 0 (a refit's
/// half): 1.7 / 2.2 / 3.5 / 4.9 ns a row at 1 / 4 / 5 / 8 features by the
/// blocks, 0.54 / 1.19 / 1.45 / 2.57 by this; from 16 features the two
/// are level, and the blocks keep every width past 8.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn gram_fixed<const NF: usize>(
    rows: &Rows<'_>,
    wt: &[f64],
    mx: &[f64],
    my: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut m = [0.0; NF];
    m.copy_from_slice(mx);
    let mut acc = [[0.0_f64; NF]; NF];
    let mut b = [0.0_f64; NF];
    for (i, &w) in wt.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let x = rows.x(i);
        let dy = rows.y(i) - my;
        let (mut d, mut wd) = ([0.0; NF], [0.0; NF]);
        for p in 0..NF {
            d[p] = x[p] - m[p];
            wd[p] = w * d[p];
            b[p] += wd[p] * dy;
        }
        for p in 0..NF {
            for q in 0..=p {
                acc[p][q] += wd[p] * d[q];
            }
        }
    }
    let mut a = vec![0.0; NF * NF];
    for (p, row) in acc.iter().enumerate() {
        a[p * NF..p * NF + p + 1].copy_from_slice(&row[..=p]);
    }
    (a, b.to_vec())
}

/// [`gram_lower`] in 4 × 4 blocks, at any width: the rows are centred and
/// weighted [`GRAM_CHUNK`] at a time into small buffers padded to a
/// multiple of 4 columns (zeros past `nf`, which touch only the padding),
/// and each 4 × 4 block on or below the diagonal runs down the chunk with
/// its 16 sums in registers. The row-by-row loop loaded and stored every
/// entry of the Gram for every row, and at 20 features and 2,500 rows took
/// 130 µs on an M-series core, where this takes 57; building only its
/// lower triangle took 128, the short rows' scalar tails eating the
/// products saved.
fn gram_blocked(rows: &Rows<'_>, wt: &[f64], mx: &[f64], my: f64) -> (Vec<f64>, Vec<f64>) {
    let nf = rows.nf;
    let nb = nf.div_ceil(4);
    let ns = nb * 4;
    let mut a = vec![0.0; ns * ns];
    let mut b = vec![0.0; nf];
    let mut dm = vec![0.0; GRAM_CHUNK * ns];
    let mut wdm = vec![0.0; GRAM_CHUNK * ns];
    let mut rows_left = wt.iter().enumerate().filter(|&(_, &w)| w != 0.0).peekable();
    while rows_left.peek().is_some() {
        let mut r = 0;
        for (i, &w) in rows_left.by_ref().take(GRAM_CHUNK) {
            let dy = rows.y(i) - my;
            let d_row = &mut dm[r * ns..r * ns + nf];
            let wd_row = &mut wdm[r * ns..r * ns + nf];
            for ((((d, wd), b), &x), &m) in d_row
                .iter_mut()
                .zip(wd_row.iter_mut())
                .zip(b.iter_mut())
                .zip(rows.x(i))
                .zip(mx)
            {
                *d = x - m;
                *wd = w * *d;
                *b += *wd * dy;
            }
            r += 1;
        }
        // In AVX2's lanes where the CPU has them; the scalar blocks below
        // everywhere else. The blocks stay written out here rather than in
        // a function of their own: moved into one, they compiled on arm64
        // to other registers and four more instructions, every function
        // after them moved by 16 bytes, and `pa` and `huber`, whose code
        // was the same, ran 1-2% slower. As they are, arm64's machine code
        // is the same as it was without the lanes, byte for byte.
        #[cfg(target_arch = "x86_64")]
        if gram_blocks_lanes(&mut a, &dm, &wdm, ns, r) {
            continue;
        }
        for pb in 0..nb {
            for qb in 0..=pb {
                let mut acc = [[0.0_f64; 4]; 4];
                for (k, acc_k) in acc.iter_mut().enumerate() {
                    acc_k.copy_from_slice(&a[(pb * 4 + k) * ns + qb * 4..][..4]);
                }
                for (wd, d) in wdm.chunks_exact(ns).zip(dm.chunks_exact(ns)).take(r) {
                    let wd = &wd[pb * 4..pb * 4 + 4];
                    let d = &d[qb * 4..qb * 4 + 4];
                    for (acc_k, &wd_k) in acc.iter_mut().zip(wd) {
                        for (s, &d_l) in acc_k.iter_mut().zip(d) {
                            *s += wd_k * d_l;
                        }
                    }
                }
                for (k, acc_k) in acc.iter().enumerate() {
                    a[(pb * 4 + k) * ns + qb * 4..][..4].copy_from_slice(acc_k);
                }
            }
        }
    }
    // Row `p` from `p·ns` to `p·nf`, its strict upper triangle (the blocks'
    // spill past the diagonal) cleared, and the padding dropped.
    for p in 0..nf {
        a.copy_within(p * ns..p * ns + p + 1, p * nf);
        a[p * nf + p + 1..p * nf + nf].fill(0.0);
    }
    a.truncate(nf * nf);
    (a, b)
}

/// [`gram_lower`]'s 4 × 4 blocks on or below the diagonal, over the first
/// `r` rows of a chunk (`a[p][q] += wd_p · d_q`, the rows in their order),
/// in AVX2's lanes where this CPU has them (pulp's check at run time, and
/// its safe calls: no `unsafe` here) and from [`GRAM_LANES_FROM`] padded
/// columns: whether it took them. Where it did not, nothing is added, and
/// the caller runs the scalar blocks.
#[cfg(target_arch = "x86_64")]
fn gram_blocks_lanes(a: &mut [f64], dm: &[f64], wdm: &[f64], ns: usize, r: usize) -> bool {
    let Some(simd) = gram_lanes(ns) else {
        return false;
    };
    pulp::Simd::vectorize(simd, GramLanes { a, dm, wdm, ns, r });
    true
}

/// The padded width from which [`gram_lower`]'s blocks take the lanes:
/// every width there is, since a padded width is a multiple of 4. Measured
/// on x86-64 (Linux, an AVX2 CPU), the blocks of 2,560 rows against the
/// scalar blocks: −39% at 4 padded columns, −47 to −53% from 8 to 48.
#[cfg(target_arch = "x86_64")]
const GRAM_LANES_FROM: usize = 4;

/// The lanes [`gram_blocks_lanes`] takes at `ns` padded columns: AVX2's
/// where this CPU has them, from [`GRAM_LANES_FROM`].
#[cfg(target_arch = "x86_64")]
fn gram_lanes(ns: usize) -> Option<pulp::x86::V3> {
    if ns >= GRAM_LANES_FROM {
        crate::sgd::x86_v3()
    } else {
        None
    }
}

/// The scalar blocks with each block's four rows of sums in four vectors:
/// a row's `wd_p` broadcast, times the row's four `d_q`, added to the sums.
/// Each lane is one entry of the block, summed over the rows in their
/// order, one product and one sum at a time, with no fused multiply-add:
/// the scalar blocks' arithmetic to the bit.
#[cfg(target_arch = "x86_64")]
struct GramLanes<'a> {
    a: &'a mut [f64],
    dm: &'a [f64],
    wdm: &'a [f64],
    ns: usize,
    r: usize,
}

#[cfg(target_arch = "x86_64")]
impl pulp::WithSimd for GramLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self { a, dm, wdm, ns, r } = self;
        // Only AVX2's four lanes reach here (`gram_lanes`): a block's row
        // of four sums is one vector.
        debug_assert_eq!(S::F64_LANES, 4);
        let one = |v: &[f64]| S::as_simd_f64s(v).0[0];
        let nb = ns / 4;
        for pb in 0..nb {
            for qb in 0..=pb {
                let at = |k: usize| (pb * 4 + k) * ns + qb * 4;
                let (mut s0, mut s1, mut s2, mut s3) = (
                    one(&a[at(0)..at(0) + 4]),
                    one(&a[at(1)..at(1) + 4]),
                    one(&a[at(2)..at(2) + 4]),
                    one(&a[at(3)..at(3) + 4]),
                );
                for (wd, d) in wdm.chunks_exact(ns).zip(dm.chunks_exact(ns)).take(r) {
                    let wd = &wd[pb * 4..pb * 4 + 4];
                    let d = one(&d[qb * 4..qb * 4 + 4]);
                    s0 = simd.add_f64s(s0, simd.mul_f64s(simd.splat_f64s(wd[0]), d));
                    s1 = simd.add_f64s(s1, simd.mul_f64s(simd.splat_f64s(wd[1]), d));
                    s2 = simd.add_f64s(s2, simd.mul_f64s(simd.splat_f64s(wd[2]), d));
                    s3 = simd.add_f64s(s3, simd.mul_f64s(simd.splat_f64s(wd[3]), d));
                }
                for (k, s) in [s0, s1, s2, s3].into_iter().enumerate() {
                    S::as_mut_simd_f64s(&mut a[at(k)..at(k) + 4]).0[0] = s;
                }
            }
        }
    }
}

/// The refit of a model without sums of its own (`sgd`): IRLS over the
/// buffered rows from the weighted least-squares fit, statsmodels' start,
/// each pass a weighted least-squares solve ([`wls`]) at `v_i · u_i`, to
/// convergence or [`REFIT_PASSES`]. `l2` is each slope's penalty per row,
/// as the steps apply it, unweighted: so its mass is `l2_j · Σ_i c_i`, `c_i`
/// each learned row counted once and decayed as its weight is, and the
/// minimum is that of `Σ v_i ρ(r_i/s) + ½ Σ_j l2_j β_j² Σ_i c_i`. The fit,
/// and the passes taken (the last one at the cap means it did not
/// converge); `None` where no pass solves.
pub(crate) fn irls(
    rows: &Rows<'_>,
    intercept: bool,
    delta: f64,
    kind: HuberScale,
    ridge: &[f64],
    l2: &[f64],
) -> Option<(Vec<f64>, u32)> {
    let n = rows.len();
    let v = rows.decayed_weights();
    let vs = rows.scale_weights();
    let count: f64 = (0..n).map(|i| v[i] / rows.w(i)).sum();
    let penalty: Vec<f64> = l2.iter().map(|l| l * count).collect();
    let mut beta = wls(rows, &v, intercept, ridge, &penalty)?;
    let mut absr = vec![0.0; n];
    let mut u = vec![1.0; n];
    let mut wt = vec![0.0; n];
    let mut passes = 0;
    for _ in 0..REFIT_PASSES {
        passes += 1;
        for (i, a) in absr.iter_mut().enumerate() {
            *a = (rows.y(i) - fitted(&beta, rows.x(i), intercept)).abs();
        }
        let scale = scale_of(kind, &absr, &vs);
        huber_weights(&absr, scale, delta, &mut u);
        for ((t, &vi), &ui) in wt.iter_mut().zip(&v).zip(&u) {
            *t = vi * ui;
        }
        let Some(next) = wls(rows, &wt, intercept, ridge, &penalty) else {
            break;
        };
        let done = converged(rows, intercept, Some(&beta), &next, scale);
        beta = next;
        if done {
            break;
        }
    }
    Some((beta, passes))
}

/// A stream whose refit converges slowly (task 278): `y = 1 + 2x + 0.5e`
/// with a level added to a share of the rows with `x > 0`, its length (50
/// to 500 rows), share (up to 45%) and level drawn from `trial`. Trial 687
/// is 71 rows at 39% whose IRLS needs 880 passes; the probe that found it
/// drew 3,000 trials.
#[cfg(test)]
pub(crate) fn slow_refit_stream(trial: u64) -> Vec<(f64, f64)> {
    let mut state: u64 = (trial + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 50 + (rnd() * 450.0) as usize;
    let frac = rnd() * 0.45;
    let level = (rnd() * 6.0 - 1.0).exp() * 3.0;
    (0..n)
        .map(|_| {
            let x = rnd() * 2.0 - 1.0;
            let e = (-2.0 * rnd().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * rnd()).cos();
            let out = if rnd() < frac && x > 0.0 { level } else { 0.0 };
            (x, 1.0 + 2.0 * x + 0.5 * e + out)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::CanonBits;

    /// The buffer's bytes: 8 each for its rows and its runs, 48 for each
    /// learned row's `|e|` and its place in the tree under the MAD, and its
    /// first stamp.
    #[test]
    fn a_buffers_held_bytes_are_its_rows_runs_and_residuals() {
        let stamp = std::mem::size_of::<Option<crate::Stamp>>() as u64;
        let (mut plain, mut mad) = (RefitBuf::new(), RefitBuf::keeping_resid());
        assert_eq!((plain.held_bytes(), mad.held_bytes()), (stamp, stamp));
        for b in [&mut plain, &mut mad] {
            for i in 0..3 {
                b.learn_scored(&[1.0 + f64::from(i), 2.0], 3.0, 0.5, 1.0, 0.9, 0.9, OPEN);
            }
            b.age(0.9, 0.9, OPEN);
            b.age(0.8, 0.8, OPEN);
            // Under a span the second ageing folds into the first's run,
            // its product the two factors in order (review 584 M19-2);
            // under a count it is a run of its own.
        }
        // 3 rows of 2 + 4 numbers and 1 run of 4.
        assert_eq!(plain.held_bytes(), 8 * (18 + 4) + stamp);
        assert_eq!(mad.held_bytes(), 8 * (18 + 4) + 48 * 3 + stamp);
        assert_eq!(plain.ages, vec![0.9 * 0.8, 0.9 * 0.8, 1.0, 3.0]);
        let mut counted = RefitBuf::new();
        for i in 0..3 {
            counted.learn_scored(&[1.0 + f64::from(i), 2.0], 3.0, 0.5, 1.0, 0.9, 0.9, 10);
        }
        counted.age(0.9, 0.9, 10);
        counted.age(0.8, 0.8, 10);
        assert_eq!(counted.ages.len(), 8, "two runs under a count");
    }

    /// [`gram_lower`]'s scalar blocks as a function, the same loop, for the
    /// lanes to be held to (`the_blocked_gram_is_the_row_by_row_loop` holds
    /// `gram_lower`'s own, through whichever path it takes).
    fn gram_blocks_scalar(a: &mut [f64], dm: &[f64], wdm: &[f64], ns: usize, r: usize) {
        let nb = ns / 4;
        for pb in 0..nb {
            for qb in 0..=pb {
                let mut acc = [[0.0_f64; 4]; 4];
                for (k, acc_k) in acc.iter_mut().enumerate() {
                    acc_k.copy_from_slice(&a[(pb * 4 + k) * ns + qb * 4..][..4]);
                }
                for (wd, d) in wdm.chunks_exact(ns).zip(dm.chunks_exact(ns)).take(r) {
                    let wd = &wd[pb * 4..pb * 4 + 4];
                    let d = &d[qb * 4..qb * 4 + 4];
                    for (acc_k, &wd_k) in acc.iter_mut().zip(wd) {
                        for (s, &d_l) in acc_k.iter_mut().zip(d) {
                            *s += wd_k * d_l;
                        }
                    }
                }
                for (k, acc_k) in acc.iter().enumerate() {
                    a[(pb * 4 + k) * ns + qb * 4..][..4].copy_from_slice(acc_k);
                }
            }
        }
    }

    /// The blocks as [`gram_lower`] dispatches them: the lanes where this
    /// CPU has them, the scalar blocks where it has not.
    fn gram_blocks(a: &mut [f64], dm: &[f64], wdm: &[f64], ns: usize, r: usize) {
        #[cfg(target_arch = "x86_64")]
        if gram_blocks_lanes(a, dm, wdm, ns, r) {
            return;
        }
        gram_blocks_scalar(a, dm, wdm, ns, r);
    }

    /// The Gram's blocks through the lanes (on an x86-64 CPU with AVX2) and
    /// the scalar blocks leave the same bits, at every padded width from 4
    /// to 48, over chunks of 1 to 64 rows whose values span many binades,
    /// added onto sums already there. Elsewhere -- without AVX2, or on
    /// another architecture, such as an arm64 Mac -- the dispatch takes the
    /// scalar blocks, and the test holds them to themselves.
    #[test]
    fn gram_lanes_match_the_scalar_blocks_to_the_bit() {
        let mut s = 0x2545_f491_4f6c_dd1d_u64;
        let mut draw = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for ns in (4..=48).step_by(4) {
            for r in [1, 2, 3, 7, 33, 64] {
                let dm: Vec<f64> = (0..GRAM_CHUNK * ns)
                    .map(|i| draw() * 10f64.powi((i % 9) as i32 - 4))
                    .collect();
                let wdm: Vec<f64> = (0..GRAM_CHUNK * ns)
                    .map(|i| draw() * 10f64.powi((i % 7) as i32 - 3))
                    .collect();
                let start: Vec<f64> = (0..ns * ns).map(|_| draw()).collect();
                let (mut x, mut y) = (start.clone(), start);
                gram_blocks(&mut x, &dm, &wdm, ns, r);
                gram_blocks_scalar(&mut y, &dm, &wdm, ns, r);
                let bits = |v: &[f64]| v.iter().map(|q| q.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&x), bits(&y), "ns = {ns}, r = {r}");
            }
        }
    }

    /// The lanes at every padded width from `GRAM_LANES_FROM`, and not one
    /// below, where this CPU has AVX2; nowhere where it has not. Where they
    /// are not taken, nothing is added.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gram_takes_the_lanes_from_their_width() {
        let avx2 = crate::sgd::x86_v3().is_some();
        assert!(gram_lanes(GRAM_LANES_FROM - 1).is_none());
        assert!(gram_lanes(0).is_none());
        assert_eq!(gram_lanes(GRAM_LANES_FROM).is_some(), avx2);
        assert_eq!(gram_lanes(48).is_some(), avx2);
        let (dm, wdm) = (vec![1.0; GRAM_CHUNK * 8], vec![2.0; GRAM_CHUNK * 8]);
        let mut a = vec![0.5; 64];
        assert_eq!(gram_blocks_lanes(&mut a, &dm, &wdm, 8, 3), avx2);
        let want = if avx2 { 0.5 + 3.0 * 2.0 } else { 0.5 };
        assert_eq!(a[5 * 8 + 1], want, "an entry below the diagonal");
        assert_eq!(a[4], 0.5, "an entry above the diagonal's blocks");
    }

    /// The default's room: the rows whose reservation `max_state_bytes`
    /// holds, every target's together, on wherever it holds two rows a
    /// coefficient, at any feature count (task 751). And the reservation:
    /// the rows and their four runs each, `8 * rows * (features + 20)`
    /// bytes.
    #[test]
    fn the_default_room_is_the_cap_over_a_rows_reservation() {
        let cap = crate::clock_span::DEFAULT_STATE_BYTES;
        assert_eq!(
            adaptive_refit_cap_rows(1, 1, true, cap),
            (cap / (8 * 27)) as u32
        );
        assert_eq!(
            adaptive_refit_cap_rows(1, 2, false, cap),
            (cap / (2 * 8 * 21)) as u32
        );
        assert_eq!(
            adaptive_refit_cap_rows(1, 1, true, u64::MAX),
            MAX_REFIT_ROWS
        );
        // 2 * 8 * (k + 4 + 6 + 16) rows' bytes a coefficient: 100 features
        // fit 256 KiB (2 * 101 rows of 1,008 bytes), 127 do not.
        assert!(default_adaptive_refit(100, 1, true, true, cap));
        assert!(!default_adaptive_refit(127, 1, true, true, cap));
        assert!(default_adaptive_refit(127, 1, true, true, 4 * cap));
        assert!(!default_adaptive_refit(
            1,
            1,
            true,
            true,
            2 * 2 * 8 * 27 - 1
        ));
        assert!(default_adaptive_refit(1, 1, true, true, 2 * 2 * 8 * 27));
        assert_eq!(refit_reservation(20, 500, false), 160_000);
        assert_eq!(refit_reservation(20, 500, true), 184_000);
        assert_eq!(refit_reservation(1, 50, false), 8 * 50 * 21);
        assert_eq!(refit_reservation(1, 50, true), 8 * 50 * 27);
        assert_eq!(refit_reservation(3, 0, true), 0);
        // The ceiling a spec's count is refused past: 2^20 rows, the
        // learned rows alone 40 MiB a target at one feature.
        assert_eq!(MAX_REFIT_ROWS, 1_048_576);
        assert_eq!(MAX_REFIT_ROWS as usize * (1 + 4) * 8, 40 << 20);
        // The bins': 30 rows a bin of the widest feature, at least 500.
        assert_eq!(default_bin_refit_rows(1), 500);
        assert_eq!(default_bin_refit_rows(16), 500);
        assert_eq!(default_bin_refit_rows(17), 510);
        assert_eq!(default_bin_refit_rows(64), 1920);
        assert_eq!(default_bin_refit_rows(usize::MAX), u32::MAX);
    }

    /// Read back from a state mid-refit, a buffer holds only its rows; its
    /// next learned row reserves its full size again, rows, `|e|` and the
    /// tree's nodes, so it never grows past the reservation by doubling
    /// (task 335, F6), and it reads what the live buffer reads, its tree
    /// built as it was read with no call a loader can forget (F9: read
    /// alone, it had no tree and its next row panicked).
    #[test]
    fn a_buffer_read_back_mid_refit_reserves_its_full_size_again() {
        let (nf, cap) = (3usize, 40u32);
        let mut live = RefitBuf::keeping_resid();
        let mut back: Option<RefitBuf> = None;
        // And a copy taken there, as a model's state and its restore copy
        // a buffer: a copy keeps no spare room either (task 345: the
        // buffer asks for its room once, by a flag a copy does not keep).
        let mut copy: Option<RefitBuf> = None;
        for i in 0..cap - 1 {
            let x = [f64::from(i), 1.0, -f64::from(i % 5)];
            let e = f64::from((i * 7) % 11) + 0.5;
            if i == 13 {
                let bytes = rmp_serde::to_vec_named(&live).unwrap();
                let b: RefitBuf = rmp_serde::from_slice(&bytes).unwrap();
                assert!(b.rows.capacity() < cap as usize * (nf + 4));
                back = Some(b);
                let c = live.clone();
                assert!(c.rows.capacity() < cap as usize * (nf + 4));
                copy = Some(c);
            }
            for b in [back.as_mut(), copy.as_mut()].into_iter().flatten() {
                assert_eq!(b.warm_scale(), live.warm_scale(), "row {i}");
                b.learn_scored(&x, 1.0, e, 1.0, 0.99, 0.98, cap);
                if i % 4 == 0 {
                    b.age(0.9, 0.9, cap);
                }
            }
            live.learn_scored(&x, 1.0, e, 1.0, 0.99, 0.98, cap);
            if i % 4 == 0 {
                live.age(0.9, 0.9, cap);
            }
        }
        let (back, copy) = (back.unwrap(), copy.unwrap());
        assert_eq!(back, live);
        assert_eq!(copy, live);
        assert_eq!(back.warm_scale(), live.warm_scale());
        for b in [&back, &copy, &live] {
            assert_eq!(b.rows.capacity(), cap as usize * (nf + 4));
            assert_eq!(b.resid.as_ref().unwrap().capacity(), cap as usize);
            assert_eq!(b.median.reserved_bytes(), live.median.reserved_bytes());
        }
        assert_eq!(live.median.reserved_bytes(), cap as usize * 40);
    }

    /// A buffer is held at its full size from its first row, so it never
    /// grows past the reservation; given up to the budget it is done,
    /// empty and marked, and one already done is left as it was; a refit
    /// that no pass solved is marked failed.
    #[test]
    fn a_buffer_is_sized_once_given_up_whole_and_marked_when_it_fails() {
        let mut b = RefitBuf::new();
        assert!(!b.learn(&[1.0, 2.0, 3.0], 4.0, 1.0, 1.0, 1.0, 50));
        assert!(b.rows.capacity() >= 50 * 7, "{}", b.rows.capacity());
        let mut one = RefitBuf::new();
        one.learn(&[1.0], 2.0, 1.0, 1.0, 1.0, 50);
        assert!(one.rows.capacity() >= 50 * 5, "{}", one.rows.capacity());
        b.age(0.5, 0.5, 50);
        assert!(b.held() > 0 && b.open());
        b.give_up_over_budget();
        let s = b.status();
        assert!(
            s.done && s.over_budget && !s.abandoned && !s.failed,
            "{s:?}"
        );
        assert_eq!((b.held(), b.rows.capacity(), b.ages.capacity()), (0, 0, 0));
        assert!(!b.open());
        assert!(!b.learn(&[1.0, 2.0, 3.0], 4.0, 1.0, 1.0, 1.0, 50));
        assert_eq!(b.status().learned, 1);

        let mut done = RefitBuf::new();
        assert!(done.learn(&[1.0], 2.0, 1.0, 1.0, 1.0, 1));
        done.done = true;
        done.give_up_over_budget();
        assert!(!done.status().over_budget);
        assert_eq!(done.held(), 5, "a buffer already done keeps what it held");

        let mut failed = RefitBuf::new();
        assert!(!failed.status().failed);
        failed.fail();
        assert!(failed.status().failed);
    }

    #[test]
    fn the_weighted_median_is_the_halfway_point_of_the_weight() {
        assert_eq!(weighted_median(&[3.0, 1.0, 2.0], &[1.0, 1.0, 1.0]), 2.0);
        assert_eq!(weighted_median(&[3.0, 1.0, 2.0], &[1.0, 0.0, 5.0]), 2.0);
        assert_eq!(weighted_median(&[3.0, 1.0, 2.0], &[4.0, 1.0, 1.0]), 3.0);
        // At an even count the lower middle, where numpy averages the two.
        assert_eq!(weighted_median(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4]), 2.0);
        assert!(weighted_median(&[1.0], &[0.0]).is_nan());
    }

    /// The buffer counts learned rows, ages only after the first, keeps
    /// repeated ageings as one run, and reads its history back in order:
    /// the weights decayed by the model's factors and by the scale's.
    #[test]
    fn a_buffer_keeps_learned_rows_and_runs_of_ageings() {
        let mut b = RefitBuf::new();
        b.age(0.5, 0.5, 2);
        assert_eq!(b.held(), 0, "nothing to age before a learned row");
        assert!(!b.learn(&[1.0], 2.0, 1.0, 0.9, 0.8, 2));
        for _ in 0..3 {
            b.age(0.5, 0.25, 2);
        }
        assert_eq!(b.runs(), 1, "three ageings at the same factors are one run");
        b.age(0.5, 0.5, 2);
        assert_eq!(b.runs(), 2, "another factor is another run");
        assert!(
            b.learn(&[3.0], 4.0, 2.0, 0.9, 0.8, 2),
            "the second fills it"
        );
        let (rows, ages) = (b.rows.clone(), b.ages.clone());
        let r = Rows::new(&rows, &ages, 1);
        assert_eq!(r.len(), 2);
        assert_eq!(
            r.events(),
            vec![
                Event::Row(0),
                Event::Age {
                    lam: 0.5,
                    lam_s: 0.25,
                    count: 3
                },
                Event::Age {
                    lam: 0.5,
                    lam_s: 0.5,
                    count: 1
                },
                Event::Row(1),
            ]
        );
        // v_0 = 1 · 0.5³ · 0.5 · 0.9, and by the scale's clock 1 · 0.25³ · 0.5 · 0.8.
        assert_eq!(r.decayed_weights(), vec![0.5f64.powi(4) * 0.9, 2.0]);
        assert_eq!(r.scale_weights(), vec![0.25f64.powi(3) * 0.5 * 0.8, 2.0]);
        let t = b.take();
        assert_eq!((t.rows, t.ages, t.resid), (rows, ages, None));
        assert!(!b.open() && b.held() == 0);
        assert!(
            !b.learn(&[1.0], 1.0, 1.0, 1.0, 1.0, 2),
            "a done buffer takes nothing"
        );
    }

    /// The replay's events, one at a time, are the history's, in order:
    /// runs before the first row, between rows, several at one place, and
    /// after the last row.
    #[test]
    fn the_events_one_at_a_time_are_the_historys() {
        let nf = 2;
        let rows: Vec<f64> = (0..5 * (nf + 4)).map(|i| i as f64).collect();
        let run = |count: f64, before: f64| [0.5, 0.25, count, before];
        let cases: Vec<Vec<[f64; 4]>> = vec![
            vec![],
            vec![run(2.0, 0.0)],
            vec![run(1.0, 1.0), run(3.0, 1.0), run(2.0, 4.0)],
            vec![run(1.0, 0.0), run(7.0, 2.0), run(2.0, 5.0), run(4.0, 5.0)],
            vec![run(9.0, 5.0)],
        ];
        for runs in cases {
            let ages: Vec<f64> = runs.iter().flatten().copied().collect();
            let r = Rows::new(&rows, &ages, nf);
            assert_eq!(r.len(), 5);
            let each: Vec<Event> = r.events_iter().collect();
            assert_eq!(each, r.events(), "{runs:?}");
            assert_eq!(each.len(), 5 + runs.len());
        }
    }

    /// A restored buffer must be one the configuration writes.
    #[test]
    fn a_buffer_that_was_not_written_so_does_not_fit() {
        let mut b = RefitBuf::new();
        b.learn(&[1.0], 2.0, 1.0, 0.9, 0.8, 5);
        b.age(0.5, 0.5, 5);
        assert!(b.fits(1, 5, false) && RefitBuf::new().fits(1, 5, false));
        assert!(!b.fits(1, 1, false), "as many learned as the count");
        assert!(!b.fits(2, 5, false), "rows of another width");
        let bad = |f: &dyn Fn(&mut RefitBuf)| {
            let mut c = b.clone();
            f(&mut c);
            !c.fits(1, 5, false)
        };
        assert!(bad(&|c| c.learned = 0), "rows held before any was learned");
        assert!(bad(&|c| c.rows[2] = 0.0), "a learned row of no weight");
        assert!(bad(&|c| c.rows[3] = 1.5), "a factor above 1");
        // A factor of 0 is a gap past the decay's underflow, which a buffer
        // holds (REG-1); one below 0, or NaN, no stream writes.
        assert!(!bad(&|c| c.ages[1] = 0.0), "a run's scale factor of 0");
        assert!(!bad(&|c| c.rows[3] = 0.0), "a row's scale factor of 0");
        assert!(bad(&|c| c.ages[1] = -0.5), "a run's scale factor below 0");
        assert!(
            bad(&|c| c.rows[3] = f64::NAN),
            "a row's scale factor of NaN"
        );
        assert!(bad(&|c| c.ages[2] = 1.5), "a run of no whole count");
        assert!(bad(&|c| c.ages[2] = 0.0), "a run of no rows");
        assert!(bad(&|c| c.ages[3] = 2.0), "a run after a row not learned");
        assert!(bad(&|c| c.passes = 3), "passes before the refit");
        assert!(bad(&|c| c.failed = true), "a failure before the refit");
        assert!(bad(&|c| c.abandoned = true), "given up and still open");
        let mut done = b.clone();
        done.take();
        assert!(done.fits(1, 5, false));
        assert!(bad(&|c| c.done = true), "done and still holding rows");
        assert!(
            bad(&|c| c.over_budget = true),
            "over the budget and still open"
        );
        assert!(
            bad(&|c| c.rows[2] = f64::INFINITY),
            "a learned row of infinite weight"
        );
        // At most four runs a row of the count: eight at a count of 2.
        let mut runs = RefitBuf::new();
        runs.learn(&[1.0], 2.0, 1.0, 0.9, 0.8, 2);
        runs.ages = [0.5, 0.5, 1.0, 1.0].repeat(8);
        assert!(runs.fits(1, 2, false), "four runs a row of the count");
        runs.ages = [0.5, 0.5, 1.0, 1.0].repeat(9);
        assert!(!runs.fits(1, 2, false), "past four runs a row of the count");
        assert!(
            bad(&|c| {
                c.done = true;
                c.ages.clear();
            }),
            "done and still holding learned rows"
        );
        assert!(
            bad(&|c| {
                c.done = true;
                c.rows.clear();
            }),
            "done and still holding runs"
        );
    }

    /// A buffer keeping each learned row's `|e|` holds a number the sketch
    /// would take, or [`NOT_TAKEN`]: an infinite or negative `|e|` and a NaN
    /// are none (task 329). It fits only under the MAD, with an `|e|` a
    /// learned row, each one of those.
    #[test]
    fn a_buffer_keeping_its_e_holds_and_fits_only_what_the_sketch_takes() {
        let mut b = RefitBuf::keeping_resid();
        for e in [0.5, f64::INFINITY, -0.5, f64::NAN, 0.0] {
            b.learn_scored(&[1.0], 2.0, e, 1.0, 0.9, 0.8, 10);
        }
        assert_eq!(
            b.resid.as_deref(),
            Some(&[0.5, NOT_TAKEN, NOT_TAKEN, NOT_TAKEN, 0.0][..])
        );
        assert!(b.fits(1, 10, true));
        assert!(!b.fits(1, 10, false), "an |e| kept under the RMS");
        let bad = |f: &dyn Fn(&mut Vec<f64>)| {
            let mut c = b.clone();
            f(c.resid.as_mut().unwrap());
            !c.fits(1, 10, true)
        };
        assert!(bad(&|r| r.push(1.0)), "an |e| more than the rows");
        assert!(
            bad(&|r| {
                r.pop();
            }),
            "an |e| fewer"
        );
        for e in [-0.5, f64::INFINITY, f64::NAN, f64::NEG_INFINITY] {
            assert!(bad(&|r| r[0] = e), "an |e| of {e}");
        }
        let mut done = b.clone();
        done.take();
        assert!(done.fits(1, 10, true));
        assert!(!done.fits(1, 10, false), "an |e| list kept under the RMS");
    }

    /// Past [`REFIT_RUNS_PER_ROW`] runs a row of its count, a target's refit
    /// is given up: the buffer freed, done, and marked.
    #[test]
    fn a_buffer_past_its_cap_of_runs_gives_up() {
        let mut b = RefitBuf::new();
        b.learn(&[1.0], 2.0, 1.0, 0.9, 0.8, 2);
        for i in 0..8 {
            b.age(0.5 + 0.01 * f64::from(i), 0.5, 2);
        }
        assert!(b.open() && b.runs() == 8, "the cap, 4 runs a row of 2");
        b.age(0.4, 0.5, 2);
        assert!(!b.open() && b.status().abandoned && b.held() == 0);
        assert!(!b.learn(&[1.0], 1.0, 1.0, 1.0, 1.0, 2));
        // A regular clock's ageings are one run, however many.
        let mut r = RefitBuf::new();
        r.learn(&[1.0], 2.0, 1.0, 0.9, 0.8, 2);
        for _ in 0..10_000 {
            r.age(0.5, 0.5, 2);
        }
        assert!(r.open() && r.runs() == 1);
    }

    #[test]
    fn a_power_by_squaring_is_the_product() {
        assert_eq!(pow_n(0.5, 10), 0.5f64.powi(10));
        assert_eq!(pow_n(0.3, 1), 0.3);
        assert_eq!(pow_n(0.3, 0), 1.0);
        assert_eq!(pow_n(0.9, 3), 0.9 * 0.9 * 0.9);
        let mut seen = Vec::new();
        Event::age_by(0.5, 3, |l| seen.push(l));
        assert_eq!(seen, vec![0.5; 3], "a short run decay by decay");
        seen.clear();
        Event::age_by(0.999, EXACT_RUN + 1, |l| seen.push(l));
        assert_eq!(
            seen,
            vec![pow_n(0.999, EXACT_RUN + 1)],
            "a long one at once"
        );
    }

    /// The rebuilt scale is the stream's own recursion over the rows, at
    /// their raw weights and aged on the scale's clock row by row: `σ²` the
    /// EW mean of `e²` and its weight, and under the MAD a sketch fed the
    /// same residuals. Three rows -- learned, two ageings, learned -- worked
    /// by hand: `W` = 1 · 0.5 · 0.5 · 0.5 + 2 = 2.125, and `σ²` = (0.125 · 4
    /// + 2 · 1) / 2.125.
    #[test]
    fn the_rebuilt_scale_is_the_streams_recursion() {
        let mut b = RefitBuf::new();
        b.learn(&[1.0], 10.0, 1.0, 0.9, 0.5, 9);
        b.age(0.9, 0.5, 9);
        b.age(0.9, 0.5, 9);
        b.learn(&[2.0], 20.0, 2.0, 0.9, 0.5, 9);
        let (rows, ages) = (b.rows.clone(), b.ages.clone());
        let r = Rows::new(&rows, &ages, 1);
        let resid = |i: usize| if i == 0 { 2.0 } else { -1.0 };
        let rms = rebuild_scale(&r, None, resid);
        assert_eq!(rms.wsig, 2.125);
        assert_eq!(rms.sig2, (0.125 * 4.0 + 2.0 * 1.0) / 2.125);
        assert!(rms.mad.is_none());
        let fixed = EwQuantile::bounded(&[0.5], crate::robust::MAD_BAND_OCTAVES).unwrap();
        let mad = rebuild_scale(&r, Some(&fixed), resid);
        assert_eq!((mad.wsig, mad.sig2), (rms.wsig, rms.sig2));
        let q = mad.mad.expect("a sketch under the MAD");
        // |e| of 2 at weight 0.125 and 1 at weight 2: the median is 1.
        assert!((q.get(0).unwrap() - 1.0).abs() < 0.01, "{:?}", q.get(0));
        // A residual that is not finite leaves the scale as it was.
        let inf = rebuild_scale(&r, None, |i| if i == 0 { 2.0 } else { f64::INFINITY });
        assert_eq!((inf.wsig, inf.sig2), (0.125, 4.0));
    }

    /// A rebuilt anchored sketch reads to the rounding of the residuals'
    /// size, whatever the first residual's size (task 278, qequiv): each
    /// residual moved by `1e-12`, as a level of `1e4` rounds them, moves the
    /// read by about that over the median, `1e-12` -- where a sketch
    /// anchored at a first residual of `1e-6` moved by `1e-6`, a million
    /// times more, and every band drawn from it with it. A power of two
    /// still scales the read to the bit.
    #[test]
    fn a_rebuilt_sketch_reads_to_the_residuals_rounding() {
        let mut b = RefitBuf::new();
        let mut s = 7u64;
        let mut e = Vec::new();
        for i in 0..300 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            e.push(if i == 0 { 1e-6 } else { u });
            b.learn(&[0.0], 0.0, 1.0, 1.0, 1.0, 9);
        }
        let (rows, ages) = (b.rows.clone(), b.ages.clone());
        let r = Rows::new(&rows, &ages, 1);
        let read = |f: &dyn Fn(usize) -> f64| {
            let like = EwQuantile::anchored(&[0.5], crate::robust::MAD_BAND_OCTAVES).unwrap();
            let q = rebuild_scale(&r, Some(&like), f).mad.unwrap();
            (q.get(0).unwrap(), q.anchor().unwrap())
        };
        let (base, anchor) = read(&|i| e[i]);
        let (moved, _) = read(&|i| e[i] + if i % 2 == 0 { 1e-12 } else { -1e-12 });
        let rel = (moved - base).abs() / base;
        assert!(rel <= 1e-11, "{rel:e}");
        assert!(anchor > 0.1, "anchored at the median size: {anchor}");
        let (scaled, _) = read(&|i| e[i] * 2f64.powi(-30));
        assert_eq!(scaled.to_bits(), (base * 2f64.powi(-30)).to_bits());
    }

    fn two_rows() -> (Vec<f64>, Vec<f64>) {
        let mut b = RefitBuf::new();
        b.learn(&[0.0], 1.0, 1.0, 1.0, 1.0, 9);
        b.age(1.0, 1.0, 9);
        b.learn(&[1.0], 3.0, 1.0, 1.0, 1.0, 9);
        (b.rows, b.ages)
    }

    /// Weighted least squares on two rows through `y = 1 + 2x`: the line,
    /// with and without an intercept's slot; a penalty's mass divided by
    /// the total weight; and no fit without weight, whose means would be
    /// `0/0`.
    #[test]
    fn weighted_least_squares_takes_a_penalty_and_needs_weight() {
        let (rows, ages) = two_rows();
        let r = Rows::new(&rows, &ages, 1);
        let fit = wls(&r, &[1.0, 3.0], true, &[0.0], &[0.0]).unwrap();
        assert!(
            (fit[0] - 1.0).abs() < 1e-12 && (fit[1] - 2.0).abs() < 1e-12,
            "{fit:?}"
        );
        let origin = wls(&r, &[1.0, 1.0], false, &[0.0], &[0.0]).unwrap();
        assert!((origin[0] - 3.0).abs() < 1e-12, "{origin:?}");
        // Centred at equal weights the variance is 0.25 and the covariance
        // 0.5: a mass of 0.5 over a weight of 2 doubles the variance.
        let shrunk = wls(&r, &[1.0, 1.0], true, &[0.0], &[0.5]).unwrap();
        assert!(
            (shrunk[1] - 1.0).abs() < 1e-12 && (shrunk[0] - 1.5).abs() < 1e-12,
            "{shrunk:?}"
        );
        assert_eq!(wls(&r, &[0.0, 0.0], true, &[0.0], &[0.0]), None);
        assert_eq!(wls(&r, &[0.0, 0.0], false, &[1e-6], &[0.0]), None);
        assert_eq!(wls(&r, &[f64::INFINITY, 1.0], true, &[0.0], &[0.0]), None);
    }

    /// statsmodels' `RLM(y, [1, x], M=HuberT(1.345)).fit(scale_est="mad",
    /// conv="coefs", tol=1e-14)` on 31 fixed rows, its digits written here
    /// so the comparison runs where `cargo mutants` sees it: 3.1320549757807723
    /// and 2.3494099687612335, in 38 iterations. The rows: `x_i = (37 i mod
    /// 31)/31 − 0.5`, `y_i = 3 + 2 x_i + ((17 i mod 13) − 6)/10`, and 5 more
    /// on every row `i` with `i mod 7 = 3`. At unit weights, an odd count and
    /// no ridge the refit's iteration is statsmodels' loop.
    #[test]
    fn the_refit_is_statsmodels_converged_fit() {
        let mut b = RefitBuf::new();
        for i in 0..31u32 {
            let x = f64::from((i * 37) % 31) / 31.0 - 0.5;
            let noise = (f64::from((i * 17) % 13) - 6.0) / 10.0;
            let y = 3.0 + 2.0 * x + noise + if i % 7 == 3 { 5.0 } else { 0.0 };
            b.learn(&[x], y, 1.0, 1.0, 1.0, 99);
        }
        let crate::huber_refit::Taken { rows, ages, .. } = b.take();
        let r = Rows::new(&rows, &ages, 1);
        let (fit, passes) = irls(&r, true, 1.345, HuberScale::Mad, &[0.0], &[0.0]).unwrap();
        assert!((fit[0] - 3.132_054_975_780_772_3).abs() < 1e-9, "{fit:?}");
        assert!((fit[1] - 2.349_409_968_761_233_5).abs() < 1e-9, "{fit:?}");
        assert!(passes > 2 && passes < REFIT_PASSES as u32, "{passes}");
    }

    /// The 31 rows of [`the_refit_is_statsmodels_converged_fit`]'s noise
    /// and spikes, as a location sample, sorted: `((17 i mod 13) − 6)/10`,
    /// and 5 more on every row `i` with `i mod 7 = 3`.
    fn location_rows() -> Vec<f64> {
        let mut y: Vec<f64> = (0..31u32)
            .map(|i| (f64::from((i * 17) % 13) - 6.0) / 10.0 + if i % 7 == 3 { 5.0 } else { 0.0 })
            .collect();
        y.sort_by(f64::total_cmp);
        y
    }

    /// statsmodels' digits, written here so `cargo mutants` sees them:
    /// `RLM(y, 1, M=HuberT(1.345)).fit(start_scale=0.5, update_scale=False,
    /// conv="coefs", tol=1e-15)` gives 0.10302083333333342, the M-location at
    /// the fixed cut 1.345 · 0.5; and `.fit(scale_est="mad", ...)` gives
    /// 0.11402545645429082 at the scale 0.5722467145475555, the joint fixed
    /// point (27 iterations). An odd count, so the weighted median is
    /// numpy's median and the scale statsmodels' MAD.
    #[test]
    fn the_location_is_statsmodels_m_location() {
        let y = location_rows();
        let v = vec![1.0; y.len()];
        let m = huber_location(&y, &v, 1.345 * 0.5, f64::NAN).unwrap();
        assert!((m - 0.103_020_833_333_333_42).abs() < 1e-13, "{m}");
        let (joint, passes) = location_refit(&y, &v, &v, 1.345).unwrap();
        assert!((joint - 0.114_025_456_454_290_82).abs() < 1e-9, "{joint}");
        assert!(passes > 1 && passes < 27, "{passes}");
        // Each pass solves the location exactly: fewer passes than RLM's
        // steps. And the root is a root: g(m) = Σ ψ(y − m) is 0.
        let absr: Vec<f64> = y.iter().map(|yi| (yi - joint).abs()).collect();
        let s = scale_of(HuberScale::Mad, &absr, &v).unwrap();
        assert!((s - 0.572_246_714_547_555_5).abs() < 1e-9, "{s}");
    }

    /// The exact root against bisection on `g(m) = Σ v ψ_c(y − m)`, which
    /// shares no arithmetic with the sweep: over weighted samples with
    /// outliers, a far level, ties and rows of weight 0, the two agree to
    /// rounding of the level, and `g` at the root is 0 to rounding of the
    /// weight times the cut. A cut that is not finite is the weighted mean;
    /// no positive weight, no location.
    #[test]
    fn the_location_is_the_root_of_the_estimating_equation() {
        let g = |y: &[f64], v: &[f64], c: f64, m: f64| -> f64 {
            y.iter()
                .zip(v)
                .map(|(yi, vi)| vi * (yi - m).clamp(-c, c))
                .sum()
        };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..300 {
            let n = 1 + trial % 40;
            let level = [0.0, 1e6, -3.0e3][trial % 3];
            let mut y: Vec<f64> = (0..n)
                .map(|_| {
                    let base = level + (next() - 0.5) * 2.0;
                    let r = next();
                    if r < 0.2 {
                        base + 50.0
                    } else if r < 0.3 {
                        level // a tie
                    } else {
                        base
                    }
                })
                .collect();
            y.sort_by(f64::total_cmp);
            let v: Vec<f64> = (0..n)
                .map(|_| if next() < 0.1 { 0.0 } else { 0.1 + next() })
                .collect();
            let c = [0.05, 0.7, 3.0, 1e3][trial % 4];
            let total: f64 = v.iter().sum();
            let toward = level + [0.0, 100.0, -100.0][trial % 3];
            let Some(m) = huber_location(&y, &v, c, toward) else {
                assert_eq!(total, 0.0, "trial {trial}");
                continue;
            };
            // Bisection over the sample's range.
            let (mut lo, mut hi) = (y[0] - 1.0, y[n - 1] + 1.0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if g(&y, &v, c, mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let tol = 1e-12 * (1.0 + level.abs()) + 1e-12 * c;
            assert!(
                g(&y, &v, c, m).abs() <= 1e-10 * total * c.max(1.0) * (1.0 + level.abs() / 1e3),
                "trial {trial}: g({m}) = {}",
                g(&y, &v, c, m)
            );
            // Where g is flat at 0 over a segment every point is a root:
            // the bisection's lies in it, and so does ours.
            if (m - lo).abs() > tol + 1e-9 {
                assert!(g(&y, &v, c, lo).abs() <= 1e-9 * total * c, "trial {trial}");
            }
        }
        assert_eq!(huber_location(&[1.0, 2.0], &[0.0, 0.0], 1.0, 0.0), None);
        let mean = huber_location(&[1.0, 2.0, 10.0], &[1.0, 1.0, 2.0], f64::INFINITY, 0.0).unwrap();
        assert_eq!(mean, 23.0 / 4.0);
        // Two far clusters of equal weight: every point between their bands
        // is a root, and the one nearest `toward` is taken -- `toward`
        // itself inside the interval, its nearer end outside, the middle
        // without one; so for a bin of a clean row and a wild one.
        let y = [0.0, 0.0, 100.0, 100.0];
        assert_eq!(huber_location(&y, &[1.0; 4], 1.0, 30.0), Some(30.0));
        let low = huber_location(&y, &[1.0; 4], 1.0, -5.0).unwrap();
        assert!((low - 1.0).abs() < 1e-12, "{low}");
        assert_eq!(huber_location(&y, &[1.0; 4], 1.0, f64::NAN), Some(50.0));
        let two = huber_location(&[1.0, 51.0], &[1.0; 2], 3.1, 0.5).unwrap();
        assert!((two - 4.1).abs() < 1e-12, "{two}");
    }

    /// The stop reads each coefficient against the residual scale through
    /// the fitted values, not against `max|β|` (task 278's follow-ups): the
    /// same slope move is refused at a level of 0 and of `1e3` alike, where
    /// the old rule took `1e-8` at `1e3`; the intercept is held to the scale
    /// directly; a coefficient the rows do not see -- a feature that is 0 on
    /// every row -- may move freely; without a scale only rounding is left,
    /// and a level of `1e6` may move by a few hundred units in its last
    /// place.
    #[test]
    fn the_stop_reads_the_fit_against_the_scale_not_the_level() {
        let mut b = RefitBuf::new();
        for i in 0..21u32 {
            let x = f64::from(i) / 10.0 - 1.0;
            b.learn(&[x, 0.0], 0.0, 1.0, 1.0, 1.0, 99);
        }
        let crate::huber_refit::Taken { rows, ages, .. } = b.take();
        let r = Rows::new(&rows, &ages, 2);
        let s = Some(0.5);
        for level in [0.0, 1e3, -1e3] {
            let before = [level + 1.0, 2.0, 0.0];
            let moved = |d: [f64; 3]| [before[0] + d[0], before[1] + d[1], before[2] + d[2]];
            // A slope move of 1e-8 is 2e-8 of the scale: refused at any level.
            assert!(
                !converged(&r, true, Some(&before), &moved([0.0, 1e-8, 0.0]), s),
                "{level}"
            );
            assert!(
                converged(&r, true, Some(&before), &moved([0.0, 1e-11, 0.0]), s),
                "{level}"
            );
            // The intercept against the scale: 1e-11 is 2e-11 of it.
            assert!(
                converged(&r, true, Some(&before), &moved([1e-11, 0.0, 0.0]), s),
                "{level}"
            );
            assert!(
                !converged(&r, true, Some(&before), &moved([1e-9, 0.0, 0.0]), s),
                "{level}"
            );
            // The second feature is 0 on every row: no fit sees its slope.
            assert!(
                converged(&r, true, Some(&before), &moved([0.0, 0.0, 5.0]), s),
                "{level}"
            );
        }
        // Without a scale a move must be rounding: 100 units in the last
        // place of a fit of 1e6 is, 1e-6 is not; nothing moved has converged.
        let far = [1e6, 2.0, 0.0];
        let ulps = |n: f64| [far[0] + n * 1e6 * f64::EPSILON, far[1], far[2]];
        assert!(converged(&r, true, Some(&far), &ulps(100.0), None));
        assert!(!converged(
            &r,
            true,
            Some(&far),
            &[far[0] + 1e-6, 2.0, 0.0],
            None
        ));
        assert!(converged(&r, true, Some(&far), &far, None));
        // The first pass has nothing to compare with; without an intercept
        // the slopes alone make the fit.
        assert!(!converged(&r, true, None, &far, s));
        assert!(!converged(
            &r,
            false,
            Some(&[2.0, 0.0]),
            &[2.0 + 1e-8, 0.0],
            s
        ));
        assert!(converged(
            &r,
            false,
            Some(&[2.0, 0.0]),
            &[2.0 + 1e-11, 0.0],
            s
        ));
        // The location's rule is the same for its one coefficient: at a
        // level of 1e3 the joint fixed point moves with the level, to
        // rounding, and takes the same passes.
        let y = location_rows();
        let v = vec![1.0; y.len()];
        let (m0, p0) = location_refit(&y, &v, &v, 1.345).unwrap();
        let shifted: Vec<f64> = y.iter().map(|yi| yi + 1e3).collect();
        let (m1, p1) = location_refit(&shifted, &v, &v, 1.345).unwrap();
        assert!((m1 - 1e3 - m0).abs() <= 1e-12, "{m0} against {m1}");
        assert_eq!(p0, p1);
    }

    #[test]
    fn the_scale_is_none_without_spread() {
        assert_eq!(scale_of(HuberScale::Mad, &[0.0, 0.0], &[1.0, 1.0]), None);
        assert_eq!(scale_of(HuberScale::Rms, &[0.0], &[1.0]), None);
        let s = scale_of(HuberScale::Rms, &[3.0, 4.0], &[1.0, 1.0]).unwrap();
        assert!((s - 12.5f64.sqrt()).abs() < 1e-15);
        // A row without weight is no part of the scale, whatever its residual.
        assert_eq!(
            scale_of(HuberScale::Rms, &[f64::INFINITY, 3.0], &[0.0, 1.0]),
            Some(3.0)
        );
        assert_eq!(
            scale_of(HuberScale::Mad, &[f64::INFINITY, 3.0], &[0.0, 1.0]),
            Some(3.0 / NORMAL_Q3)
        );
        let mut u = [0.0; 3];
        huber_weights(&[1.0, 4.0, 0.0], Some(1.0), 2.0, &mut u);
        assert_eq!(u, [1.0, 0.5, 1.0]);
        huber_weights(&[1.0, 4.0, 0.0], None, 2.0, &mut u);
        assert_eq!(u, [1.0, 1.0, 1.0]);
    }

    /// `g(m) = Σ v ψ_c(y − m)` evaluated afresh: the estimating equation the
    /// location solves, sharing no sum with the sweep.
    fn estimating(y: &[f64], v: &[f64], c: f64, m: f64) -> f64 {
        y.iter()
            .zip(v)
            .map(|(yi, vi)| vi * (yi - m).clamp(-c, c))
            .sum()
    }

    /// Bisection on `g` over `[lo, hi]`, 200 halvings: the root to the last
    /// bit where `g` falls through 0.
    fn bisect(y: &[f64], v: &[f64], c: f64, (mut lo, mut hi): (f64, f64)) -> f64 {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if estimating(y, v, c, mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// The sweep carries its sums through additions and subtractions, and a
    /// far cluster that enters the band and leaves it below the root leaves
    /// a rounding of its own size behind: `1e9` a row is `1e-7` of residue.
    /// The segment's line is formed afresh (task 281, mutants), so the root
    /// is bisection's to rounding of the near rows, not of the far ones.
    #[test]
    fn a_far_cluster_leaves_no_rounding_in_the_location() {
        let mut y = vec![-1e9 + 0.1, -1e9 + 0.37, -1e9 + 0.71, -1e9 + 0.93];
        y.extend([0.05, 0.13, 0.29, 0.41, 0.47, 0.62, 0.83]);
        let v = [1.3, 0.7, 1.1, 0.9, 1.0, 0.6, 1.4, 0.8, 1.2, 1.0, 0.5];
        for c in [0.5, 1.0, 3.0] {
            let m = huber_location(&y, &v, c, f64::NAN).unwrap();
            let root = bisect(&y, &v, c, (-10.0, 10.0));
            assert!((m - root).abs() <= 1e-14, "cut {c}: {m} against {root}");
            assert!(estimating(&y, &v, c, m).abs() <= 1e-13, "cut {c}");
        }
    }

    /// The roots are where `g` crosses `±τ`, `τ = 64 ε c Σv`: with every row
    /// inside a cut of `1e12` the line is `g(m) = Σv (ȳ − m)`, so the least
    /// root is `ȳ − τ/Σv = ȳ − 64 ε c` and the greatest `ȳ + 64 ε c`, and a
    /// `toward` far below or above takes the one nearest it; at `Σv = 4`
    /// the interval is a weight's worth, not its square or its inverse.
    #[test]
    fn the_roots_are_where_g_crosses_a_rounding_of_its_scale() {
        let y = [0.25, 0.5, 1.0, 2.25];
        let v = [1.0; 4];
        let c = 1e12;
        let mean = 1.0;
        let half = 64.0 * f64::EPSILON * c;
        let low = huber_location(&y, &v, c, -1e6).unwrap();
        let high = huber_location(&y, &v, c, 1e6).unwrap();
        assert!((low - (mean - half)).abs() <= 1e-9 * half, "{low}");
        assert!((high - (mean + half)).abs() <= 1e-9 * half, "{high}");
        // The middle where `toward` is not a number, and `toward` itself
        // inside the interval.
        assert_eq!(
            huber_location(&y, &v, c, f64::NAN),
            Some(0.5 * (low + high))
        );
        assert_eq!(huber_location(&y, &v, c, 1.0 + 1e-3), Some(1.0 + 1e-3));
    }

    /// Rows `1e16` apart at a cut of `1e-3`, each band narrower than its
    /// row's rounding, `y_i ± c` one double, so `g` steps at each row: the
    /// root is the top row, which carries more than half the weight. Read
    /// from sums carried up the breakpoints it was `2.1e16` from it
    /// (task 281's search, which found this case), and an earlier form of
    /// the search read past its last breakpoint.
    #[test]
    fn bands_narrower_than_their_rows_rounding_step_g_at_each_row() {
        let y = [
            -1.822164633079547e16,
            -8166305640259041.0,
            2.439867804361081e16,
        ];
        let v = [0.835622537224729, 1.051623972756464, 2.280822064161749];
        let m = huber_location(&y, &v, 1e-3, f64::NAN).unwrap();
        assert!((m - y[2]).abs() <= 8.0, "{m}");
    }

    /// `g` flat at exactly `+τ` between two bands, `τ = 64 ε c Σv`: the
    /// weights `1 − 2⁻⁴⁶` and `1 + 2⁻⁴⁶` sum to 2, their difference at a
    /// cut of 1 is `2⁻⁴⁵`, which is `τ`, every number exact. The least root
    /// is the first breakpoint at which `g` is at most `τ`, where the flat
    /// stretch begins, a cut above the lower row: the search stops at a
    /// breakpoint where `g` equals the level, not at the first below it, a
    /// cut below the upper row (task 281, mutants).
    #[test]
    fn a_flat_stretch_at_the_level_starts_the_roots() {
        let tiny = 2f64.powi(-46);
        let (y, v) = ([0.0, 10.0], [1.0 - tiny, 1.0 + tiny]);
        assert_eq!(64.0 * f64::EPSILON * (v[0] + v[1]), v[1] - v[0]);
        assert_eq!(estimating(&y, &v, 1.0, 5.0), v[1] - v[0]);
        assert_eq!(huber_location(&y, &v, 1.0, -100.0), Some(1.0));
    }

    /// A last breakpoint at which `g` is still above `−τ`: the top row
    /// carries all but `2e-20` of the weight and sits `1e16` above the
    /// others, so its band's edges `1e16 ± 1e-3` round to the row itself,
    /// its term is 0 there, and `g` at the last breakpoint is the light
    /// rows' `−2e-23`, above `−τ = −1.4e-17`. The greatest root is then
    /// that breakpoint, and the location the heavy row (task 281, mutants).
    #[test]
    fn a_last_breakpoint_above_the_level_is_the_greatest_root() {
        let (y, v) = ([0.0, 0.0, 1e16], [1e-20, 1e-20, 1.0]);
        for toward in [f64::NAN, 2e16] {
            let m = huber_location(&y, &v, 1e-3, toward).unwrap();
            assert_eq!(m, 1e16, "{toward}");
        }
    }

    /// Rows `1e16` to `1e17` from a cluster whose band is `1e-3` wide: the
    /// sweep's sums, carried through those rows' entries and exits, round
    /// at a few units where `g` itself is `1e-3` a row, and the location
    /// they read sat `5e16` from the cluster (found by the search behind
    /// the test above, task 281). Each breakpoint's `g` is read afresh,
    /// each term clipped to the cut, so the root is bisection's.
    #[test]
    fn rows_far_beyond_the_cut_leave_the_root_in_the_cluster() {
        let mut y = vec![
            -1.0054330951384432e17,
            -3.0483978458765236e16,
            5.677624234228088e16,
        ];
        y.extend([
            0.00034, 0.00173, 0.00176, 0.00180, 0.00195, 0.00211, 0.00298, 0.00635, 0.00663,
            0.00856,
        ]);
        y.sort_by(f64::total_cmp);
        let v = [
            0.9, 1.1, 0.7, 1.3, 0.6, 1.0, 1.2, 0.8, 0.5, 1.4, 0.9, 1.1, 0.75,
        ];
        for c in [1e-3, 2e-3] {
            let m = huber_location(&y, &v, c, f64::NAN).unwrap();
            let root = bisect(&y, &v, c, (-1.0, 1.0));
            assert!((m - root).abs() <= 1e-12, "cut {c}: {m} against {root}");
        }
    }

    /// The joint location and scale scale with the rows, to the stop's
    /// tolerance of the scale: the rows at `1e-6`, at `1e6`, and moved so
    /// the fixed point sits at 0 (statsmodels' digits as in
    /// `the_location_is_statsmodels_m_location`), where the stop's rounding
    /// term reads `|m|` near 0 and must not loosen it.
    #[test]
    fn the_joint_location_scales_and_shifts_with_its_rows() {
        let at = 0.114_025_456_454_290_82;
        let y = location_rows();
        let v = vec![1.0; y.len()];
        for k in [1e-6, 1e6] {
            let scaled: Vec<f64> = y.iter().map(|yi| yi * k).collect();
            let (m, _) = location_refit(&scaled, &v, &v, 1.345).unwrap();
            assert!((m / k - at).abs() <= 1e-9, "{k}: {}", m / k);
        }
        let moved: Vec<f64> = y.iter().map(|yi| yi - at).collect();
        let (m, _) = location_refit(&moved, &v, &v, 1.345).unwrap();
        assert!(m.abs() <= 1e-9, "{m}");
    }

    /// Without an intercept the rounding term's size is the slopes' terms
    /// alone: a fit of `1e6` on a feature reaching `±1` may move by a few
    /// hundred units in its last place, and not by `1e-6`.
    #[test]
    fn the_stop_reads_the_slopes_terms_through_the_origin() {
        let mut b = RefitBuf::new();
        for i in 0..21u32 {
            b.learn(&[f64::from(i) / 10.0 - 1.0], 0.0, 1.0, 1.0, 1.0, 99);
        }
        let crate::huber_refit::Taken { rows, ages, .. } = b.take();
        let r = Rows::new(&rows, &ages, 1);
        let far = [1e6];
        assert!(converged(
            &r,
            false,
            Some(&far),
            &[1e6 + 100.0 * 1e6 * f64::EPSILON],
            None
        ));
        assert!(!converged(&r, false, Some(&far), &[1e6 + 1e-6], None));
    }

    /// Weighted least squares at a level of `1e6` in the feature and twice
    /// that in the target, on rows of the line `y = 1 + 2x`: the centred
    /// sums cancel the level, so the slope is 2 to the rounding of the
    /// rows' values, where centring either side by its mean added rather
    /// than taken away leaves a term of the level times the rounding of
    /// `Σ w (x − x̄)`.
    #[test]
    fn weighted_least_squares_is_centred_at_a_level() {
        let mut b = RefitBuf::new();
        let xs = [1e6 + 0.1, 1e6 + 0.7, 1e6 + 0.3, 1e6 + 0.45];
        for &x in &xs {
            b.learn(&[x], 1.0 + 2.0 * x, 1.0, 1.0, 1.0, 9);
        }
        let crate::huber_refit::Taken { rows, ages, .. } = b.take();
        let r = Rows::new(&rows, &ages, 1);
        let fit = wls(&r, &[1.0, 3.0, 0.7, 1.9], true, &[0.0], &[0.0]).unwrap();
        assert!((fit[1] - 2.0).abs() <= 1e-8, "{fit:?}");
    }

    /// [`stops`] decides as the rule read in full ([`pass_move`]'s move and
    /// terms) on every side of its edge: floors at, just inside and just
    /// outside the move less the rounding allowance, a floor the move alone
    /// passes or meets, features and coefficients far from 1, a coefficient
    /// NaN, with and without an intercept, and over a subset of the rows.
    #[test]
    fn the_stop_reads_the_terms_only_where_the_move_does_not_decide() {
        let mut g = 7u64;
        let mut next = move || {
            g = g
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (g >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut decided = [0usize; 3];
        for trial in 0..400 {
            let nf = 1 + trial % 4;
            let n = 5 + trial % 37;
            let level = [1.0, 1e3, 1e-3, 1e8][trial % 4];
            let mut buf = Vec::new();
            for _ in 0..n {
                buf.extend((0..nf).map(|_| level * (next() - 0.3)));
                buf.extend([next(), 1.0, 1.0, 1.0]);
            }
            let rows = Rows::new(&buf, &[], nf);
            for intercept in [true, false] {
                let k = nf + usize::from(intercept);
                let mut after: Vec<f64> = (0..k).map(|_| 1e4 * (next() - 0.5)).collect();
                if trial.is_multiple_of(53) {
                    after[k - 1] = f64::NAN;
                }
                let tiny = [1e-14, 1e-11, 1e-3][trial % 3];
                let before: Vec<f64> = after.iter().map(|a| a + tiny * (next() - 0.5)).collect();
                let (moved, size) = pass_move(&rows, intercept, &before, &after);
                let edge = moved - REFIT_ROUNDING * size;
                for floor in [
                    0.0,
                    moved,
                    moved * (1.0 + f64::EPSILON),
                    moved * (1.0 - f64::EPSILON),
                    edge,
                    edge * (1.0 + 4.0 * f64::EPSILON),
                    edge * (1.0 - 4.0 * f64::EPSILON),
                    edge.next_up(),
                    edge.next_down(),
                    0.5 * edge,
                ] {
                    let want = moved <= floor + REFIT_ROUNDING * size;
                    let got = stops(&rows, intercept, &before, &after, floor, |_| true);
                    assert_eq!(got, want, "trial {trial} {intercept} floor {floor:e}");
                    decided[usize::from(moved <= floor) + usize::from(want)] += 1;
                }
                // Over every other row: the rule over those rows alone.
                let keep = |i: usize| i.is_multiple_of(2);
                let sub: Vec<f64> = buf
                    .chunks(nf + 4)
                    .enumerate()
                    .filter(|&(i, _)| keep(i))
                    .flat_map(|(_, r)| r.iter().copied())
                    .collect();
                let (m2, s2) = pass_move(&Rows::new(&sub, &[], nf), intercept, &before, &after);
                for floor in [
                    m2 - REFIT_ROUNDING * s2,
                    (m2 - REFIT_ROUNDING * s2).next_down(),
                ] {
                    assert_eq!(
                        stops(&rows, intercept, &before, &after, floor, keep),
                        m2 <= floor + REFIT_ROUNDING * s2,
                        "trial {trial} subset"
                    );
                }
            }
        }
        // Each way of deciding was reached: by the bound, and by the terms
        // either way.
        assert!(decided.iter().all(|&c| c > 0), "{decided:?}");
    }

    /// The Gram, by the fixed widths and by the blocks, is the row-by-row
    /// loop's to the bit, entry for entry of the lower triangle and the
    /// right-hand side, its strict upper triangle 0: every feature count
    /// from 0 to 9 (the fixed widths' last and the blocks' edges and
    /// padding), more rows than a chunk with a partial last one,
    /// rows of weight 0 among them (skipped, as the loop skips them), a
    /// row of weight NaN (kept, as the loop keeps it), and features and
    /// targets far from their means.
    #[test]
    fn the_blocked_gram_is_the_row_by_row_loop() {
        let mut g = 11u64;
        let mut next = move || {
            g = g
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (g >> 11) as f64 / (1u64 << 53) as f64
        };
        for nf in 0..10 {
            for n in [1, 3, GRAM_CHUNK, 2 * GRAM_CHUNK + 5] {
                let mut buf = Vec::new();
                for _ in 0..n {
                    buf.extend((0..nf).map(|_| 1e3 * next() - 400.0));
                    buf.extend([5.0 * next() + 1e4, 1.0, 1.0, 1.0]);
                }
                let rows = Rows::new(&buf, &[], nf);
                let mut wt: Vec<f64> = (0..n)
                    .map(|i| if i % 7 == 3 { 0.0 } else { 0.1 + next() })
                    .collect();
                if nf == 4 && n > 3 {
                    wt[2] = f64::NAN;
                }
                let mx: Vec<f64> = (0..nf).map(|_| 100.0 * next()).collect();
                let my = 1e4 + next();
                let (mut ea, mut eb) = (vec![0.0; nf * nf], vec![0.0; nf]);
                let mut d = vec![0.0; nf];
                for (i, &w) in wt.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    for q in 0..nf {
                        d[q] = rows.x(i)[q] - mx[q];
                    }
                    let dy = rows.y(i) - my;
                    for p in 0..nf {
                        let wdp = w * d[p];
                        eb[p] += wdp * dy;
                        for q in 0..nf {
                            ea[p * nf + q] += wdp * d[q];
                        }
                    }
                }
                let bits = |v: &[f64]| v.iter().map(|x| x.canon_bits()).collect::<Vec<_>>();
                // Both forms, whichever `gram_lower` takes at this width.
                for (form, (a, b)) in [
                    ("gram_lower", gram_lower(&rows, &wt, &mx, my)),
                    ("gram_blocked", gram_blocked(&rows, &wt, &mx, my)),
                ] {
                    assert_eq!(bits(&b), bits(&eb), "{form}: nf {nf}, n {n}");
                    assert_eq!(a.len(), nf * nf);
                    for p in 0..nf {
                        for q in 0..nf {
                            let want = if q <= p { ea[p * nf + q] } else { 0.0 };
                            assert_eq!(
                                a[p * nf + q].canon_bits(),
                                want.canon_bits(),
                                "{form}: nf {nf}, n {n}, ({p}, {q})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The weighted median by selection is the sorted walk's value to the
    /// bit ([`weighted_median_sorted`], the definition) on inputs made to
    /// part them: values drawn from a few (ties), signed zeros, infinities
    /// and NaNs of both signs; weights of 0, negative and NaN (left out),
    /// all equal (an exact half at every even count), drawn from a few
    /// powers of two (exact sums, so masses at exactly half), spread over
    /// thirty orders of magnitude, subnormal, and past the double's range
    /// in total; one row, none, and up to 300.
    #[test]
    fn the_selected_weighted_median_is_the_sorted_walks() {
        let mut g = 5u64;
        let mut next = move || {
            g = g
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            g >> 11
        };
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
        ];
        let (mut selected, mut equal) = (0, 0);
        for trial in 0..20_000u64 {
            let n = match trial % 5 {
                0 => (next() % 4) as usize,
                1 => (next() % 12) as usize,
                _ => (next() % 300) as usize,
            };
            let values = trial / 5 % 4;
            let a: Vec<f64> = (0..n)
                .map(|_| match values {
                    0 => (next() % 5) as f64,
                    1 => specials[(next() % specials.len() as u64) as usize],
                    2 => (next() as f64 / (1u64 << 53) as f64 - 0.5) * 1e3,
                    _ => [-2.5, 0.0, 3.0][(next() % 3) as usize],
                })
                .collect();
            let weights = trial / 20 % 7;
            let v: Vec<f64> = (0..n)
                .map(|_| {
                    let u = next();
                    match weights {
                        0 => 1.0,
                        1 => [0.0, 0.5, 1.0, 2.0, 4.0][(u % 5) as usize],
                        2 => [0.0, -1.0, f64::NAN, 1.0, 3.0][(u % 5) as usize],
                        3 => 10f64.powi((u % 31) as i32 - 15),
                        4 => 5e-324 * (u % 4) as f64,
                        5 => f64::MAX / [1.0, 2.0, 3.0][(u % 3) as usize],
                        _ => 0.1 + (u as f64 / (1u64 << 53) as f64),
                    }
                })
                .collect();
            let fast = weighted_median(&a, &v);
            let slow = weighted_median_sorted(&a, &v);
            assert_eq!(
                fast.canon_bits(),
                slow.canon_bits(),
                "trial {trial}: {a:?} at {v:?}: {fast} against {slow}"
            );
            let live: Vec<f64> = v.iter().copied().filter(|&w| w > 0.0).collect();
            if live.len() > 1 && live.iter().all(|&w| w == live[0]) {
                equal += 1;
            } else if live.len() > 1 {
                selected += 1;
            }
        }
        // Both of the selection's paths ran, many times over.
        assert!(selected > 5_000 && equal > 1_000, "{selected} {equal}");
    }

    /// The weighted median through [`weighted_median`], with the paths it
    /// took on this thread: `(value, [selected, sorted])`.
    fn median_and_path(a: &[f64], v: &[f64]) -> (f64, [u32; 2]) {
        MEDIAN_PATHS.with(|c| c.set([0; 2]));
        let m = weighted_median(a, v);
        (m, MEDIAN_PATHS.with(std::cell::Cell::get))
    }

    /// Mutants of 1b7e5178: a selection that fails, or whose sums cannot be
    /// trusted, falls back to the sort, so the value stays right and only
    /// the path shows it. On ordinary inputs -- distinct values at decayed
    /// weights, from 2 to 600 rows, in random, ascending and descending
    /// order, totals from 1e-9 to 1e9 -- every median is the selection's,
    /// the sort never runs, and the value is the sorted walk's to the bit.
    /// Ascending and descending rows are where a pivot taken from the ends
    /// alone needs a partition a row and runs out of its 64.
    #[test]
    fn on_ordinary_rows_the_selection_decides_and_the_sort_never_runs() {
        let mut g = 11u64;
        let mut next = move || {
            g = g
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (g >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut calls = 0;
        for trial in 0..600usize {
            let n = 2 + (trial * 7919) % 599;
            let scale = [1e-9, 1e-3, 1.0, 1e3, 1e9][trial % 5];
            let mut a: Vec<f64> = (0..n).map(|_| next() * 10.0 - 3.0).collect();
            match trial % 3 {
                1 => a.sort_by(f64::total_cmp),
                2 => a.sort_by(|p, q| q.total_cmp(p)),
                _ => {}
            }
            let lam = 0.999 - 0.1 * next();
            let v: Vec<f64> = (0..n)
                .map(|i| scale * lam.powi(i as i32) * (0.5 + next()))
                .collect();
            let (m, paths) = median_and_path(&a, &v);
            assert_eq!(paths, [1, 0], "trial {trial}, n = {n}: the paths");
            assert_eq!(
                m.to_bits(),
                weighted_median_sorted(&a, &v).to_bits(),
                "trial {trial}, n = {n}"
            );
            calls += 1;
        }
        assert_eq!(calls, 600);
    }

    /// The margin's edges, on 256 rows whose weights are whole multiples of
    /// `2^-50` summing to 1: every partial sum is exact in any order, so
    /// the selection's sums are the walk's and both answers are the same,
    /// and only the margin decides which path gives it. At 256 rows the
    /// margin `4(n + 256)·ε·total` is `2^-41` exactly. The value's weight
    /// below (`B`) and up to it (`U`) placed at, within and past the
    /// margin about half: the selection stands only where `B < 1/2 −
    /// 2^-41` and `U ≥ 1/2 + 2^-41`. A margin a quarter or less of this
    /// one, one 256 times as wide, either comparison loosened or made
    /// inclusive at the edge, each takes the other path on one of these.
    #[test]
    fn the_selection_stands_only_past_its_margin() {
        let g = std::cell::Cell::new(3u64);
        let next = || {
            g.set(
                g.get()
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407),
            );
            g.get() >> 11
        };
        let unit = 2f64.powi(-50);
        let margin = 2f64.powi(-41);
        // Split `sum` (a multiple of `unit`) into `count` positive
        // multiples of `unit`, unequal.
        let split = |sum: f64, count: usize| -> Vec<f64> {
            let total = (sum / unit) as u64;
            let mut cuts: Vec<u64> = (1..count).map(|_| 1 + next() % (total - 1)).collect();
            cuts.sort_unstable();
            cuts.dedup();
            assert_eq!(cuts.len(), count - 1, "distinct cuts");
            let mut prev = 0;
            let mut parts: Vec<f64> = cuts
                .iter()
                .chain([&total])
                .map(|&c| {
                    let p = (c - prev) as f64 * unit;
                    prev = c;
                    p
                })
                .collect();
            parts.rotate_left((next() % count as u64) as usize);
            parts
        };
        // `(below, own weight)` of the value 128 among 0..256, the
        // selection's verdict, and what the case is.
        let cases = [
            (0.5 - margin, 2.0 * margin, false, "below at the margin"),
            (0.5 - margin / 2.0, 2.0 * margin, false, "below within it"),
            (0.5 - 2.0 * margin, 4.0 * margin, true, "both just past it"),
            (0.25, 0.25, false, "up to it at half"),
            (
                0.5 - 2.0 * margin,
                2.0 * margin + margin / 2.0,
                false,
                "up to it within",
            ),
            (
                0.5 - 2.0 * margin,
                3.0 * margin,
                true,
                "up to it at the margin",
            ),
        ];
        for (below, own, selected, what) in cases {
            let mut v = split(below, 128);
            v.push(own);
            v.extend(split(1.0 - below - own, 127));
            let mut rows: Vec<(f64, f64)> = (0..256).map(|i| (i as f64, v[i])).collect();
            for i in (1..rows.len()).rev() {
                rows.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            let (a, v): (Vec<f64>, Vec<f64>) = rows.into_iter().unzip();
            assert_eq!(v.iter().sum::<f64>(), 1.0, "{what}: the total");
            let (m, paths) = median_and_path(&a, &v);
            assert_eq!(m, 128.0, "{what}");
            let want = if selected { [1, 0] } else { [0, 1] };
            assert_eq!(paths, want, "{what}: the path");
        }
    }

    /// A total near the bottom of the range, where halving it rounds: the
    /// walk decides, not the selection, though the selection would find the
    /// same value on these rows (`the_selected_weighted_median_is_the_sorted_walks`
    /// holds its subnormal weights to the value). Ordinary rows otherwise.
    #[test]
    fn on_a_total_near_the_bottom_of_the_range_the_sort_decides() {
        for scale in [1e-210, 1e-300, 1e-310] {
            let a: Vec<f64> = (0..40).map(|i| f64::from((i * 17) % 40)).collect();
            let v: Vec<f64> = (0..40)
                .map(|i| scale * (1.0 + (f64::from(i) * 0.7311).fract()))
                .collect();
            let (m, paths) = median_and_path(&a, &v);
            assert_eq!(paths, [0, 1], "{scale:e}: the path");
            assert_eq!(m.to_bits(), weighted_median_sorted(&a, &v).to_bits());
        }
    }

    /// The order key is `total_cmp`'s order, and goes back to the bits.
    #[test]
    fn the_order_key_is_total_cmps_order() {
        let xs = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -5e-324,
            -0.0,
            0.0,
            5e-324,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            -f64::NAN,
        ];
        for &x in &xs {
            assert_eq!(from_total_key(total_key(x)).to_bits(), x.to_bits());
            for &y in &xs {
                assert_eq!(total_key(x).cmp(&total_key(y)), x.total_cmp(&y), "{x} {y}");
            }
        }
    }
}

#[cfg(test)]
#[path = "huber_refit/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
#[path = "huber_refit/rows_tests.rs"]
mod rows_tests;

#[cfg(test)]
#[path = "huber_refit/mean_between_tests.rs"]
mod mean_between_tests;

#[cfg(test)]
#[path = "huber_refit/selection_tests.rs"]
mod selection_tests;

#[cfg(test)]
#[path = "huber_refit/signed_resid_tests.rs"]
mod signed_resid_tests;
