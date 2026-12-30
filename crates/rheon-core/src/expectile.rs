//! Expectile regression by recursive reweighted least squares (docs/PLAN.md
//! task 501; the study: docs/records/STUDY-501-509.md, Part A, on the
//! branch `vm/study-501`, not merged).
//!
//! **The quantity.** At level `τ` in `(0, 1)` the expectile regression
//! minimises the asymmetric squared loss
//!
//! ```text
//! L(β) = Σ_i v_i a(r_i) r_i²,    r_i = y_i − x̃_i'β,
//! a(r) = τ      if r > 0
//!      = 1 − τ  if r ≤ 0
//! ```
//!
//! (Newey and Powell 1987), `x̃ = [1, x]` (`x` alone without an intercept),
//! `v_i` the row's weight decayed to now. `L` is convex, piecewise
//! quadratic and C1, so for a fixed assignment of sides its minimiser is a
//! weighted least-squares fit, and the minimiser of `L` is the WLS fit whose
//! sides agree with its own residuals: `Σ v a(r) r x̃ = 0`. At `τ = 1/2` it
//! is the weighted least-squares fit; the loss's curvature lies between
//! `min(τ, 1 − τ)` and `max(τ, 1 − τ)` times least squares' everywhere, so
//! no smoothing band and no residual scale are needed, as `quantile` needs.
//!
//! **One pass** (the default). Each target keeps, at the asymmetric
//! weights, its features' means `m` and their centred co-moments `C`, the
//! target's mean `ȳ` and the centred cross-moments `c`, the asymmetric
//! weight `S` and its coefficients `β` (Welford's recursion, so a feature
//! far from 0 against its spread keeps its digits); under a ridge, at the
//! rows' raw weights, each feature's mean `μ` and spread `s` (its mean
//! square without an intercept), which the penalty reads. Row `t`, of
//! weight `w` and clock step `Δ`, `λ = 2^(−Δ/half_life)`:
//!
//! ```text
//! pred = x̃'β                    r = y − pred       (out of sample: before the update)
//! a    = a(r), or 1/2 before the target's first fit
//! S'   = λ S + w a
//! f    = w a / S'               (no update where w a = 0)
//! d    = x − m,  e = y − ȳ
//! m'   = m + f d,  ȳ' = ȳ + f e
//! C'   = (1 − f)(C + f d d'),  c' = (1 − f)(c + f d e)
//! W'   = λ W + w                (the raw weight of the target's rows; n_eff is every row's)
//! g    = w / W',  u = x − μ
//! μ'   = μ + g u,  s' = (1 − g)(s + g u²)    (each feature; without an intercept s' = s + g (x² − s))
//! β_s' = (C' + r (W'/S') diag(s'))⁻¹ c',   β₀' = ȳ' − m''β_s'
//! ```
//!
//! `r` is the `ridge`, on the slopes alone (the intercept unpenalized), each
//! slope's in its feature's own spread, so `β` minimises `Σ v a(r) r² + r W
//! Σ s_i β_i²` at the sides judged, `s_i` the feature's spread: `r` is `r`
//! pseudo-rows' share of the weight in every feature's units, and the fit
//! of `x`, of `1000 x` and of `x + 10⁴` predict the same (a ridge in the
//! raw units all but ignored a feature of spread 0.001). It keeps every
//! solve defined from the first row, a duplicated feature included; a
//! feature constant over the rows has no spread, takes a penalty of `r
//! W/S` and a slope of 0. With `r = 0` the fit is the exact loss's, and
//! waits for `p` rows of positive weight. A system too near singular to solve
//! as given is solved with a share of its own diagonal added, and the fit
//! withheld where that shows (`singular`'s module docs). Without an
//! intercept the sums are the mean-form `G =
//! E[x x']` and `c = E[x y]`, and `s_i` each feature's mean square. The
//! refits minimise the same penalized loss, `W` the weight of the rows they
//! hold and `s_i` each feature's spread at those rows' raw weights, and the
//! one pass reads the same spreads: so one row after a refit, its fit is
//! the penalized fit of every row at the sides it holds them on, and where
//! the batch fit puts them there, the batch fit. Read at the sides' weights
//! instead, a tail level's spread is mostly the heavy side's, and the fit
//! one row after a refit stood up to 0.74 of the batch fit's sampling error
//! from it at a ridge of 0.3. At `τ = 1/2` every side weighs 1/2, `S = W/2`,
//! and the two spreads are the same numbers.
//!
//! A row's own update cannot move its residual across zero: `β' − β = w a
//! (S'G')⁻¹ x̃ r`, so `r_after = r (1 − w a h)`, `h = x̃'(S'G')⁻¹x̃`, and `0 ≤ w
//! a h ≤ 1` because `S'G'` holds `w a x̃x̃'`. Judging the side after the row
//! picks the same side, so one solve a row is the whole step (the study's
//! table R2: 0 of 29,960 rows differ). What one pass cannot do is re-judge
//! an earlier row whose side the fit has since crossed: at `τ = 1/2` it is
//! the decayed WLS to rounding, and elsewhere a statistical approximation
//! whose fitted values stand within the batch fit's own sampling error of
//! the exact decayed fit (the study's R3: with decay the mean gap is 0.02 to
//! 0.4 of `√(p / n_kish)` residual scales, the largest 1.2).
//!
//! **The first rows refit** (`refit_rows`). Without decay the rows judged
//! on the wrong side early stay at full weight. Each target's first
//! `refit_rows` learned rows are kept, and on the row that fills the
//! buffer, after its update, they are fitted exactly (below) at their
//! decayed weights, warm-started at the one-pass fit; the sums are rebuilt
//! with each row's side judged at the converged fit (`S = Σ v a`, the means
//! and centred moments at the weights `v a`; under a ridge `μ` and `s` at
//! the weights `v`, as the refit's penalty read them), and the buffer
//! freed.
//! **The adaptive refit**, the default away from `τ = 1/2` (at 1/2 the one
//! pass is the decayed least-squares fit to rounding, and a refit would
//! change last bits only), needs no count: the buffer grows by doubling
//! from `max(2p, 16)` rows and at each doubling the rows are fitted exactly
//! and checked, committing once every row's leverage at the weights the fit
//! uses, `c = v a`, is at most 1/16 (or at most one row in 20 above half
//! that) and the Kish count of those weights, `(Σ c)²/Σ c²`, is at least
//! 16 times the fit's degrees of freedom: at a tail level the rows on the
//! heavy side weigh `τ/(1 − τ)` times the rest and are what the fit is
//! made of (at 0.99 the raw weights' count committed with six rows above
//! the fit, two yardsticks off). The leverages are the rows' own, without
//! the ridge: it holds each slope as much at every later row as at the
//! check, so a leverage small for its sake says nothing of how settled the
//! rows' sides are (read with it, a ridge of 1 handed over at a quarter of
//! the rows and left the one pass three times as far from the batch fit);
//! it is read only where the rows cannot determine a slope. It commits too where the rows of the last
//! check have kept at most 7.5% of their weight under decay
//! ([`crate::refit_rule::DECAY_PLATEAU_KEPT`]), the fade spread over the
//! rows since that check (the row midway through them keeps at least its
//! square root, which a single clock gap fails;
//! [`crate::refit_rule::plateaued`]). A check that does not commit installs its fit and
//! sums, so the rows until the next check are the one pass's from it. The study measured
//! a fivefold cut in the gap at 500 rows without decay (0.102 to 0.020 of
//! the yardstick at `τ = 0.9`).
//!
//! *The replay* (docs/PLAN.md task 815). Those criteria read the rows, not
//! what the one pass makes of them: it holds each row at the side of the
//! fit before it, and where the order of the rows tells of their targets
//! (a positive residual known later than a negative one), the sides it
//! froze are the wrong ones and the gap lasts (a `t(4)` stream whose
//! positive residuals came 10 rows late left `expectile(0.9)` 16.5
//! standard errors from the batch fit). So a check also commits only where
//! its replay passes ([`crate::refit_rule::replay`]): the one pass run
//! from the last check's fit, `β_rec`, against the check's batch fit `b`,
//!
//! ```text
//! L² = (β_rec − b)'A(β_rec − b)/φ,   A = Σ v a x̃x̃' + P,   φ = Σ v² a² r² / Σ v a
//! ```
//!
//! at most 1/4. It is the gap in the batch fit's own standard errors: the
//! estimating equations `Σ v a r x̃ = P b` have the sandwich `A⁻¹BA⁻¹`, `B
//! = Σ v² a² r² x̃x̃'`, and with `v a r²` read apart from `x̃`, `B ≈ φA`, so
//! the fit's variance is `φA⁻¹` (at `τ = 1/2` and unit weights,
//! `σ²(X'X)⁻¹`); a factor on every weight moves `A` and `φ` alike, and so
//! not `L`. The first check
//! has none to read and does not commit, nor does a later one whose
//! replay is past the cut, unless it is at the decay's plateau: the rows of
//! the last check have faded to 7.5% of their weight, so the one pass since
//! has all but forgotten that check's fit, and its replay reads the one
//! pass's own lag, which no later commit changes (twenty features under a
//! half-life of 160 rows read 0.40 to 0.69 at every doubling and slid for
//! the stream's life). Its cost is the first checks on an ordinary
//! stream (at `τ = 0.99` on a stationary one, 1.25 at 1,024 rows, so a
//! commit there moved to 2,048) and on a wide one, whose replay reads 106
//! coefficients' gap jointly (2.8, 1.8, 0.90 and 0.29 at 424 to 3,392
//! rows).
//!
//! *The slide*. Where the buffer fills the room `max_state_bytes` gives it
//! with no replay passed, it is no longer committed whatever its rows say:
//! its oldest quarter of the room ([`crate::refit_rule::slide_block`]) is
//! frozen at the sides of the room's batch fit, their `Σ c x̃x̃'`, `Σ c x̃y`,
//! `Σ c y²` and `Σ c` (`c = v a`) summed and the rows freed, and every
//! later fit of the buffer minimises the rows held beside the frozen ones'
//! loss `Σ c (y − x̃'b)²`, exact for them while their sides hold. The
//! checks at the doublings read their replay as before and the one that
//! passes commits, its sums the frozen ones beside the rows'. A target
//! that reaches the room so is said once by the bank and counted in
//! `summary()`'s `refit_at_room`. The frozen sums cost `8 (p(p+1)/2 + p +
//! 2)` bytes a target beside the room; the room is held until the replay
//! passes, on a stream whose fit never settles for its life, where a
//! `half_life` is the remedy. `refit_clock = D` is the same refit over a
//! span of the clock (docs/PLAN.md task 538): a target's rows from its first
//! learned row through the first at least `D` clock units after it, once
//! they hold a row per coefficient, `D` read off the rows' exact stamps
//! ([`crate::clock_span::span_reached`]); on the row clock, `D + 1` rows.
//! How many rows that is the data decides, so they are checked against
//! `max_state_bytes` as they come, as a clock window's are.
//!
//! **The exact refit**, of a buffer or a window: start from the sides at
//! the fit before (warm) or from least squares (cold); a pass is one WLS
//! solve at the current sides, `(Σ v a x̃x̃' + r V D) β = Σ v a x̃ y`, then every side is judged again. A step that
//! does not lower `L` is halved (the loss is convex, so a halving always
//! helps). It stops when no side changes after a full step, which is the
//! exact minimiser; when the fitted values moved by at most `max(1e-12 s, 8
//! ε max|fitted|)`, `s` the weighted residual RMS, since rows at rounding
//! level trade sides with no effect on the fit and an exact fit has `s =
//! 0`; when a side pattern comes back with no lower loss than it had, the
//! lowest loss met kept; or after [`EXPECTILE_REFIT_PASSES`] passes, which
//! counts in `solve_failures`, the lowest-loss fit kept. At `τ = 1/2` one
//! solve is the answer.
//!
//! **A window** (`window_rows`, or `window_clock`): the fit is the exact
//! expectile regression of the rows in it alone, refit on every row
//! warm-started at the fit before, so the prediction for a row is the fit of
//! the window before it. A window forgets by dropping, so it takes no
//! decay. `window_rows = N` keeps the last `N` rows of positive weight;
//! `window_clock = D` the rows of the last `D` clock units, decided on the
//! rows' exact stamps ([`crate::Stamp::cmp_span`]) under `closed`: `Right`,
//! the default, drops a row exactly `D` old, `Both` keeps it. A row leaves
//! at the first row at or after the one it ages out on, before that row's
//! prediction, and the fit of what is left is refit then. Under a window,
//! `n_eff` is the weight of the rows in it (hard rule 8), read before the
//! row's own clock step, as weight a decay takes at the row is still
//! undecayed in it.
//!
//! **The solve schedule** (`solve_every`, `max_rows_between_solves`;
//! docs/PLAN.md task 607). Left out, or at 0, each target's fit is solved
//! from its sums on every row it learns (under a window, refit), as above.
//! A cadence above 0 solves as `ewridge`'s, `huber`'s and `quantile`'s do:
//! once `solve_every` clock units have passed since the last solve, on the
//! rows' exact stamps ([`crate::since::Since`]), or `max_rows_between_solves`
//! rows with weight; in its first period also once the weight learned since
//! the last reaches [`crate::DEFAULT_SOLVE_SHARE`] of the weight the fit
//! holds ([`crate::since::FirstPeriod`]). A due solve solves every target
//! that has learned a row since its own last (a window: refits it). Between
//! solves the sums take every row and `β` stands, so each row is predicted
//! and its side judged at the last solve's fit: the one pass's argument
//! that a row cannot cross its own residual no longer covers the rows
//! between, which the next solve's sums carry at the sides they were
//! judged on. A target with no fit is solved on each row it learns until it
//! has one; the first rows' refit runs when due and installs its fit with
//! its sums. A row of weight 0 never solves and is no row of the cap; a
//! solve due on it waits for the next row with weight.
//! Under a window rows leave as they age, and the fit is the window's as of
//! the last solve.
//!
//! **A row of weight 0** learns nothing and counts in no clock (hard rule
//! 9): its prediction is read as any row's, and the next row that counts
//! steps as if it were not there, its gap taken once from the last row that
//! counted -- the two rows' stamps where the caller hands them
//! ([`crate::OnlineModel::stamp_next`]), the step itself on the row clock,
//! where a row of weight 0 is no step, and the steps summed only for a
//! caller that hands no stamps. It is in no window and none of `n_eff`.
//!
//! **The state.** Per target, `p(p+1)/2 + 2p + 4` numbers (the means and
//! `C` packed, `c`, `β`, `S`, the target's weight, its row count and
//! whether it has a fit), under a ridge `2 n_features` more beside an
//! intercept (`μ` and `s`) or `n_features` without one, and the shared
//! weight and clock; under a window only `β` and the flags, the fit being
//! the window's. The parts the data
//! could size are bounded at the call: a refit buffer of `k + 2` numbers a
//! row a target -- `refit_rows` rows, or under the adaptive default up to
//! `max_state_bytes`, 256 KB a group, sums included, which a spec's
//! `refit_budget` of 320 MiB reserves for 1,280 groups at a time -- and a
//! row window of `window_rows (k + m + 1)` numbers (`k` features, `m`
//! targets) beside one flag a target a row, checked against
//! `max_state_bytes` as the model is built. The buffered weights are aged
//! in O(1) by one running decay factor (rescaled only when the factor nears
//! underflow or an arrival's scaled weight nears overflow). A clock window holds the rows
//! its span has, which the data decides: it is checked as it runs, a warning
//! at half of `max_state_bytes` and the row that would pass it not learned,
//! nor any after it ([`OnlineModel::state_over_cap`]).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::clock_span::Place;
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::since::Since;
use crate::solve::dot_aug;
use crate::{Decay, RefitStatus, Stamp, WindowClosed};

mod singular;
use singular::holds_a_digit;

#[cfg(test)]
mod accessor_tests;
#[cfg(test)]
mod constant_tests;
#[cfg(test)]
mod cost_tests;
#[cfg(test)]
mod fit_tests;
#[cfg(test)]
mod handover_tests;
#[cfg(test)]
mod moments_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod refit_clock_tests;
#[cfg(test)]
mod refit_tests;
#[cfg(test)]
mod review_tests;
#[cfg(test)]
mod run_tests;
#[cfg(test)]
mod schedule_tests;
#[cfg(test)]
mod singular_tests;
#[cfg(test)]
mod slide_tests;
#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod survivor_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_584;

/// The most passes an exact refit takes; one that takes them all counts in
/// `solve_failures`. The study's refits took at most 10 on awkward
/// problems (duplicated rows) and 5 on ordinary ones.
pub const EXPECTILE_REFIT_PASSES: u32 = 50;

/// The least of [`default_expectile_refit_rows`], kept for direct Rust callers.
pub const DEFAULT_EXPECTILE_REFIT_ROWS: u32 = 200;

// The adaptive refit's leverage ceiling, `crate::refit_rule::H_CUT`
// (`h_max ≤ 1/16`, equivalently leave-one-out variance inflation
// `1 / (1 − h_i) ≤ 16/15` and Kish count `n_kish ≥ 16 · edf`, the cut `glm`
// and `huber` read), here on the rows' own information (`leverage_check`).
// Under a ridge every leverage at the penalized fit is small because the
// penalty holds the fit. `glm` waits while its ridge holds more than 1/16
// of a coefficient, since its ridge is a fixed number of pseudo-rows that
// the rows outgrow. This ridge is `r W`, a share of the rows' weight, and
// holds the fit as much at every later row as at the check, so that wait
// would last to `max_state_bytes` (a ridge of 1 holds 0.75 to 0.81 of a
// slope at every doubling); and a check that read the penalized leverages
// handed over at a quarter to half the rows a ridge of 0 waits for, after
// which the one pass stood 0.054 of the batch fit's sampling error from it
// 1,500 rows on (mean of six streams at `τ = 0.9`, ridge 1; the penalized
// minimiser by scipy, `test_second_opinion_expectile.py`). Read from the
// rows alone, the check hands over where it would with no ridge, and the
// gap is 0.018, against 0.0064 for the buffer kept to the doubling before
// the state's cap. `glm`'s other wait, while the rows under half the cut
// determine less than half the fit's `edf`, is not taken: those rows'
// weights differ by the sides' ratio `τ/(1 − τ)` alone, which the Kish
// count reads, not by the orders of magnitude a Fisher weight can take that
// let a few rows own a `glm` fit; beside the penalized leverages it moved
// no handover on twelve streams (levels 0.1 to 0.99, ridges 0 to 1).

/// The bytes a group's state may hold by default, a spec's
/// `max_state_bytes`: 256 KB.
pub const EXPECTILE_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;

/// A pivot of `G` below this share of its largest diagonal is not solved as
/// given ([`singular`]).
const PIVOT_FLOOR: f64 = 1e-12;

/// The refit's relative stop on the fitted values, in residual scales.
const REFIT_TOL: f64 = 1e-12;

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_true(v: &bool) -> bool {
    *v
}

fn yes() -> bool {
    true
}

/// Maximum rows per target that fit inside a group byte cap `cap` beside
/// Expectile's fixed sums, the features' raw moments among them under a
/// `ridge` above 0.
pub fn adaptive_expectile_refit_cap_rows(
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    ridge: f64,
    cap: u64,
) -> u32 {
    let fixed = Expectile::sums_bytes(n_features, n_targets, fit_intercept, false).saturating_add(
        Expectile::moments_bytes(n_features, n_targets, fit_intercept, false, ridge),
    );
    let row = 8u64
        .saturating_mul(n_targets.max(1) as u64)
        .saturating_mul((n_features as u64).saturating_add(2));
    u32::try_from(cap.saturating_sub(fixed) / row.max(1)).unwrap_or(u32::MAX)
}

/// Whether the default adaptive refit is enabled for Expectile: enabled
/// whenever non-windowed, the level `tau` is not 1/2 and `cap` holds at
/// least `2 k` rows per target beside the sums (with no fixed feature-count
/// cliff). At 1/2 every side weighs 1/2 and the one pass is the decayed
/// least-squares fit to rounding, so a refit would buffer, reserve and
/// check for nothing; an explicit `refit_rows` still runs.
pub fn default_expectile_adaptive_refit(
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    windowed: bool,
    cap: u64,
    tau: f64,
    ridge: f64,
) -> bool {
    if windowed || tau == 0.5 {
        return false;
    }
    let k = (n_features + usize::from(fit_intercept)).max(1) as u32;
    adaptive_expectile_refit_cap_rows(n_features, n_targets, fit_intercept, ridge, cap)
        >= 2u32.saturating_mul(k)
}

/// A fixed-count refit size held to `cap` bytes beside the sums (with no
/// feature-count cliff), 0 under a window or when `cap` holds fewer than `2 k`
/// rows.
pub fn default_expectile_refit_rows(
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    windowed: bool,
    cap: u64,
    ridge: f64,
) -> u32 {
    if windowed {
        return 0;
    }
    let k = (n_features + usize::from(fit_intercept)).max(1) as u32;
    let fits = adaptive_expectile_refit_cap_rows(n_features, n_targets, fit_intercept, ridge, cap);
    let rows = DEFAULT_EXPECTILE_REFIT_ROWS
        .max(10u32.saturating_mul(k))
        .min(fits);
    if rows < 2u32.saturating_mul(k) {
        0
    } else {
        rows
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectileCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// `τ`, the level, in `(0, 1)`.
    pub expectile: f64,
    /// `r`, the penalty `r V Σ s_i β_i²` on the slopes, `V` the rows'
    /// weight and `s_i` each feature's spread (the module docs): at least 0.
    pub ridge: f64,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub min_weight: f64,
    /// Each target's first learned rows fitted exactly, once; 0 is off (or
    /// delegated to `refit_clock` / `adaptive_refit`).
    pub refit_rows: u32,
    /// Fit the last this many rows of positive weight alone.
    #[serde(default)]
    pub window_rows: Option<usize>,
    /// Fit the rows of the last this many clock units alone (seconds on a
    /// temporal clock).
    #[serde(default)]
    pub window_clock: Option<f64>,
    /// Which edge of a clock window keeps the row exactly its span old.
    #[serde(default)]
    pub closed: WindowClosed,
    /// The bytes a group's state may hold; the default is
    /// [`EXPECTILE_MAX_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// The refit over a span of the clock in place of a count of rows:
    /// each target's rows from its first learned row through the first at
    /// least this many clock units after it (seconds on a temporal clock),
    /// once they hold a row per coefficient. `refit_rows` is 0 beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit_clock: Option<f64>,
    /// Adaptive doubling refit gated on leverage (`h_max ≤ 1/16` or ≥95% of
    /// rows at `h_i ≤ 1/32`, with `n_kish ≥ 16 · edf`, both at the weights
    /// the fit uses and from the rows' own information, not the ridge's,
    /// or the rows of the last check faded under decay to
    /// 7.5% of their weight) and bounded strictly by `max_state_bytes`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub adaptive_refit: bool,
    /// The solve cadence in clock units, as `ewridge`'s, `huber`'s and
    /// `quantile`'s: `None`, or at most 0, solves each target's fit from
    /// its sums on every row it is learned on (the one pass, and a window's
    /// exact refit); above 0 once that much clock has passed since the last
    /// solve ([`crate::since::clock_due`]), `inf` never on the clock. Absent
    /// when not given, so a state without a cadence writes none.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub solve_every: Option<f64>,
    /// The most rows with weight between two solves under a `solve_every`
    /// above 0, at least 1; `None` is no cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_between_solves: Option<u32>,
    /// What the ridge's slopes are measured in, as `ewridge`'s
    /// `standardize`: `true` (the default, and every state written before
    /// the setting) each feature's own spread about its mean at the rows'
    /// raw weights (its mean square without an intercept), so the fit of
    /// `x`, `1000 x` and `x + 10⁴` predict the same; `false` the features'
    /// raw squared units, `r (W/S)` on every slope. Skipped when true.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub standardize: bool,
}

impl ExpectileCfg {
    /// Whether the fit is solved on a cadence ([`Self::solve_every`] above
    /// 0) rather than on every row.
    pub fn scheduled(&self) -> bool {
        self.solve_every.is_some_and(|e| e > 0.0)
    }

    /// The row cap between solves: [`Self::max_rows_between_solves`], or
    /// none.
    fn row_cap(&self) -> u32 {
        self.max_rows_between_solves.unwrap_or(u32::MAX)
    }

    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// The bytes a group's state may hold.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(EXPECTILE_MAX_STATE_BYTES)
    }

    fn windowed(&self) -> bool {
        self.window_rows.is_some() || self.window_clock.is_some()
    }

    /// Whether the first rows are refit, after a count, a span, or adaptively.
    fn refits(&self) -> bool {
        self.refit_rows > 0 || self.refit_clock.is_some() || self.adaptive_refit
    }

    /// Maximum rows per target an adaptive refit may buffer within [`Self::cap`].
    pub fn adaptive_cap_rows(&self) -> u32 {
        adaptive_expectile_refit_cap_rows(
            self.n_features,
            self.n_targets,
            self.fit_intercept,
            self.moment_ridge(),
            self.cap(),
        )
    }

    /// The bytes of the sums, the features' raw moments among them under a
    /// ridge ([`Expectile::sums_bytes`], [`Expectile::moments_bytes`]).
    pub fn sums_bytes(&self) -> u64 {
        let (k, m, w) = (self.n_features, self.n_targets, self.windowed());
        Expectile::sums_bytes(k, m, self.fit_intercept, w).saturating_add(Expectile::moments_bytes(
            k,
            m,
            self.fit_intercept,
            w,
            self.moment_ridge(),
        ))
    }

    /// Whether each target keeps its features' moments at the rows' raw
    /// weights: under a ridge, which reads them, and outside a window,
    /// whose refit reads its rows.
    fn keeps_moments(&self) -> bool {
        self.ridge > 0.0 && self.standardize && !self.windowed()
    }

    /// The ridge the features' moments are kept for: the ridge under
    /// [`Self::standardize`], whose penalty reads them, and 0 in raw units,
    /// which reads none.
    pub fn moment_ridge(&self) -> f64 {
        if self.standardize { self.ridge } else { 0.0 }
    }

    /// The numbers of one target's raw moments: each feature's mean and
    /// spread beside an intercept, its mean square without one.
    fn moments_len(&self) -> usize {
        self.n_features * if self.fit_intercept { 2 } else { 1 }
    }

    /// The bytes the settings fix: the sums, a refit buffer at its full
    /// size and a row window full; a clock window's rows are the data's
    /// ([`Expectile::clock_state_bytes`]).
    pub fn fixed_bytes(&self) -> u64 {
        let (k, m) = (self.n_features, self.n_targets);
        // Saturating (review 584, X3-4): `window_rows = 737869762948382065`
        // wrapped to 9 bytes a row and built.
        self.sums_bytes()
            .saturating_add(
                (8 * m as u64)
                    .saturating_mul(u64::from(self.refit_rows))
                    .saturating_mul(k as u64 + 2),
            )
            .saturating_add(self.window_rows.map_or(0, |n| {
                (n as u64).saturating_mul(Expectile::window_row_bytes(k, m, false))
            }))
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("expectile: {e}")));
        no.take(crate::model::check_dims(
            "expectile",
            self.n_features,
            self.n_targets,
        ));
        no.take(crate::model::check_min_weight("expectile", self.min_weight));
        if !(self.expectile > 0.0 && self.expectile < 1.0) {
            no.refuse(format!(
                "expectile: expectile, the level tau, must be above 0 and below 1, but it is \
                 {}. Give the level, such as 0.9 for an upper expectile or 0.5 for the \
                 mean.",
                self.expectile
            ));
        }
        let p = self.k_total();
        if !(self.ridge >= 0.0 && self.ridge.is_finite()) {
            no.refuse(format!(
                "expectile: ridge must be finite and at least 0, but it is {}. Set ridge to a \
                 small number, such as the default 1e-6, in the features' squared units, or \
                 to 0 for the exact fit.",
                self.ridge
            ));
        }
        if let Some(n) = self.window_rows
            && n < p.max(1)
        {
            no.refuse(format!(
                "expectile: window_rows must hold at least one row per coefficient, {p}, but \
                 it is {n}: a window of fewer rows never determines the fit. Raise \
                 window_rows, or leave it out for no window."
            ));
        }
        if let Some(d) = self.refit_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "expectile: refit_span must be a finite number of clock units above 0, but \
                     it is {d}. Give the span of clock whose rows the refit fits, or leave it \
                     out for refit_rows."
                ));
            }
            if self.refit_rows > 0 {
                no.refuse(format!(
                    "expectile: refit_span and refit_rows = {} are two refits of the first \
                     rows, and a target is refit once. Leave one of them out.",
                    self.refit_rows
                ));
            }
        }
        if let Some(d) = self.window_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "expectile: the clock window must be a finite number of clock units above \
                     0, but it is {d}. Give the span of clock the fit keeps rows of, or leave \
                     it out for no window."
                ));
            }
            if self.window_rows.is_some() {
                no.refuse(
                    "expectile: a window of clock units and window_rows are two windows, and \
                     the fit holds one. Leave one of them out.",
                );
            }
        } else if self.closed != WindowClosed::Right {
            no.refuse(
                "expectile: closed = \"both\" says which edge of a clock window keeps the row \
                 exactly its span old, but there is no clock window. Give the window's span, \
                 or leave closed out.",
            );
        }
        if self.windowed() {
            if self.decay.check().is_ok() && self.decay.factor(1.0) != 1.0 {
                no.refuse(
                    "expectile: a window forgets by dropping its oldest rows, so it takes no \
                     decay, but half_life (or lam) decays too. Set half_life to inf, or leave \
                     out the window.",
                );
            }
            if self.refit_rows > 0 {
                no.refuse(format!(
                    "expectile: a window refits its rows exactly on every row, so the first \
                     rows' refit has nothing to add, but refit_rows is {}. Set refit_rows to \
                     0, or leave out the window.",
                    self.refit_rows
                ));
            }
            if self.refit_clock.is_some() {
                no.refuse(
                    "expectile: a window refits its rows exactly on every row, so the first \
                     rows' refit has nothing to add, but refit_span is set. Leave out \
                     refit_span, or the window.",
                );
            }
            if self.adaptive_refit {
                no.refuse(
                    "expectile: a window refits its rows exactly on every row, so adaptive_refit \
                     has nothing to add. Turn adaptive_refit off, or leave out the window.",
                );
            }
        }
        if self.adaptive_refit {
            if self.refit_rows > 0 || self.refit_clock.is_some() {
                no.refuse(
                    "expectile: adaptive_refit cannot be combined with explicit refit_rows or \
                     refit_span. Leave one mode out.",
                );
            }
            let min_rows = self.k_total().max(1) as u32;
            let cap_rows = self.adaptive_cap_rows();
            if self.n_targets > 0 && !self.windowed() && cap_rows < min_rows {
                no.refuse(format!(
                    "expectile: adaptive_refit needs room for at least {min_rows} rows per \
                     target beside the sums, but {} holds only {cap_rows}. \
                     Raise max_state_bytes, or set refit_rows = 0 for the one-pass fit alone.",
                    crate::cap_words::cap_paren(self.cap())
                ));
            }
        }
        if let Some(e) = self.solve_every {
            no.take(crate::model::check_solve_every("expectile", e));
        }
        if self.max_rows_between_solves == Some(0) {
            no.refuse(
                "expectile: max_rows_between_solves must be at least 1, but it is 0. Set it to \
                 the most rows between two solves, 1 for every row, or leave it out for no cap.",
            );
        }
        match self.max_state_bytes {
            Some(0) => no.refuse(
                "expectile: max_state_bytes must be above 0, but it is 0. Give the bytes a \
                 group's state may hold, or leave it out for 256 KB.",
            ),
            _ => {
                let (bytes, cap) = (self.fixed_bytes(), self.cap());
                if self.n_targets > 0 && bytes > cap {
                    no.refuse(format!(
                        "expectile: its state would hold {bytes} bytes a group, past \
                         {cap_w1}: {}. Lower {}, or raise max_state_bytes.",
                        self.bytes_said(),
                        if self.window_rows.is_some() {
                            "window_rows"
                        } else {
                            "refit_rows"
                        },
                        cap_w1 = crate::cap_words::cap_of(cap)
                    ));
                }
            }
        }
        no.finish()
    }

    /// Where the fixed bytes go, for a refusal.
    fn bytes_said(&self) -> String {
        let (k, m) = (self.n_features, self.n_targets);
        let mut s = format!(
            "{} bytes of sums for {}",
            self.sums_bytes(),
            crate::model::count(m, "target")
        );
        if self.refit_rows > 0 {
            s.push_str(&format!(
                ", and a refit buffer of {} rows of {} numbers for each",
                self.refit_rows,
                k + 2
            ));
        }
        if let Some(n) = self.window_rows {
            s.push_str(&format!(
                ", and a window of {n} rows of {} bytes each",
                Expectile::window_row_bytes(k, m, false)
            ));
        }
        s
    }
}

/// Why an adaptive try runs: the learned rows reached a doubling, the
/// buffer the room `max_state_bytes` gives it, or both.
#[derive(Debug, Clone, Copy)]
struct RefitDue {
    doubling: bool,
    room: bool,
}

/// One target's refit buffer: its learned rows, `n_features + 2` numbers
/// each -- the features, the target and the row's weight divided by `decay`
/// (its current decayed weight is `stored * decay`) -- until the refit runs
/// or is given up, and how it went.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Refit {
    rows: Vec<f64>,
    /// Running decay factor applied to every buffered row's stored weight:
    /// aged in O(1) by `decay *= lam`, with new arrivals stored as
    /// `weight / decay`, and rescaled back to `1.0` when `decay * lam`
    /// drops below `1e-150` (including `lam == 0`) or `weight / decay`
    /// exceeds `1e300` / is not finite.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    decay: f64,
    learned: u32,
    done: bool,
    passes: u32,
    failed: bool,
    over_budget: bool,
    /// Under a refit over a span of the clock, the stamp of the target's
    /// first learned row, from which the span runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    first: Option<Stamp>,
    /// Under adaptive refit, the row count of the previous doubling check.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    tried: u32,
    /// Under adaptive refit, the share of their weight the rows held at
    /// the previous check keep now: the product of the decay factors since
    /// it, 1 with no decay ([`crate::refit_rule::DECAY_PLATEAU_KEPT`]).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept: f64,
    /// Under adaptive refit, the share of its weight the row midway
    /// through the rows since the previous check keeps now
    /// ([`crate::refit_rule::midway`]): the product of the decay factors
    /// since it, 1 before it comes. The plateau needs the fade spread over
    /// those rows, this at least the square root of `kept`
    /// ([`crate::refit_rule::plateaued`]). A state of schema 74 or earlier
    /// has none, and reads 1: the decay since its load.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept_mid: f64,
    /// Under adaptive refit, while the buffer slides at the room's limit
    /// (the module docs, *The replay and the slide*): the oldest learned
    /// rows frozen out of `rows` at the sides of the fit of their time,
    /// `learned` counting them too. 0 before the room is reached, and once
    /// the refit has run.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    frozen: u32,
    /// The frozen rows' `Σ c x̃x̃'` (`c = v a`, each row's decayed weight
    /// times its frozen side's), packed lower, `p(p+1)/2` numbers, decayed
    /// as the buffer's weights are. Empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_gram: Vec<f64>,
    /// The frozen rows' `Σ c x̃ y`, `p` numbers, then `Σ c y²` and `Σ c`:
    /// with `frozen_gram`, their loss `Σ c (y − x̃'b)²` at any fit and their
    /// share of the sums' weight. Empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_cross: Vec<f64>,
    /// Whether the refit reached the room before its replay passed:
    /// latched, counted in `summary()`'s `refit_at_room`.
    #[serde(default, skip_serializing_if = "is_false")]
    at_room: bool,
    /// Whether the last doubling's replay passed while the leverage rules
    /// held its commit back: the room's try between doublings then commits.
    #[serde(default, skip_serializing_if = "is_false")]
    replayed: bool,
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl Refit {
    /// The plateau's shares age by a row's decay factor `lam`: the last
    /// check's row's on every row, the midway row's once the buffer holds
    /// it ([`crate::refit_rule::midway`]). Before the first check neither
    /// is read, and the midway row's stays 1.
    fn age_kept(&mut self, lam: f64) {
        self.kept *= lam;
        if self.tried > 0 && self.learned > crate::refit_rule::midway(self.tried) {
            self.kept_mid *= lam;
        }
    }

    fn new() -> Self {
        Self {
            rows: Vec::new(),
            decay: 1.0,
            learned: 0,
            done: false,
            passes: 0,
            failed: false,
            over_budget: false,
            first: None,
            tried: 0,
            kept: 1.0,
            kept_mid: 1.0,
            frozen: 0,
            frozen_gram: Vec::new(),
            frozen_cross: Vec::new(),
            at_room: false,
            replayed: false,
        }
    }

    /// The rows the buffer holds: those learned less those frozen.
    fn held(&self) -> u32 {
        self.learned - self.frozen
    }

    /// The frozen sums age with the buffer's weights.
    fn age_frozen(&mut self, lam: f64) {
        self.frozen_gram.iter_mut().for_each(|g| *g *= lam);
        self.frozen_cross.iter_mut().for_each(|h| *h *= lam);
    }

    /// Age every buffered row's weight by `lam` in O(1) via `self.decay`,
    /// rescaling stored weights back to `decay = 1.0` when `self.decay * lam`
    /// falls below `1e-150` or is not finite (including `lam == 0`).
    fn age_weights(&mut self, lam: f64, width: usize) {
        if self.rows.is_empty() || lam == 1.0 {
            return;
        }
        let next = self.decay * lam;
        if next >= 1e-150 && next.is_finite() {
            self.decay = next;
        } else {
            let old = self.decay;
            for row in self.rows.chunks_exact_mut(width) {
                row[width - 1] = (row[width - 1] * old) * lam;
            }
            self.decay = 1.0;
        }
    }

    /// Convert an arriving row's weight into the buffer's current scale
    /// `weight / decay`, renormalizing stored weights back to `decay = 1.0`
    /// first if the scaled weight would exceed `1e300` or be non-finite.
    fn scaled_weight(&mut self, weight: f64, width: usize) -> f64 {
        if self.decay == 1.0 {
            return weight;
        }
        let v = weight / self.decay;
        if v.is_finite() && v <= 1e300 {
            v
        } else {
            let old = self.decay;
            for row in self.rows.chunks_exact_mut(width) {
                row[width - 1] *= old;
            }
            self.decay = 1.0;
            weight
        }
    }

    /// Free the buffer and the frozen sums: the refit has run.
    fn free(&mut self) {
        self.rows = Vec::new();
        self.decay = 1.0;
        self.replayed = false;
        self.frozen = 0;
        self.frozen_gram = Vec::new();
        self.frozen_cross = Vec::new();
    }

    fn status(&self) -> RefitStatus {
        RefitStatus {
            learned: self.learned,
            done: self.done,
            passes: self.passes,
            abandoned: false,
            failed: self.failed,
            over_budget: self.over_budget,
            at_room: self.at_room,
        }
    }

    /// Whether the buffer's shape is its mode's: `learned` rows of `width`
    /// numbers until the refit runs, and fewer rows than its count or cap.
    fn fits(&self, width: usize, cfg: &ExpectileCfg) -> bool {
        let clocked = cfg.refit_clock.is_some();
        let adaptive = cfg.adaptive_refit;
        if self.frozen > self.learned {
            return false;
        }
        let n = if self.done { 0 } else { self.held() as usize };
        let limit_ok = if self.done || clocked {
            true
        } else if adaptive {
            self.held() < cfg.adaptive_cap_rows().max(1)
        } else {
            self.learned < cfg.refit_rows.max(1)
        };
        let adaptive_fields_ok = if adaptive {
            // The midway row came after the last check's, so it keeps at
            // least as much: each keeps the product of the factors since it,
            // and rounding is monotone factor by factor.
            self.tried <= self.learned
                && (0.0..=1.0).contains(&self.kept)
                && (self.kept..=1.0).contains(&self.kept_mid)
        } else {
            self.tried == 0 && self.kept == 1.0 && self.kept_mid == 1.0
        };
        let p = cfg.k_total();
        let frozen_ok = if self.frozen == 0 {
            self.frozen_gram.is_empty() && self.frozen_cross.is_empty()
        } else {
            adaptive
                && !self.done
                && self.frozen_gram.len() == p * (p + 1) / 2
                && self.frozen_cross.len() == p + 2
                && self
                    .frozen_gram
                    .iter()
                    .chain(&self.frozen_cross)
                    .all(|v| v.is_finite())
        };
        n.checked_mul(width) == Some(self.rows.len())
            && self.decay.is_finite()
            && self.decay > 0.0
            && self.decay <= 1.0
            && (!self.rows.is_empty() || self.decay == 1.0)
            && limit_ok
            && adaptive_fields_ok
            && frozen_ok
            && (!self.done || !self.replayed)
            && (clocked || self.first.is_none())
            // A span runs from the first row it holds.
            && (!clocked || self.done || self.learned == 0 || self.first.is_some())
    }
}

/// The rows a window holds, oldest first: each row's features, its
/// targets (a target absent on the row has its flag off and holds 0), its
/// weight, and under a clock window its stamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RowWindow {
    x: VecDeque<f64>,
    y: VecDeque<f64>,
    present: VecDeque<bool>,
    w: VecDeque<f64>,
    #[serde(default)]
    stamp: VecDeque<Stamp>,
}

impl RowWindow {
    fn new() -> Self {
        Self {
            x: VecDeque::new(),
            y: VecDeque::new(),
            present: VecDeque::new(),
            w: VecDeque::new(),
            stamp: VecDeque::new(),
        }
    }

    fn rows(&self) -> usize {
        self.w.len()
    }

    fn has_shape(&self, k: usize, m: usize, clocked: bool) -> bool {
        let n = self.w.len();
        n.checked_mul(k) == Some(self.x.len())
            && n.checked_mul(m) == Some(self.y.len())
            && n.checked_mul(m) == Some(self.present.len())
            && self.stamp.len() == if clocked { n } else { 0 }
    }

    fn pop_front(&mut self, k: usize, m: usize) {
        self.x.drain(..k);
        self.y.drain(..m);
        self.present.drain(..m);
        self.w.pop_front();
        self.stamp.pop_front();
    }

    /// The weight in the window: every row's, or target `j`'s rows'.
    fn weight(&self, m: usize, j: Option<usize>) -> f64 {
        let mut s = 0.0;
        for (r, w) in self.w.iter().enumerate() {
            if j.is_none_or(|j| self.present[r * m + j]) {
                s += w;
            }
        }
        s
    }

    /// Kish's size `(Σw)² / Σw²` of the rows held that carry target `j`
    /// (every row's, at `None`): 0 where none does. A window does not
    /// decay, so its rows weigh their own weights.
    fn kish(&self, m: usize, j: Option<usize>) -> f64 {
        let (mut s, mut s2) = (0.0, 0.0);
        for (r, w) in self.w.iter().enumerate() {
            if j.is_none_or(|j| self.present[r * m + j]) {
                s += w;
                s2 += w * w;
            }
        }
        if s2 > 0.0 { s * (s / s2) } else { 0.0 }
    }
}

/// What the rows so far have been: none, only rows of weight 0, or at least
/// one that counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Seen {
    #[default]
    Nothing,
    OnlyZero,
    Counted,
}

/// The model's clock: where the last row that counted stood, and what the
/// rows of weight 0 since have stepped over.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Clock {
    seen: Seen,
    /// Rows of weight 0 have come since the last row that counted.
    skipped: bool,
    /// Their steps, summed: read only by a caller that hands no stamps.
    carry: f64,
    /// The stamp of the last row that counted, where one was handed off
    /// the row clock: where the gap over rows of weight 0 is taken from.
    last: Option<Stamp>,
    /// The place a clock window and a refit span key their rows by, the
    /// one span clock ([`Place`]): the row's own stamp on every clock.
    place: Place,
}

/// Where a `solve_every` cadence stands ([`ExpectileCfg::scheduled`]), as
/// `huber`'s and `quantile`'s does: the clock since the last solve on the
/// rows' stamps ([`Since`]), the rows with weight and the weight learned
/// since it, whether the cadence's first period still solves by the
/// weight's share as well ([`crate::since::FirstPeriod`]), and which
/// targets have learned a row since their last solve. State only under a
/// cadence, so a state without one writes none of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Schedule {
    since: Since,
    rows: u32,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    weight: f64,
    #[serde(default, skip_serializing_if = "is_false")]
    first_period: bool,
    /// Per target: a row learned since its fit was last solved (or refit).
    stale: Vec<bool>,
}

impl Schedule {
    fn new(m: usize) -> Self {
        Self {
            stale: vec![false; m],
            ..Self::default()
        }
    }

    /// The cadence's counters start over at a solve.
    fn restart(&mut self) {
        self.since.restart();
        self.rows = 0;
        self.weight = 0.0;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expectile {
    pub(crate) cfg: ExpectileCfg,
    /// The solve cadence's place, under a `solve_every` above 0; `None`
    /// where every row solves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    schedule: Option<Schedule>,
    w_sum: f64,
    /// Per target, the weight of the rows that carried it, decayed.
    w_target: Vec<f64>,
    /// Per target, the asymmetric weight `S`; empty under a window.
    s: Vec<f64>,
    /// Per target, `G`'s lower triangle packed row by row, mean form; empty
    /// under a window.
    gram: Vec<Vec<f64>>,
    /// Per target, `c`; empty under a window.
    cross: Vec<Vec<f64>>,
    /// Per target under a ridge, its features' moments at the rows' raw
    /// weights, which the penalty reads ([`Expectile::solve`]): beside an
    /// intercept each feature's mean and then each one's spread about it,
    /// without one each feature's mean square, by Welford's recursion at `f
    /// = w/W'`. Empty at a ridge of 0, which reads none, and under a
    /// window, whose refit reads its rows; so such a state writes none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    raw_moments: Vec<Vec<f64>>,
    beta: Vec<Vec<f64>>,
    fitted: Vec<bool>,
    /// Per target, the rows of positive weight learned, one each.
    rows: Vec<u64>,
    /// Per target with the refit on; empty with it off.
    refit: Vec<Refit>,
    window: Option<RowWindow>,
    clock: Clock,
    /// The bytes a clock window's next row would have taken the state to,
    /// past the cap: from then on no row is learned.
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    warned: bool,
    /// Refits that ran to their pass cap or found no fit.
    pub(crate) solve_failures: u64,
    /// Whether the stamp handed for the next row is the row clock's, on
    /// which a row of weight 0 is no step of the decay's gap; and a warning
    /// raised and not yet taken. Never state.
    #[serde(skip)]
    next_on_rows: bool,
    #[serde(skip)]
    warning: Option<u64>,
    /// The first target whose adaptive refit reached the room with its
    /// replay not passed, not yet taken by the bank. Never state.
    #[serde(skip)]
    room_notice: Option<usize>,
    #[serde(skip)]
    work: Work,
    /// Without a window: per target, `Σw²` of the rows that carried it,
    /// aged as `w_target` by the square of the decay, kept while the
    /// default `min_weight` floor reads Kish's size `w_target² / Σw²`
    /// ([`OnlineModel::min_weight_kish`]), and empty, and not written,
    /// while the floor reads the weight (schema 75). A window reads the
    /// size from the rows it holds, and keeps none.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Under a window, whether the floor reads Kish's size of its rows: set
    /// from the spec, and not part of the state.
    #[serde(skip)]
    kish_window: bool,
}

/// The scratch a row writes: not state.
#[derive(Debug, Clone, Default)]
struct Work {
    x: Vec<f64>,
    /// The system a one-pass solve factorizes, `G` (or `C`) and its ridge,
    /// and its right-hand side.
    a: Vec<f64>,
    b: Vec<f64>,
    l: Vec<f64>,
    d: Vec<f64>,
    fit: Fit,
    /// Per target, the asymmetric weight the newest row entered at, or would
    /// have at most where it did not carry the target
    /// ([`Expectile::solve_past_floor`]). Written on every row that can solve.
    newest: Vec<f64>,
    /// The targets' weights a windowed row is gated on.
    weights: Vec<f64>,
    /// Tests only: a replay that always passes, for a test of the
    /// leverage rules alone.
    #[cfg(test)]
    replay_off: bool,
    /// Tests only: a replay that never passes, its reading infinite, for a
    /// test of what commits without it.
    #[cfg(test)]
    replay_refused: bool,
    /// Tests only: the fits of a window's rows made, for a test that a row
    /// makes one.
    #[cfg(test)]
    window_refits: u64,
}

impl PartialEq for Work {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The buffers an exact refit reads and writes: the rows as `x̃` (row-major,
/// `n × p`), their targets and weights, and the solve's scratch.
#[derive(Debug, Clone, Default)]
struct Fit {
    /// The ridge `r` and whether `β`'s first entry is the intercept, which
    /// the penalty spares; the penalty's diagonal in sums form
    /// ([`Fit::set_penalty`]), 0 on the intercept.
    ridge: f64,
    icpt: bool,
    /// The slopes' penalty in raw units (`standardize = false`), not in
    /// each feature's spread.
    raw: bool,
    pen: Vec<f64>,
    z: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    c: Vec<f64>,
    l: Vec<f64>,
    b: Vec<f64>,
    trial: Vec<f64>,
    step: Vec<f64>,
    /// [`Fit::set_penalty`]'s moments, scratch kept between refits.
    mom: Vec<f64>,
    /// Whether the last [`Fit::wls`] was refused for what its raise cost.
    ill: bool,
    /// Whether the rows' features are dependent, once a pass has asked: their
    /// least-squares system was refused. One that only the sides' weights
    /// starve is not raised ([`singular`]).
    dependent: Option<bool>,
    /// A sliding buffer's frozen rows ([`Refit`]'s `frozen_gram` and
    /// `frozen_cross`), entering every pass's sums and the loss as the
    /// rows they stand for; empty where none are frozen.
    frozen_g: Vec<f64>,
    frozen_c: Vec<f64>,
}

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// A feature's spread as the penalty reads it: the spread itself, or 1
/// where it is 0 (a feature constant over the rows, whose slope the rows
/// say nothing of: any positive penalty holds it at 0) or not a number.
#[inline]
fn penalty_scale(spread: f64) -> f64 {
    if spread > 0.0 && spread.is_finite() {
        spread
    } else {
        1.0
    }
}

/// The asymmetric weight of a residual: `τ` above 0, `1 − τ` at or below.
#[inline]
fn side_weight(r: f64, tau: f64) -> f64 {
    if r > 0.0 { tau } else { 1.0 - tau }
}

/// Solve `A x = b` for `A` symmetric, its lower triangle packed in `a`, by a
/// Cholesky factor written into `l`: `false` where a pivot is below
/// [`PIVOT_FLOOR`] of `A`'s largest diagonal, or not finite -- no fit.
fn chol_solve(a: &[f64], b: &[f64], k: usize, l: &mut Vec<f64>, x: &mut Vec<f64>) -> bool {
    chol_solve_floor::<false>(a, b, k, l, x)
}

/// [`chol_solve`] with the floor read against each pivot's own diagonal
/// where `OWN`: the pivot over its diagonal is one less the share of the
/// column the columns before it explain, whatever the columns' scales.
/// The centred solves read it so: a feature that is always 0 beside one
/// whose spread is 1e7 has the ridge alone as its diagonal and its pivot,
/// the whole of it, where against the largest diagonal it was under the
/// floor and the fit was refused. A raw `[1, x]` system keeps the largest
/// diagonal's floor, which also refuses a feature nearly constant against
/// the intercept: the centred solve then takes it, about the means.
/// Factor `A = L Lᵀ` into `l` with relative pivot floor [`PIVOT_FLOOR`]
/// (against each pivot's own diagonal when `OWN`, else `A`'s largest
/// diagonal). Returns `false` if any pivot fails or is non-finite.
pub(crate) fn chol_factor_floor<const OWN: bool>(a: &[f64], k: usize, l: &mut Vec<f64>) -> bool {
    let top = (0..k).fold(0.0_f64, |m, i| m.max(a[at(i, i)]));
    if !(top > 0.0 && top.is_finite()) {
        return false;
    }
    l.clear();
    l.resize(a.len(), 0.0);
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[at(i, j)];
            for m in 0..j {
                s -= l[at(i, m)] * l[at(j, m)];
            }
            if i == j {
                let floor = if OWN { a[at(i, i)] } else { top };
                if !(s > 0.0 && s >= PIVOT_FLOOR * floor && s.is_finite()) {
                    return false;
                }
                l[at(i, i)] = s.sqrt();
            } else {
                l[at(i, j)] = s / l[at(j, j)];
            }
        }
    }
    true
}

pub(crate) fn chol_solve_floor<const OWN: bool>(
    a: &[f64],
    b: &[f64],
    k: usize,
    l: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> bool {
    if !chol_factor_floor::<OWN>(a, k, l) {
        return false;
    }
    x.clear();
    x.extend_from_slice(b);
    for i in 0..k {
        let mut s = x[i];
        for m in 0..i {
            s -= l[at(i, m)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
    for i in (0..k).rev() {
        let mut s = x[i];
        for m in i + 1..k {
            s -= l[at(m, i)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
    x.iter().all(|v| v.is_finite())
}

/// What an exact refit found: the fit, the passes it took, and whether it
/// stopped by a rule rather than at the cap.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Refitted {
    pub beta: Vec<f64>,
    pub passes: u32,
    pub converged: bool,
}

impl Fit {
    fn n(&self) -> usize {
        self.y.len()
    }

    fn clear(&mut self) {
        self.z.clear();
        self.y.clear();
        self.v.clear();
        self.frozen_g.clear();
        self.frozen_c.clear();
    }

    /// The frozen rows' loss `Σ c (y − x̃'b)² = b'G_f b − 2 h_f'b + Σ c y²`,
    /// 0 where none are frozen.
    fn frozen_loss(&self, b: &[f64]) -> f64 {
        if self.frozen_g.is_empty() {
            return 0.0;
        }
        let p = b.len();
        let mut q = 0.0;
        for i in 0..p {
            let mut off = 0.0;
            for (m, bm) in b.iter().enumerate().take(i) {
                off += self.frozen_g[at(i, m)] * bm;
            }
            q += b[i] * (self.frozen_g[at(i, i)] * b[i] + 2.0 * off);
        }
        q - 2.0
            * self.frozen_c[..p]
                .iter()
                .zip(b)
                .map(|(h, v)| h * v)
                .sum::<f64>()
            + self.frozen_c[p]
    }

    /// The asymmetric loss and its penalty, `Σ v a(r) r² + Σ_i P_i β_i²`,
    /// at `b` ([`Fit::set_penalty`]).
    fn loss(&self, b: &[f64], p: usize, tau: f64) -> f64 {
        let mut f = 0.0;
        for i in 0..self.n() {
            let r = self.y[i] - dot(&self.z[i * p..(i + 1) * p], b);
            f += self.v[i] * side_weight(r, tau) * r * r;
        }
        f + self.frozen_loss(b) + self.pen.iter().zip(b).map(|(q, x)| q * x * x).sum::<f64>()
    }

    /// The penalty of the rows held, into `pen`, in sums form: `r V s_i` on
    /// slope `i`, `V = Σ v` and `s_i` the feature's spread over the rows at
    /// their weights `v` ([`penalty_scale`]) -- about its weighted mean
    /// beside an intercept, its mean square without one -- so that `r` is
    /// `r` pseudo-rows' share of the weight in every feature's own units; 0
    /// on the intercept. Read at the raw weights, not at the sides', so the
    /// refit's loss is one convex function whose minimiser the passes seek;
    /// the one pass reads the same spreads, kept at the raw weights
    /// ([`Expectile::learn_moments`]) and rebuilt here at a refit
    /// ([`Fit::moments_into`]).
    fn set_penalty(&mut self, p: usize) {
        self.pen.clear();
        self.pen.resize(p, 0.0);
        if self.ridge <= 0.0 {
            return;
        }
        if self.raw {
            let v: f64 = self.v.iter().sum();
            if v > 0.0 && v.is_finite() {
                for t in &mut self.pen[usize::from(self.icpt)..] {
                    *t = self.ridge * v;
                }
            }
            return;
        }
        // The moments go into the refit's own scratch, kept between refits:
        // a window refits on every row, and a new vector each time was two
        // allocations a row (allocations.rs, `expectile_window`).
        let mut mom = std::mem::take(&mut self.mom);
        if let Some(v) = self.moments_into(p, &mut mom) {
            let (off, q) = (usize::from(self.icpt), p - usize::from(self.icpt));
            for (t, &spread) in mom[mom.len() - q..].iter().enumerate() {
                self.pen[t + off] = self.ridge * v * penalty_scale(spread);
            }
        }
        self.mom = mom;
    }

    /// The features' moments over the rows held at their raw weights `v`,
    /// into `out` in [`Expectile::raw_moments`]' layout: beside an
    /// intercept each feature's weighted mean and then its spread about it,
    /// `Σ v (z − m)² / V`, without one its mean square `Σ v z² / V`; and
    /// `V = Σ v`, `None` (and `out` untouched) where `V` is not above 0 and
    /// finite.
    fn moments_into(&self, p: usize, out: &mut Vec<f64>) -> Option<f64> {
        let n = self.n();
        let v: f64 = self.v.iter().sum();
        if !(v > 0.0 && v.is_finite()) {
            return None;
        }
        let off = usize::from(self.icpt);
        out.clear();
        if self.icpt {
            out.extend(
                (off..p).map(|q| (0..n).map(|i| self.v[i] * self.z[i * p + q]).sum::<f64>() / v),
            );
        }
        for q in off..p {
            let mean = if self.icpt { out[q - off] } else { 0.0 };
            // A feature constant over the rows has no spread beside an
            // intercept, whatever the rounding of its weighted mean leaves
            // (`1e-33` at a level of 0.1, which all but unpenalized a slope
            // the rows cannot tell from the intercept): 0, as the running
            // recursion gives it exactly.
            let first = self.z.get(q).copied();
            let constant = self.icpt && (0..n).all(|i| Some(self.z[i * p + q]) == first);
            let spread = if constant {
                0.0
            } else {
                (0..n)
                    .map(|i| {
                        let d = self.z[i * p + q] - mean;
                        self.v[i] * d * d
                    })
                    .sum::<f64>()
                    / v
            };
            out.push(spread);
        }
        Some(v)
    }

    /// The WLS fit at the sides `b` gives (`None` for least squares, every
    /// side at 1/2), into `out`: `false` where it has none.
    fn wls(&mut self, sides_at: Option<&[f64]>, p: usize, tau: f64, out: &mut Vec<f64>) -> bool {
        self.g.clear();
        self.g.resize(p * (p + 1) / 2, 0.0);
        self.c.clear();
        self.c.resize(p, 0.0);
        let mut counted = 0usize;
        for i in 0..self.n() {
            let z = &self.z[i * p..(i + 1) * p];
            let a = match sides_at {
                Some(b) => side_weight(self.y[i] - dot(z, b), tau),
                None => 0.5,
            };
            let c = self.v[i] * a;
            if c == 0.0 {
                continue;
            }
            counted += 1;
            for r in 0..p {
                let cz = c * z[r];
                for (s, zs) in z.iter().enumerate().take(r + 1) {
                    self.g[at(r, s)] += cz * zs;
                }
                self.c[r] += cz * self.y[i];
            }
        }
        for i in 0..p {
            self.g[at(i, i)] += self.pen[i];
        }
        if !self.frozen_g.is_empty() {
            for (g, f) in self.g.iter_mut().zip(&self.frozen_g) {
                *g += f;
            }
            for (c, f) in self.c.iter_mut().zip(&self.frozen_c) {
                *c += f;
            }
            counted += p;
        }
        self.ill = false;
        if sides_at.is_none() {
            self.dependent = Some(false);
        }
        let enough = if self.ridge > 0.0 { 1 } else { p };
        if counted < enough {
            return false;
        }
        let solved = chol_solve(&self.g, &self.c, p, &mut self.l, out);
        // The frozen rows of a sliding buffer have no system but this one.
        if solved && (!self.frozen_g.is_empty() || holds_a_digit(&self.g, &self.l, p)) {
            return true;
        }
        if solved {
            return self.past_limit(sides_at, p, tau, out);
        }
        if self.icpt {
            p > 1 && self.centred_wls(sides_at, p, tau, out)
        } else {
            self.origin_past_floor(sides_at, p, tau, out)
        }
    }

    /// [`Self::wls`] without an intercept, where its system failed the pivot
    /// floor ([`singular`]).
    #[cold]
    #[inline(never)]
    fn origin_past_floor(
        &mut self,
        sides_at: Option<&[f64]>,
        p: usize,
        tau: f64,
        out: &mut Vec<f64>,
    ) -> bool {
        // As in `centred_wls`: frozen rows are not held, nor their squares.
        if !self.frozen_g.is_empty() {
            return false;
        }
        self.found_dependent(sides_at);
        let (mut s, mut s2, mut square) = (0.0, 0.0, 0.0);
        for i in 0..self.n() {
            let a = match sides_at {
                Some(b) => side_weight(self.y[i] - dot(&self.z[i * p..(i + 1) * p], b), tau),
                None => 0.5,
            };
            let c = self.v[i] * a;
            s += c;
            s2 += c * c;
            square += c * self.y[i] * self.y[i];
        }
        let (a, b) = (std::mem::take(&mut self.g), std::mem::take(&mut self.c));
        let done = self.past_floor((&a, &b), (square, s * (s / s2), p), out);
        (self.g, self.c) = (a, b);
        done
    }

    /// [`Self::wls`] about the rows' own weighted means, where the raw
    /// system failed its pivot floor: the same penalized minimiser, the
    /// intercept being unpenalized, `β_s = (Σ c (z − m)(z − m)' + r V I)⁻¹
    /// Σ c (z − m)(y − ȳ)` and the intercept `ȳ − m'β_s`, `m` and `ȳ` the
    /// means at the weights `c = v a`. Formed from the rows themselves, it
    /// is exact where a feature is constant (the raw pivot is the ridge
    /// alone) or far from 0 against its spread (the raw pivot is lost to
    /// the level squared), where the one pass's fallback, read from the
    /// mean-form sums, can only be as good as their cancellation. Its floor
    /// is read against each pivot's own diagonal ([`chol_solve_floor`]).
    #[cold]
    #[inline(never)]
    fn centred_wls(
        &mut self,
        sides_at: Option<&[f64]>,
        p: usize,
        tau: f64,
        out: &mut Vec<f64>,
    ) -> bool {
        // The frozen rows are raw sums, which no centring of the rows held
        // reaches: a sliding buffer has the raw system or none.
        if !self.frozen_g.is_empty() {
            return false;
        }
        let q = p - 1;
        let n = self.n();
        let mut cw = Vec::with_capacity(n);
        let (mut s, mut sy) = (0.0, 0.0);
        let mut m = vec![0.0; q];
        for i in 0..n {
            let z = &self.z[i * p..(i + 1) * p];
            let a = match sides_at {
                Some(b) => side_weight(self.y[i] - dot(z, b), tau),
                None => 0.5,
            };
            let c = self.v[i] * a;
            cw.push(c);
            s += c;
            sy += c * self.y[i];
            for (mr, zr) in m.iter_mut().zip(&z[1..]) {
                *mr += c * zr;
            }
        }
        if !(s > 0.0 && s.is_finite()) {
            return false;
        }
        let ybar = sy / s;
        m.iter_mut().for_each(|v| *v /= s);
        let mut a = vec![0.0; q * (q + 1) / 2];
        let mut b = vec![0.0; q];
        let mut d = vec![0.0; q];
        for (i, &c) in cw.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            let z = &self.z[i * p + 1..(i + 1) * p];
            for (dr, (zr, mr)) in d.iter_mut().zip(z.iter().zip(&m)) {
                *dr = zr - mr;
            }
            let r = self.y[i] - ybar;
            for t in 0..q {
                let cd = c * d[t];
                for (u, du) in d.iter().enumerate().take(t + 1) {
                    a[at(t, u)] += cd * du;
                }
                b[t] += cd * r;
            }
        }
        for t in 0..q {
            a[at(t, t)] += self.pen[t + 1];
        }
        let (mut l, mut x) = (Vec::new(), Vec::new());
        if !chol_solve_floor::<true>(&a, &b, q, &mut l, &mut x)
            || (!holds_a_digit(&a, &l, q) && (sides_at.is_none() || self.rows_dependent(p, tau)))
        {
            self.found_dependent(sides_at);
            let square = (cw.iter().zip(&self.y))
                .map(|(c, y)| c * (y - ybar) * (y - ybar))
                .sum();
            let size = s * (s / cw.iter().map(|c| c * c).sum::<f64>());
            if !self.past_floor((&a, &b), (square, size, p), &mut x) {
                return false;
            }
        }
        out.clear();
        out.push(ybar - m.iter().zip(&x).map(|(mi, xi)| mi * xi).sum::<f64>());
        out.extend_from_slice(&x);
        out.iter().all(|v| v.is_finite())
    }

    /// The exact expectile regression of the rows held, warm-started at
    /// `warm` (the module docs): `None` where the rows determine no fit.
    fn refit(&mut self, p: usize, tau: f64, warm: Option<&[f64]>) -> Option<Refitted> {
        self.set_penalty(p);
        self.dependent = None;
        if tau == 0.5 {
            let mut b = std::mem::take(&mut self.b);
            let ok = self.wls(None, p, tau, &mut b);
            self.b = b;
            return ok.then(|| Refitted {
                beta: self.b.clone(),
                passes: 1,
                converged: true,
            });
        }
        let mut beta = Vec::with_capacity(p);
        match warm {
            Some(b) => beta.extend_from_slice(b),
            None => {
                let mut b = std::mem::take(&mut self.b);
                let ok = self.wls(None, p, tau, &mut b);
                self.b = b;
                if !ok {
                    return None;
                }
                beta.extend_from_slice(&self.b);
            }
        }
        let n = self.n();
        let eps = f64::EPSILON;
        let sides_of = |fit: &Fit, b: &[f64]| -> Vec<bool> {
            (0..n)
                .map(|i| fit.y[i] - dot(&fit.z[i * p..(i + 1) * p], b) > 0.0)
                .collect()
        };
        let mut sides = sides_of(self, &beta);
        let mut f_old = self.loss(&beta, p, tau);
        let f_floor = 8.0
            * eps
            * ((0..n)
                .map(|i| self.v[i] * self.y[i] * self.y[i])
                .sum::<f64>()
                + self.frozen_c.get(p).copied().unwrap_or(0.0));
        let wsum: f64 = self.v.iter().sum();
        let mut seen: Vec<(Vec<bool>, f64, Vec<f64>)> = vec![(sides.clone(), f_old, beta.clone())];
        let mut best = (f_old, beta.clone());
        for pass in 1..=EXPECTILE_REFIT_PASSES {
            let mut new = std::mem::take(&mut self.trial);
            let ok = self.wls(Some(&beta), p, tau, &mut new);
            if !ok {
                self.trial = new;
                // A warm start is a fit of other rows: where these rows
                // give no first pass from it, they start cold, from least
                // squares, or determine no fit.
                if pass == 1 && warm.is_some() {
                    return self.refit(p, tau, None);
                }
                if self.ill {
                    return None;
                }
                return Some(Refitted {
                    beta: best.1,
                    passes: pass,
                    converged: false,
                });
            }
            self.step.clear();
            self.step.extend(new.iter().zip(&beta).map(|(a, b)| a - b));
            let mut f_new = self.loss(&new, p, tau);
            let mut h = 1.0;
            while f_new > f_old + f_old.max(f_floor) * 8.0 * eps && h > 1e-6 {
                h *= 0.5;
                for ((t, b), s) in new.iter_mut().zip(&beta).zip(&self.step) {
                    *t = b + h * s;
                }
                f_new = self.loss(&new, p, tau);
            }
            let (mut moved, mut rounding, mut rss) = (0.0_f64, 0.0_f64, 0.0);
            let mut new_sides = Vec::with_capacity(n);
            for i in 0..n {
                let z = &self.z[i * p..(i + 1) * p];
                let fitted = dot(z, &new);
                let r = self.y[i] - fitted;
                moved = moved.max((fitted - dot(z, &beta)).abs());
                rounding = rounding.max(fitted.abs());
                rss += self.v[i] * r * r;
                new_sides.push(r > 0.0);
            }
            let scale = (rss / wsum.max(1e-300)).sqrt();
            rounding *= 8.0 * eps;
            beta.clear();
            beta.extend_from_slice(&new);
            self.trial = new;
            f_old = f_new;
            if f_new < best.0 {
                best = (f_new, beta.clone());
            }
            let done = |b: Vec<f64>| {
                Some(Refitted {
                    beta: b,
                    passes: pass,
                    converged: true,
                })
            };
            if h == 1.0 && new_sides == sides {
                return done(beta);
            }
            // Read only at a finite scale: residuals past the doubles'
            // range give no yardstick for "moved".
            if scale.is_finite() && moved <= (REFIT_TOL * scale).max(rounding) {
                return done(beta);
            }
            // A side pattern met before with no lower loss since: rows at
            // rounding level trading sides, which no further pass resolves.
            if let Some(prev) = seen.iter().find(|(s, _, _)| *s == new_sides)
                && f_new >= prev.1 - f_new.max(f_floor) * 8.0 * eps
            {
                return done(best.1);
            }
            seen.push((new_sides.clone(), f_new, beta.clone()));
            sides = new_sides;
        }
        Some(Refitted {
            beta: best.1,
            passes: EXPECTILE_REFIT_PASSES,
            converged: false,
        })
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// The leverages of the rows held at the fit `beta`, at the weights it
/// uses, `c = v a` (each row's weight times its side's), from the rows' own
/// information: `h = c (1/S + d'C⁻¹d)` about the weighted means beside an
/// intercept (`S = Σ c`, `d` the row's features less their means), `h = c
/// x'G⁻¹x` without one, and `edf = Σ h`. The penalty is read only where the
/// rows cannot determine the fit and it holds the fit for good: on a slope
/// whose feature no row moves, and, where the rows alone have no factor
/// (features collinear over them), on all of them, `C + P`. Elsewhere it
/// holds each slope at every later row as at the check, so leverages small
/// for its sake alone say nothing of how settled the rows' sides are
/// ([`crate::refit_rule::H_CUT`]). `n_kish = (Σ c)²/Σ c²`: at a tail level the
/// rows on the heavy side weigh `τ/(1 − τ)` times the rest and are what
/// the fit is made of, so the count of the raw weights would count the
/// light side's rows as if they determined it. `None` where the system has
/// no factor.
fn leverage_check(
    fit: &Fit,
    beta: &[f64],
    p: usize,
    tau: f64,
) -> Option<crate::refit_rule::Leverage> {
    let n = fit.n();
    let off = usize::from(fit.icpt);
    let cw: Vec<f64> = (0..n)
        .map(|i| fit.v[i] * side_weight(fit.y[i] - dot(&fit.z[i * p..(i + 1) * p], beta), tau))
        .collect();
    crate::refit_rule::leverage(
        n,
        p - off,
        fit.icpt,
        |i| &fit.z[i * p + off..(i + 1) * p],
        &cw,
        &fit.pen[off..],
        1.0,
    )
}

/// The one pass's sums rebuilt at the fit `beta`'s sides, in the model's
/// mean form: `S = Σ c`, `c = v a`; beside an intercept the weighted means
/// in `G`'s first column (`G[0]` is 1) and the target's in `c[0]`, the
/// centred co-moments and cross-moments over `S` in the rest; without one
/// `G = Σ c x x' / S` and `c = Σ c x y / S`.
fn sums_at(fit: &Fit, beta: &[f64], p: usize, tau: f64) -> (f64, Vec<f64>, Vec<f64>) {
    if !fit.frozen_g.is_empty() {
        return sums_at_frozen(fit, beta, p, tau);
    }
    let n = fit.n();
    let cw: Vec<f64> = (0..n)
        .map(|i| fit.v[i] * side_weight(fit.y[i] - dot(&fit.z[i * p..(i + 1) * p], beta), tau))
        .collect();
    let s: f64 = cw.iter().sum();
    let mut g = vec![0.0; p * (p + 1) / 2];
    let mut c = vec![0.0; p];
    if s.is_nan() || s <= 0.0 {
        return (s, g, c);
    }
    if fit.icpt {
        let mut m = vec![0.0; p];
        let mut ybar = 0.0;
        for (i, &w) in cw.iter().enumerate() {
            let z = &fit.z[i * p..(i + 1) * p];
            for (mt, zt) in m.iter_mut().zip(z) {
                *mt += w * zt;
            }
            ybar += w * fit.y[i];
        }
        m.iter_mut().for_each(|v| *v /= s);
        ybar /= s;
        for (i, &w) in cw.iter().enumerate() {
            let z = &fit.z[i * p..(i + 1) * p];
            let e = fit.y[i] - ybar;
            for t in 1..p {
                let dt = w * (z[t] - m[t]);
                for u in 1..=t {
                    g[at(t, u)] += dt * (z[u] - m[u]);
                }
                c[t] += dt * e;
            }
        }
        g.iter_mut().for_each(|v| *v /= s);
        c.iter_mut().for_each(|v| *v /= s);
        g[0] = 1.0;
        for t in 1..p {
            g[at(t, 0)] = m[t];
        }
        c[0] = ybar;
    } else {
        for (i, &w) in cw.iter().enumerate() {
            let z = &fit.z[i * p..(i + 1) * p];
            for t in 0..p {
                for u in 0..=t {
                    g[at(t, u)] += w * z[t] * z[u];
                }
                c[t] += w * z[t] * fit.y[i];
            }
        }
        g.iter_mut().for_each(|v| *v /= s);
        c.iter_mut().for_each(|v| *v /= s);
    }
    (s, g, c)
}

/// The replay of a one-pass fit `b_rec` against a try's fit `b` of the
/// rows in `fit` ([`crate::refit_rule::replay`]): the expectile's estimating
/// equations `Σ v a (y − x̃'b) x̃ = P b`, `a` the side's weight, have the
/// sandwich `A⁻¹BA⁻¹`, `A = Σ v a x̃x̃' + P` and `B = Σ v² a² r² x̃x̃'`, the
/// weights read as the library reads them, at their own size (`glm`'s `u`);
/// with `v a r²` read apart from `x̃`, `B ≈ φ A` at `φ = Σ v² a² r² / Σ v
/// a`, the
/// rows' Pearson dispersion under the sides, so the fit's variance is `φ
/// A⁻¹` and `L² = Δ'AΔ/φ` (the frozen rows in `A` at their frozen sides,
/// and not in `φ`, which the rows held estimate). A factor on every weight
/// moves `A` and `φ` alike, and so not `L`.
fn replay_of(fit: &Fit, b_rec: &[f64], b: &[f64], p: usize, tau: f64) -> f64 {
    let mut g = if fit.frozen_g.is_empty() {
        vec![0.0; p * (p + 1) / 2]
    } else {
        fit.frozen_g.clone()
    };
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for i in 0..fit.n() {
        let z = &fit.z[i * p..(i + 1) * p];
        let r = fit.y[i] - dot(z, b);
        let a = side_weight(r, tau);
        let c = fit.v[i] * a;
        num += c * c * r * r;
        den += c;
        for t in 0..p {
            for u in 0..=t {
                g[at(t, u)] += c * z[t] * z[u];
            }
        }
    }
    let phi = if den > 0.0 { num / den } else { f64::NAN };
    crate::refit_rule::replay(&g, &fit.pen, b_rec, b, phi)
}

/// [`sums_at`] for a sliding buffer: the frozen rows' raw sums beside the
/// rows held's at `beta`'s sides, `G = G_f + Σ c x̃x̃'` and `h = h_f + Σ c
/// x̃ y`, put in the mean form from the raw totals (`S = G[0, 0]`, the
/// means `G[t, 0]/S` and `h[0]/S`, the co-moments `G[t, u]/S − m_t m_u`
/// and `h[t]/S − m_t ȳ`) beside an intercept, `G/S` and `h/S` without one.
/// The rows are no longer at hand to centre on, so the co-moments carry
/// the cancellation of the raw sums.
fn sums_at_frozen(fit: &Fit, beta: &[f64], p: usize, tau: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let mut g = fit.frozen_g.clone();
    let mut c = fit.frozen_c[..p].to_vec();
    for i in 0..fit.n() {
        let z = &fit.z[i * p..(i + 1) * p];
        let w = fit.v[i] * side_weight(fit.y[i] - dot(z, beta), tau);
        for t in 0..p {
            for u in 0..=t {
                g[at(t, u)] += w * z[t] * z[u];
            }
            c[t] += w * z[t] * fit.y[i];
        }
    }
    let s = fit.frozen_c[p + 1]
        + (0..fit.n())
            .map(|i| fit.v[i] * side_weight(fit.y[i] - dot(&fit.z[i * p..(i + 1) * p], beta), tau))
            .sum::<f64>();
    if s.is_nan() || s <= 0.0 {
        return (s, vec![0.0; p * (p + 1) / 2], vec![0.0; p]);
    }
    g.iter_mut().for_each(|v| *v /= s);
    c.iter_mut().for_each(|v| *v /= s);
    if fit.icpt {
        let m: Vec<f64> = (0..p).map(|t| g[at(t, 0)]).collect();
        let ybar = c[0];
        for t in 1..p {
            for u in 1..=t {
                g[at(t, u)] -= m[t] * m[u];
            }
            c[t] -= m[t] * ybar;
        }
        g[0] = 1.0;
    }
    (s, g, c)
}

impl Expectile {
    pub fn new(cfg: ExpectileCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let m = cfg.n_targets;
        let windowed = cfg.windowed();
        let sums = if windowed { 0 } else { m };
        Ok(Self {
            schedule: cfg.scheduled().then(|| Schedule::new(m)),
            w_sum: 0.0,
            w_target: vec![0.0; m],
            s: vec![0.0; sums],
            gram: vec![vec![0.0; k * (k + 1) / 2]; sums],
            cross: vec![vec![0.0; k]; sums],
            raw_moments: if cfg.keeps_moments() {
                vec![vec![0.0; cfg.moments_len()]; m]
            } else {
                Vec::new()
            },
            beta: vec![vec![0.0; k]; m],
            fitted: vec![false; m],
            rows: vec![0; m],
            refit: if cfg.refits() {
                vec![Refit::new(); m]
            } else {
                Vec::new()
            },
            window: windowed.then(RowWindow::new),
            clock: Clock::default(),
            over: None,
            warned: false,
            solve_failures: 0,
            next_on_rows: false,
            warning: None,
            room_notice: None,
            work: Work::default(),
            kish: Default::default(),
            kish_window: false,
            cfg,
        })
    }

    pub fn cfg(&self) -> &ExpectileCfg {
        &self.cfg
    }

    /// Per target, `[intercept, slopes…]`; `NaN` before its first fit.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        self.beta
            .iter()
            .zip(&self.fitted)
            .map(|(b, &f)| {
                if f {
                    b.clone()
                } else {
                    vec![f64::NAN; b.len()]
                }
            })
            .collect()
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated, where target `j` has a fit: `false`, and `dst` untouched,
    /// where it has none (its row is `NaN`) or is not `dst`'s length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        match (self.beta.get(j), self.fitted.get(j)) {
            (Some(b), Some(true)) if b.len() == dst.len() => {
                dst.copy_from_slice(b);
                true
            }
            _ => false,
        }
    }

    /// Whether any target has a fit: before one, there are no coefficients
    /// to report.
    pub fn has_fit(&self) -> bool {
        self.fitted.iter().any(|&f| f)
    }

    /// The weight the fit is made of (hard rule 8): every row's, decayed,
    /// and under a window the weight of the rows it holds.
    pub fn n_eff(&self) -> f64 {
        match &self.window {
            Some(w) => w.weight(self.cfg.n_targets, None),
            None => self.w_sum,
        }
    }

    /// Per target, the weight of the rows it learned from (under a window,
    /// of the rows in it).
    pub fn target_weights(&self) -> Vec<f64> {
        match &self.window {
            Some(w) => (0..self.cfg.n_targets)
                .map(|j| w.weight(self.cfg.n_targets, Some(j)))
                .collect(),
            None => self.w_target.clone(),
        }
    }

    pub fn solve_failures(&self) -> u64 {
        self.solve_failures
    }

    /// The stamp last handed to a step, `None` before one: where a caller
    /// that stamps its rows resumes from a restored state.
    pub fn last_stamp(&self) -> Option<Stamp> {
        self.clock.place.last()
    }

    /// The rows a window holds; 0 without a window.
    pub fn window_rows(&self) -> usize {
        self.window.as_ref().map_or(0, RowWindow::rows)
    }

    /// How each target's refit stands; empty with the refit off.
    pub fn refit_status(&self) -> Vec<RefitStatus> {
        self.refit.iter().map(Refit::status).collect()
    }

    /// The bytes this model's refit buffers can hold at most: under a
    /// refit over a span of the clock, what the cap leaves beside the sums,
    /// since past that the run is refused.
    pub fn refit_reservation(&self) -> usize {
        if self.refit.is_empty() {
            return 0;
        }
        if self.cfg.refit_clock.is_some() {
            let sums = self.cfg.sums_bytes();
            return usize::try_from(self.cfg.cap().saturating_sub(sums)).unwrap_or(usize::MAX);
        }
        if self.cfg.adaptive_refit {
            let rows = self.cfg.adaptive_cap_rows() as usize;
            return self.cfg.n_targets * 8 * rows * (self.cfg.n_features + 2);
        }
        self.cfg.n_targets * 8 * self.cfg.refit_rows as usize * (self.cfg.n_features + 2)
    }

    /// The bytes the state holds under a refit over a span of the clock,
    /// with `extra` more rows in its buffers: the sums, each buffered row's
    /// `k + 2` numbers and each target's first stamp.
    fn refit_clock_bytes(&self, extra: usize) -> u64 {
        let (k, m) = (self.cfg.n_features, self.cfg.n_targets);
        let held = self
            .refit
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.rows.len() as u64));
        let add = (extra as u64).saturating_mul((k as u64).saturating_add(2));
        let stamps = (m as u64).saturating_mul(std::mem::size_of::<Option<Stamp>>() as u64);
        self.cfg
            .sums_bytes()
            .saturating_add(held.saturating_add(add).saturating_mul(8))
            .saturating_add(stamps)
    }

    /// The run-time check of a state the data sizes, over this model's
    /// fields ([`crate::clock_span::HeldCap`]).
    fn held_cap(&mut self) -> crate::clock_span::HeldCap<'_> {
        crate::clock_span::HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Give every target's refit up before it begins: its rows are freed
    /// and it keeps the one-pass fit.
    pub fn refit_give_up(&mut self) {
        for r in self.refit.iter_mut().filter(|r| !r.done) {
            r.rows = Vec::new();
            r.decay = 1.0;
            r.done = true;
            r.over_budget = true;
        }
    }

    /// The bytes of the sums: per target `8 (p(p+1)/2 + 2p + 4)` -- under a
    /// window `8 (p + 3)`, `β`, its weight, its row count and its flag --
    /// and the shared weight and clock, `8 · 6` and two stamps
    /// ([`std::mem::size_of`] a [`Stamp`], an `Option` of one each). A
    /// ridge above 0 adds the features' raw moments, [`Self::moments_bytes`]
    /// ([`ExpectileCfg::sums_bytes`] is the two together).
    pub fn sums_bytes(
        n_features: usize,
        n_targets: usize,
        fit_intercept: bool,
        windowed: bool,
    ) -> u64 {
        let p = (n_features + usize::from(fit_intercept)) as u64;
        let per = if windowed {
            p + 3
        } else {
            p * (p + 1) / 2 + 2 * p + 4
        };
        let stamp = std::mem::size_of::<Option<Stamp>>() as u64;
        8 * (n_targets as u64 * per + 6) + 2 * stamp
    }

    /// The bytes of the features' moments at the rows' raw weights, which
    /// the penalty reads: under a `ridge` above 0 and outside a window, per
    /// target `8 · 2 n_features` beside an intercept (each feature's mean
    /// and spread) and `8 n_features` without one (its mean square); else 0.
    pub fn moments_bytes(
        n_features: usize,
        n_targets: usize,
        fit_intercept: bool,
        windowed: bool,
        ridge: f64,
    ) -> u64 {
        if windowed || ridge <= 0.0 || ridge.is_nan() {
            return 0;
        }
        let per = n_features as u64 * if fit_intercept { 2 } else { 1 };
        8u64.saturating_mul(n_targets as u64).saturating_mul(per)
    }

    /// The bytes of one row a window holds: its features, its targets and
    /// its weight, 8 bytes each, a flag a target, and under a clock window
    /// its stamp.
    pub fn window_row_bytes(n_features: usize, n_targets: usize, clocked: bool) -> u64 {
        8 * (n_features + n_targets + 1) as u64
            + n_targets as u64
            + if clocked {
                std::mem::size_of::<Stamp>() as u64
            } else {
                0
            }
    }

    /// The bytes a clock window's state holds with `rows` rows in it.
    pub fn clock_state_bytes(
        n_features: usize,
        n_targets: usize,
        fit_intercept: bool,
        rows: usize,
    ) -> u64 {
        Self::sums_bytes(n_features, n_targets, fit_intercept, true).saturating_add(
            (rows as u64).saturating_mul(Self::window_row_bytes(n_features, n_targets, true)),
        )
    }

    fn clock_bytes_with(&self, extra: usize) -> u64 {
        Self::clock_state_bytes(
            self.cfg.n_features,
            self.cfg.n_targets,
            self.cfg.fit_intercept,
            self.window_rows() + extra,
        )
    }

    fn ensure_work(&mut self) {
        let k = self.cfg.k_total();
        if self.work.x.len() != k {
            self.work.x = vec![0.0; k];
            if self.cfg.fit_intercept {
                self.work.x[0] = 1.0;
            }
        }
    }

    /// Target `j`'s prediction at `x`, gated on `floor`.
    fn read(&self, j: usize, x: &[f64], weight: f64, floor: f64) -> f64 {
        if self.fitted[j] && self.floor_met(j, weight, floor) {
            dot_aug(&self.beta[j], x, self.cfg.fit_intercept)
        } else {
            f64::NAN
        }
    }

    /// The gap a row that counts decays by: its own step where it follows a
    /// row that counted; else taken once from the last row that counted --
    /// the two stamps, or on the row clock the step alone, a row of weight
    /// 0 being no step there -- and only for a caller that hands no stamps
    /// the steps summed.
    fn gap(&self, d_clock: f64, now: Option<(Stamp, bool)>) -> f64 {
        if !self.clock.skipped {
            return d_clock;
        }
        match (now, self.clock.last) {
            (Some((_, true)), _) => d_clock,
            (Some((now, false)), Some(last)) => now.since(last),
            _ => self.clock.carry + d_clock,
        }
    }

    /// Whether the oldest row of a clock window has left at `now`.
    fn oldest_has_left(&self, now: Stamp) -> bool {
        let Some(span) = self.cfg.window_clock else {
            return false;
        };
        self.window
            .as_ref()
            .and_then(|w| w.stamp.front())
            .is_some_and(|&s| self.cfg.closed.has_left(now, s, span))
    }

    /// Drop a clock window's rows that have left at `now`: true if any did.
    fn trim(&mut self, now: Stamp) -> bool {
        let (k, m) = (self.cfg.n_features, self.cfg.n_targets);
        let mut dropped = false;
        while self.oldest_has_left(now) {
            self.window.as_mut().expect("windowed").pop_front(k, m);
            dropped = true;
        }
        dropped
    }

    /// Every target refit on the window's rows, warm-started at its fit.
    fn refit_window(&mut self) {
        self.refit_window_of(None);
    }

    /// [`Self::refit_window`] for the targets `only` marks, or every one.
    fn refit_window_of(&mut self, only: Option<&[bool]>) {
        let (k, m, p) = (self.cfg.n_features, self.cfg.n_targets, self.cfg.k_total());
        let tau = self.cfg.expectile;
        let icpt = self.cfg.fit_intercept;
        let Some(w) = self.window.as_ref() else {
            return;
        };
        #[cfg(test)]
        {
            self.work.window_refits += 1;
        }
        let fit = &mut self.work.fit;
        fit.ridge = self.cfg.ridge;
        fit.icpt = icpt;
        fit.raw = !self.cfg.standardize;
        for j in 0..m {
            if only.is_some_and(|o| !o[j]) {
                continue;
            }
            fit.clear();
            for r in 0..w.rows() {
                if !w.present[r * m + j] {
                    continue;
                }
                if icpt {
                    fit.z.push(1.0);
                }
                fit.z.extend((0..k).map(|f| w.x[r * k + f]));
                fit.y.push(w.y[r * m + j]);
                fit.v.push(w.w[r]);
            }
            let warm = self.fitted[j].then_some(self.beta[j].as_slice());
            match fit.refit(p, tau, warm) {
                Some(r) => {
                    if !r.converged {
                        self.solve_failures += 1;
                    }
                    self.beta[j] = r.beta;
                    self.fitted[j] = true;
                }
                // A window whose rows no longer determine the fit it had
                // (emptied, or too few rows carry the target) found no fit,
                // which counts; a target never fitted lost nothing.
                None => {
                    if self.fitted[j] {
                        self.solve_failures += 1;
                    }
                    // The mark of a fit withheld ([`singular`]), taken off
                    // where the rows left determine none at all.
                    if fit.ill {
                        self.beta[j].fill(f64::NAN);
                    } else if self.beta[j].iter().any(|b| b.is_nan()) {
                        self.beta[j].fill(0.0);
                    }
                    self.fitted[j] = false;
                }
            }
        }
    }

    /// Target `j`'s features' moments at the raw weights take the row, of
    /// weight `w`, `W` the target's weight with the row's in it: `f = w/W`,
    /// beside an intercept `d = x − m`, `s' = (1 − f)(s + f d²)`, `m' = m +
    /// f d`; without one `q' = q + f (x² − q)`. Written as the side-weighted
    /// recursion's diagonal is ([`Self::learn`]), so at `τ = 1/2`, where
    /// every side weighs 1/2 and `S = W/2`, the two are the same numbers.
    fn learn_moments(&mut self, j: usize, w: f64) {
        let Some(mom) = self.raw_moments.get_mut(j) else {
            return;
        };
        let total = self.w_target[j];
        if !(w > 0.0 && total > 0.0) {
            return;
        }
        let f = w / total;
        let nf = self.cfg.n_features;
        let off = usize::from(self.cfg.fit_intercept);
        let x = &self.work.x[off..];
        if self.cfg.fit_intercept {
            let (mean, spread) = mom.split_at_mut(nf);
            for ((m, s), xi) in mean.iter_mut().zip(spread.iter_mut()).zip(x) {
                let d = xi - *m;
                *s = (1.0 - f) * (*s + f * d * d);
                *m += f * (xi - *m);
            }
        } else {
            for (q, xi) in mom.iter_mut().zip(x) {
                *q += f * (xi * xi - *q);
            }
        }
    }

    /// Target `j`'s one-pass update at the asymmetric weight `c = w a`
    /// (the module docs): with an intercept the means and the centred
    /// moments by Welford's recursion, `d = x − m`, `e = y − ȳ`, `m' = m + f
    /// d`, `ȳ' = ȳ + f e`, `C' = (1 − f)(C + f d d')`, `c' = (1 − f)(c + f d
    /// e)`; without one the mean-form `G' = G + f (x x' − G)`, `c' = c + f
    /// (x y − c)`.
    fn learn(&mut self, j: usize, y: f64, c: f64, lam: f64) {
        let k = self.cfg.k_total();
        let s = lam * self.s[j] + c;
        self.s[j] = s;
        if c == 0.0 || s <= 0.0 {
            return;
        }
        let f = c / s;
        let x = &self.work.x;
        let g = &mut self.gram[j];
        let cr = &mut self.cross[j];
        if self.cfg.fit_intercept {
            // `g[at(i, 0)]` is feature `i`'s mean, `g[at(i, m)]` (`i, m ≥
            // 1`) the centred co-moment, `cr[0]` the target's mean and
            // `cr[i]` the centred cross-moment; `g[0]` is 1.
            let e = y - cr[0];
            for i in 1..k {
                let di = x[i] - g[at(i, 0)];
                for m in 1..=i {
                    let dm = x[m] - g[at(m, 0)];
                    let at_im = at(i, m);
                    g[at_im] = (1.0 - f) * (g[at_im] + f * di * dm);
                }
                cr[i] = (1.0 - f) * (cr[i] + f * di * e);
            }
            for (i, xi) in x.iter().enumerate().skip(1) {
                let at_i0 = at(i, 0);
                g[at_i0] += f * (xi - g[at_i0]);
            }
            g[0] = 1.0;
            cr[0] += f * e;
        } else {
            for i in 0..k {
                for (m, xm) in x.iter().enumerate().take(i + 1) {
                    let at_im = at(i, m);
                    g[at_im] += f * (x[i] * xm - g[at_im]);
                }
            }
            for (ci, xi) in cr.iter_mut().zip(x) {
                *ci += f * (xi * y - *ci);
            }
        }
        self.rows[j] += 1;
        // Under a cadence the solve waits for the row it comes due on
        // (`Self::solve_due`); a target with no fit yet solves at once.
        match self.schedule.as_mut() {
            Some(sc) if self.fitted[j] => sc.stale[j] = true,
            _ => self.solve(j),
        }
    }

    /// Target `j`'s fit from its sums, `β = (G + r (W/S) D)⁻¹ c`, `W` its
    /// rows' raw weight and `D` the slopes' diagonal of their features'
    /// spreads at those raw weights ([`Self::learn_moments`]), as the
    /// refit and the batch definition read them: with an intercept the
    /// slopes solve the centred system `(C + r (W/S) D) β_s = c` and the
    /// intercept is `ȳ − m'β_s`; without one `D` reads the mean squares. In
    /// sums form that is `S C + r W D`, the penalty `r W s_i` of the module
    /// docs. From its first row under a ridge and
    /// once it has a row per coefficient without one; where the system is
    /// not positive definite it is judged ([`Self::solve_past_floor`]), and
    /// where it holds too few rows -- a history forgotten to its last -- the
    /// fit before stands.
    fn solve(&mut self, j: usize) {
        let k = self.cfg.k_total();
        let ridge = self.cfg.ridge;
        if ridge == 0.0 && self.rows[j] < k as u64 {
            return;
        }
        let pen = if ridge > 0.0 && self.s[j] > 0.0 {
            ridge * self.w_target[j] / self.s[j]
        } else {
            0.0
        };
        let (g, c) = (&self.gram[j], &self.cross[j]);
        let Work { l, d, a, b, .. } = &mut self.work;
        if self.cfg.fit_intercept {
            let q = k - 1;
            if q == 0 {
                self.beta[j][0] = c[0];
                self.fitted[j] = true;
                return;
            }
            a.clear();
            a.resize(q * (q + 1) / 2, 0.0);
            for i in 0..q {
                for m in 0..=i {
                    a[at(i, m)] = g[at(i + 1, m + 1)];
                }
                if pen > 0.0 {
                    a[at(i, i)] += pen
                        * self
                            .raw_moments
                            .get(j)
                            .map_or(1.0, |r| penalty_scale(r[q + i]));
                }
            }
            b.clear();
            b.extend_from_slice(&c[1..]);
            if chol_solve_floor::<true>(a, b, q, l, d) && holds_a_digit(a, l, q) {
                let level = c[0] - (0..q).map(|i| g[at(i + 1, 0)] * d[i]).sum::<f64>();
                if level.is_finite() {
                    let beta = &mut self.beta[j];
                    beta[0] = level;
                    beta[1..].copy_from_slice(d);
                    self.fitted[j] = true;
                }
            } else {
                self.solve_past_floor(j);
            }
        } else {
            a.clear();
            a.extend_from_slice(g);
            if pen > 0.0 {
                for i in 0..k {
                    a[at(i, i)] +=
                        pen * self.raw_moments.get(j).map_or(1.0, |r| penalty_scale(r[i]));
                }
            }
            if chol_solve(a, c, k, l, d) && holds_a_digit(a, l, k) {
                self.beta[j].copy_from_slice(d);
                self.fitted[j] = true;
            } else {
                b.clear();
                b.extend_from_slice(c);
                self.solve_past_floor(j);
            }
        }
    }

    /// Target `j`'s first rows fitted exactly, and its sums rebuilt at the
    /// converged sides (the module docs). Under adaptive refit (`due`), a
    /// try at a doubling commits where the leverage and Kish criteria hold
    /// and its replay passes, never at the first try; a try that does not
    /// commit installs its fit and sums all the same, so the rows until the
    /// next try are the one pass's from it, which its replay reads. At the
    /// room a buffer whose replay has not passed slides (*The replay and the
    /// slide*); where it passed, or no fit converged, the room commits.
    fn run_refit(&mut self, j: usize, due: Option<RefitDue>) {
        let tau = self.cfg.expectile;
        // Read before the check starts the count again.
        let plateau_kept = crate::refit_rule::plateaued(self.refit[j].kept, self.refit[j].kept_mid);
        self.load_fit(j);
        let sliding = self.refit[j].frozen > 0;
        let p = self.cfg.k_total();
        let warm = (self.fitted[j] || sliding).then(|| self.beta[j].clone());
        let got = self.work.fit.refit(p, tau, warm.as_deref());
        if let Some(due) = due {
            let mut replay = f64::INFINITY;
            if due.doubling {
                let (committed, read) = self.adaptive_check(j, got.as_ref(), plateau_kept);
                if committed {
                    return;
                }
                replay = read;
            }
            if !due.room {
                return;
            }
            if !due.doubling && self.refit[j].replayed {
                replay = 0.0;
            }
            if replay > crate::refit_rule::REPLAY_CUT {
                self.reached_room(j);
                if let Some(g) = got.as_ref().filter(|g| g.converged) {
                    let b = g.beta.clone();
                    self.slide(j, &b);
                    return;
                }
            }
        }
        let r = &mut self.refit[j];
        r.free();
        r.done = true;
        let Some(got) = got else {
            r.failed = true;
            self.solve_failures += 1;
            return;
        };
        r.passes = got.passes;
        if !got.converged {
            self.solve_failures += 1;
        }
        let (s_sum, g, c) = sums_at(&self.work.fit, &got.beta, p, tau);
        self.s[j] = s_sum;
        self.gram[j] = g;
        self.cross[j] = c;
        // The raw moments rebuilt from the rows too, as the refit's penalty
        // read them: the running ones' rounding, or a seeded state's moments
        // ([`OnlineModel::restore`]), give way to the rows'.
        if let Some(mom) = self.raw_moments.get_mut(j) {
            self.work.fit.moments_into(p, mom);
        }
        self.beta[j] = got.beta;
        self.fitted[j] = true;
        // The refit's fit is its rebuilt sums' own: nothing for a cadence's
        // next solve to bring up to date.
        if let Some(sc) = self.schedule.as_mut() {
            sc.stale[j] = false;
        }
    }

    /// The refit's scratch takes target `j`'s rows held and its frozen sums.
    fn load_fit(&mut self, j: usize) {
        let nf = self.cfg.n_features;
        let icpt = self.cfg.fit_intercept;
        let fit = &mut self.work.fit;
        fit.ridge = self.cfg.ridge;
        fit.icpt = icpt;
        fit.raw = !self.cfg.standardize;
        fit.clear();
        let decay = self.refit[j].decay;
        for row in self.refit[j].rows.chunks_exact(nf + 2) {
            if icpt {
                fit.z.push(1.0);
            }
            fit.z.extend_from_slice(&row[..nf]);
            fit.y.push(row[nf]);
            fit.v.push(row[nf + 1] * decay);
        }
        fit.frozen_g.extend_from_slice(&self.refit[j].frozen_gram);
        fit.frozen_c.extend_from_slice(&self.refit[j].frozen_cross);
    }

    /// An adaptive try at a doubling (the module docs): whether it
    /// committed, and its replay. Its fit and sums are installed wherever it
    /// converged.
    fn adaptive_check(
        &mut self,
        j: usize,
        got: Option<&Refitted>,
        plateau_kept: bool,
    ) -> (bool, f64) {
        let (p, tau) = (self.cfg.k_total(), self.cfg.expectile);
        let r = &mut self.refit[j];
        let had_check = r.tried > 0;
        let sliding = r.frozen > 0;
        r.tried = r.learned;
        r.kept = 1.0;
        r.kept_mid = 1.0;
        r.replayed = false;
        let Some(got) = got.filter(|g| g.converged) else {
            return (false, f64::INFINITY);
        };
        let fit = &self.work.fit;
        // Under a decay, the rows of the last try faded to the plateau: the
        // one pass since has all but forgotten that try's fit, so its replay
        // reads the one pass's own lag, which no later commit changes
        // ([`crate::refit_rule::plateaued`]).
        let plateau = had_check && plateau_kept;
        // The leverages were read before the room filled: at the room only
        // the replay and the plateau decide.
        let settled = if sliding {
            true
        } else {
            let Some(check) = leverage_check(fit, &got.beta, p, tau) else {
                return (false, f64::INFINITY);
            };
            check.settled(fit.n()) || plateau
        };
        let replay = if had_check {
            replay_of(fit, &self.beta[j], &got.beta, p, tau)
        } else {
            f64::INFINITY
        };
        #[cfg(test)]
        let replay = if self.work.replay_refused {
            f64::INFINITY
        } else {
            replay
        };
        #[cfg(test)]
        let replayed = replay <= crate::refit_rule::REPLAY_CUT || plateau || self.work.replay_off;
        #[cfg(not(test))]
        let replayed = replay <= crate::refit_rule::REPLAY_CUT || plateau;
        let (s_sum, g, c) = sums_at(fit, &got.beta, p, tau);
        // The check's fit and sums, whether or not it commits.
        self.s[j] = s_sum;
        self.gram[j] = g;
        self.cross[j] = c;
        if let Some(mom) = self.raw_moments.get_mut(j) {
            fit.moments_into(p, mom);
        }
        self.beta[j] = got.beta.clone();
        self.fitted[j] = true;
        let commit = settled && replayed;
        let r = &mut self.refit[j];
        if commit {
            r.free();
            r.done = true;
            r.passes = got.passes;
        } else {
            r.replayed = replayed;
        }
        (commit, replay)
    }

    /// The buffer at the room with the replay not passed: latched once, and
    /// said once by the bank ([`Expectile::take_room_notice`]).
    fn reached_room(&mut self, j: usize) {
        let r = &mut self.refit[j];
        if !r.at_room {
            r.at_room = true;
            if self.room_notice.is_none() {
                self.room_notice = Some(j);
            }
        }
    }

    /// The slide: the buffer's oldest [`crate::refit_rule::slide_block`]
    /// rows frozen at the sides of the try's fit `b`, their sums added to
    /// the frozen ones, and freed. The fit and sums are not moved: they run
    /// on from the last doubling's, which the next doubling's replay reads.
    fn slide(&mut self, j: usize, b: &[f64]) {
        let (nf, p, tau) = (self.cfg.n_features, self.cfg.k_total(), self.cfg.expectile);
        let icpt = self.cfg.fit_intercept;
        let block = crate::refit_rule::slide_block(self.cfg.adaptive_cap_rows());
        let r = &mut self.refit[j];
        let width = nf + 2;
        let n = (block as usize).min(r.rows.len() / width);
        if r.frozen == 0 {
            r.frozen_gram = vec![0.0; p * (p + 1) / 2];
            r.frozen_cross = vec![0.0; p + 2];
        }
        let mut z = vec![1.0; p];
        let off = usize::from(icpt);
        let decay = r.decay;
        for row in r.rows[..n * width].chunks_exact(width) {
            z[off..].copy_from_slice(&row[..nf]);
            let (y, v) = (row[nf], row[nf + 1] * decay);
            let c = v * side_weight(y - dot(&z, b), tau);
            for t in 0..p {
                for u in 0..=t {
                    r.frozen_gram[at(t, u)] += c * z[t] * z[u];
                }
                r.frozen_cross[t] += c * z[t] * y;
            }
            r.frozen_cross[p] += c * y * y;
            r.frozen_cross[p + 1] += c;
        }
        r.rows.drain(..n * width);
        if r.rows.is_empty() {
            r.decay = 1.0;
        }
        r.frozen += n as u32;
    }

    /// The first target whose adaptive refit reached the room its
    /// `max_state_bytes` gives it while its replay had not passed (the
    /// module docs), once: said by the bank as a notice.
    pub fn take_room_notice(&mut self) -> Option<usize> {
        self.room_notice.take()
    }

    /// Whether the default floor reads Kish's size ([`Self::kish`]).
    #[inline]
    fn kish_on(&self) -> bool {
        self.kish_window || self.kish.is_on()
    }

    /// Target `j`'s Kish size, of the window's rows under a window, where
    /// the floor reads it; `None` where it reads the weight.
    #[inline]
    fn kish_of(&self, j: usize, weight: f64) -> Option<f64> {
        match &self.window {
            Some(w) if self.kish_window => Some(w.kish(self.cfg.n_targets, Some(j))),
            None if self.kish.is_on() => Some(self.kish.count(j, weight)),
            _ => None,
        }
    }

    /// Whether target `j`, of weight `weight` (the window's rows' under a
    /// window), meets `floor`: by its Kish size where the default floor
    /// reads it, else by its weight.
    #[inline]
    fn floor_met(&self, j: usize, weight: f64, floor: f64) -> bool {
        match self.kish_of(j, weight) {
            Some(n) => crate::sqsum::kish_meets(n, floor),
            None => weight >= floor,
        }
    }

    /// Each target's weight, the window's rows' under a window, into
    /// `out`: what `min_weight` is checked against.
    fn weights_into(&self, out: &mut Vec<f64>) {
        let m = self.cfg.n_targets;
        out.clear();
        match &self.window {
            Some(w) => out.extend((0..m).map(|j| w.weight(m, Some(j)))),
            None => out.extend_from_slice(&self.w_target),
        }
    }

    /// The row's reading: each target's prediction at the fit as it stands,
    /// gated on `weights`, the targets' weights before the row's own clock
    /// step (a clock window's of the rows left at the row, as `n_eff` is:
    /// hard rule 8), which the step reports beside `n_eff`.
    fn read_into(&self, x: &[f64], floor: f64, n_eff: f64, weights: &[f64], out: &mut Step) {
        out.pred.clear();
        for (j, &weight) in weights.iter().enumerate() {
            out.pred.push(self.read(j, x, weight, floor));
        }
        if (weights.iter().enumerate())
            .any(|(j, &w)| self.withheld_fit(j) && self.floor_met(j, w, floor))
        {
            out.withhold(crate::Reason::IllConditioned);
        }
        out.n_eff = n_eff;
        out.extra = None;
        out.target_n_eff.clear();
        out.target_n_eff.extend_from_slice(weights);
        out.target_kish.clear();
        if self.kish_on() {
            out.target_kish.extend(
                weights
                    .iter()
                    .enumerate()
                    .map(|(j, &w)| self.kish_of(j, w).unwrap_or(0.0)),
            );
        }
    }

    /// What a row `d_clock` after the last stepped reads: under a clock
    /// window whose oldest row has left by then, the fit of the rows left,
    /// on a copy; else the fit as it stands.
    fn read_ahead(&self, x: &[f64], d_clock: f64, key: Stamp, floor: f64, out: &mut Step) {
        let mut weights = Vec::new();
        if self.oldest_has_left(key) {
            let mut at = self.clone();
            at.ensure_work();
            at.trim(key);
            // Under a cadence the fit stays the last solve's.
            if at.schedule.is_none() {
                at.refit_window();
            }
            at.weights_into(&mut weights);
            at.read_into(x, floor, at.n_eff(), &weights, out);
            return;
        }
        let _ = d_clock;
        self.weights_into(&mut weights);
        self.read_into(x, floor, self.n_eff(), &weights, out);
    }

    /// [`OnlineModel::predict`] for a row whose place on the clock the
    /// caller knows, `stamp`, as [`OnlineModel::stamp_next`] hands a
    /// step's, on every clock (the row clock's stamp is the stream's row
    /// number). Without a clock window the stamp is not read.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        self.predict_with_floor_at(x, d_clock, stamp, self.cfg.min_weight)
    }

    /// [`OnlineModel::predict_with_floor`] for a row whose place on the
    /// clock the caller knows, `stamp`.
    pub fn predict_with_floor_at(&self, x: &[f64], d_clock: f64, stamp: Stamp, floor: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_ahead(x, d_clock, stamp, floor, &mut out);
        out
    }

    /// Drop the next row's handed stamp, on a row refused at the cap.
    fn discard_next(&mut self) {
        self.clock.place.discard_next();
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.discard_next();
        }
    }

    /// Under a `solve_every` cadence, after a row with weight is learned:
    /// a solve when one is due -- `solve_every` clock units or
    /// `max_rows_between_solves` rows with weight since the last, or in the
    /// cadence's first period the weight learned since the last reaching
    /// [`crate::DEFAULT_SOLVE_SHARE`] of `held`, the weight the fit holds
    /// ([`crate::since::FirstPeriod`]) -- of every target that learned a
    /// row since its last (under a window, the window's refit). A window's
    /// target with no fit yet is refit on each row it is present on until
    /// it has one, as the one pass solves such a target at once
    /// ([`Self::learn`]).
    fn run_cadence(&mut self, held: f64, y: &[Option<f64>]) {
        let Some(sc) = self.schedule.as_mut() else {
            return;
        };
        let every = self.cfg.solve_every.unwrap_or(0.0);
        let explicit = crate::since::clock_due(&sc.since, every) || sc.rows >= self.cfg.row_cap();
        let first = sc.first_period;
        let due = explicit || (first && sc.weight >= crate::DEFAULT_SOLVE_SHARE * held);
        if due {
            // A solve inside the first period keeps the cadence's own clock
            // and row count where they were; the one that ends it starts them.
            let period = crate::since::FirstPeriod::keep(first && !explicit, &sc.since, sc.rows);
            sc.restart();
            sc.first_period &= !(first && explicit);
            period.put_back(&mut sc.since, &mut sc.rows);
            let stale = std::mem::replace(&mut sc.stale, vec![false; self.cfg.n_targets]);
            if self.window.is_some() {
                self.refit_window();
            } else {
                for (j, _) in stale.iter().enumerate().filter(|(_, s)| **s) {
                    self.solve(j);
                }
            }
        } else if self.window.is_some() {
            let fresh: Vec<bool> = (0..self.cfg.n_targets)
                .map(|j| !self.fitted[j] && y.get(j).is_some_and(Option::is_some))
                .collect();
            if fresh.iter().any(|&f| f) {
                self.refit_window_of(Some(&fresh));
            }
        }
    }

    fn step_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let key = self.clock.place.peek(d_clock);
        let handed = self
            .clock
            .place
            .handed()
            .map(|s| (s, std::mem::take(&mut self.next_on_rows)));
        let floor = self.cfg.min_weight;
        // Once past the cap no row mutates any field, clock included.
        if self.over.is_some() {
            self.discard_next();
            self.read_ahead(x, d_clock, key, floor, out);
            return;
        }
        // A row of weight 0 counts in no clock (hard rule 9): read as any
        // row is, from the last row that counted, and nothing kept of it but
        // the clock it stepped over.
        if weight <= 0.0 {
            self.read_ahead(x, d_clock, key, floor, out);
            match self.clock.seen {
                Seen::Counted => {
                    self.clock.skipped = true;
                    self.clock.carry += d_clock;
                }
                _ => self.clock.seen = Seen::OnlyZero,
            }
            self.clock.place.step(d_clock);
            // The cadence's clock moves on; a solve due here waits for the
            // next row with weight, which is no row of the cap.
            if let Some(sc) = self.schedule.as_mut() {
                sc.since.step(d_clock);
            }
            return;
        }
        // Check a clock window's or clock refit's byte cap atomically before
        // advancing `self.clock`, trimming expired rows, or mutating any target.
        if let Some(span) = self.cfg.window_clock {
            let expired = self.window.as_ref().map_or(0, |w| {
                w.stamp
                    .iter()
                    .take_while(|&&s| self.cfg.closed.has_left(key, s, span))
                    .count()
            });
            let bytes = Self::clock_state_bytes(
                self.cfg.n_features,
                self.cfg.n_targets,
                self.cfg.fit_intercept,
                self.window_rows() - expired + 1,
            );
            let cap = self.cfg.cap();
            if !self.held_cap().admit(bytes, cap) {
                self.discard_next();
                self.read_ahead(x, d_clock, key, floor, out);
                return;
            }
        } else if self.cfg.refit_clock.is_some() {
            let joining = self
                .refit
                .iter()
                .zip(y)
                .filter(|(r, t)| !r.done && t.is_some())
                .count();
            let (bytes, cap) = (self.refit_clock_bytes(joining), self.cfg.cap());
            if !self.held_cap().admit(bytes, cap) {
                self.discard_next();
                self.read_into(x, floor, self.n_eff(), &self.w_target, out);
                return;
            }
        }
        let gap = match self.clock.seen {
            Seen::Counted => self.gap(d_clock, handed),
            Seen::OnlyZero => 0.0,
            Seen::Nothing => d_clock,
        };
        self.clock.seen = Seen::Counted;
        self.clock.skipped = false;
        self.clock.carry = 0.0;
        self.clock.place.step(d_clock);
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.step(d_clock);
            sc.rows = sc.rows.saturating_add(1);
            sc.weight += weight;
        }
        if let Some((s, rows)) = handed {
            self.clock.last = (!rows).then_some(s);
        }
        let lam = self.cfg.decay.factor(gap);
        let n_eff = self.n_eff();
        let (m, nf) = (self.cfg.n_targets, self.cfg.n_features);
        let off = usize::from(self.cfg.fit_intercept);
        self.ensure_work();
        self.work.x[off..].copy_from_slice(x);
        if self.window.is_some() {
            // The rows out of a clock window by now leave before the row is
            // read, and the fit of what is left is the one it reads, gated
            // on the weight of the rows left, as `n_eff` reports it (hard
            // rule 8: the weight a row reports and gates on is that of the
            // rows its fit is read from; review 584, M16-5).
            // Under a cadence the fit stays the last solve's, as the window
            // stood then, until the next solve (`ewridge`'s hard window).
            if self.cfg.window_clock.is_some() && self.trim(key) && self.schedule.is_none() {
                self.refit_window();
            }
            let n_eff = self.n_eff();
            let mut weights = std::mem::take(&mut self.work.weights);
            self.weights_into(&mut weights);
            self.read_into(x, floor, n_eff, &weights, out);
            self.work.weights = weights;
            let w = self.window.as_mut().expect("windowed");
            // In stamp order: a row learned after younger ones (PLAN 670)
            // goes among them, and leaves the window by its own time.
            let at = if self.cfg.window_clock.is_some() {
                crate::window::stamp_slot(&w.stamp, key)
            } else {
                w.rows()
            };
            crate::window::insert_run(&mut w.x, at * nf, x.iter().copied());
            let ys = y.iter().take(m);
            crate::window::insert_run(&mut w.y, at * m, ys.clone().map(|t| t.unwrap_or(0.0)));
            crate::window::insert_run(&mut w.present, at * m, ys.map(Option::is_some));
            crate::window::insert_run(&mut w.w, at, [weight]);
            if self.cfg.window_clock.is_some() {
                crate::window::insert_run(&mut w.stamp, at, [key]);
            } else if let Some(cap) = self.cfg.window_rows
                && w.rows() > cap
            {
                w.pop_front(nf, m);
            }
            if self.schedule.is_some() {
                let held = self.window.as_ref().map_or(0.0, |w| w.weight(m, None));
                self.run_cadence(held, y);
            } else {
                self.refit_window();
            }
            if self.cfg.window_clock.is_some() {
                let (bytes, cap) = (self.clock_bytes_with(0), self.cfg.cap());
                self.held_cap().note(bytes, cap);
            }
            return;
        }
        self.read_into(x, floor, n_eff, &self.w_target, out);
        let tau = self.cfg.expectile;
        let p = self.cfg.k_total();
        // The targets' weights first: a solve reads its rows' weight `W`
        // with this row's in it, as `S` has it.
        crate::model::age_target_weights(&mut self.w_target, |j| y[j].is_some(), lam, weight);
        if self.kish.is_on() {
            self.kish.age(|j| y[j].is_some(), lam, weight);
        }
        self.work.newest.clear();
        self.work.newest.resize(m, weight * tau.max(1.0 - tau));
        let adaptive = self.cfg.adaptive_refit;
        for (j, &yj) in y.iter().enumerate().take(m) {
            let Some(t) = yj else {
                // The sums age with the clock, whether or not the row
                // carries the target.
                self.s[j] *= lam;
                if let Some(r) = self.refit.get_mut(j).filter(|r| !r.done) {
                    r.age_weights(lam, nf + 2);
                    if adaptive {
                        r.age_kept(lam);
                        r.age_frozen(lam);
                    }
                }
                continue;
            };
            // The side at the fit before the row, unmasked by `min_weight`.
            let a = if self.fitted[j] || self.withheld_fit(j) {
                side_weight(t - dot_aug(&self.beta[j], x, self.cfg.fit_intercept), tau)
            } else {
                0.5
            };
            self.work.newest[j] = weight * a;
            self.learn_moments(j, weight);
            self.learn(j, t, weight * a, lam);
            if let Some(r) = self.refit.get_mut(j).filter(|r| !r.done) {
                r.age_weights(lam, nf + 2);
                if adaptive {
                    r.age_kept(lam);
                    r.age_frozen(lam);
                }
                let sw = r.scaled_weight(weight, nf + 2);
                r.rows.extend_from_slice(x);
                r.rows.push(t);
                r.rows.push(sw);
                r.learned = r.learned.saturating_add(1);
                let (due, adaptive_check) = if self.cfg.adaptive_refit {
                    // A try at each doubling of the learned rows, and one
                    // where the buffer fills the room (the module docs).
                    let next_due = if r.tried == 0 {
                        crate::refit_rule::first_check(p, u32::MAX)
                    } else {
                        crate::refit_rule::next_check(r.tried, u32::MAX)
                    };
                    let doubling = r.learned >= next_due;
                    let frozen =
                        crate::refit_rule::frozen_rows(r.frozen, p * (p + 3) / 2 + 2, nf + 2);
                    let room = r.held().saturating_add(frozen) >= self.cfg.adaptive_cap_rows();
                    (doubling || room, Some(RefitDue { doubling, room }))
                } else {
                    let d = match self.cfg.refit_clock {
                        Some(span) => {
                            let first = *r.first.get_or_insert(key);
                            r.learned as usize >= p.max(1)
                                && crate::clock_span::span_reached(key, first, span)
                        }
                        None => r.learned >= self.cfg.refit_rows,
                    };
                    (d, None)
                };
                if due {
                    self.run_refit(j, adaptive_check);
                }
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        if self.schedule.is_some() {
            self.run_cadence(self.w_sum, y);
        }
        if self.cfg.refit_clock.is_some() {
            let (bytes, cap) = (self.refit_clock_bytes(0), self.cfg.cap());
            self.held_cap().note(bytes, cap);
        }
    }
}

impl OnlineModel for Expectile {
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        // [`Self::target_weights`], into the caller's buffer.
        self.weights_into(out);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish_on()
    }

    /// Under a window the size is read from the rows held; without one the
    /// sums start from the weights held, read as counts.
    fn set_min_weight_kish(&mut self, on: bool) {
        if self.window.is_some() {
            self.kish_window = on;
        } else {
            self.kish.set_on(on, &self.w_target);
        }
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.kish_on() {
            return false;
        }
        let m = self.cfg.n_targets;
        out.extend((0..m).map(|j| {
            let w = match &self.window {
                Some(win) => win.weight(m, Some(j)),
                None => self.w_target[j],
            };
            self.kish_of(j, w).unwrap_or(0.0)
        }));
        true
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        self.step_row(x, y, d_clock, weight, out);
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        let key = self.clock.place.peek(d_clock);
        self.read_ahead(x, d_clock, key, self.cfg.min_weight, &mut out);
        out
    }

    /// A row's stamp decides the gap over rows of weight 0, and a clock
    /// window's edge.
    fn stamp_next(&mut self, stamp: Stamp) {
        self.clock.place.hand(stamp);
        self.next_on_rows = false;
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.stamp_next(stamp);
        }
    }

    /// On the row clock a row of weight 0 is no step of the decay's gap; a
    /// clock window keys its rows by the stamp, as on any clock. A solve
    /// cadence counts from a row before the first, as
    /// `max_rows_between_solves` does.
    fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        self.clock.place.hand(stamp);
        self.next_on_rows = true;
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.stamp_next_on_rows(stamp);
        }
    }

    /// An explicit `solve_every`'s first period also solves by the
    /// weight's share ([`crate::since::FirstPeriod`]), as `huber`'s does.
    fn set_first_period_by_share(&mut self, on: bool) {
        let every = self.cfg.solve_every.unwrap_or(0.0);
        if let Some(sc) = self.schedule.as_mut() {
            sc.first_period = on && crate::since::explicit_cadence(None, every);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        let (k, m, i) = (
            self.cfg.n_features,
            self.cfg.n_targets,
            self.cfg.fit_intercept,
        );
        if self.cfg.window_clock.is_some() {
            Some((
                Self::clock_state_bytes(k, m, i, self.window_rows()),
                self.cfg.cap(),
            ))
        } else if self.cfg.refit_clock.is_some() {
            Some((self.refit_clock_bytes(0), self.cfg.cap()))
        } else {
            None
        }
    }

    fn state_row_bytes(&self) -> Option<u64> {
        let (k, m, i) = (
            self.cfg.n_features,
            self.cfg.n_targets,
            self.cfg.fit_intercept,
        );
        if self.cfg.window_clock.is_some() {
            let n = self.window_rows();
            Some(
                Self::clock_state_bytes(k, m, i, n + 1)
                    .saturating_sub(Self::clock_state_bytes(k, m, i, n)),
            )
        } else if self.cfg.refit_clock.is_some() {
            Some(
                self.refit_clock_bytes(m)
                    .saturating_sub(self.refit_clock_bytes(0)),
            )
        } else {
            None
        }
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        if self.cfg.refit_clock.is_some() {
            return None;
        }
        self.cfg.window_clock.map(|span| crate::ClockSpanBound {
            span,
            span_ns: None,
            inclusive: self.cfg.closed == WindowClosed::Both,
            clears_on_gap: false,
        })
    }

    fn state(&self) -> State {
        State::new(ModelState::Expectile(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Expectile(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("expectile", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                let sums = if m.cfg.windowed() { 0 } else { n };
                // Schema 72's loader (PLAN 678): a state of 72 or earlier
                // read each slope's penalty from its feature's spread at the
                // sides' weights its sums hold, and keeps no moments at the
                // raw weights. It loads with them seeded from those sums --
                // each feature's side-weighted mean and spread, or its mean
                // square without an intercept -- so its penalty at the load
                // is the one it was saved with; from there the rows it learns
                // come in at their raw weights, and a refit still to run
                // rebuilds the moments from its rows.
                if s.schema_version < 73
                    && m.cfg.keeps_moments()
                    && m.raw_moments.is_empty()
                    && m.gram.len() == n
                    && m.gram.iter().all(|g| g.len() == k * (k + 1) / 2)
                {
                    let (icpt, nf) = (m.cfg.fit_intercept, m.cfg.n_features);
                    m.raw_moments = m
                        .gram
                        .iter()
                        .map(|g| {
                            if icpt {
                                (1..=nf)
                                    .map(|i| g[at(i, 0)])
                                    .chain((1..=nf).map(|i| g[at(i, i)]))
                                    .collect()
                            } else {
                                (0..nf).map(|i| g[at(i, i)]).collect()
                            }
                        })
                        .collect();
                }
                let width = m.cfg.n_features + 2;
                let shaped = m.w_target.len() == n
                    && m.kish.fits(n)
                    && (m.window.is_none() || !m.kish.is_on())
                    && m.s.len() == sums
                    && m.gram.len() == sums
                    && m.gram.iter().all(|g| g.len() == k * (k + 1) / 2)
                    && m.cross.len() == sums
                    && m.cross.iter().all(|c| c.len() == k)
                    && m.raw_moments.len() == if m.cfg.keeps_moments() { n } else { 0 }
                    && m.raw_moments.iter().all(|r| r.len() == m.cfg.moments_len())
                    && m.beta.len() == n
                    && m.beta.iter().all(|b| b.len() == k)
                    && m.fitted.len() == n
                    && m.rows.len() == n
                    && m.refit.len() == if m.cfg.refits() { n } else { 0 }
                    && m.refit.iter().all(|r| r.fits(width, &m.cfg))
                    // Only a span's buffers or a clock window can be stopped
                    // at the cap.
                    && (m.over.is_none()
                        || m.cfg.refit_clock.is_some()
                        || m.cfg.window_clock.is_some())
                    && match &m.schedule {
                        None => !m.cfg.scheduled(),
                        Some(sc) => m.cfg.scheduled() && sc.stale.len() == n,
                    }
                    && match (&m.window, m.cfg.windowed()) {
                        (None, false) => true,
                        (Some(w), true) => {
                            w.has_shape(m.cfg.n_features, n, m.cfg.window_clock.is_some())
                                && m.cfg.window_rows.is_none_or(|c| w.rows() <= c)
                        }
                        _ => false,
                    };
                if !shaped {
                    return Err(crate::model::damaged(
                        "expectile",
                        "its running sums have the wrong shape",
                    ));
                }
                // Weights and span/window caps (review 2026-11-23, STATE-3):
                // every weight is finite and at least 0 (window rows are
                // strictly positive; a refit row may decay to 0 on a long
                // gap), and a clock window or span refit with buffered rows
                // stays within `max_state_bytes`.
                let non_neg = |v: f64| v.is_finite() && v >= 0.0;
                // A spread or a mean square is at least 0, a mean finite.
                let nf = m.cfg.n_features;
                let means = if m.cfg.fit_intercept { nf } else { 0 };
                let weights_ok = non_neg(m.w_sum)
                    && m.raw_moments.iter().all(|r| {
                        r[..means].iter().all(|v| v.is_finite())
                            && r[means..].iter().copied().all(non_neg)
                    })
                    && m.w_target.iter().copied().all(non_neg)
                    && m.s.iter().copied().all(non_neg)
                    && non_neg(m.clock.carry)
                    && m.schedule.as_ref().is_none_or(|sc| non_neg(sc.weight))
                    && non_neg(m.clock.place.own())
                    && m.refit.iter().all(|r| {
                        r.rows
                            .chunks_exact(width)
                            .all(|row| non_neg(row[width - 1]))
                    })
                    && m.window
                        .as_ref()
                        .is_none_or(|w| w.w.iter().all(|&v| v.is_finite() && v > 0.0));
                if !weights_ok {
                    return Err(crate::model::damaged(
                        "expectile",
                        "its saved weights hold a value no stream writes",
                    ));
                }
                let cap = m.cfg.cap();
                if m.cfg.window_clock.is_some() {
                    let bytes = m.clock_bytes_with(0);
                    if bytes > cap {
                        return Err(crate::model::damaged(
                            "expectile",
                            format!("it holds {bytes} bytes, past max_state_bytes of {cap}"),
                        ));
                    }
                } else if m.cfg.refit_clock.is_some() && m.refit.iter().any(|r| !r.rows.is_empty())
                {
                    let bytes = m.refit_clock_bytes(0);
                    if bytes > cap {
                        return Err(crate::model::damaged(
                            "expectile",
                            format!("it holds {bytes} bytes, past max_state_bytes of {cap}"),
                        ));
                    }
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "expectile",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }
}
