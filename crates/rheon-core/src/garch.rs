//! The GARCH family: a conditional variance for each target, a zero-mean
//! return series, with its parameters estimated online by recursive
//! quasi-maximum likelihood after a start fitted by batch likelihood.
//!
//! **The processes** (`vol`), with `s_t` the variance of row `t`'s residual
//! `e_t` given the rows before it, `z_t = e_t/√s_t`:
//!
//! ```text
//! garch    s_t = ω + α e²_{t−1} + β s_{t−1}
//! gjr      s_t = ω + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1}
//! egarch   ln s_t = ω + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1}
//! figarch  s_t = ω/(1 − β) + Σ_{j=1..M} λ_j e²_{t−j}
//!          λ_1 = φ − β + d,  λ_j = β λ_{j−1} + δ_j − φ δ_{j−1},  δ_j = d Π_{i=2..j} (i − 1 − d)/i
//! ```
//!
//! **Inputs** (GARCH-X, `n_inputs` of them, the row's features): the
//! row's own `x_t`, known before its residual by the bank's contract,
//! enters its variance, each with a coefficient `π` after the process's
//! parameters:
//!
//! ```text
//! garch-X   s_t = ω + α e²_{t−1} + β s_{t−1} + π'x_t                   π ≥ 0, x_t ≥ 0
//! gjr-X     s_t = ω + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1} + π'x_t
//! egarch-X  ln s_t = ω + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1} + π'x_t
//! ```
//!
//! (`rugarch`'s `external.regressors`, which read the same row: the caller
//! lags an input measured the row before.) Under GARCH and GJR the variance
//! is positive by `π ≥ 0` with `x ≥ 0`, so a row with an input below 0 is
//! refused as a row with a feature that is not a number is: it reports
//! nothing and is learned at weight 0. EGARCH-X's `π` and input take any
//! sign. FIGARCH and variance targeting take no inputs.
//!
//! FIGARCH is the fractionally integrated GARCH(1,d,1) written as an
//! ARCH(∞) and cut at `M` lags (`truncation`, 1,000 by default, `arch`'s);
//! the untruncated weights sum to 1, so its long-run variance is set by the
//! tail mass the cut leaves, and `M` is part of the model. Each process's
//! lags before the first row are `arch`'s backcast `b`, the
//! `0.94^i`-weighted mean of the first 75 squared residuals: every `e²` and
//! `s` lag `b`, GJR's asymmetric term `b/2`, EGARCH's news terms 0.
//!
//! **The innovations** (`dist`): normal; Student's t, `ν > 2`; Hansen's
//! skewed t, `−1 < λ < 1`; each standardized to mean 0 and variance 1, as
//! `arch`'s `StudentsT` and `SkewStudent` are. The t takes `garch` and
//! `gjr`, the skewed t `garch` alone: under a skewed `z` GJR's persistence
//! is `α + γ E[z² 1(z < 0)] + β`, not the `α + γ/2 + β` a symmetric `z`
//! gives.
//!
//! **The estimator.** Row `t`'s log-likelihood is `l_t = log f(z_t) − ½ ln
//! s_t`; its score in the process's parameters is `g_t = ½ w_t ∂ln
//! s_t/∂θ`, with `w = z² − 1` for the normal and the t's bounded `w`
//! (`garch::dist`), and the sensitivity `∂ln s_t/∂θ` carried by its own
//! recursion at the current parameters (`garch::filter`). Each learned row
//! of weight `w_t` steps
//!
//! ```text
//! a_t = w_t / W_t,        W_t the weight learned so far, this row and the start's included
//! H  ← H + a_t (I_t − H)
//! θ  ← Proj_H(θ + a_t H⁻¹ g_t)
//! ```
//!
//! `a_t = 1/(n + n₀)` for unit weights after a start of `n₀` rows: the
//! recursive prediction-error method, whose estimate agrees with the batch
//! fit's to first order. `I_t` is the normal's expected information `½ ∂ln
//! s ∂ln sᵀ`, or for a t the outer product of the whole score, the shape's
//! included (BHHH). `Proj_H` projects onto the admissible set in `H`'s own
//! metric, `argmin (y − x)ᵀ H (y − x)`, a t's shape eliminated by the Schur
//! complement: a Newton step projected in the Euclidean metric is no ascent
//! where the bounds hold parameters the likelihood barely tells apart. The
//! set is `arch`'s with the persistence at most `1 − 10⁻⁴` and `ω` at least
//! `10⁻⁶` of the running mean square. A t's `ν` is stepped as `s = ln(ν −
//! 2)`, `ν − 2 ← (ν − 2) e^{Δs}`, so no step carries `ν` across 2, and held
//! to `arch`'s `[2.05, 300]`; `λ` to `[−0.99, 0.99]`.
//!
//! **EGARCH** has no sign constraints in `arch`, and its likelihood is
//! defined only where the inverted recursion is stable. Its guard
//! (`garch::guard`) keeps the filter that runs contracting: its steps and
//! its start are projected onto `0 ≤ α ≤ 1`, `|γ| ≤ 1` and `0 ≤ β ≤ 1 −
//! 10⁻⁴`; its variance is held at least `10⁻⁶` of the 0.94-weighted mean
//! `m` of `e²` and at most `hi = 10⁶ max(m, v̄)`, `v̄` the running mean
//! square, above which it grows as `hi (1 + ln(s/hi))`, in the returns' own
//! units; and the mean of `ln |β − (α |z| + γ z)/2|` over the standardized
//! residuals the filter has met, the recursion's Lyapunov exponent, read at
//! the parameters as they stand from 64 bins of `z`, is held below 0, a
//! step that would break it cut back along the step to where it holds.
//! That exponent is the condition; the news curve `α |z| + γ z` may dip
//! below 0 (`|γ| > α`), as in Nelson's model and `arch`'s. Where `arch`'s fit
//! lies in the box and its filter contracts, the two agree; the guard
//! carries no proof that the estimate it guards is consistent.
//!
//! **Variance targeting** (`variance_targeting`, `garch` with normal
//! innovations): `ω = v̄ (1 − α − β)`, `v̄` the running mean of `e²`, and
//! `(α, β)` stepped alone, the score Huber-clipped, `z² − 1 → (min(z², 4)
//! − κ)/m` with `κ` and `m` the running means of `min(z², 4)` and `z² 1[z²
//! < 4]`. It is a different estimand from the free fit's: `ω` is a moment
//! estimate, not a likelihood one, so it agrees with the batch targeted fit
//! to within a share of a standard error that does not shrink with the
//! rows, and it needs returns with a finite fourth moment. The clip is
//! used only here: centred on its own running mean it has mean 0 at every
//! level of the variance, so only the target identifies the level.
//!
//! **The start.** The first `warm_rows` rows learned (by default
//! [`default_garch_warm_rows`], 64 for the forms without inputs; at least
//! 1), or the rows of the first `warm_span` of the clock (up to and
//! including the first row at or past the span), are buffered and report
//! nothing (`below_warm_rows`); then the model's own optimizer (projected
//! Newton run to its rounding, `garch::optim`) fits them by the form's
//! likelihood from a small grid, and the buffer is replayed at the fit to
//! build `H` and the running means. Steps run from the next row. The buffer
//! is `16 + 8q` bytes a row; after the start it is gone.
//!
//! **A start reports only a process its rows identify.** With no
//! conditional variance to find, the likelihood is flat along a ridge (`β`
//! is not identified once `α` is 0) and the fit is noise. So the fit is
//! withheld (`not_identified`) unless:
//!
//! - its likelihood-ratio statistic against constant variance, `2 (f − f₀)
//!   Σw/Σw²` (`f₀` the normal's at the mean square, or the t's with its
//!   shape fitted and held to the same optimum rule as the fit; the
//!   weights at Kish's count, so scaling them changes nothing), divided under
//!   Gaussian QML (`dist = "normal"`) by `max(c_z, c_satt)` where
//!   `c_z = max(1, (κ̂_z − 1) / 2)` is the kurtosis factor of the fitted
//!   standardized residuals `ẑ² = y² / s` and `c_satt = max(1, tr(M²) / tr(M))`
//!   is the Kent (1982) / Satterthwaite (1946) QML factor on the tested
//!   dynamics parameters (`M = (H⁻¹)_{ψψ}⁻¹ (H⁻¹ J H⁻¹)_{ψψ}`; Bollerslev
//!   and Wooldridge 1992; `dist = "t"` and `"skewt"` carry the tail in their
//!   likelihood and keep the factor `1`), reaches χ²
//!   for the degrees of freedom the process adds to one constant variance
//!   (2 for GARCH(1,1), free or targeted, `α = β = 0`; 3 for GJR and EGARCH,
//!   `α = γ = β = 0`, and FIGARCH, whose `d = 0` and `φ = β` are two
//!   equations but leave its four parameters one variance, `ω/(1 − β)`;
//!   and one more for each input, `π = 0`) at the try's share of the level
//!   0.001 spent over all the start's tries: `0.001 / (j (j + 1))` at the
//!   `j`-th, so the chance a stream with no process ever starts stays near
//!   0.001 even under heavy tails (at most three times the stated level down
//!   to Student's t with 3 degrees of freedom), where a fixed level a try
//!   would make it near certain. For GARCH(1,1) the cut is 15.2 at the first
//!   try, 17.4 at the second, 23.2 at the tenth;
//! - its parameters are localized by the asymptotic standard errors of
//!   the start's expected information at Kish's count, multiplied under
//!   Gaussian QML (`dist = "normal"`) by `√c_z` with `c_z = max(1,
//!   (κ̂_z − 1) / 2)` from the fitted standardized residuals `ẑ² = y² / s`
//!   (matching `arch`'s robust covariance asymptotically under conditionally
//!   i.i.d. innovations; for a t, the
//!   t's exact block; for a skewed t's `λ`, the outer product of its
//!   scores): each dimensionless dynamics parameter within `1 / (2
//!   Φ⁻¹(0.9995)) ≈ 0.152` times its domain's width, so a two-sided 99.9%
//!   interval cannot span the domain (GARCH's `α` and `β`, GJR's `α`, `γ`,
//!   `β`, EGARCH's `α`, `γ/2`, `β`, FIGARCH's `d` -- at `φ = β`, where the
//!   rows leave one direction of `(ω, φ, β)` untold, with that direction
//!   left out (`fit::figarch_d_se`) --, a t's `2/ν`, a skewed
//!   t's `λ/2`); and without inputs, the rates the handoff to the online
//!   steps needs told from 0 relative to their size: `ω` (`SE(ω)/ω ≤ 1 /
//!   Φ⁻¹(0.90)`), the shock feedback (`α`, GJR's `α + γ/2`; `≤ 1 /
//!   Φ⁻¹(0.99)`) and the mean reversion `1 − P` (`≤ 2`); FIGARCH's `ω`
//!   likewise, and under targeting the target's own long-run error. The
//!   default start (no `warm_rows`, no `warm_span`) holds the dynamics to
//!   half that width, a t's shape to a third, `ω` and the feedback to half
//!   their cuts, `1 − P` (and EGARCH's `1 − β` and `α`) to `1 /
//!   Φ⁻¹(0.975)`: from a short start the online steps did not recover what
//!   the batch fit would have found (measured against `arch` at 10,000 and
//!   100,000 rows, the one-level cuts left the online estimate two to
//!   seven times as far from the batch fit). A bound the set holds at every
//!   step is no hypothesis the rows must reject, and is not tested: on the
//!   persistence margin `1 − 10⁻⁴` no number of rows tells `1 − P` from 0,
//!   and the repo's BTCUSDT one-minute returns, whose optimum sits there,
//!   waited for good; `ω` on its floor likewise. Off the margin, the
//!   default's test of `1 − P` waits long on a persistent series (at
//!   persistence 0.999, past the 16,372 rows its cap holds for one target),
//!   which an explicit `warm_rows` does not;
//! - with inputs, the start's information in the variance equation's
//!   parameters, scaled to a unit diagonal, passes the relative pivot rule:
//!   no pivot of its Cholesky factorization at or under `10⁻¹⁰` of its
//!   largest diagonal entry (`fit::PIVOT_FLOOR`), as the library's other
//!   definite solves read a system. An input constant over the start is
//!   `ω` again, and two inputs that move together are one. `π = 0`, where
//!   an input that explains nothing sits, is no bound that makes a start
//!   wait.
//!
//! A fit is stepped from only at its optimum: the gain its Newton step
//! predicts inside the process's set, `gᵀd − ½ dᵀ M d` for the step `d`
//! projected onto the set in `M`'s metric (`½ gᵀ M⁻¹ g` where it stays
//! inside), at most `10⁻⁶` nats at Kish's count, which an optimum on a face
//! of the set meets as one inside it does; the optimizer reaches a face's
//! optimum by the same projected step. A try short of it, or with no finite
//! likelihood, waits as `not_converged`. A try that does not start keeps its
//! buffer: the next comes once as many new rows have come as had come in
//! all at it, so at each doubling of the rows seen: twice the rows while
//! `max_state_bytes` holds them (each target's share
//! of it, [`GARCH_MAX_STATE_BYTES`] by default: 16,372 rows for one target
//! of a form without inputs, 8,181 each for two), and from then on the
//! latest rows the share holds, the oldest leaving as each new one comes.
//! Nothing is cleared, which could not cure a shortage of evidence, and no
//! count of tries ends the wait. How the iteration stopped decides nothing:
//! a stop for want of an ascent at an optimum (decrement at the rounding,
//! `10⁻¹²` or less) once doubled a start on one platform and not another.
//!
//! **What a row reports**, per target, all before the row is learned
//! (hard rule 2): the variance `s_t`; the standardized residual `z_t =
//! e_t/√s_t`; and, at each of `forecast_rows`, the variance `h − 1` rows past
//! this one and the sum of the variances over those `h` rows, this one's
//! included (`garch::horizons` states each process's recursion: each later
//! row's `e²` read as its variance and GJR's asymmetric term as half of it,
//! as `arch`'s analytic forecast reads them; EGARCH's by Nelson's closed
//! form; each input past the row held at `x̄`, its weighted mean over the
//! rows learned). Horizon 1 is `s_t` itself. Not a number before the start, or
//! while the target's weight is under `min_weight`.
//!
//! **Rows, weights and the clock.** The recursion is per observation: a
//! row's lags are the row before it, however far back on the clock that
//! was, so a gap, a capped gap or a session change breaks nothing and no
//! parameter of the process has a duration form. Only the start is a span,
//! of rows (`warm_rows`) or of the clock (`warm_span`). A row's weight
//! scales its evidence: its score and its information in `H` and the
//! running means, and its term in the start's likelihood; scaling every
//! weight changes nothing but `weight_sum`. A row of weight 0, or whose
//! target is absent, is read and learned from not at all: it does not step
//! the recursion, so the next row's lags are the last learned row's, as if
//! the row were not there (hard rule 9). `weight_sum` is the weight learned
//! before the row and before its own decay, and each target's own weight
//! gates it (hard rule 8).
//!
//! **A decay** (`half_life` or `lam`, on rows or on the clock; none by
//! default) decays the evidence the parameters are fitted from, as every
//! other model's: the process, its filter and its forecasts stay GARCH, and
//! the weight each running mean divides by is decayed (`garch::decay`), with
//! `d_t` the factor of row `t`'s step:
//!
//! ```text
//! W_t = d_t W_{t−1} + w_t,   V_t = d_t² V_{t−1} + w_t²,   n_t = W_t² / V_t   (Kish's count)
//! a_t = w_t / W_t            every running mean, H and the step as above
//! ```
//!
//! With unit weights on a row clock `a_t` tends to `1 − λ` and `n_t` to
//! `(1 + λ)/(1 − λ)`, about `2.885 h` rows at a half-life of `h`: the
//! estimate's stationary covariance `c H⁻¹/n` is the decay-weighted QML's
//! own at Kish's count. The recursion is the weighted QML to first order,
//! not its exact maximum, which filters every row at one `θ` and is no one
//! pass. The start fits its buffered rows at their decayed weights (each
//! buffered at `w g`, `g ← g/d_t`, so their ratios are the decayed
//! weights'; the fit, its tests and Kish's count read only ratios), and
//! holds every start to the explicit start's one-level cuts: a constant gain
//! forgets a short start at the half-life, and the default's tighter cuts
//! are not met at steady weights below a half-life of about 1,000 rows. As
//! the evidence can now shrink, two conditions are read on every row: before
//! each report the start's localization cuts at the information `H`, Kish's
//! `n_t` and the kurtosis factor of the running mean of `z⁴`, a fit they
//! fail withheld (`not_identified`) while its steps go on; and a row the
//! weight held would not outweigh `n_free` times, `W_t < n_free w_t` (after a
//! gap of many half-lives, or a row far heavier than the rest), takes the
//! series back to its start, that row its first. A half-life of under about
//! 100 learned rows never identifies a GARCH: at steady weights the share
//! of decay-weighted fits that pass the start's tests is 0 at half-lives of
//! 25 and 50 rows, 0.1 at 100, 0.8 at 250 and 1 at 500, so such a series
//! withholds for good; `ew_cov` is the exponentially weighted variance for
//! a short memory. `window_size` is refused: a row cannot be taken out of a
//! likelihood whose every later variance it entered.
//!
//! **The same numbers on every platform.** `ln`, `exp` and `ln_1p` are the
//! `libm` crate's, compiled from source, not the platform's math library,
//! whose last bits differ between macOS, glibc and Windows: the start's
//! optimizer, on a short start whose likelihood is flat along a ridge,
//! ends where its comparisons at the rounding left it, so those bits chose
//! the fit (`garch::math`). A decay's factor is the `libm` crate's `exp2`
//! and `pow` too, as the start's weights. Every other operation is IEEE
//! arithmetic in a fixed order, so a row's outputs and the state are the same bits
//! everywhere.
//!
//! **State**, per target, in bytes: `8 (2k + q + m + n(n + 1)/2 + 9)` for
//! `k` parameters in the variance equation, `q` of them inputs' (their
//! running mean `x̄` the `q`), `m` shape parameters and `n` stepped
//! coordinates, 16 more under a decay (`V` and the mean of `z⁴`, or the
//! forward scale while starting; 184 for `garch`),
//! EGARCH's 64 bins of `z` (512) beside them, plus the larger of the start's
//! buffer, `16 + 8q` bytes a row until it is fitted, and FIGARCH's ring, `8 M`: 168
//! for `garch` (144 targeted), 216 for `gjr`, 728 for `egarch`, 208 and 256
//! for `garch` with a t and a skewed t, 264 for `gjr` with a t, and `216 + 8
//! M` (8,216 at `M = 1000`) for `figarch`, each with the start's buffer,
//! 1,024 bytes at the default's first try, until it is fitted (after a try
//! that does not start, up to its share of `max_state_bytes`), and 16 for
//! the model. A row costs `O(n³)` (the solve, `n ≤ 14`) and FIGARCH's
//! `O(M)` pass for its weights and their derivatives. A start's try costs
//! a few hundred evaluations of its likelihood, each `O(rows)` for GARCH,
//! GJR and EGARCH and `O(rows × M)` for FIGARCH, whose try reads at most
//! [`FIGARCH_TRY_WORK`]` / M` rows, the latest it holds: 2.7 s at that
//! bound (16,000 rows at `M = 1000`, one Apple M-series core); the other
//! forms' 16,000-row try is a small part of that.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, Stamp};

mod decay;
mod dist;
mod filter;
mod fit;
mod guard;
mod horizons;
pub(crate) mod linalg;
mod math;
pub(crate) mod optim;
mod series;

pub use horizons::{HORIZON_WORK, HORIZON_WORK_CEILING, LIBM_CALL_COST, MAX_HORIZONS};
use series::{Series, bound};

/// The bytes a group's state may hold by default, a spec's
/// `max_state_bytes`: 256 KB.
pub const GARCH_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;
/// The fewest rows any GARCH start accepts (`warm_rows >= 1`): short starts
/// that do not identify the process withhold as `not_identified` by the
/// likelihood-ratio test and the parameters' localization, not by a floor
/// on the rows.
pub const MIN_START_ROWS: usize = 1;

/// The rows of the default start's first try, when neither `warm_rows` nor
/// `warm_span` is given: `max(64, next_power_of_two(8 * n_free))`, where
/// `64` is the smallest power of two above `4 χ²₁(0.999) ≈ 43.3`, the rows
/// at which a parameter of unit information per row could first meet `SE
/// ≤ 1/(2 √χ²₁(0.999))`. Tries double (`n0, 2 n0, 4 n0, …`) until the
/// likelihood-ratio test, the optimum and the localization all pass,
/// bounded by `max_state_bytes`, under the default's handoff cuts.
pub fn default_garch_warm_rows(
    vol: GarchVol,
    dist: GarchDist,
    variance_targeting: bool,
    n_inputs: usize,
) -> usize {
    let n_free = if variance_targeting {
        2
    } else {
        vol.k() + n_inputs + dist.shape_len()
    };
    (8 * n_free).next_power_of_two().max(64)
}
/// FIGARCH's truncation by default, `arch`'s.
pub const FIGARCH_TRUNCATION: usize = 1000;
/// The lag terms one evaluation of FIGARCH's start likelihood may read,
/// `2²⁴`: a try reads at most `2²⁴ / M` rows, each row's `M` lags. Every
/// evaluation of its likelihood costs `O(rows × M)` and a fit takes a few
/// hundred, so a try at this bound took 2.7 s (16,000 rows at `M = 1000`,
/// one Apple M-series core, release build), and its time is linear in
/// both; without it a try at a 64 MiB cap's four million rows would
/// take about eleven minutes on the row that triggers it. At the default
/// cap and lags the bytes bind first (about 15,800 rows).
pub const FIGARCH_TRY_WORK: u64 = 1 << 24;

/// The rows a FIGARCH try of `m` lags reads at most: [`FIGARCH_TRY_WORK`]
/// over its lags.
pub(crate) fn figarch_try_rows(m: usize) -> u64 {
    FIGARCH_TRY_WORK / m.max(1) as u64
}
/// The most inputs a spec may give the variance equation.
pub const MAX_INPUTS: usize = 8;
/// The most parameters a variance equation holds: EGARCH's or GJR's four
/// and [`MAX_INPUTS`].
pub(crate) const MAX_K: usize = 4 + MAX_INPUTS;

/// The variance process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GarchVol {
    #[default]
    Garch,
    Gjr,
    Egarch,
    Figarch,
}

impl GarchVol {
    /// The process's parameters: `(ω, α, β)`, `(ω, α, γ, β)` or `(ω, φ, d,
    /// β)`.
    pub fn k(self) -> usize {
        match self {
            GarchVol::Garch => 3,
            _ => 4,
        }
    }

    /// The parameters' names, in the order `coefficients` gives them.
    pub fn names(self) -> &'static [&'static str] {
        match self {
            GarchVol::Garch => &["omega", "alpha", "beta"],
            GarchVol::Gjr | GarchVol::Egarch => &["omega", "alpha", "gamma", "beta"],
            GarchVol::Figarch => &["omega", "phi", "d", "beta"],
        }
    }
}

/// The innovations' distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GarchDist {
    #[default]
    Normal,
    T,
    Skewt,
}

impl GarchDist {
    /// The shape's parameters: none, `ν`, or `(ν, λ)`.
    pub fn shape_len(self) -> usize {
        match self {
            GarchDist::Normal => 0,
            GarchDist::T => 1,
            GarchDist::Skewt => 2,
        }
    }

    /// The shape's names, after the process's in `coefficients`.
    pub fn names(self) -> &'static [&'static str] {
        &["nu", "lambda"][..self.shape_len()]
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GarchCfg {
    /// The series, one per target, each with its own parameters.
    pub n_targets: usize,
    pub vol: GarchVol,
    pub dist: GarchDist,
    /// FIGARCH's lags `M`; `None` is [`FIGARCH_TRUNCATION`]. The other
    /// processes take none.
    #[serde(default)]
    pub truncation: Option<usize>,
    /// `ω` set by the running mean square, `ω = v̄ (1 − α − β)`, with a
    /// Huber-clipped score: `garch` with normal innovations only.
    #[serde(default)]
    pub variance_targeting: bool,
    /// The start's rows, when `warm_span` is not given. A state of before
    /// it was renamed holds `start_rows`.
    #[serde(alias = "start_rows")]
    pub warm_rows: usize,
    /// The start's span of the clock, in its units (seconds on a temporal
    /// clock), in place of `warm_rows`. How many rows that is, the data
    /// decides. A state of before it was renamed holds `start_span`.
    #[serde(default, alias = "start_span")]
    pub warm_span: Option<f64>,
    /// The forecasts' horizons in rows, each at least 1: horizon `h` is the
    /// variance `h − 1` rows past the row read and the sum of the
    /// variances over those `h` rows (`garch::horizons`). Empty reports
    /// none. A state of before it holds `horizon`, a count of rows ahead
    /// (1 for none), read as the one horizon it names.
    #[serde(
        default,
        rename = "forecast_rows",
        alias = "horizon",
        deserialize_with = "horizons::read"
    )]
    pub horizons: Vec<usize>,
    /// The multiply-adds a target's forecasts may take a row: the largest
    /// horizon times one step's work ([`horizons::step_cost`]). `None` is
    /// [`HORIZON_WORK`]. Neither field is skipped when empty. A state of
    /// before it was renamed holds `max_horizon_work`.
    #[serde(default, alias = "max_horizon_work")]
    pub max_forecast_work: Option<u64>,
    /// `weight_sum` before a row reports, each target's own.
    pub min_weight: f64,
    /// The bytes a group's state may hold, the start's buffer included;
    /// `None` is [`GARCH_MAX_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// The exogenous inputs `x` in the variance equation, `q` of them: the
    /// row's features, read on the row whose variance they enter, each with
    /// its own coefficient `π` after the process's (GARCH-X). 0 for none.
    #[serde(default)]
    pub n_inputs: usize,
    /// Whether the start is the default one, neither `warm_rows` nor
    /// `warm_span` given: its handoff to the online steps is held to
    /// tighter standard errors ([`fit`]'s adaptive cuts). Written only when
    /// true, so a state of an explicit start keeps its positions.
    #[serde(default)]
    pub adaptive_start: bool,
    /// The decay of the evidence the parameters are fitted from, on the
    /// model's clock: `Halflife(inf)`, none, by default. Written only when it
    /// decays, so an undecayed state keeps its bytes.
    #[serde(default = "no_decay")]
    pub decay: Decay,
}

/// No decay: a `half_life` of `inf`, the default.
fn no_decay() -> Decay {
    Decay::Halflife(f64::INFINITY)
}

impl Serialize for GarchCfg {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let decays = self.decay.decays();
        let len = if decays {
            14
        } else if self.adaptive_start {
            13
        } else if self.n_inputs > 0 {
            12
        } else {
            11
        };
        let mut s = serializer.serialize_struct("GarchCfg", len)?;
        s.serialize_field("n_targets", &self.n_targets)?;
        s.serialize_field("vol", &self.vol)?;
        s.serialize_field("dist", &self.dist)?;
        s.serialize_field("truncation", &self.truncation)?;
        s.serialize_field("variance_targeting", &self.variance_targeting)?;
        s.serialize_field("warm_rows", &self.warm_rows)?;
        s.serialize_field("warm_span", &self.warm_span)?;
        s.serialize_field("forecast_rows", &self.horizons)?;
        s.serialize_field("max_forecast_work", &self.max_forecast_work)?;
        s.serialize_field("min_weight", &self.min_weight)?;
        s.serialize_field("max_state_bytes", &self.max_state_bytes)?;
        if len >= 12 {
            s.serialize_field("n_inputs", &self.n_inputs)?;
        }
        if len >= 13 {
            s.serialize_field("adaptive_start", &self.adaptive_start)?;
        }
        if decays {
            s.serialize_field("decay", &self.decay)?;
        }
        s.end()
    }
}

impl GarchCfg {
    /// FIGARCH's `M`, 0 for the other processes.
    pub fn truncation(&self) -> usize {
        match self.vol {
            GarchVol::Figarch => self.truncation.unwrap_or(FIGARCH_TRUNCATION),
            _ => 0,
        }
    }

    /// The inputs' count, `q`.
    pub fn q(&self) -> usize {
        self.n_inputs
    }

    /// The variance equation's parameters: the process's, then each
    /// input's `π`.
    pub fn k(&self) -> usize {
        self.vol.k() + self.n_inputs
    }

    /// The parameters `coefficients` reports for a target: the process's,
    /// each input's, then the shape's.
    pub fn n_params(&self) -> usize {
        self.k() + self.dist.shape_len()
    }

    /// The inputs a row's features give the model: the first `q`, the
    /// features past them not read.
    pub fn inputs_of<'a>(&self, x: &'a [f64]) -> &'a [f64] {
        &x[..self.n_inputs.min(x.len())]
    }

    /// Whether a row's inputs are refused: one below 0 under GARCH or GJR,
    /// whose variance is positive only where `π'x ≥ 0`, held by `π ≥ 0` and
    /// `x ≥ 0`. EGARCH-X's input enters the log-variance and may take any
    /// sign.
    pub fn refuses_inputs(&self, x: &[f64]) -> bool {
        self.n_inputs > 0
            && matches!(self.vol, GarchVol::Garch | GarchVol::Gjr)
            && self.inputs_of(x).iter().any(|v| *v < 0.0)
    }

    /// The coordinates the step moves: `(α, β)` under variance targeting,
    /// every parameter otherwise.
    pub(crate) fn n_free(&self) -> usize {
        if self.variance_targeting {
            2
        } else {
            self.n_params()
        }
    }

    /// Each target's slots in a row's report: the variance, the
    /// standardized residual, and each horizon's variance and sum.
    pub fn slots(&self) -> usize {
        2 + 2 * self.horizons.len()
    }

    pub(crate) fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(GARCH_MAX_STATE_BYTES)
    }

    /// Whether the evidence decays ([`Self::decay`]).
    #[inline]
    pub fn decays(&self) -> bool {
        self.decay.decays()
    }

    /// Whether the start's handoff is held to the default start's tighter
    /// cuts: the default start, undecayed. Under a decay the one-level cuts
    /// hold for every start, since the steps' constant gain forgets a short
    /// start at the half-life, where gains of `1/n` never do, and the
    /// tighter cuts are not met at steady weights below a half-life near
    /// 1,000 rows.
    pub(crate) fn adaptive_cuts(&self) -> bool {
        self.adaptive_start && !self.decays()
    }

    pub fn validate(&self) -> Result<(), String> {
        self.decay.check().map_err(|e| format!("garch: {e}"))?;
        if self.n_targets == 0 {
            return Err(
                "garch: it needs at least one target, a series of returns whose variance it \
                 models. Name the return column in targets."
                    .into(),
            );
        }
        if self.dist == GarchDist::Skewt && self.vol == GarchVol::Gjr {
            return Err(
                "garch: dist = \"skewt\" does not take vol = \"gjr\". Under skewed innovations \
                 GJR's persistence reads E[z² 1(z < 0)], not the half of E[z²] a symmetric \
                 distribution gives, and neither its forecast nor arch's checks it. Set dist to \
                 \"t\", or vol to \"garch\"."
                    .into(),
            );
        }
        if self.variance_targeting
            && (self.vol != GarchVol::Garch || self.dist != GarchDist::Normal)
        {
            return Err(format!(
                "garch: variance_targeting takes vol = \"garch\" and dist = \"normal\" only, but \
                 vol is {:?} and dist {:?}. The targeted estimator and its clipped score are \
                 checked against arch's targeted fit on that form alone. Leave \
                 variance_targeting out, or set vol to \"garch\" and dist to \"normal\".",
                self.vol.name(),
                self.dist.name(),
            ));
        }
        if self.dist != GarchDist::Normal
            && matches!(self.vol, GarchVol::Egarch | GarchVol::Figarch)
        {
            return Err(format!(
                "garch: dist = {:?} takes vol = \"garch\" or \"gjr\" only, but vol is {:?}. The \
                 online estimator of a t's shape is checked against arch's fit on those two \
                 processes, and on no other. Set dist to \"normal\", or vol to \"garch\" or \"gjr\".",
                self.dist.name(),
                self.vol.name(),
            ));
        }
        if self.vol != GarchVol::Figarch && self.truncation.is_some() {
            return Err(format!(
                "garch: truncation is FIGARCH's count of lags, but vol is {:?}, which keeps one \
                 lag. Leave truncation out, or set vol to \"figarch\".",
                self.vol.name()
            ));
        }
        if self.truncation == Some(0) {
            return Err(
                "garch: truncation must be at least 1, but it is 0. Give FIGARCH's count \
                        of lags, or leave it out for 1000."
                    .into(),
            );
        }
        if self.n_inputs > 0 {
            if self.vol == GarchVol::Figarch {
                return Err(format!(
                    "garch: vol = \"figarch\" takes no inputs, but features lists {}. \
                     FIGARCH's variance is an ARCH(∞) cut at its lags, and an input term in it \
                     has no form checked against another implementation. Leave out features, \
                     or set vol to \"garch\", \"gjr\" or \"egarch\".",
                    self.n_inputs
                ));
            }
            if self.variance_targeting {
                return Err(
                    "garch: variance_targeting takes no inputs, but features is not empty. \
                     Targeting sets ω from the running mean square as the long-run variance, \
                     ω = v̄ (1 − α − β), which an input term moves. Leave out features, or \
                     variance_targeting."
                        .into(),
                );
            }
            if self.n_inputs > MAX_INPUTS {
                return Err(format!(
                    "garch: it takes at most {MAX_INPUTS} inputs, but features lists {}. Each \
                     adds a coefficient to the start's fit and the step's information matrix, \
                     whose size grows with their square. Give {MAX_INPUTS} or fewer.",
                    self.n_inputs
                ));
            }
        }
        if self.warm_span.is_none() && self.warm_rows < MIN_START_ROWS {
            return Err(format!(
                "garch: warm_rows must be at least {MIN_START_ROWS}, but it is {}. The start \
                 buffers these rows and waits until the likelihood-ratio test and \
                 Fisher-information standard errors identify the process. Set warm_rows to \
                 {MIN_START_ROWS} or more, or leave it out for the adaptive doubling default.",
                self.warm_rows,
            ));
        }
        if let Some(span) = self.warm_span
            && !(span.is_finite() && span > 0.0)
        {
            return Err(format!(
                "garch: warm_span must be a finite span above 0, but it is {span}. Give the \
                 clock span the start buffers, or leave it out for warm_rows."
            ));
        }
        horizons::check(self)?;
        crate::model::check_min_weight("garch", self.min_weight)?;
        if self.max_state_bytes == Some(0) {
            return Err(
                "garch: max_state_bytes must be above 0, but it is 0. Give the \
                        bytes a group's state may hold, or leave it out for 256 KB."
                    .into(),
            );
        }
        if self.vol == GarchVol::Figarch
            && self.warm_span.is_none()
            && self.warm_rows as u64 > figarch_try_rows(self.truncation())
        {
            return Err(format!(
                "garch: a FIGARCH start reads at most {} rows at truncation {}, but warm_rows is \
                 {}. Each evaluation of its likelihood reads every row's {} lags, and a fit \
                 takes hundreds, so a try is held to {FIGARCH_TRY_WORK} lag terms an \
                 evaluation. Lower warm_rows or truncation.",
                figarch_try_rows(self.truncation()),
                self.truncation(),
                self.warm_rows,
                self.truncation(),
            ));
        }
        let rows = if self.warm_span.is_some() {
            0
        } else {
            self.warm_rows
        };
        let bytes = Garch::state_bytes(self, rows);
        if bytes > self.cap() {
            return Err(format!(
                "garch: its state would hold {bytes} bytes, past {}, with \
                 {} targets{}. Lower {}, or raise max_state_bytes.",
                crate::cap_words::cap_of(self.cap()),
                self.n_targets,
                if self.vol == GarchVol::Figarch {
                    format!(" and truncation {}", self.truncation())
                } else {
                    String::new()
                },
                if self.vol == GarchVol::Figarch {
                    "truncation or warm_rows"
                } else {
                    "warm_rows"
                },
            ));
        }
        Ok(())
    }
}

impl GarchVol {
    fn name(self) -> &'static str {
        match self {
            GarchVol::Garch => "garch",
            GarchVol::Gjr => "gjr",
            GarchVol::Egarch => "egarch",
            GarchVol::Figarch => "figarch",
        }
    }
}

impl GarchDist {
    fn name(self) -> &'static str {
        match self {
            GarchDist::Normal => "normal",
            GarchDist::T => "t",
            GarchDist::Skewt => "skewt",
        }
    }
}

thread_local! {
    /// FIGARCH's weights and the forecast pass's values, read on the row
    /// and dropped.
    static SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Garch {
    cfg: GarchCfg,
    series: Vec<Series>,
    /// The weight learned, every target's rows.
    w_sum: f64,
    /// The clock summed from the rows' steps, the stamp of a row no stamp
    /// was handed for (a start of a clock span).
    own: f64,
    /// The stamp handed for the next row, and the warning raised and not
    /// yet taken. Never state: neither is held between two calls (review
    /// 2026-11-23, BANK-10).
    #[serde(skip)]
    next: Option<Stamp>,
    /// The bytes a buffered row would have taken the state to, past the cap.
    over: Option<u64>,
    warned: bool,
    #[serde(skip)]
    warning: Option<u64>,
}

impl Garch {
    pub fn new(mut cfg: GarchCfg) -> Result<Self, String> {
        cfg.validate()?;
        // a decay that does not decay (`lam` of 1) is none, and saved as none
        if !cfg.decays() {
            cfg.decay = no_decay();
        }
        Ok(Self {
            series: (0..cfg.n_targets).map(|_| Series::new(&cfg)).collect(),
            w_sum: 0.0,
            own: 0.0,
            next: None,
            over: None,
            warned: false,
            warning: None,
            cfg,
        })
    }

    pub fn cfg(&self) -> &GarchCfg {
        &self.cfg
    }

    /// The weight learned, every row's, before the next row (hard rule 8),
    /// decayed under a decay.
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The bytes one target's series holds with `rows` buffered for its
    /// start: `8 (2k + q + m + n(n + 1)/2 + 9)` for `k` parameters in the
    /// variance equation, `q` of them inputs' (whose running mean is the
    /// `q`), EGARCH's bins, `8 · 64`, and the larger of the buffer, `(16 +
    /// 8q) rows`, and FIGARCH's ring, `8 M`.
    pub fn series_bytes(cfg: &GarchCfg, rows: usize) -> u64 {
        let (k, q, m, n) = (cfg.k(), cfg.q(), cfg.dist.shape_len(), cfg.n_free());
        let bins = if cfg.vol == GarchVol::Egarch {
            guard::BINS
        } else {
            0
        };
        // under a decay, `V` and the mean of `z⁴` once started, the forward
        // scale while starting ([`decay`]): two numbers at most
        let decayed = if cfg.decays() { 2 } else { 0 };
        let fixed = 8 * (2 * k + q + m + n * (n + 1) / 2 + 9 + bins + decayed) as u64;
        // Saturating (review 584, X3-4): a row count or a ring whose bytes
        // pass `u64` is past every cap, where a wrap read it as a few bytes.
        let buffer = (16 + 8 * q as u64).saturating_mul(rows as u64);
        let ring = (cfg.truncation() as u64).saturating_mul(8);
        fixed.saturating_add(buffer.max(ring))
    }

    /// The bytes a model of `cfg` holds with `rows` buffered for each
    /// target's start: [`Self::series_bytes`] for each target, and 16 of
    /// its own.
    pub fn state_bytes(cfg: &GarchCfg, rows: usize) -> u64 {
        (cfg.n_targets as u64)
            .saturating_mul(Self::series_bytes(cfg, rows))
            .saturating_add(16)
    }

    /// The run-time check of a start of a clock span's rows, over this
    /// model's fields ([`crate::clock_span::HeldCap`]).
    fn held_cap(&mut self) -> crate::clock_span::HeldCap<'_> {
        crate::clock_span::HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// The bytes the state would hold after buffering a row of weight `weight`
    /// and targets `y`, if any target in its first `warm_span` (`tried == 0`)
    /// is buffering this row; `None` otherwise. Read-only, so both [`Garch`]
    /// and [`crate::Dcc`] can check the whole row against the cap before
    /// mutating any target or clock field.
    /// `d` is the row's decay factor (1 without a decay): a series it takes
    /// back to its start ([`series::Series::restarts`], or a factor of 0)
    /// buffers the row as its first.
    ///
    /// Only a start of a clock span is held to this check, so a model without
    /// one returns here, in its caller, and every row pays the test alone.
    #[inline]
    pub(crate) fn span_cap_check(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        weight: f64,
        d: f64,
    ) -> Option<u64> {
        self.cfg.warm_span.as_ref()?;
        self.span_cap_total(x, y, weight, d)
    }

    #[inline(never)]
    fn span_cap_total(&self, x: &[f64], y: &[Option<f64>], weight: f64, d: f64) -> Option<u64> {
        if !(weight > 0.0 && self.cfg.warm_span.is_some()) || self.cfg.refuses_inputs(x) {
            return None;
        }
        let mut total = self.bytes();
        let mut checks = false;
        let cap = self.cfg.cap();
        let b = bound(&self.cfg);
        for (j, series) in self.series.iter().enumerate() {
            if y.get(j).copied().flatten().is_none() {
                continue;
            }
            if d == 0.0 || series.restarts(&self.cfg, d, weight) {
                total += Self::series_bytes(&self.cfg, 1);
                total -= series.bytes(&self.cfg);
                checks = true;
                continue;
            }
            if series.started {
                continue;
            }
            let rows = series.buffer.len();
            let delta = Self::series_bytes(&self.cfg, rows + 1) - series.bytes(&self.cfg);
            if series.tried == 0 {
                total += delta;
                checks = true;
            } else if total + delta <= cap && (rows as u64) < b {
                total += delta;
            }
        }
        checks.then_some(total)
    }

    /// Drop any handed stamp for a row that was not admitted.
    pub(crate) fn discard_next(&mut self) {
        self.next = None;
    }

    /// The bytes the state holds as it stands.
    pub fn bytes(&self) -> u64 {
        self.series.iter().map(|s| s.bytes(&self.cfg)).sum::<u64>() + 16
    }

    /// Each target's parameters, the process's then the shape's (the
    /// names of [`GarchVol::names`] and [`GarchDist::names`]); not a number
    /// before its start, a fit the start withheld included.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        self.series
            .iter()
            .map(|s| {
                if !s.started {
                    return vec![f64::NAN; s.theta.len()];
                }
                // `ω` and the inputs' `π` are variances' coefficients, kept
                // in the series' own units ([`series::Series::unit`])
                let mut th = s.theta.clone();
                let (_, back) = s.factors();
                if self.cfg.vol != GarchVol::Egarch {
                    th[0] *= back;
                    let vk = self.cfg.vol.k();
                    for p in &mut th[vk..self.cfg.k()] {
                        *p *= back;
                    }
                }
                th
            })
            .collect()
    }

    /// Whether a target's series is buffering its start's rows before its
    /// first try, the model's own warm-up: not waiting on
    /// [`Self::no_effect`] or [`Self::not_converged`].
    pub fn starting(&self) -> bool {
        self.series.iter().any(|s| s.warming())
    }

    /// Whether a target's series waits because its last try's fit was not
    /// at its optimum by its Newton decrement inside the set (or its null
    /// model's was not), or no fit had a finite likelihood, so it buffers
    /// more rows.
    pub fn not_converged(&self) -> bool {
        self.series.iter().any(|s| s.not_converged())
    }

    /// Whether a target's series waits because its start's fit did not
    /// identify its variance process: its likelihood-ratio statistic against
    /// a constant variance was under χ² of the restrictions at 0.999, a
    /// dimensionless parameter was not localized in its domain at the same
    /// level, it had no shock feedback, or its inputs were collinear, so it
    /// buffers more.
    pub fn no_effect(&self) -> bool {
        self.series.iter().any(|s| s.no_effect())
    }

    /// Whether target `j`'s series waits at its buffer's bound because its
    /// start's fit did not identify its variance process
    /// ([`Self::no_effect`], one target's): its test has read every row its
    /// cap holds (rows have left the buffer), so more rows add no evidence
    /// a try can hold, and the constant variance it does not reject is the
    /// model its rows support.
    pub fn no_effect_at_bound(&self, j: usize) -> bool {
        self.series
            .get(j)
            .is_some_and(|s| s.no_effect() && s.dropped > 0)
    }

    /// Whether any target waits at its buffer's bound because its start's fit
    /// did not identify its variance process ([`Self::no_effect_at_bound`]).
    #[inline]
    pub fn any_no_effect_at_bound(&self) -> bool {
        self.series.iter().any(|s| s.no_effect() && s.dropped > 0)
    }

    /// Target `j`'s Student-t degrees of freedom `ν` as they stand, where
    /// its innovations are a t or a skewed t and its start has been
    /// fitted; `None` otherwise. Read without forming
    /// [`Self::coefficients`].
    pub fn nu(&self, j: usize) -> Option<f64> {
        let s = self.series.get(j)?;
        (self.cfg.dist != GarchDist::Normal && s.started)
            .then(|| s.theta.get(self.cfg.vol.k()).copied())
            .flatten()
    }

    /// Whether target `j`'s start has been fitted ([`Self::started`]'s
    /// `j`th, read without a `Vec`).
    pub fn started_at(&self, j: usize) -> bool {
        self.series.get(j).is_some_and(|s| s.started)
    }

    /// Whether each target's start has been fitted.
    pub fn started(&self) -> Vec<bool> {
        self.series.iter().map(|s| s.started).collect()
    }

    /// Each target's start, as it stands: its tries that did not start, and
    /// whether the fit it steps from was at its optimum (false before the
    /// start; always, after it, since a fit short of it is never stepped
    /// from).
    pub fn start_report(&self) -> Vec<(u32, bool)> {
        self.series.iter().map(|s| (s.refits, s.sound)).collect()
    }

    /// EGARCH's guard per target: the mean of `ln |β − (α |z| + γ z)/2|`
    /// at the parameters as they stand, over the standardized residuals the
    /// filter has met, which the steps hold below 0 (0 before the start, and
    /// for the other processes).
    pub fn invertibility(&self) -> Vec<f64> {
        self.series
            .iter()
            .map(|s| {
                if s.started && !s.zbins.is_empty() {
                    guard::mean_log_mu(&s.theta, &s.zbins)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// A row of [`OnlineModel::step_row_into`] past its refusals, `DECAY`
    /// whether the evidence decays ([`GarchCfg::decays`]).
    fn row<const DECAY: bool>(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let handed = self.next.take();
        // The row's decay factor, 1 without a decay ([`decay`]).
        let d = if DECAY {
            self.cfg.decay.portable_factor(d_clock)
        } else {
            1.0
        };
        // Check total post-row bytes across all targets before advancing `own`,
        // `w_sum`, or mutating any target's series.
        let span_total = self.span_cap_check(x, y, weight, d);
        if let Some(total) = span_total {
            let cap = self.cfg.cap();
            let mut held = self.held_cap();
            if !held.admit(total, cap) {
                self.read_into(x, Some(y), out);
                return;
            }
            held.note(total, cap);
        }
        let now = self.cfg.warm_span.map(|_| {
            self.own += d_clock;
            handed.unwrap_or(Stamp::from(self.own))
        });
        let (n, k) = (self.cfg.n_targets, self.cfg.k());
        out.pred.clear();
        out.pred.resize(n * self.cfg.slots(), f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        let learns = weight > 0.0;
        if DECAY && d != 1.0 {
            self.w_sum *= d;
        }
        if learns {
            self.w_sum += weight;
        }
        let mut dl = [0.0; MAX_K];
        for j in 0..n {
            let e = y.get(j).copied().flatten();
            let s = self.series[j].read(&self.cfg, x, &mut dl[..k]);
            if self.report::<DECAY>(j, s, e, &mut out.pred) {
                out.withhold(crate::Reason::NotIdentified);
            }
            // A row of weight 0, or with no residual for this target, is
            // not learned: the recursion does not step, so the next row
            // reads this target's lags as the last learned row left them.
            // Under a decay its weight still decays with the row's step.
            let Some(e) = e.filter(|_| learns) else {
                if DECAY {
                    self.series[j].decay_by(&self.cfg, d);
                }
                continue;
            };
            // Under a decay, a fit the weight it holds no longer determines
            // goes back to its start, this row its first ([`decay`]).
            let series = &mut self.series[j];
            if DECAY {
                let restarts = series.restarts(&self.cfg, d, weight);
                series.decay_by(&self.cfg, d);
                if restarts {
                    *series = series::Series::new(&self.cfg);
                }
            }
            if series.started {
                // A variance that is not a positive number has no score: the
                // row is not learned, as an absent residual is not (the
                // bounds on the parameters keep every variance above 0, so
                // only a state from outside this build reaches it).
                if s > 0.0 && s.is_finite() {
                    let (c, _) = series.factors();
                    series.learn_as::<DECAY>(&self.cfg, e * c, x, weight, s, &dl[..k], false);
                }
                continue;
            }
            // The start's buffer. After a try the buffer grows to its share of
            // the cap ([`bound`]) while the state holds a row more, and then
            // keeps its latest rows.
            let mine = self.series[j].bytes(&self.cfg);
            let rows = self.series[j].buffer.len();
            let with = self.bytes() - mine + Self::series_bytes(&self.cfg, rows + 1);
            let cap = self.cfg.cap();
            let grows = with <= cap && (rows as u64) < bound(&self.cfg);
            if self.series[j].buffer_row(&self.cfg, e, x, weight, now, grows) {
                self.series[j].start(&self.cfg);
            }
        }
    }

    /// Write the row's report for target `j` into `out` at its slots, the
    /// variance `s` given; `e` the row's residual where there is one. True
    /// where a decay's running gate withholds it ([`decay`]): the fit is
    /// not localized by the evidence it holds now.
    fn report<const DECAY: bool>(&self, j: usize, s: f64, e: Option<f64>, out: &mut [f64]) -> bool {
        let series = &self.series[j];
        // `s` is in the series' own units ([`series::Series::unit`]); the
        // report in the returns'
        let (c, back) = series.factors();
        // a variance that is not a positive number is withheld (review
        // 2026-11-23, GARCH-12)
        let open = series.w_sum >= self.cfg.min_weight && s > 0.0 && s.is_finite();
        let gated = DECAY && open && !series.localized(&self.cfg);
        let open = open && !gated;
        let base = j * self.cfg.slots();
        out[base] = if open { s * back } else { f64::NAN };
        out[base + 1] = match e {
            Some(e) if open => e * c / s.sqrt(),
            _ => f64::NAN,
        };
        if !self.cfg.horizons.is_empty() {
            let at = &mut out[base + 2..base + self.cfg.slots()];
            if open {
                crate::scratch::with_borrow_mut(&SCRATCH, |sc| {
                    horizons::forecasts(
                        &self.cfg,
                        &series.theta[..self.cfg.k()],
                        &series.xbar,
                        &series.filter,
                        s,
                        at,
                        sc,
                    );
                    at.iter_mut().for_each(|v| *v *= back);
                });
            } else {
                at.fill(f64::NAN);
            }
        }
        gated
    }

    /// The row's report, the state untouched, `x` the row's inputs; `y`
    /// where the residual is known. A row whose inputs are refused
    /// ([`GarchCfg::refuses_inputs`]) reports nothing.
    fn read_into(&self, x: &[f64], y: Option<&[Option<f64>]>, out: &mut Step) {
        out.pred.clear();
        out.pred
            .resize(self.cfg.n_targets * self.cfg.slots(), f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        if self.cfg.refuses_inputs(x) {
            out.withhold(crate::Reason::FeatureNegative);
            return;
        }
        let decays = self.cfg.decays();
        for j in 0..self.cfg.n_targets {
            let s = self.series[j].variance(&self.cfg, x);
            let e = y.and_then(|y| y.get(j).copied().flatten());
            let gated = if decays {
                self.report::<true>(j, s, e, &mut out.pred)
            } else {
                self.report::<false>(j, s, e, &mut out.pred)
            };
            if gated {
                out.withhold(crate::Reason::NotIdentified);
            }
        }
    }
}

impl OnlineModel for Garch {
    /// The state as it stands, each series' start buffer included.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.bytes())
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its start: buffering before a try, for want of an effect, or for a fit at its optimum.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.starting() {
            crate::Reason::WarmRows
        } else if self.no_effect() {
            crate::Reason::NotIdentified
        } else if self.not_converged() {
            crate::Reason::NotConverged
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A residual, an input or a weight that is not usable, by the rule
        // every model keeps (`OnlineModel`): such a residual is absent, such
        // an input or weight makes the row one of weight 0 that reports
        // nothing. The model reads its `q` inputs, none without them.
        let x = self.cfg.inputs_of(x);
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // Once past the cap no row mutates `own`, `w_sum`, or any series.
        if self.over.is_some() {
            self.next = None;
            self.read_into(x, Some(y), out);
            return;
        }
        // An input below 0 under GARCH or GJR is refused the same way: its
        // term could take the variance below 0, so the row reports nothing
        // and is learned as a row of weight 0, every input 0.
        if self.cfg.refuses_inputs(x) {
            let zeros = vec![0.0; x.len()];
            self.step_into(&zeros, y, d_clock, 0.0, out);
            out.pred.fill(f64::NAN);
            out.withhold(crate::Reason::FeatureNegative);
            return;
        }
        // The row's own code is one for each of the two forms, so that the
        // undecayed one has no decay's branch in it ([`decay`]).
        if self.cfg.decays() {
            self.row::<true>(x, y, d_clock, weight, out);
        } else {
            self.row::<false>(x, y, d_clock, weight, out);
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        let x = self.cfg.inputs_of(x);
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_into(x, None, &mut out);
        out
    }

    /// The standardized residual reads the row's residual out of `y`.
    fn predict_with(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        let x = self.cfg.inputs_of(x);
        if let Some(refused) = crate::model::refused_predict_with(self, x, y, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_into(x, Some(y), &mut out);
        out
    }

    /// A start of a clock span learns its rows' stamps: they decide where
    /// it closes.
    fn stamp_next(&mut self, stamp: Stamp) {
        if self.cfg.warm_span.is_some() {
            self.next = Some(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg
            .warm_span
            .is_some()
            .then(|| (self.bytes(), self.cfg.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        // A row adds one to the buffer of every series still starting.
        self.cfg.warm_span.is_some().then(|| {
            self.series
                .iter()
                .filter(|s| !s.started)
                .map(|s| {
                    Self::series_bytes(&self.cfg, s.buffer.len() + 1)
                        .saturating_sub(s.bytes(&self.cfg))
                })
                .fold(0u64, u64::saturating_add)
        })
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.series.iter().map(|s| s.w_sum));
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::Garch(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Garch(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("garch", m.cfg.validate())?;
                // Named apart from the rest of the shape: EGARCH's guard,
                // cutting a step from a point it broke, once kept the four
                // parameters of the form and dropped the inputs'
                // coefficients, and a state saved on that row holds too few.
                if let Some(s) = m.series.iter().find(|s| s.theta.len() != m.cfg.n_params()) {
                    return Err(crate::model::damaged(
                        "garch",
                        format!(
                            "a series holds {} parameters where its spec has {}",
                            s.theta.len(),
                            m.cfg.n_params()
                        ),
                    ));
                }
                let shaped = m.series.len() == m.cfg.n_targets
                    && m.series.iter().all(|s| s.has_shape(&m.cfg));
                if !shaped {
                    return Err(crate::model::damaged(
                        "garch",
                        "its running sums have the wrong shape",
                    ));
                }
                // The values (review 2026-11-23, GARCH-6): a shape out of its
                // range sent `ln Γ` into a loop that never ended, and a
                // parameter outside its set, a weight below 0 or a buffer
                // past the cap went on as if sound.
                if !(m.w_sum >= 0.0 && m.w_sum.is_finite() && m.own.is_finite())
                    || !m.series.iter().all(|s| s.has_values(&m.cfg))
                {
                    return Err(crate::model::damaged(
                        "garch",
                        "a weight, a parameter or a running mean is out of its range",
                    ));
                }
                if m.bytes() > m.cfg.cap() {
                    return Err(crate::model::damaged(
                        "garch",
                        format!(
                            "it holds {} bytes, past {}",
                            m.bytes(),
                            crate::cap_words::cap_of(m.cfg.cap())
                        ),
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "garch",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The series are the targets; the features are the inputs, none
    /// without them.
    fn n_features(&self) -> usize {
        self.cfg.q()
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * self.cfg.slots()
    }
}

#[cfg(test)]
mod decay_tests;
#[cfg(test)]
mod dist_oracle_tests;
#[cfg(test)]
mod horizons_def_tests;
#[cfg(test)]
mod linalg_oracle_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod review_584_tests;
#[cfg(test)]
mod review_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_x;
#[cfg(test)]
mod vol02_tests;

#[cfg(test)]
#[path = "garch/sweep_o_tests.rs"]
mod sweep_o_tests;
