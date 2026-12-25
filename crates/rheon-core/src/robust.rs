//! Robust regression: Huber and quantile (docs/PLAN.md §4.5).
//!
//! IRLS-style reweighting on the EW-ridge update: each row's weight is scaled by
//! the robust weight of its *prior* residual, so the reweighting is still
//! out-of-sample (the residual comes from the prediction made before the update).
//!
//! Huber, with `d = huber_delta` in units of the target's residual scale `s_j`:
//!
//! ```text
//! w_robust = 1                 if |r| <= d * s
//!          = d * s / |r|       otherwise
//! ```
//!
//! Quantile (check loss at level tau) does not reweight: it takes one Newton
//! step on the check loss smoothed by a uniform kernel of half-width
//! `h = width * s`, linearised at the fit the row was scored with. The
//! smoothed loss has curvature `1/(2h)` inside the band and none outside, so
//! with `psi(r) = tau' - 1{r < 0}` the row is:
//!
//! ```text
//! |r| <  h:  a least-squares row, target y + 2h(tau' - 1/2)
//! |r| >= h:  no weight in the Gram; 2h * psi(r) * z into the cross-moment
//! ```
//!
//! `width(n)` and `tau'` are [`quantile_band`]'s: the width with the least
//! squared error at `n` rows, and never so narrow that it holds fewer rows
//! than a fit needs; and the level whose smoothed equation the `tau`-quantile
//! solves, which tends to `tau` as the band narrows.
//!
//! Both arms come from one identity: the Newton system's row is
//! `z z' beta = z z' beta_prior + 2h * psi(r) * z`, and inside the band
//! `2h * psi(r) = 2h(tau' - 1/2) + r`, which folds the prior fit back out. The
//! IRLS weight this replaced, `psi(r)/r`, is that step's *secant* where this is
//! its tangent, and it is unbounded as `r -> 0`: a row whose prior residual
//! happened to be near zero kept a weight of up to `1/quantile_eps` for ever,
//! and the fit settled a fraction `1/(1 + ln(1/eps))` of the way from the mean
//! of its own past fits to the quantile regression -- 0.164 short of
//! `statsmodels`' `QuantReg` at the median of a skewed noise after 20 000 rows,
//! and 0.477 at the 0.9 quantile (review 2026-09-12, N9).
//!
//! A nudge enters the cross-moment, a mean, as a step over the band's
//! weight, and the step is bounded so that the next solve moves the row's
//! prediction by at most its residual: the linearisation holds inside the
//! band, and a step past the row's own target is more than one term of the
//! score can justify.
//!
//! ```text
//! |step| <= |r| / (1 + u' A^-1 u)    (u' A^-1 u through the origin)
//! ```
//!
//! `A` is the band system the solve factorizes: the centred Gram over the
//! kept features, scaled under `standardize`, plus the ridge, or the raw
//! Gram through the origin. `u` is the row's deviation from the band's
//! means over the same columns, scaled alike, or its raw values through the
//! origin. The bound dates from review 2026-09-26 (G2), which read the
//! row's leverage off the Gram's diagonal; the full leverage `u' A^-1 u`
//! is review 2026-10-05's (TC1b).
//!
//! `r` is what the rows since the last solve have left of the residual, not
//! the whole of it, where as many copies of the row's step as the weight
//! since the solve holds would pass its target: those rows were scored at
//! the same fit, and the solve takes the sum of their steps
//! ([`Robust::left_of_residual`]; task 1017).
//!
//! **Which rows are Newton's.** A Newton step needs a Hessian, and only the
//! band's rows have one. A row is a least-squares row until the fit's
//! predictions are known to within the noise -- the estimation variance of a
//! row it has not seen, `σ² (1/n + (k − 1)/(n − k − 1))` over `n` rows, at
//! most `σ²`, about two rows a coefficient ([`Robust::leans`]) -- and until
//! a band holding that many rows shifts the fit by no more than its own noise
//! can hide: at `n` rows by Kish's size, `(Σ v)²/Σ v²` at the rows' decayed
//! weights `v = λᵃ ω`, one threshold for a level and a count of
//! coefficients ([`QuantileBand`]). At eleven coefficients it is 22 rows at
//! the median, 30 at 0.9 and 186 at 0.99. So a tail under a half-life, whose
//! band by the bandwidth alone would hold a few rows at its edge, has either
//! a band wide enough to step on or least-squares rows.
//!
//! **A feature that has stood still.** Rows outside the band leave the Gram
//! as it is, so a feature that has had one value in the band has no curvature
//! there when a row outside it moves the feature. That row enters the Gram,
//! at the check loss's secant weight and its own target, and the target is
//! solved on it ([`Robust::gives_first_spread`]; task 1129). About one row
//! a feature is taken so; as the weight of every row, the secant is what the
//! first paragraphs refuse.
//!
//! **What is served.** Least squares fits the mean, and a Newton fit the
//! smoothed loss under a normal reference, so the prediction served is the
//! fit's plus the constant that puts its residuals at their `tau`-quantile
//! ([`quantile_level`]), one rule on both, so nothing jumps where the one
//! follows the other. The residuals are those at the fit as it stands: of the
//! rows the refit holds, exactly, and shrunk by how surely they say that it is
//! not 0; and after them from a sketch, re-centred as the fit moves and let go
//! once the targets show that the level read from it is not theirs. The prediction is
//! withheld until the fit is known to within the noise at Kish's size
//! ([`Robust::serving`]). The fit learns from its own prediction, without the
//! level.
//!
//! **A band the data has left** takes least-squares rows until it holds a row
//! a coefficient again. A row at the input bound sets the Gram and the
//! cross-moment at its own scale, and a mean-form accumulator forgets only
//! through rows entering it; every later row is outside the band (its
//! residual is at the bound's scale, where the band is a fraction of it), so
//! only nudges would arrive, each `2h * psi * z` over the band's weight --
//! nothing beside the bound's moments until that weight has decayed to
//! nothing, and a step that outgrows the band once it has: the fit
//! oscillates, the band's weight underflows after 1400 half-lives, and the
//! prediction is withheld (the bounded-extremes contract). From one row a
//! coefficient up an outside row's step, `2h * |psi| / wj`, lands inside the
//! band.
//!
//! `s` is the residual scale of that target as the row arrives (under the
//! RMS, the EW residual std; under the MAD, below, the EW median of `|e|`
//! over `Φ⁻¹(3/4)`, which a quantile fit's band reads too). The target has one once it is
//! finite and above 0 (under the RMS, once `s²` is); before that -- no residual yet,
//! or every one so far exactly zero -- there is nothing to judge an outlier
//! against, and Huber down-weights no row: its weight is 1. Nor is there a
//! band to draw, and a quantile row is a least-squares row, as in its
//! warm-up. `s` was taken as 1 there, a cut and a band in the target's own
//! units, so a target in millions had its first predicted rows
//! down-weighted as outliers and one in millionths none, and a quantile
//! band drawn there, past the warm-up, put a target in millionths up to 2e5
//! of its own units off on the scaling test's stream (task 177). `s²`'s
//! weight is not consulted: `s²` is written only by a row of positive
//! weight, and a mean-form estimate keeps its value across a gap while its
//! weight ages, as the fit itself does (CLAUDE.md hard rule 8).
//!
//! **`min_weight` withholds the output alone** (docs/PLAN.md task 278,
//! D10). The fit learns from the prediction it makes on a row the gate
//! withholds: the scale takes its residual, Huber weighs it, the band is
//! drawn around it. So the fit is the same at any `min_weight`. What a
//! target's first prediction waits for, reported or learned from, is the
//! model's own floor ([`RobustCfg::floor`]): its first row per coefficient
//! with weight, counted once and again after its history is forgotten, the
//! row it reaches them solving it. Before schema 64 the gate held learning
//! back instead -- a withheld row taught the scale nothing and Huber took it
//! at weight 1, and the first solve waited for `min_weight` -- and a state
//! written then goes on that way ([`RobustCfg::min_weight_holds_learning`]).
//!
//! **The Huber cut's scale is a configuration, `huber_scale`**
//! ([`HuberScale`]; docs/PLAN.md task 271, docs/HUBER.md):
//!
//! - **`Mad`**, a spec's default: `s = m / Φ⁻¹(3/4)`, `m` the EW median of
//!   `|e|` read from one [`EwQuantile`] at 0.5 per target (within
//!   `tanh(1/128)` of the exact EW median; bounded to [`MAD_BAND_OCTAVES`]
//!   either side of the median, task 271 (b)), fed the residuals and raw
//!   weights `σ²` is. An outlier moves a median by its weight whatever its
//!   size, so the outliers cannot widen the cut drawn to catch them, and a
//!   fit's first residuals -- the level's size, while the intercept is near
//!   0 -- leave it once the fit has the level. At 5% one-sided outliers on a
//!   target at 1,000 with no decay the slope is 2.041 where statsmodels'
//!   converged `RLM` with the MAD gives 2.039.
//!
//!   **Where the rows are held, the MAD is read from them.** A sketch's
//!   buckets are fixed points of `log2`, so values scaled by a factor other
//!   than a power of two regroup across their edges and its median moves by
//!   up to a bucket (about 1.6%), where it should move by the factor. An
//!   anchor -- bucketing `|e| / a` -- removes that only where `a` is
//!   scaled with the residuals to a rounding of their size, and no anchor
//!   chosen from residuals seen one at a time is: the first is rounded at
//!   the target's level, not at its own size, and a start whose residuals
//!   are all small beside what follows defeats any count of them; the
//!   level they were formed at moves under a level shift where they do not
//!   ([`EwQuantile`]'s "Where the anchor is set"). So the scale chooses no
//!   anchor from one pass. While a target's refit waits
//!   ([`RobustCfg::refit_rows`]), its buffer holds each row's one-pass
//!   `|e|` beside it, and `s` is their exact weighted median at the
//!   scale's weights over `Φ⁻¹(3/4)` -- an order statistic, which scales
//!   with the residuals to a single residual's rounding, rounding being
//!   monotone -- and the sketch takes nothing. The refit then builds the
//!   sketch from the converged residuals, anchored at their weighted
//!   median ([`crate::huber_refit::one_pass_sketch`]), and a refit that
//!   never runs -- given up, abandoned, failed -- builds it the same way
//!   from the one-pass `|e|` held. With the refit off nothing is held, and
//!   the sketch keeps the grid fixed at 1 ([`EwQuantile::anchored`]):
//!   reads in two units of the same stream differ by up to a bucket, and a
//!   power of two scales them to the bit. A state written before schema
//!   65 goes on as it was: its sketches anchored at their first `|e|`, and
//!   a buffer that holds no `|e|` read through the sketch it fed.
//! - **`Rms`**: `s = √σ²`, the plain EW mean of squared residuals, in which
//!   the rows Huber down-weights count at full weight, so an outlier
//!   inflates the scale the next rows' cuts are drawn in, and without decay
//!   the first residuals stay in it for good (review 2026-09-12, D4; C-1 of
//!   review round 9): 2.676 on the same stream, least squares 4.05. The
//!   only scale before schema 63, and what a state written before it loads
//!   as ([`HuberScale::of_a_state_before_63`]).
//!
//! Either ages on `huber_scale_decay`, the model's decay unless given: a
//! robust scale holds the fit back after a level shift until the median
//! itself has moved (every post-shift row is an outlier until then), and a
//! shorter memory follows the shift sooner (docs/HUBER.md §4).
//!
//! **A quantile fit's band is drawn in the MAD too**, on the model's clock
//! (docs/PLAN.md task 278, D-Q). In the RMS, the only scale before schema
//! 64 and what a quantile state written before it keeps, a wild row
//! inflated the band drawn to bound its pull: at 5% one-sided wild targets
//! (a hundred noise deviations) the RMS stood near 11 against a noise of
//! 0.5, the band of 0.2 of it held every clean row as a least-squares row
//! and gave every wild row a pull of the band's width, and all 50 seeds
//! ended more than 0.05 from statsmodels' `QuantReg` on the same rows (the
//! worst 0.098 at 5%, 0.98 at 20%). The median of `|e|` moves by a wild
//! row's weight, not its size, so the band stays the clean rows' width.
//!
//! **Each target's first rows are refit to convergence once**
//! ([`RobustCfg::refit_rows`]): `huber`'s by IRLS ([`crate::huber_refit`]),
//! a quantile fit's to the minimum of the smoothed check loss at the band
//! its own residuals draw (`quantile_refit`; docs/PLAN.md task 278, D-Q2).
//! Without decay one pass keeps every row in its sums as it took it: the
//! warm-up's least-squares rows, and the rows a band drawn around a pulled
//! fit held, at full weight for good.
//!
//! Because the weights are per target, the `S` accumulator is per target here
//! (one [`EwCov`] each) — unlike [`crate::EwRidge`], which shares one.
//!
//! **Each coefficient's data share** (`support_coef`; docs/PLAN.md task 116,
//! docs/WARMUP-AND-CONVERGENCE.md §2.2). The ridge is mean-form: each solve
//! inverts `A = G + λI`, `G` the band Gram -- the rows as the loss weighs
//! them, centred and scaled as the solve scales them, or raw through the
//! origin -- and `λ` the ridge plus any jitter the factor needed. So
//! `S = G A⁻¹ = I − λ A⁻¹` is the shrinkage matrix, and
//!
//! ```text
//! support_coef_j = S_jj = 1 − λ (A⁻¹)_jj    in [0, 1]
//! ```
//!
//! is the share of coefficient `j` the data, as the robust loss weighs it,
//! determined rather than the ridge: `ewridge`'s statistic on the system
//! this model solves. Taken at each solve, `O(k³)`, and kept per target;
//! NaN in the intercept's slot, 0 for a column the solve dropped.

use serde::{Deserialize, Serialize};

use std::sync::{Arc, OnceLock};

use crate::ewcov::HeldSteps;
use crate::huber_refit::{
    Event, REFIT_PASSES, REFIT_ROUNDING, RefitBuf, Rows, converged, fitted, fitted_terms,
    huber_weights, kish_of_weights, rebuild_scale, scale_of, scale_of_quantile,
};
use crate::model::{Fit, ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::since::Since;
use crate::solve::{CholWork, QuadWork, dot_aug_inline};
use crate::{Decay, EwCov, EwQuantile, IQR_BAND_OCTAVES, SignedEwQuantile, SpdFactor};

mod bread_penalty;
mod norms;
mod older_squares;
mod quantile_band;
mod quantile_centre;
mod quantile_level;
pub use norms::HuberNorm;
pub(crate) use quantile_band::{Drawn, QuantileBand};
use quantile_level::{HeldResiduals, LevelStore, held_level};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobustLoss {
    /// Huber with `delta` in units of the residual scale
    /// ([`RobustCfg::huber_scale`]).
    Huber {
        #[serde(with = "crate::humanfloat::f64_or_tag")]
        delta: f64,
    },
    /// Quantile regression at level `tau`.
    Quantile { tau: f64 },
}

/// `Φ⁻¹(3/4)`, the third quartile of the standard normal: the median of
/// `|Z|` for `Z` standard normal, so `median|e| / Φ⁻¹(3/4)` is the normal's
/// standard deviation for normal errors, the MAD's consistency constant.
/// A literal, not a libm result (CLAUDE.md, no libm in the state); held to
/// scipy's `norm.ppf(0.75)` by `tests/test_huber_scale.py`.
pub const NORMAL_Q3: f64 = 0.674_489_750_196_081_7;

/// The scale a Huber cut is drawn in, per target (the module docs;
/// docs/PLAN.md task 271).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HuberScale {
    /// The exponentially weighted median of `|e|` over [`NORMAL_Q3`]: one
    /// [`EwQuantile`] at 0.5 per target, within its `tanh(1/128)` of the
    /// exact EW median. Breakdown 50%: an outlier moves the median by one
    /// row's weight whatever its size.
    Mad,
    /// The exponentially weighted root mean square of `e`, `√σ²`. Breakdown
    /// 0: one wild row sets it.
    Rms,
}

impl HuberScale {
    /// What a configuration written before schema 63, which had no such
    /// field, was fitted with: the root mean square, the only scale there
    /// was. A spec's default is [`HuberScale::Mad`]; a state's missing
    /// field is not a spec left at its default but a fit made under the
    /// RMS, and it must go on as one, to the bit (CLAUDE.md hard rule 5).
    pub fn of_a_state_before_63() -> Self {
        Self::Rms
    }

    /// The word a spec spells it with.
    pub fn word(self) -> &'static str {
        match self {
            Self::Mad => "mad",
            Self::Rms => "rms",
        }
    }
}

/// A target's MAD scale from its sketch of `|e|`: the median over
/// [`NORMAL_Q3`], once it is finite and above 0. `None` before any
/// residual, or while at least half the weight is on residuals of exactly
/// 0: no scale to judge an outlier against (the module docs).
pub(crate) fn mad_scale(q: &EwQuantile) -> Option<f64> {
    let s = q.get(0)? / NORMAL_Q3;
    (s > 0.0 && s.is_finite()).then_some(s)
}

/// The octaves a MAD sketch keeps either side of its median's bucket
/// ([`EwQuantile::bounded`]): 16 octaves in all, so a median that falls
/// from the start-up residuals to the noise's by up to a factor of 2^16
/// folds nothing it later reads (docs/PLAN.md task 271 (b)).
pub const MAD_BAND_OCTAVES: u32 = 8;

/// Default numerical floor under `quantile`'s vanishing *conquer* bandwidth
/// `((k + ln max(n, 1)) / n)^0.4` when no explicit `quantile_eps` is given.
pub const QUANTILE_EPS_FLOOR: f64 = 1e-6;

/// Relative smoothing band half-width `h / s` for `quantile`:
/// `max(eps, min(1.0, ((k + ln max(n, 1)) / n)^0.4))`.
pub(crate) fn quantile_width(eps: f64, k: usize, n: f64) -> f64 {
    let rate = if n > 0.0 && n.is_finite() {
        let num = k as f64 + n.max(1.0).ln();
        (num / n).powf(0.4).min(1.0)
    } else {
        1.0
    };
    eps.max(rate)
}

/// A row `x` that target `j` learned at weight `w`, the rows before it aged by
/// `lam`, in the features' moments the fit keeps for its scales and in those its
/// level is read at. The Gram's, `gram` before the row with its first `off`
/// places the intercept's, are neither: it holds a Newton fit's band alone.
/// What comes back is the share of the row's weight its level takes it at.
#[inline]
fn features_learn(
    spread: &mut [crate::EwDiag],
    level: &mut [LevelStore],
    j: usize,
    (x, lam, w): (&[f64], f64, f64),
    (gram, off): (&crate::EwCov, usize),
) -> f64 {
    if let Some(d) = spread.get_mut(j) {
        d.update(x, lam, w);
    }
    match level.get_mut(j) {
        Some(q) => level_features(q, (x, lam, w), (gram, off)),
        None => 0.0,
    }
}

/// [`features_learn`]'s for a level. Out of line: `huber` keeps none, and its
/// row is the shorter without the code.
#[inline(never)]
fn level_features(
    level: &mut LevelStore,
    (x, lam, w): (&[f64], f64, f64),
    (gram, off): (&crate::EwCov, usize),
) -> f64 {
    let centre = level.centre_mut();
    centre.update(x, lam, w, |i| gram.var(i + off))
}

/// One signed residual sketch per target for `quantile` under [`HuberScale::Mad`],
/// none under [`HuberScale::Rms`].
pub(crate) fn iqr_sketches(scale: HuberScale, anchored: bool, n: usize) -> Vec<SignedEwQuantile> {
    match scale {
        HuberScale::Mad => vec![
            if anchored {
                SignedEwQuantile::anchored(IQR_BAND_OCTAVES)
            } else {
                SignedEwQuantile::bounded(IQR_BAND_OCTAVES)
            }
            .expect("IQR band in range");
            n
        ],
        HuberScale::Rms => Vec::new(),
    }
}

/// Whether a restored `quantile` state's signed residual sketches match its scale
/// and anchoring setting.
pub(crate) fn iqr_sketches_fit(
    scale: HuberScale,
    anchored: bool,
    n: usize,
    q: &[SignedEwQuantile],
) -> bool {
    match scale {
        HuberScale::Mad => {
            q.len() == n
                && q.iter()
                    .all(|s| s.has_shape() && s.is_anchored() == anchored)
        }
        HuberScale::Rms => q.is_empty(),
    }
}

/// One sketch of `|e|` per target under the MAD, none under the RMS;
/// anchored ([`EwQuantile::anchored`], the grid fixed at 1 until a refit
/// anchors it) where the cfg says so ([`RobustCfg::mad_anchor`]).
pub(crate) fn mad_sketches(scale: HuberScale, anchored: bool, n: usize) -> Vec<EwQuantile> {
    match scale {
        HuberScale::Mad => vec![
            if anchored {
                EwQuantile::anchored(&[0.5], MAD_BAND_OCTAVES)
            } else {
                EwQuantile::bounded(&[0.5], MAD_BAND_OCTAVES)
            }
            .expect("0.5 is in (0, 1) and the band in range");
            n
        ],
        HuberScale::Rms => Vec::new(),
    }
}

/// Whether a restored state's sketches are the ones its scale keeps: `n`
/// sketches at the level 0.5 under the MAD, each one a sketch that can be
/// read and added to and anchored exactly when the cfg says so, and none
/// under the RMS.
pub(crate) fn mad_sketches_fit(
    scale: HuberScale,
    anchored: bool,
    n: usize,
    q: &[EwQuantile],
) -> bool {
    match scale {
        HuberScale::Mad => {
            q.len() == n
                && q.iter().all(|s| {
                    s.levels() == [0.5] && s.has_shape() && s.anchor().is_some() == anchored
                })
        }
        HuberScale::Rms => q.is_empty(),
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RobustCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    pub loss: RobustLoss,
    pub ridge: f64,
    pub standardize: bool,
    pub min_weight: f64,
    /// Solve cadence in clock units; <= 0 solves every row. Measured from
    /// the last solve on the rows' stamps, the decayed clock held exactly,
    /// where the caller hands them (`since::Since`, docs/PLAN.md task 180).
    /// A row of weight 0 never solves: a solve due on one waits for the next
    /// row with weight (hard rule 9, docs/PLAN.md task 214).
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub solve_every: f64,
    /// Row cap between solves, counted on the rows with weight.
    pub max_rows_between_solves: u32,
    /// The default cadence (docs/PLAN.md task 115 (b)): solve once the weight
    /// learned since the last solve reaches this share of the weight the fit
    /// holds, in place of `solve_every`'s clock. In steady state that is the
    /// clock's own `half_life / 50` at a share of `ln 2 / 50`; where they part
    /// -- warm-up, after a gap, a half-life far longer than the stream -- it
    /// keeps the fit that close to its data, where the clock solved once and
    /// never again. `None` keeps the clock.
    #[serde(default)]
    pub solve_share: Option<f64>,
    /// Half-width of the band a quantile fit takes its Newton step in, in
    /// units of the residual scale `s`: rows inside carry the curvature, rows
    /// outside only the score (the module docs). It was the floor under `|r|`
    /// in an IRLS weight, bounding a weight rather than naming a band (review
    /// 2026-09-12, N9).
    pub quantile_eps: f64,
    /// The scale the Huber cut is drawn in (the module docs). A state
    /// written before schema 63 has no such field and was fitted under the
    /// RMS, so it loads as [`HuberScale::Rms`]
    /// ([`HuberScale::of_a_state_before_63`]), where a spec's default is
    /// the MAD. A quantile fit's band is drawn in it too: a spec builds
    /// [`HuberScale::Mad`], and a quantile state written before schema 64
    /// says [`HuberScale::Rms`], the band's only scale then, and goes on in
    /// it (docs/PLAN.md task 278, D-Q).
    #[serde(default = "HuberScale::of_a_state_before_63")]
    pub huber_scale: HuberScale,
    /// The scale's own memory: `None` ages it on the model's `decay`, as
    /// before schema 63. Huber only.
    #[serde(default)]
    pub huber_scale_decay: Option<Decay>,
    /// Named subsets of the features (0-based, the intercept excluded),
    /// each a fit of its own from the same per-target sums, as
    /// [`crate::EwRidgeCfg::feature_sets`] are; output slots are
    /// target-major, then set. Empty: one fit over every feature. Huber
    /// only. A row's Huber weight is one number per target, since the sets
    /// share the target's Gram, so it is read from the residual of the
    /// largest set ([`Self::weighing_set`]): weighting each set by its own
    /// residual would need a Gram per set (docs/PLAN.md task 272 (a)).
    /// State since schema 63, empty in a state written before it.
    #[serde(default)]
    pub feature_sets: Vec<(String, Vec<usize>)>,
    /// RLS's decaying prior on the sum scale in place of the ridge on the
    /// means, as [`crate::EwRidgeCfg::ridge_scale`]: each target solves
    /// `(W_j S_j + p_j · m_j · ridge · I) β = W_j r_j` over its raw moments,
    /// `W_j` the weight its sums hold (Huber's reweighted rows), `p_j` the
    /// product of the decay factors they have aged by, so the prior fades as
    /// the rows arrive and the intercept is penalized with the slopes, and
    /// `m_j` its rows' mean weight, so that the prior is `ridge` rows of the
    /// stream's own size and a factor on every weight moves no fit. At
    /// `huber_delta = inf` that is `rls`'s fit, and `ewridge`'s under the
    /// same setting. Huber only, and refused beside `standardize` and two or
    /// more feature sets, as `ewridge`'s is (docs/PLAN.md task 272 (a)).
    /// State since schema 63, false in a state written before it.
    #[serde(default)]
    pub ridge_scale: bool,
    /// Report each target's residual scale `s` with every prediction, as
    /// [`crate::Extra::Huber`]: the scale the row's Huber cut is drawn in,
    /// read before the row's own residual enters it, so a caller can use it
    /// as a weight or a scoring scale that is causal by construction. NaN
    /// where the target has no scale yet (the module docs). Huber only
    /// (docs/PLAN.md task 272 (a)). State since schema 63, false in a state
    /// written before it.
    #[serde(default)]
    pub emit_scale: bool,
    /// Each target's first `refit_rows` learned rows refit to convergence,
    /// once, and its residual scale rebuilt from the converged residuals
    /// ([`crate::huber_refit`]): a spec's `huber_refit_rows`, on by default;
    /// 0 is off. Not beside `ridge_scale` nor an infinite `huber_delta`. A
    /// quantile fit's is a spec's `quantile_refit_rows`, the converged
    /// smoothed check-loss fit of those rows (`robust::quantile_refit`;
    /// docs/PLAN.md task 278, D-Q2), from three rows a coefficient up. A
    /// spec that names no count runs the adaptive refit
    /// ([`Robust::adapt_refit`]), its count then the rows `max_state_bytes`
    /// holds ([`crate::adaptive_refit_cap_rows`]), its tries kept in the
    /// buffers. A state written before schema 64 has no such field and was
    /// fitted without a refit, so it loads as 0 and goes on as it was, never
    /// refitting rows its stream has long passed.
    #[serde(default)]
    pub refit_rows: u32,
    /// Whether each MAD sketch is anchored ([`EwQuantile::anchored`]): a
    /// refit's rebuilt sketch buckets `|e|` in units of its residuals'
    /// weighted median, so the scale, and the fit it weighs, moves with a
    /// rescaled target by the factor to rounding, where the fixed buckets
    /// moved it by up to a bucket at any factor but a power of two; a
    /// sketch no refit anchors keeps the grid fixed at 1, the fixed buckets
    /// (the module docs). A spec sets it. A state written before schema 64
    /// has no such field and its sketches bucket `|e|` as it is, so it
    /// loads as `false` and goes on as it was, to the bit; one written at
    /// 64 anchored each sketch at its first `|e|` and goes on so.
    #[serde(default)]
    pub mad_anchor: bool,
    /// Whether `min_weight` holds learning back as well as the output, as
    /// it did before schema 64: a row it withheld had no prediction, so
    /// its residual taught the scale nothing and Huber weighed it at 1,
    /// and the first solve waited for the row whose weight reached it (and
    /// a late target's for its own threshold). A spec builds `false`:
    /// `min_weight` withholds the output alone, the fit learns from the
    /// prediction it would have made, its first solve falls on the first
    /// row with weight, and a target's first rows each solve it until it
    /// holds a row per coefficient ([`Robust`]'s `own_solve`), so a fit is
    /// the same with any `min_weight`. A state written before
    /// schema 64 has no such field and was fitted the old way, so it loads
    /// as `true` and goes on to the bit
    /// ([`RobustCfg::gate_held_learning_before_64`]).
    #[serde(default = "RobustCfg::gate_held_learning_before_64")]
    pub min_weight_holds_learning: bool,
    /// The refit of the first rows over a span of the clock in place of
    /// `refit_rows` (docs/PLAN.md task 538): a target's rows from its first
    /// learned row through the first at least this many clock units after
    /// it, once they hold [`Self::span_refit_least`] rows. Its buffers grow
    /// as the rows come, held to `max_state_bytes` a
    /// group.
    #[serde(default)]
    pub refit_clock: Option<f64>,
    /// The bytes a group's refit buffers may hold under a span of the
    /// clock: `None` is 256 KB, at most the run's max_total_bytes (docs/PLAN.md task 538).
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// M-estimator weight function for `huber`: Huber's monotone cut by
    /// default, or one of four redescending norms (`tukey`, `andrews`,
    /// `hampel`, `ramsay`). Huber only.
    ///
    /// Custom `Serialize` skips this field (and `refit_clock`/`max_state_bytes`
    /// when `None`) whenever `norm` is `Huber`, keeping existing bytes
    /// identical; when non-default, all trailing fields are written
    /// explicitly, the layout every state saved since holds.
    #[serde(default)]
    pub norm: HuberNorm,
}

impl Serialize for RobustCfg {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        struct HumanF64(f64);
        impl Serialize for HumanF64 {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                crate::humanfloat::f64_or_tag::serialize(&self.0, s)
            }
        }
        let custom_norm = !self.norm.is_huber();
        let has_cap = custom_norm || self.max_state_bytes.is_some();
        let has_clock = has_cap || self.refit_clock.is_some();
        let len = 20 + usize::from(has_clock) + usize::from(has_cap) + usize::from(custom_norm);
        let mut st = serializer.serialize_struct("RobustCfg", len)?;
        st.serialize_field("n_features", &self.n_features)?;
        st.serialize_field("n_targets", &self.n_targets)?;
        st.serialize_field("fit_intercept", &self.fit_intercept)?;
        st.serialize_field("decay", &self.decay)?;
        st.serialize_field("loss", &self.loss)?;
        st.serialize_field("ridge", &self.ridge)?;
        st.serialize_field("standardize", &self.standardize)?;
        st.serialize_field("min_weight", &self.min_weight)?;
        st.serialize_field("solve_every", &HumanF64(self.solve_every))?;
        st.serialize_field("max_rows_between_solves", &self.max_rows_between_solves)?;
        st.serialize_field("solve_share", &self.solve_share)?;
        st.serialize_field("quantile_eps", &self.quantile_eps)?;
        st.serialize_field("huber_scale", &self.huber_scale)?;
        st.serialize_field("huber_scale_decay", &self.huber_scale_decay)?;
        st.serialize_field("feature_sets", &self.feature_sets)?;
        st.serialize_field("ridge_scale", &self.ridge_scale)?;
        st.serialize_field("emit_scale", &self.emit_scale)?;
        st.serialize_field("refit_rows", &self.refit_rows)?;
        st.serialize_field("mad_anchor", &self.mad_anchor)?;
        st.serialize_field("min_weight_holds_learning", &self.min_weight_holds_learning)?;
        if has_clock {
            st.serialize_field("refit_clock", &self.refit_clock)?;
        }
        if has_cap {
            st.serialize_field("max_state_bytes", &self.max_state_bytes)?;
        }
        if custom_norm {
            st.serialize_field("norm", &self.norm)?;
        }
        st.end()
    }
}

/// A target's band system as a solve factorizes it -- `A`, the band Gram
/// over the kept columns, scaled, with the ridge on its diagonal -- the
/// columns kept and their scales: what a nudge reads its row's full leverage
/// from (review 2026-10-05, TC1b). `factor` is `None` where no column was
/// kept: a step then moves the intercept alone, and through the origin
/// nothing. A scale of a column not kept can be infinite (a variance that
/// overflowed), so the scales are written with [`crate::humanfloat`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BandSystem {
    factor: Option<SpdFactor>,
    keep: Vec<usize>,
    #[serde(with = "crate::humanfloat::vec_f64_or_tag")]
    s: Vec<f64>,
}

/// Each target's [`BandSystem`], kept for the nudges between solves: decay
/// moves neither the band Gram's moments nor `A`, and a row inside the band
/// moves the Gram, and the system with it where the move is exact
/// ([`Robust::move_band_system`]) or drops it, for the next nudge to build
/// again (task 170). Only a quantile fit keeps one: its nudges are the one
/// reader. State since schema 33: a system kept from a solve or built at a
/// nudge holds the Gram's system to the bit, but one a band row moved holds
/// it to rounding ([`SpdFactor::MAX_MOVES`]), and a model restored without
/// it built a fresh one where the saved model read the moved one, so a
/// resumed fit at `ridge = 0` parted from the uninterrupted one by a
/// rounding (`1e-13`). Saved, a restored model reads the factor the saved
/// one held, its moves and its cap with it, and two models with different
/// systems are not equal. A model state written before 33 carries none,
/// and its first nudge builds one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
struct BandSystems(Vec<Option<BandSystem>>);

impl BandSystems {
    /// Target `j`'s slot among `n`, the slots made on first use (a model
    /// state written before schema 33 carries none).
    fn slot(&mut self, n: usize, j: usize) -> &mut Option<BandSystem> {
        if self.0.len() != n {
            self.0 = vec![None; n];
        }
        &mut self.0[j]
    }
}

/// A nudge's working space, kept between rows so that reading a row's
/// leverage allocates nothing ([`Robust::nudge_movement`]; task 170): the
/// row's scaled deviations, and the column their quadratic form is solved
/// in. Not state, and equal whatever it holds.
#[derive(Debug, Clone, Default)]
struct NudgeScratch {
    u: Vec<f64>,
    work: QuadWork,
}

impl PartialEq for NudgeScratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// What one row does to a target's accumulators ([`Robust::row_update`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum RowUpdate {
    /// A weighted least-squares row: `w` into the Gram, `target` into the
    /// cross-moment.
    Fit { w: f64, target: f64 },
    /// A row outside the quantile band: the Gram takes nothing, the
    /// cross-moment takes `nudge * z` (review 2026-09-12, N9).
    Nudge { nudge: f64 },
}

/// Rows per coefficient a quantile fit's refit of its first rows needs
/// before it is a batch quantile fit rather than the warm-up's least
/// squares, and the least a quantile span refit closes on (review
/// 2026-09-12, N9: at one row per coefficient the Gram is near singular and
/// the ridge turns it into coefficients in the hundreds; three was stable at
/// every bandwidth and feature count tried). The stream's own warm-up reads
/// no count: it leaves least squares by the row's leverage
/// ([`Robust::row_update`]).
pub(crate) const WARM_ROWS: f64 = 3.0;

impl RobustCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// The fits per target: one per feature set, or one over every feature.
    pub fn n_sets(&self) -> usize {
        self.feature_sets.len().max(1)
    }

    /// The set whose prediction a row's Huber weight and the residual scale
    /// read: the one with the most features, the first of them where two
    /// tie, and 0 without sets (the field's docs).
    pub fn weighing_set(&self) -> usize {
        let mut best = 0;
        for (i, (_, idx)) in self.feature_sets.iter().enumerate() {
            if idx.len() > self.feature_sets[best].1.len() {
                best = i;
            }
        }
        best
    }

    /// Set `c`'s features, `None` without sets: every feature.
    fn set_of(&self, c: usize) -> Option<&[usize]> {
        self.feature_sets.get(c).map(|(_, idx)| idx.as_slice())
    }

    /// The model a spec names this loss by, which every message leads with:
    /// `huber` or `quantile`, where it said `robust`, a name no spec has
    /// (review 2026-10-06, CF5; docs/PLAN.md task 196, N1).
    pub fn kind(&self) -> &'static str {
        match self.loss {
            RobustLoss::Huber { .. } => "huber",
            RobustLoss::Quantile { .. } => "quantile",
        }
    }

    /// What a configuration written before schema 64, which had no
    /// [`Self::min_weight_holds_learning`], was fitted with: a gate that held
    /// learning back too. It must go on as one, to the bit (CLAUDE.md hard
    /// rule 5).
    pub fn gate_held_learning_before_64() -> bool {
        true
    }

    /// The weight at which a fresh model's first solve fires, where the
    /// gate holds learning back: `min_weight` ([`Self::min_weight_holds_learning`]).
    /// Otherwise no weight fires it: each target's own floor does
    /// ([`Robust`]'s `own_solve`).
    fn first_solve_at(&self) -> f64 {
        if self.min_weight_holds_learning {
            self.min_weight
        } else {
            f64::INFINITY
        }
    }

    /// The model's own floor: a target predicts once it has been present,
    /// with weight, on a row per coefficient, so no prediction, reported or
    /// learned from, is read off a fit of fewer rows than unknowns, which
    /// only the ridge determines. A count of its first rows, not decayed:
    /// a fit needs them once, and a half-life too short to hold them at a
    /// time (one row with one feature) is the caller's memory to choose,
    /// not a fit to withhold for good; a count, so a weight's scale does
    /// not reach it (task 147). Not `min_weight`, a gate on the output
    /// alone (task 278, D10). A state written before schema 64 has none:
    /// its gate stood in this floor's place. Under feature sets the
    /// coefficients counted are the weighing set's, whose prediction the
    /// row is learned from ([`Self::weighing_set`]), so that set is the fit
    /// of a `huber` on its features alone, to the bit.
    fn floor(&self) -> u32 {
        self.floor_at(self.weighing_set())
    }

    /// [`Self::floor`] given the weighing set, which a row reads once
    /// ([`Self::weighing_set`] walks the sets): the floor was read up to
    /// three times a row, and under three feature sets that cost about 0.8%
    /// of `huber`'s row (measured natively, 2026-10-26).
    fn floor_at(&self, weighing: usize) -> u32 {
        if self.min_weight_holds_learning {
            return 0;
        }
        let k = self
            .set_of(weighing)
            .map_or(self.n_features, <[usize]>::len)
            + usize::from(self.fit_intercept);
        u32::try_from(k).unwrap_or(u32::MAX)
    }

    pub fn validate(&self) -> Result<(), String> {
        let kind = self.kind();
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("{kind}: {e}")));
        no.take(crate::model::check_solve_share(kind, self.solve_share));
        no.take(crate::model::check_dims(
            kind,
            self.n_features,
            self.n_targets,
        ));
        // The refit's key names the kind's: a quantile state's message
        // named huber's (review round 10, S2-5).
        no.take(crate::clock_span::check_max_state_bytes(
            kind,
            self.max_state_bytes,
        ));
        if let Some(d) = self.refit_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "{kind}: {kind}_refit_span must be a finite number of clock units above 0, \
                     but it is {d}. Give the span of clock whose rows the refit fits, or leave \
                     it out for {kind}_refit_rows."
                ));
            }
            if self.refit_rows > 0 {
                no.refuse(format!(
                    "{kind}: {kind}_refit_span and {kind}_refit_rows = {} are two refits of the \
                     first rows, and a target is refit once. Leave one of them out.",
                    self.refit_rows
                ));
            }
        }
        if self.refit_rows > 0 || self.refit_clock.is_some() {
            // The key the refit was asked for by: its span named its count
            // (review 2026-11-23, SPEC-7).
            let key = if self.refit_clock.is_some() {
                format!("{kind}_refit_span")
            } else {
                format!("{kind}_refit_rows")
            };
            if let RobustLoss::Huber { delta } = self.loss
                && delta == f64::INFINITY
            {
                no.refuse(format!(
                    "{kind}: {key} refits a target's first rows to a Huber fit, but \
                     huber_delta is {delta}, which makes that fit least squares. Set \
                     huber_delta to a finite cut, or leave the refit out."
                ));
            }
            if self.ridge_scale {
                no.refuse(format!(
                    "{kind}: {key} and ridge_scale=\"sum\" cannot both be set: the refit \
                     fits its first rows again after the ridge they were learned under has \
                     faded. Leave out {key}, or ridge_scale."
                ));
            }
        }
        // A quantile fit's refit is a batch quantile fit of the first rows,
        // which three rows a coefficient keep stable (`WARM_ROWS`); a refit
        // of fewer is the warm-up's least squares (`robust::quantile_refit`).
        if matches!(self.loss, RobustLoss::Quantile { .. })
            && self.refit_rows > 0
            && f64::from(self.refit_rows) < WARM_ROWS * self.k_total() as f64
        {
            let least = (WARM_ROWS * self.k_total() as f64) as u64;
            no.refuse(format!(
                "{kind}: quantile_refit_rows must be 0 or at least {least}, three rows for \
                 each coefficient, the fewest a batch quantile fit of the first rows holds \
                 steady on, but it is {}. Set quantile_refit_rows to {least} or more, or to \
                 0 for no refit.",
                self.refit_rows
            ));
        }
        match self.loss {
            RobustLoss::Huber { delta } => {
                if delta <= 0.0 || delta.is_nan() {
                    no.refuse(format!(
                        "{kind}: huber_delta must be above 0, but it is {delta}. Set \
                         huber_delta to a positive cut in units of the residuals' scale, or \
                         to inf for least squares."
                    ));
                }
                if self.norm == HuberNorm::Ramsay && !delta.is_finite() {
                    no.refuse(format!(
                        "{kind}: huber_delta must be finite under norm=\"ramsay\", \
                         but it is {delta}. Set huber_delta to a finite positive value such as \
                         0.3, or use norm=\"huber\"."
                    ));
                }
                if let Some(d) = self.huber_scale_decay {
                    no.take(crate::model::check_scale_decay(kind, d));
                }
            }
            RobustLoss::Quantile { tau } => {
                if !(0.0..=1.0).contains(&tau) || tau == 0.0 || tau == 1.0 {
                    no.refuse(format!(
                        "{kind}: quantile must be above 0 and below 1, but it is {tau}. Set \
                         quantile to the level to fit, such as 0.5 for the median."
                    ));
                }
                if !self.norm.is_huber() {
                    no.refuse(format!(
                        "{kind}: norm applies only to huber, not quantile. Leave \
                         norm out, or fit with huber."
                    ));
                }
                // The band is drawn in the residuals' MAD (a spec's), or
                // their EW root mean square (a state written before schema
                // 64), on the model's clock: a memory of its own is
                // Huber's (docs/PLAN.md tasks 271 and 278, D-Q).
                if self.huber_scale_decay.is_some() {
                    no.refuse(format!(
                        "{kind}: huber_scale_half_life sets how fast the Huber cut's scale \
                         forgets, but a quantile fit has no Huber cut. Leave \
                         huber_scale_half_life out."
                    ));
                }
            }
        }
        if !self.feature_sets.is_empty() && !matches!(self.loss, RobustLoss::Huber { .. }) {
            no.refuse(format!(
                "{kind}: feature_sets applies only to huber, and a quantile fit fits every \
                 feature for each target. Leave feature_sets out, or fit with huber."
            ));
        }
        if self.emit_scale && !matches!(self.loss, RobustLoss::Huber { .. }) {
            no.refuse(format!(
                "{kind}: emit_huber_scale reports the Huber cut's scale, but a quantile fit has \
                 no Huber cut. Leave emit_huber_scale out."
            ));
        }
        if self.ridge_scale {
            if !matches!(self.loss, RobustLoss::Huber { .. }) {
                no.refuse(format!(
                    "{kind}: ridge_scale=\"sum\" applies only to huber. Leave ridge_scale out, \
                     or fit with huber."
                ));
            } else {
                // Each cause its own problem, both where both hold.
                if self.standardize {
                    no.refuse(format!(
                        "{kind}: ridge_scale=\"sum\" fits one ridge on unscaled features, but \
                         standardize is set. Leave out ridge_scale, or set standardize=False."
                    ));
                }
                if self.n_sets() > 1 {
                    no.refuse(format!(
                        "{kind}: ridge_scale=\"sum\" fits one ridge on unscaled features, but \
                         the spec has two or more feature sets. Leave out ridge_scale, or give \
                         one feature set."
                    ));
                }
            }
        }
        for (name, idx) in &self.feature_sets {
            no.take(crate::model::check_feature_set(
                kind,
                name,
                idx,
                self.n_features,
                true,
            ));
        }
        // What the spec layer refuses, refused here too, so the Rust API and
        // a state file are held to it (review 2026-10-06, CC7): a NaN ridge
        // passed `< 0` and failed every solve; a NaN `quantile_eps` passed
        // `<= 0` and read as the band's floor alone, and at `inf` every row
        // was a band row aimed at `y + inf·(tau − 1/2)`.
        if !(self.ridge.is_finite() && self.ridge >= 0.0) {
            no.refuse(format!(
                "{kind}: ridge must be finite and at least 0, but it is {}. Set ridge to 0 for \
                 no shrinkage, or to a finite positive value.",
                self.ridge
            ));
        }
        if !(self.quantile_eps.is_finite() && self.quantile_eps > 0.0) {
            no.refuse(format!(
                "{kind}: quantile_eps must be finite and above 0, but it is {}. Set \
                 quantile_eps to the half-width floor of the band the fit steps in, in units of \
                 the residuals' scale, or leave it unset for the shrinking bandwidth.",
                self.quantile_eps
            ));
        }
        no.take(crate::model::check_min_weight(kind, self.min_weight));
        // A NaN cadence never comes due on the clock, and left the row cap
        // alone to schedule the solves, with no word (review round 5, C6).
        no.take(crate::model::check_solve_every(kind, self.solve_every));
        no.finish()
    }
}

#[derive(Clone, Deserialize)]
pub struct Robust {
    cfg: RobustCfg,
    /// One accumulator per target (the robust weights are per target).
    cov: Vec<EwCov>,
    /// Per target, the weight its accumulators hold: Huber's reweighted rows,
    /// or the quantile band's. The mean-form cross-moment `cross` is over it,
    /// and so is `cov`, whose weight it equals.
    wj: Vec<f64>,
    /// Per target, the rows it was present on at their raw weights, decayed:
    /// what the per-target `min_weight` gate reads (hard rule 8, S2) and the
    /// quantile fit's warm-up counts. `wj` stood in for it, and for the
    /// quantile that is the band's weight, which a half-life caps at the
    /// band's share of the sample (the second review of 2026-09-15, F1).
    wobs: Vec<f64>,
    /// Per target, the same rows counted one each, decayed alike (a row
    /// learned late at the decay it has taken): `wobs`
    /// over the rows' mean weight, which the quantile fit's warm-up and band
    /// floor read so that a weight's scale reaches neither (docs/PLAN.md
    /// task 147: rows at weight 100 left the warm-up on their first row,
    /// and the fit reached 1e51).
    nobs: Vec<f64>,
    /// Per target, the centred cross-moment `c_j = E[(z − m_j)(y − ȳ_j)]`
    /// over `wj`, with `m_j` its accumulator's mean, and `ȳ_j` beside it
    /// (`ybar`). With an intercept slot 0 is exactly 0: `z_0 − m_0 = 0` once
    /// a row has entered. They were kept raw, `E[z·y]`, and the solves read
    /// the raw normal equations or centred them by subtraction, which loses
    /// `level²·ε` -- the whole fit at `1e8` -- where `ewridge` and `lasso`
    /// were moved to centred moments in the 2026-09-12 round and this model
    /// was not (the review of 2026-09-18, S2). A quantile nudge, a sum's worth
    /// of `2h·psi·z` over `wj`, enters as `ȳ += nudge/wj` and `c += nudge·(z
    /// − m)/wj`: the raw step `E[z·y] += nudge·z/wj` transformed exactly.
    cross: Vec<Vec<f64>>,
    ybar: Vec<f64>,
    /// EW residual variance per target (drives the robust scale).
    sig2: Vec<f64>,
    wsig: Vec<f64>,
    /// EW count of *observations* using the raw row weights, i.e. ignoring
    /// what the loss does with them. This is what `n_eff` and `min_weight`
    /// mean everywhere else, so the robust models report it too: Huber scales
    /// the accumulators by its weights and a quantile fit weighs only the rows
    /// inside its band, and the observation count must follow neither. (The
    /// IRLS weights a quantile fit once used reached `2 / quantile_eps`, so
    /// counting them inflated `n_eff` by ~1000x -- T-A5.)
    w_raw: f64,
    /// The last solve's coefficients per target: NaN for a target no solve
    /// gave a fit (review round 4, CC1).
    beta: Option<Fit<Vec<Vec<f64>>>>,
    /// Where `solve_every`'s clock stands: the stamp of the last solve, the
    /// decayed clock held exactly (docs/PLAN.md task 180).
    since_solve: Since,
    rows_since_solve: u32,
    /// Weight learned since the last solve, for `solve_share`.
    #[serde(default)]
    weight_since_solve: f64,
    pub solve_failures: u64,
    /// What each `ybar` leaves out: the mean is `ybar[j] + ybar_lo[j]`
    /// ([`crate::comp`]; docs/PLAN.md task 101). One per target.
    ybar_lo: Vec<f64>,
    /// Each target's band system, kept from its last solve or nudge for the
    /// nudges that follow ([`BandSystems`]): state since schema 33 (task
    /// 170), empty in a state written before it.
    #[serde(default)]
    systems: BandSystems,
    /// Per target, the threshold its own weight is checked against, as a
    /// bank checks it on the output (hard rule 8): the weight at which a
    /// target no solve has fit has its own first solve (docs/PLAN.md task
    /// 195, S9b; [`Self::set_target_min_weight`]). Empty: `min_weight` for
    /// every target.
    #[serde(default)]
    target_min_weight: Vec<f64>,
    /// Per target, each coefficient's data share from the last solve that
    /// fit it, `k_total` long (docs/WARMUP-AND-CONVERGENCE.md §2.2; the
    /// module doc): NaN in the intercept slot and for a target no solve has
    /// fit, 0 for a column the system dropped. Empty before the first solve.
    /// State since schema 45 (docs/PLAN.md task 116).
    #[serde(default)]
    support: Shares,
    /// Per target, the sketch of `|e|` whose median over [`NORMAL_Q3`] is
    /// the Huber cut's scale under [`HuberScale::Mad`]: fed the residuals
    /// and raw weights `sig2` is, and aged on the scale's clock as `wsig`
    /// is. Empty under the RMS, and in a state written before schema 63
    /// (docs/PLAN.md task 271).
    #[serde(default)]
    mad: Vec<EwQuantile>,
    /// Per target, the refit's buffer ([`RobustCfg::refit_rows`]): none
    /// when it is off, and in a state written before schema 64.
    #[serde(default)]
    refit: Vec<RefitBuf>,
    /// Per target, the rows with weight it has been present on, counted to
    /// the model's floor and no further ([`RobustCfg::floor`]): what its
    /// first prediction and first solve wait for. None in a state written
    /// before schema 64, and under the gate that held learning back, which
    /// has no floor.
    #[serde(default)]
    seen: Vec<u32>,
    /// Whether the explicit cadence's first period runs on the default
    /// weight-share schedule (`since::FirstPeriod`; task 278): set by a
    /// spec with a `solve_every` of its own, and cleared on the row that
    /// period ends. Schema 64; `false` in a state written before it, and in
    /// one of 64 saved before the rule, which go on with the explicit
    /// cadence alone, to the bit.
    #[serde(default)]
    first_period_by_share: bool,
    /// Under `standardize`, each target's features' moments over every row
    /// it is learned on with a positive weight, decayed as the model's own
    /// (`wobs`): the scales its solve standardizes by
    /// ([`Self::band_scales_into`]). The band's Gram holds only the rows
    /// near the fit under the quantile loss, and a 0/1 feature constant on
    /// them was dropped, its coefficient 0 where the rows outside the band
    /// held it at 20 (review 2026-11-23, REG-18; the user's decision,
    /// "Scales from every row"). Empty otherwise. Schema 72: a state of 71
    /// or earlier holds none, and starts one at its first row after the
    /// load (rule 5's twenty-ninth exception). Written always.
    #[serde(default)]
    spread: Vec<crate::EwDiag>,
    /// Each target's scales from `spread` as they stood at its last row
    /// inside the band, the one that last moved its Gram: what its solve
    /// and its nudges standardize by. A row outside the band moves the
    /// moments and not the band's system, which a nudge reads back as the
    /// next solve will, so the scales move with the system, at the rows
    /// that move it. A scale that is not a positive number has none there
    /// (the band's stands in, [`Self::band_scales_into`]). Empty until the
    /// target's first such row. Written always, as `spread`.
    #[serde(default)]
    spread_scale: Vec<Vec<f64>>,
    /// Whether a quantile fit's warm-up ends by its predictions'
    /// estimation variance ([`Robust::leans`]; review 584, X2-1): set on
    /// every quantile fit this build makes, and `false` in a state saved
    /// before the rule, which goes on under the three rows a coefficient it
    /// was saved under, to the bit. It sets the refit's stop the same way
    /// (`Robust::refit_done`): a state saved before keeps its stop at the
    /// first move inside the rounding band. Always written, and before the fields a
    /// state may leave out, so the positional encoding keeps its places.
    #[serde(default)]
    warm_by_variance: bool,
    /// Under the quantile loss, per target, the squares of the raw weights
    /// of the rows `nobs` counts, decayed as it is: with `nobs = Σ λᵃ`
    /// and `wobs = Σ λᵃ ω`, `wsq = Σ λᵃ ω²`, so the warm-up reads Kish's
    /// size of the rows, `wobs²/wsq` ([`Robust::kish_rows`]), which is
    /// `nobs` exactly at unit weights and 1 where one row holds the weight;
    /// infinite for good after a weight past about `1e154`, whose square
    /// passes the largest double, and read as `nobs` then. Empty under
    /// Huber, whose fit reads no count of rows. Always written, as
    /// `warm_by_variance` is, and for the same reason. Empty too in a
    /// quantile fit saved before the rule (schema 72 or earlier), whose rows'
    /// squares are gone: it goes on under the rule it was saved under, its
    /// warm-up reading `nobs`, to the bit, and saves so, until a reset
    /// rebuilds the model.
    #[serde(default)]
    wsq: Vec<f64>,
    /// The row's augmented values ([`RowBuf`]). Not state.
    #[serde(skip)]
    zbuf: RowBuf,
    /// A nudge's working space ([`NudgeScratch`]). Not state.
    #[serde(skip)]
    nudge: NudgeScratch,
    /// A solve's working space ([`SolveScratch`]). Not state.
    #[serde(skip)]
    scratch: SolveScratch,
    /// Under a refit over a span of the clock (task 538): the model's place
    /// on the clock, and the buffers' cap, each written only when it holds
    /// something, last.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    place: Option<crate::clock_span::Place>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    #[serde(default, skip_serializing_if = "is_false")]
    warned: bool,
    /// Variance-relative default ridge ([`Robust::set_ridge_relative`]): each
    /// feature's diagonal penalty is `ridge * c_ii`. Absent / `false` in
    /// states saved before schema 74, which go on under absolute `ridge`.
    #[serde(default, skip_serializing_if = "is_false")]
    ridge_relative: bool,
    /// Per target, the signed residual sketch (`SignedEwQuantile`, 32
    /// bins/octave, 6-octave band) used by `quantile` under [`HuberScale::Mad`].
    /// Empty under `huber`, under [`HuberScale::Rms`], and in states saved
    /// before schema 76.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    iqr: Vec<SignedEwQuantile>,
    /// Under `quantile`, per target, the sum of squared decayed weights
    /// `Σ (λ^a w)^2` (decayed by `λ^2` each step) for true Kish effective
    /// sample size `(Σ v_i)^2 / Σ v_i^2` in the *conquer* bandwidth. Empty
    /// under `huber` and in pre-73 states without `wsq`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    vsq: Vec<f64>,
    /// Under `quantile`, per target, the decayed raw weight of rows that
    /// entered the band Gram (OLS warm-up and in-band rows), tracked beside
    /// `wj` (`Σ v_i / (2 * width_i)`) so the band-population check `aged_rows >= k`
    /// reads exact raw-weight rows even as `width_i` shrinks. Empty under `huber`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    wband: Vec<f64>,
    /// Under `quantile` with [`HuberScale::Mad`], per target, what the level
    /// it is served with is read from once no row of it is held
    /// ([`quantile_level`]). Empty otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    level: Vec<LevelStore>,
    #[serde(skip)]
    warning: Option<u64>,
    #[serde(skip)]
    cap_for_test: Option<u64>,
    /// Per-target dirty flag for lazily deferring [`Self::refresh_spread_scale`]
    /// from `RowUpdate::Fit` until `spread_scale[j]` is actually read (at a
    /// solve, nudge, rejected fit, refit, save, or debug/equality read).
    #[serde(skip)]
    spread_scale_dirty: Vec<bool>,
    /// Cached `cfg.decay.factor(d_clock)` for up to 4 recent clock steps.
    #[serde(skip)]
    decay_cache: crate::shrink::ExpCache,
    /// Cached `cfg.huber_scale_decay.factor(d_clock)` for up to 4 recent clock steps.
    #[serde(skip)]
    scale_decay_cache: crate::shrink::ExpCache,
    /// Whether the default `min_weight` floor reads each target's Kish effective
    /// sample size (scale-invariant across weight units) rather than raw weight sum.
    /// Runtime setting attached from the spec (`spec.min_weight.is_none()`); not
    /// serialized so saved states keep zero extra bytes.
    #[serde(skip)]
    min_weight_kish: bool,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// Per target, how the row in hand is served ([`Serving`]): a step's
    /// working space. Not state.
    #[serde(skip)]
    serving: Servings,
    /// The quantile fit's band, shared by every fit of its configuration
    /// ([`Self::band`]). Not state.
    #[serde(skip)]
    band: OnceLock<Arc<QuantileBand>>,
}

/// A step's [`Serving`]s. Two models are equal whatever they hold.
#[derive(Debug, Clone, Default)]
struct Servings(Vec<Serving>);

impl PartialEq for Servings {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// How a target's prediction is served ([`Robust::serving`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum Serving {
    /// The fit's own.
    #[default]
    Fit,
    /// The fit's plus the quantile of its out-of-sample residuals.
    Level(f64),
    /// Not at all: [`crate::Reason::NotIdentified`].
    Withheld,
}

impl Serialize for Robust {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let Self {
            cfg,
            cov,
            wj,
            wobs,
            nobs,
            cross,
            ybar,
            sig2,
            wsig,
            w_raw,
            beta,
            since_solve,
            rows_since_solve,
            weight_since_solve,
            solve_failures,
            ybar_lo,
            systems,
            target_min_weight,
            support,
            mad,
            refit,
            seen,
            first_period_by_share,
            spread,
            spread_scale: _,
            warm_by_variance,
            wsq,
            zbuf: _,
            nudge: _,
            scratch: _,
            place,
            over,
            warned,
            ridge_relative,
            iqr,
            vsq,
            wband,
            level,
            warning: _,
            cap_for_test: _,
            spread_scale_dirty: _,
            decay_cache: _,
            scale_decay_cache: _,
            min_weight_kish: _,
            row_age: _,
            serving: _,
            band: _,
        } = self;
        // Positional msgpack: skip trailing optional fields strictly from the back.
        let has_level = !level.is_empty();
        let has_wband = has_level || !wband.is_empty();
        let has_vsq = has_wband || !vsq.is_empty();
        let has_iqr = has_vsq || !iqr.is_empty();
        let has_ridge_rel = has_iqr || *ridge_relative;
        let has_warned = has_ridge_rel || *warned;
        let has_over = has_warned || over.is_some();
        let has_place = has_over || place.is_some();
        let len = 27
            + usize::from(has_place)
            + usize::from(has_over)
            + usize::from(has_warned)
            + usize::from(has_ridge_rel)
            + usize::from(has_iqr)
            + usize::from(has_vsq)
            + usize::from(has_wband)
            + usize::from(has_level);
        let eff_spread_scale = self.effective_spread_scale();
        let mut st = serializer.serialize_struct("Robust", len)?;
        st.serialize_field("cfg", cfg)?;
        st.serialize_field("cov", cov)?;
        st.serialize_field("wj", wj)?;
        st.serialize_field("wobs", wobs)?;
        st.serialize_field("nobs", nobs)?;
        st.serialize_field("cross", cross)?;
        st.serialize_field("ybar", ybar)?;
        st.serialize_field("sig2", sig2)?;
        st.serialize_field("wsig", wsig)?;
        st.serialize_field("w_raw", w_raw)?;
        st.serialize_field("beta", beta)?;
        st.serialize_field("since_solve", since_solve)?;
        st.serialize_field("rows_since_solve", rows_since_solve)?;
        st.serialize_field("weight_since_solve", weight_since_solve)?;
        st.serialize_field("solve_failures", solve_failures)?;
        st.serialize_field("ybar_lo", ybar_lo)?;
        st.serialize_field("systems", systems)?;
        st.serialize_field("target_min_weight", target_min_weight)?;
        st.serialize_field("support", support)?;
        st.serialize_field("mad", mad)?;
        st.serialize_field("refit", refit)?;
        st.serialize_field("seen", seen)?;
        st.serialize_field("first_period_by_share", first_period_by_share)?;
        st.serialize_field("spread", spread)?;
        st.serialize_field("spread_scale", &eff_spread_scale)?;
        st.serialize_field("warm_by_variance", warm_by_variance)?;
        st.serialize_field("wsq", wsq)?;
        if has_place {
            st.serialize_field("place", place)?;
        }
        if has_over {
            st.serialize_field("over", over)?;
        }
        if has_warned {
            st.serialize_field("warned", warned)?;
        }
        if has_ridge_rel {
            st.serialize_field("ridge_relative", ridge_relative)?;
        }
        if has_iqr {
            st.serialize_field("iqr", iqr)?;
        }
        if has_vsq {
            st.serialize_field("vsq", vsq)?;
        }
        if has_wband {
            st.serialize_field("wband", wband)?;
        }
        if has_level {
            st.serialize_field("level", level)?;
        }
        st.end()
    }
}

impl PartialEq for Robust {
    fn eq(&self, other: &Self) -> bool {
        self.cfg == other.cfg
            && self.cov == other.cov
            && self.wj == other.wj
            && self.wobs == other.wobs
            && self.nobs == other.nobs
            && self.cross == other.cross
            && self.ybar == other.ybar
            && self.sig2 == other.sig2
            && self.wsig == other.wsig
            && self.w_raw == other.w_raw
            && self.beta == other.beta
            && self.since_solve == other.since_solve
            && self.rows_since_solve == other.rows_since_solve
            && self.weight_since_solve == other.weight_since_solve
            && self.solve_failures == other.solve_failures
            && self.ybar_lo == other.ybar_lo
            && self.systems == other.systems
            && self.target_min_weight == other.target_min_weight
            && self.support == other.support
            && self.mad == other.mad
            && self.refit == other.refit
            && self.seen == other.seen
            && self.first_period_by_share == other.first_period_by_share
            && self.spread == other.spread
            && self.effective_spread_scale() == other.effective_spread_scale()
            && self.warm_by_variance == other.warm_by_variance
            && self.wsq == other.wsq
            && self.place == other.place
            && self.over == other.over
            && self.warned == other.warned
            && self.ridge_relative == other.ridge_relative
            && self.iqr == other.iqr
            && self.vsq == other.vsq
            && self.wband == other.wband
            && self.level == other.level
    }
}

/// Every field as `derive(Debug)` writes it, but the solves' working space,
/// which is no part of the model ([`SolveScratch`]): a model's `Debug`, and
/// a state's, which holds the model, read the same whatever its buffers
/// hold. The destructuring names every field, so a new one is written here
/// or left out on purpose.
impl std::fmt::Debug for Robust {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            cfg,
            cov,
            wj,
            wobs,
            nobs,
            wsq,
            cross,
            ybar,
            sig2,
            wsig,
            w_raw,
            beta,
            since_solve,
            rows_since_solve,
            weight_since_solve,
            solve_failures,
            ybar_lo,
            systems,
            target_min_weight,
            support,
            mad,
            refit,
            seen,
            first_period_by_share,
            spread,
            spread_scale: _,
            zbuf,
            nudge,
            scratch: _,
            place,
            over,
            warned,
            ridge_relative,
            iqr,
            vsq,
            wband,
            level,
            warning: _,
            cap_for_test: _,
            spread_scale_dirty: _,
            decay_cache: _,
            scale_decay_cache: _,
            min_weight_kish: _,
            row_age: _,
            serving: _,
            band: _,
            warm_by_variance,
        } = self;
        let eff_spread_scale = self.effective_spread_scale();
        f.debug_struct("Robust")
            .field("cfg", cfg)
            .field("cov", cov)
            .field("wj", wj)
            .field("wobs", wobs)
            .field("nobs", nobs)
            .field("wsq", wsq)
            .field("cross", cross)
            .field("ybar", ybar)
            .field("sig2", sig2)
            .field("wsig", wsig)
            .field("w_raw", w_raw)
            .field("beta", beta)
            .field("since_solve", since_solve)
            .field("rows_since_solve", rows_since_solve)
            .field("weight_since_solve", weight_since_solve)
            .field("solve_failures", solve_failures)
            .field("ybar_lo", ybar_lo)
            .field("systems", systems)
            .field("target_min_weight", target_min_weight)
            .field("support", support)
            .field("mad", mad)
            .field("refit", refit)
            .field("seen", seen)
            .field("first_period_by_share", first_period_by_share)
            .field("spread", spread)
            .field("spread_scale", &eff_spread_scale.as_ref())
            .field("place", place)
            .field("over", over)
            .field("warned", warned)
            .field("ridge_relative", ridge_relative)
            .field("iqr", iqr)
            .field("vsq", vsq)
            .field("wband", wband)
            .field("level", level)
            .field("warm_by_variance", warm_by_variance)
            .field("zbuf", zbuf)
            .field("nudge", nudge)
            .finish()
    }
}

/// A solve's working space, kept between solves so that a solve allocates
/// nothing it would drop (task 297): the band system's scales, kept columns
/// and matrix ([`Robust::band_system_into`]), the coefficient slots a
/// solve's data shares go to, faer's scratch for the factorization, the
/// right-hand sides' columns and the spare factors, one of each order a
/// solve has needed, the coefficient table the next solve fills (the one
/// before the last), and the lists of the band system a quantile fit's band
/// row last dropped, for its next nudge to build one in
/// ([`Robust::nudge_movement`]), and a refit replay's held co-moment steps
/// ([`HeldSteps`]). Each is written in full before it is read,
/// so a solve gives the bits one that made them afresh gave: that was about
/// a dozen allocations a solve, whose cost moved with the heap's layout
/// from one process to the next. A spare factor of the solve's order is
/// written over and handed to the data shares, and the factor they held
/// comes back as a spare, so one of each order is kept besides the ones the
/// shares hold. Not state: neither serialized, compared nor shown, and a
/// copy holds its own. [`Robust::settle_readiness`] drops it with the
/// factors the shares held, so a stream at rest keeps the memory it kept
/// before.
#[derive(Clone, Default)]
struct SolveScratch {
    s: Vec<f64>,
    inv_s: Vec<f64>,
    keep: Vec<usize>,
    /// Precomputed full `keep` across feature sets for one target `j` so
    /// [`Robust::solve_target`] runs [`Robust::band_scales_into`] once per
    /// target instead of once per feature set.
    base_keep: Vec<usize>,
    reuse_scales: bool,
    a: Vec<f64>,
    to: Vec<usize>,
    chol: CholWork,
    cols: Vec<QuadWork>,
    spares: Vec<SpdFactor>,
    beta: Vec<Vec<f64>>,
    band: Option<BandSystem>,
    held: HeldSteps,
    /// Each target's residuals of the rows its refit holds, at the fit that
    /// stands ([`Robust::hold_residuals`]).
    residuals: Vec<HeldResiduals>,
}

impl SolveScratch {
    /// A spare factor of order `k`, if one is kept.
    fn spare(&mut self, k: usize) -> Option<SpdFactor> {
        let i = self.spares.iter().position(|f| f.order() == k)?;
        Some(self.spares.swap_remove(i))
    }

    /// Keep `f`, a factor its holder has done with, as a spare, unless one
    /// of its order is kept already.
    fn give(&mut self, f: SpdFactor) {
        if self.spares.iter().all(|g| g.order() != f.order()) {
            self.spares.push(f);
        }
    }
}

/// The right-hand side's column for a system of order `k` among `cols`
/// ([`SolveScratch`]): one kept per order, as each feature set's system has
/// its own.
fn col_of(cols: &mut Vec<QuadWork>, k: usize) -> &mut QuadWork {
    let i = match cols.iter().position(|c| c.order() == Some(k)) {
        Some(i) => i,
        None => {
            cols.push(QuadWork::default());
            cols.len() - 1
        }
    };
    &mut cols[i]
}

impl PartialEq for SolveScratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The row's augmented values, `[1, x]` with an intercept and `x` through
/// the origin, written in full at the start of every row before anything
/// reads them. Not state, and two models are equal whatever it holds -- a
/// restored model's is zeros where the saved one's holds its last row -- as
/// `EwCov`'s scratch is; it compared, and no restored model equalled the one
/// saved (task 170).
#[derive(Debug, Clone, Default)]
struct RowBuf(Vec<f64>);

impl PartialEq for RowBuf {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::ops::Deref for RowBuf {
    type Target = Vec<f64>;

    fn deref(&self) -> &Vec<f64> {
        &self.0
    }
}

impl std::ops::DerefMut for RowBuf {
    fn deref_mut(&mut self) -> &mut Vec<f64> {
        &mut self.0
    }
}

/// One solve's data shares for one target, taken when something reads them
/// (docs/PLAN.md task 116): `A⁻¹`'s diagonal is `O(k³)` and a solve runs
/// every few rows, so it waits for a `coef` row, the summary, a save or the
/// end of the stream's chunk, as `ewridge`'s does (tasks 140 and 265). The
/// arithmetic is the same whenever it runs.
#[derive(Debug, Clone)]
struct PendingShares {
    factor: SpdFactor,
    /// The ridge plus the jitter the factor needed.
    lam: f64,
    /// Per kept column, in the factor's order, the coefficient slot its
    /// share goes to.
    to: Vec<usize>,
    /// The coefficients a target has, and whether the first is an
    /// intercept.
    k: usize,
    intercept: bool,
    /// The fit's feature set, `None` for every feature: kept only under
    /// sets, so a plain solve allocates nothing for it. A base of `k`
    /// shares allocated at every solve, read or not, cost a 20-feature
    /// `huber` solve 3% (docs/PLAN.md task 272 (e), R5-4).
    set: Option<Vec<usize>>,
    shares: OnceLock<Vec<f64>>,
}

impl PendingShares {
    /// Write into `out` the shares before any column's: NaN in the
    /// intercept's slot, which is not a share, and in a slot outside the
    /// fit's feature set (`set`, `None` for every feature), which has no
    /// coefficient to share, as `ewridge`'s sets have it; and 0 elsewhere, a
    /// column the solve dropped having none of the data's.
    fn fill_base(out: &mut [f64], intercept: bool, set: Option<&[usize]>) {
        let off = usize::from(intercept);
        out.fill(0.0);
        if let Some(set) = set {
            for (i, v) in out.iter_mut().enumerate().skip(off) {
                if !set.contains(&(i - off)) {
                    *v = f64::NAN;
                }
            }
        }
        if intercept && let Some(first) = out.first_mut() {
            *first = f64::NAN;
        }
    }

    /// `1 − λ (A⁻¹)_jj` for each kept column, in its slot (the module doc).
    fn shares(&self) -> &[f64] {
        self.shares.get_or_init(|| {
            let mut out = vec![0.0; self.k];
            Self::fill_base(&mut out, self.intercept, self.set.as_deref());
            let inv = self.factor.inverse_diagonal(self.to.len());
            for (&slot, inv) in self.to.iter().zip(inv) {
                // NaN in the base is no share: the intercept, which the
                // sum-scale system solves with the slopes.
                if !out[slot].is_nan() {
                    out[slot] = (1.0 - self.lam * inv).clamp(0.0, 1.0);
                }
            }
            out
        })
    }
}

/// What a slot's solve leaves beside the coefficients it writes: the factor
/// of the system it solved and the `λ` its data shares read -- the ridge
/// plus the factor's jitter -- with the coefficient slots the shares go to
/// in [`SolveScratch`]'s `to`; `None` where no column was kept.
type Solved = Option<(SpdFactor, f64)>;

/// Each target's data shares (`support_coef`): the ones stored, and per
/// target the last solve's while nothing has read them. A save writes the
/// shares a read would give, as [`Fit`] writes a fit, and two are equal on
/// those values, by their bits (the intercept's is NaN).
#[derive(Debug, Clone, Default)]
struct Shares {
    stored: Vec<Vec<f64>>,
    pending: Vec<Option<PendingShares>>,
}

impl Shares {
    /// `n` targets of `k` coefficients: NaN, no fit, for a target the
    /// table had no room for -- all of them before the first solve.
    fn shape(&mut self, n: usize, k: usize) {
        if self.stored.len() != n || self.stored.iter().any(|v| v.len() != k) {
            self.stored = vec![vec![f64::NAN; k]; n];
        }
        if self.pending.len() != n {
            self.pending = vec![None; n];
        }
    }

    /// Target `j` has no fit, so no shares: NaN.
    fn unfit(&mut self, j: usize) {
        self.stored[j].fill(f64::NAN);
        self.pending[j] = None;
    }

    /// Every target's shares, a pending solve's taken.
    fn settled(&self) -> Vec<Vec<f64>> {
        self.stored
            .iter()
            .enumerate()
            .map(|(j, v)| match self.pending.get(j) {
                Some(Some(p)) => p.shares().to_vec(),
                _ => v.clone(),
            })
            .collect()
    }

    /// Store every pending solve's shares and drop its factor.
    fn settle(&mut self) {
        if self.pending.iter().any(Option::is_some) {
            self.stored = self.settled();
            self.pending.iter_mut().for_each(|p| *p = None);
        }
    }
}

impl Serialize for Shares {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Fit(self.settled()).serialize(s)
    }
}

impl<'de> Deserialize<'de> for Shares {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let stored = Fit::<Vec<Vec<f64>>>::deserialize(d)?.0;
        let pending = vec![None; stored.len()];
        Ok(Self { stored, pending })
    }
}

impl PartialEq for Shares {
    fn eq(&self, other: &Self) -> bool {
        Fit(self.settled()) == Fit(other.settled())
    }
}

impl Robust {
    pub fn new(cfg: RobustCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let m = cfg.n_targets;
        let is_quantile = matches!(cfg.loss, RobustLoss::Quantile { .. });
        Ok(Self {
            // No window here, so no runs (docs/PLAN.md task 128).
            cov: vec![EwCov::new(k).without_runs(); m],
            wj: vec![0.0; m],
            wobs: vec![0.0; m],
            nobs: vec![0.0; m],
            wsq: if is_quantile {
                vec![0.0; m]
            } else {
                Vec::new()
            },
            cross: vec![vec![0.0; k]; m],
            ybar: vec![0.0; m],
            sig2: vec![0.0; m],
            wsig: vec![0.0; m],
            w_raw: 0.0,
            beta: None,
            since_solve: Since::default(),
            rows_since_solve: 0,
            weight_since_solve: 0.0,
            solve_failures: 0,
            ybar_lo: vec![0.0; m],
            zbuf: RowBuf(vec![0.0; k]),
            systems: BandSystems(vec![None; m]),
            target_min_weight: Vec::new(),
            support: Shares::default(),
            mad: if is_quantile {
                Vec::new()
            } else {
                mad_sketches(cfg.huber_scale, cfg.mad_anchor, m)
            },
            iqr: if is_quantile {
                iqr_sketches(cfg.huber_scale, cfg.mad_anchor, m)
            } else {
                Vec::new()
            },
            vsq: if is_quantile {
                vec![0.0; m]
            } else {
                Vec::new()
            },
            wband: if is_quantile {
                vec![0.0; m]
            } else {
                Vec::new()
            },
            level: if is_quantile && cfg.huber_scale == HuberScale::Mad {
                vec![LevelStore::new(cfg.n_features); m]
            } else {
                Vec::new()
            },
            nudge: NudgeScratch::default(),
            scratch: SolveScratch::default(),
            refit: RefitBuf::per_target_signed(
                cfg.refit_rows.max(u32::from(cfg.refit_clock.is_some())),
                m,
                cfg.huber_scale == HuberScale::Mad,
                is_quantile,
            ),
            place: cfg.refit_clock.map(|_| crate::clock_span::Place::default()),
            over: None,
            warned: false,
            ridge_relative: false,
            warning: None,
            cap_for_test: None,
            spread_scale_dirty: Vec::new(),
            decay_cache: crate::shrink::ExpCache::default(),
            scale_decay_cache: crate::shrink::ExpCache::default(),
            min_weight_kish: false,
            row_age: Default::default(),
            serving: Servings::default(),
            band: OnceLock::new(),
            seen: if cfg.min_weight_holds_learning {
                Vec::new()
            } else {
                vec![0; m]
            },
            first_period_by_share: false,
            warm_by_variance: matches!(cfg.loss, RobustLoss::Quantile { .. }),
            spread: if cfg.standardize {
                vec![crate::EwDiag::new(cfg.n_features); m]
            } else {
                Vec::new()
            },
            spread_scale: if cfg.standardize {
                vec![Vec::new(); m]
            } else {
                Vec::new()
            },
            cfg,
        })
    }

    pub fn cfg(&self) -> &RobustCfg {
        &self.cfg
    }

    /// Whether `ridge` is scaled by each feature's diagonal variance `c_ii`
    /// (raw second moment without an intercept).
    #[inline]
    pub fn ridge_relative(&self) -> bool {
        self.ridge_relative
    }

    /// Whether the band system and nudges scale features by their spreads
    /// (`standardize` or variance-relative default ridge).
    #[inline]
    pub(super) fn scales_relative(&self) -> bool {
        self.cfg.standardize || self.ridge_relative
    }

    /// Check that `ridge_relative` is valid for this model's configuration.
    fn validate_ridge_relative(&self) -> Result<(), String> {
        let kind = self.cfg.kind();
        if self.cfg.standardize {
            return Err(format!(
                "{kind}: ridge_relative cannot be combined with standardize=True: under \
                 standardize=True, ridge is already relative to each feature's variance. Set \
                 ridge instead, or set standardize=False."
            ));
        }
        if self.cfg.ridge_scale {
            return Err(format!(
                "{kind}: ridge_relative cannot be combined with ridge_scale=\"sum\": \
                 ridge_scale=\"sum\" applies a sum-scale penalty on unscaled features. Set \
                 ridge instead, or set ridge_scale=\"mean\"."
            ));
        }
        if !(self.cfg.ridge.is_finite() && self.cfg.ridge > 0.0) {
            return Err(format!(
                "{kind}: ridge_relative requires a finite positive ridge_factor. Set \
                 ridge_factor to a finite positive number, or set ridge=0.0 for no shrinkage."
            ));
        }
        Ok(())
    }

    /// Turn variance-relative ridge scaling on or off: configuration that
    /// travels with the saved state (absent / `false` in states saved before
    /// schema 74, which go on under absolute `ridge` to the bit). Under
    /// variance-relative ridge (`!standardize`), each feature scales by its
    /// variance across all learned rows (`spread`, matching `standardize` so
    /// features that begin out-of-band are never dropped), falling back to the
    /// band covariance `cov` when `spread` has not yet yielded a usable scale.
    pub fn set_ridge_relative(&mut self, on: bool) -> Result<(), String> {
        if on {
            self.validate_ridge_relative()?;
            if self.spread.is_empty() {
                let m = self.cfg.n_targets;
                self.spread = vec![crate::EwDiag::new(self.cfg.n_features); m];
                self.spread_scale = vec![Vec::new(); m];
            }
        } else if !self.cfg.standardize {
            self.spread.clear();
            self.spread_scale.clear();
            self.spread_scale_dirty.clear();
        }
        self.ridge_relative = on;
        Ok(())
    }

    /// Each target's own `min_weight`, as a bank holds a list of them: one
    /// value `>= 0` per target, or none for `min_weight` everywhere. A
    /// target no solve has fit is solved on the row its own weight first
    /// reaches its own threshold, as a fresh model's first solve fires on
    /// the row its weight reaches `min_weight` (docs/PLAN.md task 195, S9b).
    pub fn set_target_min_weight(&mut self, own: Vec<f64>) -> Result<(), String> {
        crate::model::check_target_min_weight(self.cfg.kind(), &own, self.cfg.n_targets)?;
        self.target_min_weight = own;
        Ok(())
    }

    /// Whether this row solves the fit for target `j`'s sake, outside the
    /// cadence: the row on which it reaches the model's floor, a row per
    /// coefficient ([`RobustCfg::floor`]), so the first row it predicts
    /// reads a fit of its own rows, as a fresh model's and a target that
    /// joins after the first solve alike, not the cadence's next solve. It
    /// reads no `min_weight`, which withholds the output alone (task 278,
    /// D10).
    ///
    /// Under the gate that held learning back (a state written before
    /// schema 64; [`RobustCfg::min_weight_holds_learning`]) it is the row
    /// whose own weight, before it and after it, crosses into its own
    /// `min_weight` while no solve has fit it: the row its own first solve
    /// fell on (S9b). A target's weight grows only on a row that carries
    /// it, `lam·W + w` there as in the update below.
    ///
    /// `floor` is the model's floor ([`RobustCfg::floor`]), read once a row.
    ///
    /// The count it reads is the row's own, after the reset the update
    /// makes where the target's history is gone (forgotten on this row, or
    /// aged to nothing while it was absent): the schedule is decided before
    /// the targets learn the row, and read the count before the reset, so a
    /// returning target under a floor of one coefficient (one feature, no
    /// intercept) found `seen >= floor` on its next row and predicted, and
    /// learned from, its pre-gap fit until the cadence solved -- never under
    /// `solve_every = inf` (review round 10, S2-1).
    fn own_solve(&self, j: usize, present: bool, lam: f64, weight: f64, floor: u32) -> bool {
        if !present || !(weight > 0.0 && weight.is_finite()) {
            return false;
        }
        if !self.cfg.min_weight_holds_learning {
            return self.seen.get(j).is_some_and(|&n| {
                let lam_t = crate::gaps::decay_into(lam, self.wobs[j], weight);
                let n = if lam_t * self.wobs[j] == 0.0 { 0 } else { n };
                n + 1 == floor
            });
        }
        let t = crate::model::min_weight_of(&self.target_min_weight, self.cfg.min_weight, j);
        let reached = |w: f64| w >= t && w > 0.0;
        let before = self.wobs[j];
        !reached(before) && reached(lam * before + weight) && !self.fitted(j)
    }

    /// Whether a solve has fit target `j`: its weighing set's slot holds no
    /// NaN ([`RobustCfg::weighing_set`]), the slot its Huber weights read.
    fn fitted(&self, j: usize) -> bool {
        let slot = j * self.cfg.n_sets() + self.cfg.weighing_set();
        self.beta
            .as_ref()
            .is_some_and(|b| b[slot].iter().all(|v| !v.is_nan()))
    }

    /// Whether `min_weight` reads Kish's effective sample size (the default
    /// floor, scale-invariant across arbitrary weight units) rather than raw
    /// weight sum (`w_raw`).
    #[inline]
    pub fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// Set whether `min_weight` reads each target's Kish effective sample size
    /// (for the default floor when no explicit `min_weight` is given).
    #[inline]
    pub fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    /// Refit each target's first rows adaptively ([`crate::refit_rule`]):
    /// tried at `max(2k, 16)` learned rows and at each doubling, handed to
    /// the stream at the first try whose fit its rows settle, and at the
    /// latest at [`RobustCfg::refit_rows`], the rows the state's room holds
    /// ([`crate::adaptive_refit_cap_rows`]). Set on a model that has
    /// learned no row; nothing under a refit over a span of the clock or
    /// with the refit off. The tries' places are the buffers' own, so a
    /// saved state carries them.
    pub fn adapt_refit(&mut self) {
        if self.cfg.refit_clock.is_some() || self.cfg.refit_rows == 0 {
            return;
        }
        let first = crate::refit_rule::first_check(self.cfg.k_total(), self.cfg.refit_rows);
        for b in &mut self.refit {
            b.adapt(first, self.cfg.refit_rows);
        }
    }

    /// Whether a refit of target `j` running on `n` learned rows is an
    /// adaptive try before its last ([`Self::adapt_refit`]): by a count,
    /// short of it. A count's own refit runs only at the count.
    fn adaptive_try(&self, n: usize) -> bool {
        self.cfg.refit_clock.is_none() && (n as u64) < u64::from(self.cfg.refit_rows)
    }

    /// Whether an adaptive try's fit `b` of the rows `rows` is handed to the
    /// stream ([`crate::huber_refit::try_settled`]): the rows' leverages at
    /// their decayed weights, over the weighing set's features, read at the
    /// fit's variance per row of information in units of its scale `s`.
    /// Under Huber's loss (or a norm) that is the M-estimate's
    /// `E[ψ²]/(s E[ψ'])²` ([`crate::huber_refit::m_rho`]); under the quantile
    /// loss `τ(1 − τ)/(f σ)²`, the check loss's (Koenker 2005, §3.2), its
    /// density `f` at the quantile the rows' share inside the band the refit
    /// draws over the band's width, `2h`, and `σ` the noise's scale, the
    /// residuals' spread about their own median. Where the leverages settle
    /// it, the rows split at the last try must agree too, each half fit by
    /// the model's own estimate from unit weights ([`Self::half_fit`]).
    fn try_settled(&self, rows: &Rows<'_>, b: &[f64]) -> bool {
        let n = rows.len();
        let intercept = self.cfg.fit_intercept;
        let r: Vec<f64> = (0..n)
            .map(|i| rows.y(i) - fitted(b, rows.x(i), intercept))
            .collect();
        let v = rows.decayed_weights();
        let rho = self.rho_at(rows, &r, &v, &rows.scale_weights(), self.cfg.k_total());
        let cols = self.cfg.set_of(self.cfg.weighing_set());
        let q = cols.map_or(self.cfg.n_features, <[usize]>::len);
        let pen = vec![
            if self.cfg.ridge > 0.0 {
                self.cfg.ridge
            } else {
                1.0
            };
            q
        ];
        let first = crate::refit_rule::first_check(self.cfg.k_total(), self.cfg.refit_rows);
        crate::huber_refit::try_settled(rows, rho, intercept, cols, &pen, first, |h, v, vs| {
            self.half_fit(h, v, vs)
        })
    }

    /// The fit's variance per row of information in units of its scale at
    /// the residuals `r` of the rows of weight above 0 in `v` (the fit's;
    /// `vs` the scale's), `k` coefficients ([`Self::try_settled`]).
    fn rho_at(&self, rows: &Rows<'_>, r: &[f64], v: &[f64], vs: &[f64], k: usize) -> f64 {
        let n = rows.len();
        match self.cfg.loss {
            RobustLoss::Huber { delta } => {
                let absr: Vec<f64> = r.iter().map(|ri| ri.abs()).collect();
                let scale = scale_of(self.cfg.huber_scale, &absr, vs);
                let norm = self.cfg.norm;
                crate::huber_refit::m_rho(r, v, scale, |ri| {
                    let s = scale.unwrap_or(1.0);
                    if norm.is_huber() {
                        let cut = delta * s;
                        (ri.clamp(-cut, cut), f64::from(u8::from(ri.abs() < cut)))
                    } else {
                        // ψ(r) = w(r/s) r, and ψ' by a central difference.
                        let psi = |t: f64| norm.weight(t.abs() / s, delta) * t;
                        let e = 1e-6 * s;
                        (psi(ri), (psi(ri + e) - psi(ri - e)) / (2.0 * e))
                    }
                })
            }
            RobustLoss::Quantile { tau } => {
                let scale = scale_of_quantile(self.cfg.huber_scale, r, vs);
                let med = crate::huber_refit::weighted_median(r, v);
                let spread: Vec<f64> = r.iter().map(|ri| (ri - med).abs()).collect();
                match (scale, scale_of(self.cfg.huber_scale, &spread, v)) {
                    (Some(s), Some(sn)) => {
                        let n_kish = kish_of_weights(v);
                        let h = s * quantile_width(self.cfg.quantile_eps, k, n_kish);
                        let sv: f64 = v.iter().sum();
                        let inside: f64 = (0..n).filter(|&i| r[i].abs() < h).map(|i| v[i]).sum();
                        let f = inside / (2.0 * h * sv);
                        tau * (1.0 - tau) / (f * sn).powi(2)
                    }
                    _ => 1.0,
                }
            }
        }
    }

    /// One half of a try's rows fit apart for the agreement gate
    /// ([`crate::refit_agree`]): the rows of weight above 0 in `v` (`vs` the
    /// scale's), by IRLS from unit weights under Huber's loss (a norm's
    /// warmed by Huber's, as the refit warms it) or by the smoothed check
    /// loss's Newton steps under the quantile loss, with the half's own
    /// scale and `ρ`. `None` where the fit does not converge.
    fn half_fit(
        &self,
        rows: &Rows<'_>,
        v: &[f64],
        vs: &[f64],
    ) -> Option<crate::refit_agree::HalfFit> {
        use crate::refit_agree::{irls_in, quantile_half, relative_ridge};
        let intercept = self.cfg.fit_intercept;
        let kind = self.cfg.huber_scale;
        let nf = rows.x(0).len();
        let b = match self.cfg.loss {
            RobustLoss::Huber { delta } => {
                let ridge = relative_ridge(rows, v, intercept, nf);
                let none = vec![0.0; nf];
                let norm = self.cfg.norm;
                let huber = |cut: f64| {
                    move |a: &[f64], s: Option<f64>, u: &mut [f64]| {
                        huber_weights(a, s, cut, u);
                    }
                };
                let (b, converged) = if norm.is_huber() {
                    irls_in(
                        rows,
                        v,
                        vs,
                        intercept,
                        kind,
                        &ridge,
                        &none,
                        None,
                        REFIT_PASSES,
                        huber(delta),
                    )?
                } else {
                    let (warm, _) = irls_in(
                        rows,
                        v,
                        vs,
                        intercept,
                        kind,
                        &ridge,
                        &none,
                        None,
                        REFIT_PASSES / 2,
                        huber(HuberNorm::Huber.default_delta()),
                    )?;
                    irls_in(
                        rows,
                        v,
                        vs,
                        intercept,
                        kind,
                        &ridge,
                        &none,
                        Some(warm),
                        REFIT_PASSES,
                        |a: &[f64], s: Option<f64>, u: &mut [f64]| {
                            norm.fill_weights(a, s, delta, u)
                        },
                    )?
                };
                converged.then_some(b)?
            }
            RobustLoss::Quantile { tau } => {
                quantile_half(rows, v, vs, intercept, tau, self.cfg.quantile_eps, kind)?
            }
        };
        let r: Vec<f64> = (0..rows.len())
            .map(|i| rows.y(i) - fitted(&b, rows.x(i), intercept))
            .collect();
        let s = match self.cfg.loss {
            RobustLoss::Quantile { .. } => scale_of_quantile(kind, &r, vs)?,
            RobustLoss::Huber { .. } => {
                let absr: Vec<f64> = r.iter().map(|x| x.abs()).collect();
                scale_of(kind, &absr, vs)?
            }
        };
        let rho = self.rho_at(rows, &r, v, vs, b.len());
        (rho > 0.0 && rho.is_finite()).then_some(crate::refit_agree::HalfFit { b, s, rho })
    }

    /// Target `j`'s Kish effective sample size for the default `min_weight`
    /// floor, invariant to scaling all row weights by a positive constant:
    /// under `quantile`, `kish_rows(wobs, wsq, nobs)` over all present rows
    /// (never capped at the band's share); under `huber`, `cov[j].n_kish()`.
    #[inline]
    pub fn target_kish_obs(&self, j: usize) -> f64 {
        match self.cfg.loss {
            RobustLoss::Quantile { .. } => match self.wsq.get(j) {
                Some(&q) => Self::kish_rows(self.wobs[j], q, self.nobs[j]),
                None => self.nobs[j],
            },
            RobustLoss::Huber { .. } => self.cov[j].n_kish().unwrap_or(0.0),
        }
    }

    /// The quantile fit's band ([`QuantileBand`]) at level `tau`.
    #[inline]
    fn band(&self, tau: f64) -> &QuantileBand {
        self.band.get_or_init(|| {
            let cfg = &self.cfg;
            QuantileBand::of(tau, cfg.k_total(), cfg.fit_intercept, cfg.quantile_eps)
        })
    }

    /// Target `j`'s rows once `lam` has aged them, counted two ways: their
    /// decayed count, no more than their weights carry
    /// ([`Self::kish_rows`]; the count itself in a fit saved before it kept
    /// their squares, `wsq`), and Kish's size `(Σ v)²/Σ v²` at their decayed
    /// weights `v = λᵃ ω`, which no further decay moves.
    #[inline]
    fn counts(&self, j: usize, lam: f64) -> (f64, f64) {
        let (present, rows) = (lam * self.wobs[j], lam * self.nobs[j]);
        let counted = match self.wsq.get(j) {
            Some(&q) => Self::kish_rows(present, lam * q, rows),
            None => rows,
        };
        let kish = match self.vsq.get(j) {
            Some(&q) => Self::true_kish(present, (lam * lam) * q, counted),
            None => counted,
        };
        (counted, kish)
    }

    /// The band a row learned by target `j`, once `lam` has aged its rows, is
    /// drawn in; `None` for a least-squares row, and under Huber's loss.
    ///
    /// The row is a Newton step where the target's warm-up is done -- its
    /// predictions known to within the noise ([`Self::leans`]) at the rows'
    /// decayed count -- where the band holds a row a coefficient: a band
    /// holding fewer is a fit the data has left behind, which takes
    /// least-squares rows until the band holds rows again -- where there is a
    /// band to draw at the rows' Kish size ([`QuantileBand::width`]), and
    /// where the target has a scale to draw it in, which
    /// [`Self::row_update`] sees to: it has none where half its residuals or
    /// more are one value.
    ///
    /// A least-squares row fits the mean, so it is one only where the level
    /// of the fit's residuals is served on top ([`Self::reads_level`]). A
    /// state saved with none to read goes on in a band of [`quantile_width`]
    /// at `τ`.
    #[inline]
    fn row_band(&self, j: usize, lam: f64) -> Option<Drawn> {
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            return None;
        };
        let (counted, kish) = self.counts(j, lam);
        let (k, intercept) = (self.cfg.k_total(), self.cfg.fit_intercept);
        let warm_done = if self.warm_by_variance {
            Self::leans(counted, k, intercept)
        } else {
            lam * self.nobs[j] >= WARM_ROWS * k as f64
        };
        if !warm_done {
            return None;
        }
        // The band's rows, in the same Kish units.
        let present = lam * self.wobs[j];
        let band = lam * self.wband.get(j).copied().unwrap_or(self.wj[j]);
        let band_rows = if present > 0.0 {
            band * (kish / present)
        } else {
            0.0
        };
        if band_rows < k as f64 {
            return None;
        }
        self.drawn(j, tau, kish)
    }

    /// The band of target `j` at `n` rows by Kish's size.
    #[inline]
    fn drawn(&self, j: usize, tau: f64, n: f64) -> Option<Drawn> {
        if !self.reads_level(j) {
            let width = quantile_width(self.cfg.quantile_eps, self.cfg.k_total(), n);
            return Some(Drawn { width, tau });
        }
        self.band(tau).drawn_at(n)
    }

    /// How target `j`'s prediction is served: the fit's own plus the level its
    /// residuals leave ([`Self::level`]), once a fit of its rows is known to
    /// within its noise ([`Self::leans`]) at their Kish size, and withheld
    /// before.
    ///
    /// Newton rows and least-squares rows are served alike, so nothing jumps
    /// where the one follows the other: a fit of least-squares rows is the
    /// conditional mean's, its residuals say so at once, and the level is
    /// nearly all of the quantile; one of Newton rows is near the quantile,
    /// and the level is 0 wherever its residuals cannot tell it from it.
    #[inline]
    fn serving(&self, j: usize) -> Serving {
        if !self.reads_level(j) {
            return Serving::Fit;
        }
        let kish = self.counts(j, 1.0).1;
        if !Self::leans(kish, self.cfg.k_total(), self.cfg.fit_intercept) {
            return Serving::Withheld;
        }
        match self.level(j) {
            0.0 => Serving::Fit,
            level => Serving::Level(level),
        }
    }

    /// Whether target `j` is served at a level of its residuals: a quantile
    /// fit whose scale is their MAD. One whose scale is their RMS, a state
    /// saved before schema 64, goes on as it was saved.
    #[inline]
    fn reads_level(&self, j: usize) -> bool {
        j < self.level.len()
    }

    /// Whether target `j`'s level is read from the rows its refit holds: the
    /// first `max(500, 10 k)`, `k` features, the refit's own default. A
    /// refit told to hold more goes on from the store there, since a read of
    /// the rows costs a pass over them.
    #[inline]
    fn level_reads_rows(&self, j: usize) -> bool {
        let most = crate::released_refit_rows(self.cfg.n_features) as usize;
        (self.refit.get(j)).is_some_and(|b| b.open() && b.learned() < most)
    }

    /// What the residuals of target `j` add to its fit ([`quantile_level`]):
    /// 0 for a fit at its level as far as they can tell, for one of no rows,
    /// and for one served as it is ([`Self::reads_level`]).
    fn level(&self, j: usize) -> f64 {
        let (RobustLoss::Quantile { tau }, Some(store)) = (self.cfg.loss, self.level.get(j)) else {
            return 0.0;
        };
        if !self.level_reads_rows(j) {
            return store.level(tau);
        }
        match (self.beta.as_ref().map(|b| &b[j]), self.refit.get(j)) {
            (Some(b), Some(held)) => {
                let rows = held.rows(self.cfg.n_features);
                let known = self.scratch.residuals.get(j).and_then(|r| r.of(&rows, b));
                held_level(&rows, b, known, self.cfg.fit_intercept, tau)
            }
            _ => 0.0,
        }
    }

    /// Target `j`'s store told of a row of weight `w` that it was off by
    /// `resid` on, `served` as it says and `taken` the share of its weight it is
    /// taken at; one taken at none is no part of the level. Out of line, as
    /// [`level_features`] is.
    #[inline(never)]
    fn level_learns(
        &mut self,
        j: usize,
        (resid, w): (f64, f64),
        taken: f64,
        served: Option<&Serving>,
    ) {
        // Not a row that no fit stood to score: `Withheld`.
        let level = match served {
            Some(Serving::Fit) => 0.0,
            Some(Serving::Level(level)) => *level,
            Some(Serving::Withheld) | None => return,
        };
        let n = self.counts(j, 1.0).1;
        if let (Some(q), RobustLoss::Quantile { tau }) = (self.level.get_mut(j), self.cfg.loss) {
            let v = w * taken;
            if v > 0.0 {
                q.score((resid - level, v), level, tau, n);
                q.add(resid, v);
            }
        }
    }

    /// The residuals of the rows each level is read from, kept for the row to
    /// be served: a solve is due every few rows, and between two only the last
    /// row's is new.
    #[inline(never)]
    fn hold_residuals(&mut self) {
        let mut kept = std::mem::take(&mut self.scratch.residuals);
        kept.resize_with(self.level.len(), Default::default);
        for (j, kept) in kept.iter_mut().enumerate() {
            if self.level_reads_rows(j)
                && let (Some(b), Some(held)) = (&self.beta, self.refit.get(j))
            {
                let rows = held.rows(self.cfg.n_features);
                kept.update(&rows, &b[j], self.cfg.fit_intercept);
            }
        }
        self.scratch.residuals = kept;
    }

    /// Target `j`'s store of the rows `rows`, at the fit that stands.
    fn level_from(&mut self, j: usize, rows: &Rows<'_>) {
        if j < self.level.len() {
            let b = self.beta.as_ref().map_or(&[][..], |b| &b[j]);
            self.level[j].rebuild(rows, b, self.cfg.fit_intercept);
        }
    }

    /// `Σ v²` of each target's rows, for a state saved before it was kept
    /// ([`older_squares`]). One saved before the squares were counted at all
    /// goes on reading its rows' count.
    fn squares_of_an_older_state(&mut self) {
        if !self.vsq.is_empty() || self.wsq.is_empty() {
            return;
        }
        let lam = self.cfg.decay.factor(1.0);
        self.vsq = (0..self.cfg.n_targets)
            .map(|j| {
                let mut refit = (0.0, 0.0);
                if let Some(held) = self.refit.get(j) {
                    held.rows(self.cfg.n_features)
                        .each_decayed(|_, _, v| refit = (refit.0 + v, refit.1 + v * v));
                }
                let gram = &self.cov[j];
                older_squares::sum_of_squares(&older_squares::Held {
                    weight: self.wobs[j],
                    rows: self.nobs[j],
                    squares: self.wsq[j],
                    lam,
                    refit,
                    gram: (
                        gram.n_eff(),
                        gram.q_sum().unwrap_or(0.0),
                        gram.rows_learned(),
                    ),
                })
            })
            .collect();
    }

    /// The stores of a state saved before them ([`LevelStore`]).
    ///
    /// One whose refit waits holds its rows, and is read as a new fit is; the
    /// sizes `|e|` it holds of their one-pass residuals, which its scale is
    /// read from, get the sign of the row's residual at the fit that stands
    /// ([`RefitBuf::sign_sizes`]), so that the scale is about their centre. Of
    /// the rest only the sizes of the residuals are left, some of them against
    /// a fit that did not stand yet, and no level is read of those: its store
    /// is empty, and what it was served at counts for the rows it learned
    /// before, beside those it scores from here on.
    fn level_of_an_older_state(&mut self) {
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. })
            || self.cfg.huber_scale != HuberScale::Mad
        {
            return;
        }
        self.level = vec![LevelStore::new(self.cfg.n_features); self.cfg.n_targets];
        let off = usize::from(self.cfg.fit_intercept);
        for j in 0..self.cfg.n_targets {
            // The features' means over every row where it has them, and else
            // its band's.
            let (band, every) = (&self.cov[j], self.spread.get(j));
            let of = |i: usize| every.map_or_else(|| band.mean(i + off), |d| d.mean(i));
            self.level[j].centre_mut().start(self.wobs[j], of);
            if let Some(b) = self.beta.as_ref().map(|b| &b[j])
                && let Some(held) = self.refit.get_mut(j)
            {
                let at = |x: &[f64], y: f64| y - fitted(b, x, off == 1);
                held.sign_sizes(at, self.cfg.n_features);
            }
            if self.level_reads_rows(j) {
                continue;
            }
            if let Some(held) = self.refit.get(j).filter(|b| b.open()).cloned() {
                self.level_from(j, &held.rows(self.cfg.n_features));
            } else {
                self.level[j].lacks(self.wobs[j]);
            }
        }
    }

    /// Target `j`'s store told of the solve that has just run: what it moved
    /// the fit by at the features' centre ([`quantile_centre`]). The fit before
    /// the solve is the table `solve` put aside.
    fn level_follows(&mut self, j: usize) {
        if !self.reads_level(j) || self.level_reads_rows(j) {
            return;
        }
        let mad = self.residual_scale(j).map(|s| s * NORMAL_Q3);
        let (Some(to), Some(from)) = (self.beta.as_ref().map(|b| &b[j]), self.scratch.beta.get(j))
        else {
            return;
        };
        let off = usize::from(self.cfg.fit_intercept);
        let level = &mut self.level[j];
        let mut by = if off == 1 { to[0] - from[0] } else { 0.0 };
        for i in off..to.len() {
            by += (to[i] - from[i]) * level.centre().mean(i - off);
        }
        if by != 0.0 {
            level.follow(by, mad);
        }
    }

    /// The level target `j`'s coefficients report in their intercept: what
    /// [`Self::serving`] adds to the next prediction, whether or not that
    /// one is withheld, as `coef` waits for no gate. 0 for a fit served as it
    /// is, and through the origin, whose coefficients have no place for it.
    fn coef_level(&self, j: usize) -> f64 {
        if self.cfg.fit_intercept {
            self.level(j)
        } else {
            0.0
        }
    }

    /// Every target's [`Serving`], over `to`: `pred` the fit's own
    /// predictions. A target with none is served as it is, and `to` is left
    /// empty under Huber's loss.
    #[inline]
    fn servings(&self, pred: &[f64], to: &mut Vec<Serving>) {
        to.clear();
        if matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            to.extend(
                pred.chunks(self.cfg.n_sets())
                    .enumerate()
                    .map(|(j, slots)| {
                        if slots.iter().any(|p| p.is_finite()) {
                            self.serving(j)
                        } else {
                            Serving::Fit
                        }
                    }),
            );
        }
    }

    /// [`Self::serve`] for a step, whose list is kept for the next one.
    /// Huber's loss has none and pays one test.
    #[inline]
    fn serve_row(&mut self, out: &mut Step, servings: Servings) {
        if !servings.0.is_empty() {
            self.serve(out, &servings.0);
            self.serving = servings;
        }
    }

    /// Serve the fit's own predictions in `out` as `servings` says.
    #[inline]
    fn serve(&self, out: &mut Step, servings: &[Serving]) {
        for (slots, serving) in out.pred.chunks_mut(self.cfg.n_sets()).zip(servings) {
            match serving {
                Serving::Fit => {}
                Serving::Level(c) => slots.iter_mut().for_each(|p| *p += c),
                Serving::Withheld => {
                    slots.fill(f64::NAN);
                    out.withheld = crate::Reason::NotIdentified;
                }
            }
        }
    }

    /// Whether `min_weight` withholds this row's output: the weight before
    /// the row, `n_eff`, short of it (or each target's Kish effective sample
    /// size short of the default floor when `min_weight_kish` is set).
    fn withheld(&self) -> bool {
        if self.min_weight_kish {
            if self.cfg.min_weight <= 0.0 {
                return false;
            }
            return !(0..self.cfg.n_targets)
                .any(|j| crate::sqsum::kish_meets(self.target_kish_obs(j), self.cfg.min_weight));
        }
        let past = self.w_raw >= self.cfg.min_weight;
        !past
    }

    /// Each slot's prediction from the last solve, whatever `min_weight`
    /// says: NaN for a slot no solve has fit, for a target short of the
    /// model's floor, a row per coefficient ([`RobustCfg::floor`]), and for
    /// a target that has forgotten its rows -- its weight 0, or, since the
    /// fit learns from this prediction (task 278, D10), below the smallest
    /// normal double, where a decay one half-life longer would have taken
    /// it to 0 (task 215's line): the fit then learns the same from a
    /// history aged to `2^-1074` of its weight as from one aged to nothing.
    ///
    /// `floor` is the model's floor ([`RobustCfg::floor`]), read once a row.
    fn slot_predictions(&self, x: &[f64], floor: u32) -> Vec<f64> {
        let mut pred = Vec::new();
        self.slot_predictions_into(x, floor, &mut pred);
        pred
    }

    /// Mask any target whose Kish effective sample size has not reached the
    /// default `min_weight` floor, returning whether any target was withheld.
    fn mask_kish_withheld(&self, pred: &mut [f64]) -> bool {
        if !self.min_weight_kish || self.cfg.min_weight <= 0.0 {
            return false;
        }
        let nc = self.cfg.n_sets();
        let mut any = false;
        for j in 0..self.cfg.n_targets {
            if !crate::sqsum::kish_meets(self.target_kish_obs(j), self.cfg.min_weight) {
                pred[j * nc..(j + 1) * nc].fill(f64::NAN);
                any = true;
            }
        }
        any
    }

    /// [`Self::slot_predictions`], written over `pred`.
    fn slot_predictions_into(&self, x: &[f64], floor: u32, pred: &mut Vec<f64>) {
        let nc = self.cfg.n_sets();
        let least = if self.cfg.min_weight_holds_learning {
            0.0
        } else {
            f64::MIN_POSITIVE
        };
        pred.clear();
        pred.resize(self.cfg.n_targets * nc, f64::NAN);
        if let Some(beta) = &self.beta {
            for (slot, p) in pred.iter_mut().enumerate() {
                let j = slot / nc;
                let w = self.wj[j];
                let reached = self.seen.get(j).is_none_or(|&n| n >= floor);
                if w > 0.0 && w >= least && reached {
                    *p = dot_aug_inline(&beta[slot], x, self.cfg.fit_intercept);
                }
            }
        }
    }

    /// [`OnlineModel::predict`] with the model's floor given, as the step
    /// reads it once for its row ([`RobustCfg::floor_at`]).
    fn predict_at(&self, x: &[f64], d_clock: f64, floor: u32) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let n_eff = self.w_raw;
        let pred = if self.withheld() {
            vec![f64::NAN; self.cfg.n_targets * self.cfg.n_sets()]
        } else {
            let mut p = self.slot_predictions(x, floor);
            self.mask_kish_withheld(&mut p);
            p
        };
        // Each target's scale as it stands: a row scored and not learned
        // (held under an embargo) reads it so (`RobustCfg::emit_scale`).
        let extra = self.cfg.emit_scale.then(|| crate::Extra::Huber {
            scale: (0..self.cfg.n_targets)
                .map(|j| self.residual_scale(j).unwrap_or(f64::NAN))
                .collect(),
        });
        let mut servings = Vec::new();
        self.servings(&pred, &mut servings);
        let mut out = Step {
            pred,
            n_eff,
            extra,
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
        };
        self.serve(&mut out, &servings);
        out
    }

    /// [`Self::predict_at`]'s `pred` and `n_eff` for a row whose features
    /// are usable, written over `out`; the step sets `extra` itself.
    /// Returns whether any target was withheld by `min_weight`.
    fn predict_at_into(&self, x: &[f64], floor: u32, out: &mut Step) -> bool {
        let any_withheld = if self.min_weight_kish {
            if self.cfg.min_weight <= 0.0 {
                self.slot_predictions_into(x, floor, &mut out.pred);
                false
            } else if self.cfg.n_targets == 1 {
                if !crate::sqsum::kish_meets(self.target_kish_obs(0), self.cfg.min_weight) {
                    out.pred.clear();
                    out.pred.resize(self.cfg.n_sets(), f64::NAN);
                    true
                } else {
                    self.slot_predictions_into(x, floor, &mut out.pred);
                    false
                }
            } else if self.withheld() {
                out.pred.clear();
                out.pred
                    .resize(self.cfg.n_targets * self.cfg.n_sets(), f64::NAN);
                true
            } else {
                self.slot_predictions_into(x, floor, &mut out.pred);
                self.mask_kish_withheld(&mut out.pred)
            }
        } else if self.withheld() {
            out.pred.clear();
            out.pred
                .resize(self.cfg.n_targets * self.cfg.n_sets(), f64::NAN);
            true
        } else {
            self.slot_predictions_into(x, floor, &mut out.pred);
            false
        };
        out.n_eff = self.w_raw;
        any_withheld
    }

    pub fn sigma2(&self) -> &[f64] {
        &self.sig2
    }

    /// Target `j`'s residual scale, once it has one: under
    /// [`HuberScale::Mad`] the EW median of `|e|` over [`NORMAL_Q3`], for
    /// either loss -- exact from the one-pass `|e|` its refit's buffer
    /// holds while the refit waits ([`RefitBuf::warm_scale`]), and from
    /// its sketch otherwise ([`mad_scale`]) -- and otherwise -- the RMS --
    /// the EW std `s = √σ²` of its residuals, `σ²` finite and above 0.
    /// `None` before -- no residual yet, or every one so far exactly zero
    /// (under the MAD, half the weight on such residuals) -- where the
    /// Huber cut has nothing to be drawn in (the module docs; task 177).
    fn residual_scale(&self, j: usize) -> Option<f64> {
        if let Some(s) = self.refit.get(j).and_then(RefitBuf::warm_scale) {
            return s;
        }
        if let Some(q) = self.iqr.get(j) {
            if let Some(s) = q.centered_mad_scale() {
                return Some(s);
            }
            if let Some(m) = self.mad.get(j) {
                return mad_scale(m);
            }
            return None;
        }
        if let Some(q) = self.mad.get(j) {
            return mad_scale(q);
        }
        let s2 = self.sig2[j];
        (s2 > 0.0 && s2.is_finite()).then(|| s2.sqrt())
    }

    /// Target `j`'s Huber cut `δ s_j` as the next row would be scored at,
    /// for the M-estimator's sandwich (review 584, M10-3): `None` under the
    /// quantile loss, and while the target has no residual scale, where the
    /// fit weighs every row as least squares does.
    pub fn huber_cut(&self, j: usize) -> Option<f64> {
        match self.cfg.loss {
            RobustLoss::Huber { delta } => self.residual_scale(j).map(|s| delta * s),
            RobustLoss::Quantile { .. } => None,
        }
    }

    /// How much of a level in its indicators target `j`'s band leaves there,
    /// of what a fit of the indicators themselves would absorb: `p / (12
    /// τ(1 − τ))`, `p` the share of the rows' weight in the band
    /// ([`crate::cusum_null_smoothed`]). 0 under Huber's loss, and with no
    /// rows; and once the level is served whole, no row of it held
    /// ([`quantile_level`]), as the level is the one with a share `τ` of the
    /// residuals under it and so absorbs the indicators' own mean.
    ///
    /// The errors' density is not level across a wide band in a tail, and there
    /// this reads high (0.35 for 0.33 at 0.9 and one scale, 0.71 for 0.55 at
    /// two, by quadrature over normal errors), so it is held to 1, the fit
    /// absorbing nothing, and the CUSUM is the smaller by it.
    ///
    /// Of least-squares rows, which are all in the band, `p` is read as at most
    /// twice the shorter side of the quantile. At the median that is all of
    /// them, and right: such a fit absorbs the residual's own mean, and `p/(12
    /// τ(1 − τ))` is 1/3 where normal errors leave 0.36. In a tail the fit is
    /// served at its residuals' quantile, which absorbs the level whole, and
    /// the 1/6 and more read here leave the CUSUM the smaller by that.
    pub fn band_smoothing(&self, j: usize) -> f64 {
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            return 0.0;
        };
        let (rows, band) = (self.wobs[j], self.wband.get(j).copied().unwrap_or(0.0));
        let whole = self.reads_level(j) && !self.level_reads_rows(j);
        if whole || rows.is_nan() || rows <= 0.0 {
            return 0.0;
        }
        let share = if self.row_band(j, 1.0).is_some() {
            band / rows
        } else {
            (band / rows).min(2.0 * tau.min(1.0 - tau))
        };
        (share / (12.0 * tau * (1.0 - tau))).min(1.0)
    }

    /// Per target, how its refit stands ([`RobustCfg::refit_rows`]): empty
    /// when the refit is off.
    pub fn refit_status(&self) -> Vec<crate::RefitStatus> {
        self.refit.iter().map(RefitBuf::status).collect()
    }

    /// Give every target's refit up before it begins, past the spec's
    /// `refit_budget` ([`RobustCfg::refit_rows`]): a bank does this to a
    /// group whose reservation the budget cannot take, and to the models
    /// a reset rebuilds for it.
    pub fn refit_give_up(&mut self) {
        for j in 0..self.refit.len() {
            if let Some(t) = self.refit[j].give_up_over_budget() {
                self.scale_from_held(j, &t);
            }
        }
    }

    /// Target `j`'s residual sketch, and the store its level is read from,
    /// built from what its buffer held, no refit having run.
    fn scale_from_held(&mut self, j: usize, t: &crate::huber_refit::Taken) {
        self.level_from(j, &Rows::new(&t.rows, &t.ages, self.cfg.n_features));
        if t.signed {
            t.rebuild_signed_sketch(self.iqr.get_mut(j), self.cfg.n_features);
        } else {
            t.rebuild_sketch(self.mad.get_mut(j), self.cfg.n_features);
        }
    }

    /// The bytes this model's refit buffers can hold at most
    /// ([`crate::refit_reservation`] a target), 0 with the refit off; under a
    /// refit over a span of the clock, the group's cap.
    pub fn refit_reservation(&self) -> usize {
        if self.refit.is_empty() {
            return 0;
        }
        if self.cfg.refit_clock.is_some() {
            return usize::try_from(
                self.cfg
                    .max_state_bytes
                    .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES),
            )
            .unwrap_or(usize::MAX);
        }
        self.cfg.n_targets
            * crate::refit_reservation(
                self.cfg.n_features,
                self.cfg.refit_rows,
                self.cfg.huber_scale == HuberScale::Mad,
            )
    }

    /// Per target, the sketch of `|e|` the MAD scale is read from (`huber` and
    /// pre-76 `quantile` fallback): empty under the RMS and schema-76+ `quantile`.
    pub fn mad_sketch(&self) -> &[EwQuantile] {
        &self.mad
    }

    /// Per target, the signed residual sketch for centered MAD (`quantile` under
    /// [`HuberScale::Mad`]): empty under `huber` and [`HuberScale::Rms`].
    pub fn iqr_sketch(&self) -> &[SignedEwQuantile] {
        &self.iqr
    }

    /// EW count of observations under the raw row weights (`w_raw`).
    pub fn n_eff(&self) -> f64 {
        self.w_raw
    }

    /// The fit's own coefficients, a row a slot: what it learns from.
    /// [`Self::served_row_into`] has those the next row is served with.
    pub fn coefficients(&self) -> Option<&[Vec<f64>]> {
        self.beta.as_deref().map(Vec::as_slice)
    }

    /// Slot `slot`'s coefficients as the next row is served, over `dst`: the
    /// fit's own ([`Self::coefficients`]), and under the quantile loss, while
    /// its rows are least-squares rows, the level it is served with in the
    /// intercept ([`Self::coef_level`]). `false`, with `dst` untouched, where
    /// there is no fit or `dst` is not a row long.
    pub fn served_row_into(&self, slot: usize, dst: &mut [f64]) -> bool {
        let Some(row) = self.coefficients().and_then(|b| b.get(slot)) else {
            return false;
        };
        if row.len() != dst.len() {
            return false;
        }
        dst.copy_from_slice(row);
        let level = self.coef_level(slot / self.cfg.n_sets());
        if level != 0.0 {
            dst[0] += level;
        }
        true
    }

    /// What a row does to one target's accumulators (the module docs).
    ///
    /// Huber reweights it: an ordinary least-squares row at `min(1, delta*s/|r|)`,
    /// a weight bounded by 1, and at weight 1 while the target has no scale
    /// to draw the cut in (task 177). The quantile loss linearises it
    /// instead, inside the band or outside it, and the two arms are
    /// [`RowUpdate`]'s; while the target has no scale to draw the band in,
    /// it takes a least-squares row, as in its warm-up.
    ///
    /// `pred` is the prediction the row was scored with, so both stay
    /// out-of-sample, and `scale` is the residual scale, `None` until one
    /// exists ([`Self::residual_scale`]).
    /// `band` is the band the quantile loss draws the row in
    /// ([`Self::row_band`]): with none the quantile fit takes an ordinary
    /// least-squares row. That is the warm-up, and it is what rebuilds the
    /// fit after a gap or a reset has aged the weight away (the module docs).
    fn row_update(
        &self,
        yj: f64,
        pred: f64,
        scale: Option<f64>,
        weight: f64,
        band: Option<Drawn>,
    ) -> RowUpdate {
        match self.cfg.loss {
            RobustLoss::Huber { delta } => {
                // No prediction is no residual, and no scale is nothing to
                // judge one against: either way the row is down-weighted by
                // nothing.
                let w_rob = match scale {
                    Some(scale) if pred.is_finite() => {
                        if self.cfg.norm.is_huber() {
                            let cut = delta * scale;
                            let a = (yj - pred).abs();
                            if a <= cut || a == 0.0 { 1.0 } else { cut / a }
                        } else {
                            let a = (yj - pred).abs();
                            if a == 0.0 {
                                1.0
                            } else {
                                self.cfg.norm.weight(a / scale, delta)
                            }
                        }
                    }
                    _ => 1.0,
                };
                RowUpdate::Fit {
                    w: weight * w_rob,
                    target: yj,
                }
            }
            RobustLoss::Quantile { .. } => {
                let least_squares = RowUpdate::Fit {
                    w: weight,
                    target: yj,
                };
                // A band is a width in units of the scale: with none yet
                // there is no band, and the row is least squares.
                let (Some(Drawn { width, tau }), Some(scale)) = (band, scale) else {
                    return least_squares;
                };
                if !pred.is_finite() {
                    return least_squares;
                }
                let h = scale * width;
                let r = yj - pred;
                // Unit-score smoothed Newton equation: divide both the Hessian
                // and score by `2 * width` so every row carries its own weight
                // `weight` in the objective even as `width` shrinks as `n^-0.4`.
                // `width` is dimensionless, preserving exact target-scale and
                // weight-scale equivariance.
                if r.abs() < h {
                    RowUpdate::Fit {
                        w: weight / (2.0 * width),
                        target: yj + 2.0 * h * (tau - 0.5),
                    }
                } else {
                    let psi = if r > 0.0 { tau } else { tau - 1.0 };
                    RowUpdate::Nudge {
                        nudge: weight * scale * psi,
                    }
                }
            }
        }
    }

    /// The refit of target `j` ([`RobustCfg::refit_rows`],
    /// [`crate::huber_refit`]): IRLS on its buffered rows to convergence,
    /// each pass's sums rebuilt by replaying the rows in their order, each
    /// aged by its own factor as the stream entered it, at `w_i · u_i`, then
    /// solved by the model's own solve on the weighing set; the first
    /// pass reads the online fit as it stands, or unit weights where there
    /// is none. Then the residual scale is rebuilt from the converged
    /// residuals, and the target's own slots are solved from the rebuilt
    /// sums if a solve had fit it -- no other target's, and the cadence is
    /// left as it stands, so no other fit moves. One that no solve has fit
    /// keeps waiting for its first, which then reads the rebuilt sums.
    #[inline(never)]
    fn refit_target(&mut self, j: usize) {
        self.flush_spread_scale_target(j);
        let delta = match self.cfg.loss {
            RobustLoss::Huber { delta } => delta,
            RobustLoss::Quantile { tau } => return self.refit_quantile(j, tau),
        };
        let nf = self.cfg.n_features;
        let held = self.refit[j].take();
        let rows = Rows::new(&held.rows, &held.ages, nf);
        let n = rows.len();
        // The scale reads the residuals at the weights its own clock has
        // left them (`huber_scale_decay`), as the stream's scale holds them.
        let vs = rows.scale_weights();
        let k = self.cfg.k_total();
        let c = self.cfg.weighing_set();
        let slot = j * self.cfg.n_sets() + c;
        let fitted_before = self.fitted(j);
        let mut beta: Option<Vec<f64>> = if fitted_before {
            self.beta.as_ref().map(|b| b[slot].clone())
        } else {
            None
        };
        let intercept = self.cfg.fit_intercept;
        let mut z = vec![0.0; k];
        let mut absr = vec![0.0; n];
        let mut u = vec![1.0; n];
        // The passes' factor jitters are the refit's, not failures of the
        // fit: the count is left as it stood, and one refit that no pass
        // solves counts once.
        let failures = self.solve_failures;
        let (mut passes, mut solved) = (0, false);
        // The fit a pass replaced, whose vector the next pass writes over.
        let mut spare = Vec::new();
        let norm = self.cfg.norm;
        if norm.is_huber() {
            for _ in 0..REFIT_PASSES {
                passes += 1;
                let mut scale = None;
                match &beta {
                    Some(b) => {
                        for (i, a) in absr.iter_mut().enumerate() {
                            *a = (rows.y(i) - dot_aug_inline(b, rows.x(i), intercept)).abs();
                        }
                        scale = scale_of(self.cfg.huber_scale, &absr, &vs);
                        huber_weights(&absr, scale, delta, &mut u);
                    }
                    None => u.fill(1.0),
                }
                self.replay(j, &rows, &u, &mut z);
                let mut next = std::mem::take(&mut spare);
                next.clear();
                next.resize(k, 0.0);
                let mut sc = std::mem::take(&mut self.scratch);
                let pass = if intercept {
                    self.solve_centred(&mut sc, k, j, c, &mut next)
                } else {
                    self.solve_through_origin(&mut sc, j, c, &mut next)
                };
                // The passes read no data shares: the factor is a spare.
                let Some(shares) = pass else {
                    self.scratch = sc;
                    break;
                };
                if let Some((f, _)) = shares {
                    sc.give(f);
                }
                self.scratch = sc;
                solved = true;
                let done = converged(&rows, intercept, beta.as_deref(), &next, scale);
                if let Some(old) = beta.replace(next) {
                    spare = old;
                }
                if done {
                    break;
                }
            }
        } else {
            // Redescending norms are non-convex: warm-start IRLS from a convex
            // monotone Huber fit (delta = 1.345) on the buffered rows so the
            // redescending stage enters the right basin even under heavy
            // contamination.
            let mut warm_beta: Option<Vec<f64>> = None;
            for _ in 0..(REFIT_PASSES / 2) {
                let mut scale = None;
                match &warm_beta {
                    Some(b) => {
                        for (i, a) in absr.iter_mut().enumerate() {
                            *a = (rows.y(i) - dot_aug_inline(b, rows.x(i), intercept)).abs();
                        }
                        scale = scale_of(self.cfg.huber_scale, &absr, &vs);
                        huber_weights(&absr, scale, HuberNorm::Huber.default_delta(), &mut u);
                    }
                    None => u.fill(1.0),
                }
                self.replay(j, &rows, &u, &mut z);
                let mut next = std::mem::take(&mut spare);
                next.clear();
                next.resize(k, 0.0);
                let mut sc = std::mem::take(&mut self.scratch);
                let pass = if intercept {
                    self.solve_centred(&mut sc, k, j, c, &mut next)
                } else {
                    self.solve_through_origin(&mut sc, j, c, &mut next)
                };
                let Some(shares) = pass else {
                    self.scratch = sc;
                    break;
                };
                if let Some((f, _)) = shares {
                    sc.give(f);
                }
                self.scratch = sc;
                let done = converged(&rows, intercept, warm_beta.as_deref(), &next, scale);
                if let Some(old) = warm_beta.replace(next) {
                    spare = old;
                }
                if done {
                    break;
                }
            }
            if warm_beta.is_some() {
                beta = warm_beta;
                solved = true;
            }
            for _ in 0..REFIT_PASSES {
                passes += 1;
                let mut scale = None;
                match &beta {
                    Some(b) => {
                        for (i, a) in absr.iter_mut().enumerate() {
                            *a = (rows.y(i) - dot_aug_inline(b, rows.x(i), intercept)).abs();
                        }
                        scale = scale_of(self.cfg.huber_scale, &absr, &vs);
                        norm.fill_weights(&absr, scale, delta, &mut u);
                        // Guard against every buffered row being rejected by a
                        // redescending cutoff: keep the last valid fit & sums.
                        if u.iter().all(|&wi| !(wi > 0.0 && wi.is_finite())) {
                            break;
                        }
                    }
                    None => u.fill(1.0),
                }
                self.replay(j, &rows, &u, &mut z);
                let mut next = std::mem::take(&mut spare);
                next.clear();
                next.resize(k, 0.0);
                let mut sc = std::mem::take(&mut self.scratch);
                let pass = if intercept {
                    self.solve_centred(&mut sc, k, j, c, &mut next)
                } else {
                    self.solve_through_origin(&mut sc, j, c, &mut next)
                };
                let Some(shares) = pass else {
                    self.scratch = sc;
                    break;
                };
                if let Some((f, _)) = shares {
                    sc.give(f);
                }
                self.scratch = sc;
                solved = true;
                let done = converged(&rows, intercept, beta.as_deref(), &next, scale);
                if let Some(old) = beta.replace(next) {
                    spare = old;
                }
                if done {
                    break;
                }
            }
        }
        self.solve_failures = failures;
        self.refit[j].ran(passes);
        // An adaptive try (`Self::adapt_refit`) that no pass solved, or that
        // took every pass, hands its rows back and waits for the next: only
        // the last refit's outcome is the refit's.
        let trying = self.adaptive_try(n);
        let Some(b) = beta.filter(|_| solved) else {
            if trying {
                let e = held.resid.clone().unwrap_or_default();
                let cap = self.refit_cap();
                self.refit[j].reopen(held, &e, nf, cap);
                return;
            }
            self.refit[j].fail();
            self.solve_failures += 1;
            // No fit to rebuild the scale from: the sketch from the
            // one-pass `|e|` held, built only here, so a refit that runs
            // allocates no sketch it then drops.
            self.scale_from_held(j, &held);
            return;
        };
        let ran_to_cap = self.refit[j].status().ran_to_cap();
        // A refit that took every pass is counted, as a seeding's Lloyd run
        // stopped at its cap is (task 278): its fit stands, the last pass's.
        if ran_to_cap && !trying {
            self.solve_failures += 1;
        }
        let scale = rebuild_scale(&rows, self.mad.get(j), |i| {
            rows.y(i) - fitted(&b, rows.x(i), intercept)
        });
        self.sig2[j] = scale.sig2;
        self.wsig[j] = scale.wsig;
        if let Some(q) = scale.mad {
            self.mad[j] = q;
        }
        self.resolve_target(j, fitted_before);
        // Under a span, the buffer is kept for a later try while the fit's
        // residual scale is not identified: at the rounding of the fitted
        // values, as a span's few rows fit exactly leave it (review 584
        // M19-8). The next try at twice the rows.
        if self.cfg.refit_clock.is_some() {
            for (a, i) in absr.iter_mut().zip(0..n) {
                *a = (rows.y(i) - fitted(&b, rows.x(i), intercept)).abs();
            }
            let s_try = scale_of(self.cfg.huber_scale, &absr, &vs);
            let identified =
                s_try.is_some_and(|s| s > REFIT_ROUNDING * fitted_terms(&rows, &b, intercept));
            if !identified {
                let cap = self.refit_cap();
                self.refit[j].reopen(held, &absr, nf, cap);
            }
        } else if trying && (ran_to_cap || !self.try_settled(&rows, &b)) {
            // An adaptive try whose fit its rows do not settle: the fit and
            // the scale it rebuilt stand for the rows until the next try,
            // which refits every row from the first.
            for (a, i) in absr.iter_mut().zip(0..n) {
                *a = (rows.y(i) - fitted(&b, rows.x(i), intercept)).abs();
            }
            let cap = self.refit_cap();
            self.refit[j].reopen(held, &absr, nf, cap);
        }
    }

    /// Target `j`'s residual scale as the row reads it after `mad.age(lam_scale)`:
    /// while a refit buffer holds the one-pass residuals, `mad` is not read;
    /// otherwise only `lam_scale == 0.0` clears it.
    fn scale_after_age(&self, j: usize, lam_scale: f64) -> Option<f64> {
        if lam_scale == 0.0
            && (self.mad.get(j).is_some() || self.iqr.get(j).is_some())
            && !self.refit.get(j).is_some_and(RefitBuf::reads_resid)
        {
            return None;
        }
        self.residual_scale(j)
    }

    /// Bytes this row adds across every open span refit buffer, read before
    /// any state moves so a breaching row can be refused atomically.
    #[allow(clippy::too_many_arguments)]
    fn span_row_delta(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        pred: &[f64],
        nc: usize,
        weighing: usize,
        weight: f64,
        lam: f64,
        lam_scale: f64,
    ) -> u64 {
        let per =
            8 * (x.len() + 4) as u64 + 48 * u64::from(self.cfg.huber_scale == HuberScale::Mad);
        let counts = weight > 0.0 && weight.is_finite();
        let mut delta = 0u64;
        for (j, b) in self.refit.iter().enumerate() {
            if !b.open() {
                continue;
            }
            let Some(yj) = y[j] else {
                delta += b.age_bytes(lam, lam_scale);
                continue;
            };
            if !counts {
                delta += b.age_bytes(lam, lam_scale);
                continue;
            }
            let buffers = match self.cfg.loss {
                RobustLoss::Quantile { .. } => true,
                RobustLoss::Huber { .. } => {
                    let pj = pred[j * nc + weighing];
                    let scale = self.scale_after_age(j, lam_scale);
                    !matches!(
                        self.row_update(yj, pj, scale, weight, None),
                        RowUpdate::Fit { w, .. } if w.is_nan()
                    )
                }
            };
            delta += if buffers {
                per
            } else {
                b.age_bytes(lam, lam_scale)
            };
        }
        delta
    }

    /// A row that only aged target `j`'s sums, into its refit's buffer; a
    /// buffer it gives up hands its rows to the target's sketch
    /// ([`Self::scale_from_held`]).
    /// Under a refit over a span of the clock, an ageing row whose stamp is
    /// past the span closes it (review 584 M19-2): true where the buffer
    /// holds its least rows and its refit is due, else the refit is given up
    /// as the count refit gives up a target gone quiet.
    fn age_refit(&mut self, j: usize, lam: f64, lam_scale: f64, now: Option<crate::Stamp>) -> bool {
        let cap = self.refit_cap();
        if let Some(t) = self
            .refit
            .get_mut(j)
            .and_then(|b| b.age(lam, lam_scale, cap))
        {
            self.scale_from_held(j, &t);
            return false;
        }
        let (Some(span), Some(now)) = (self.cfg.refit_clock, now) else {
            return false;
        };
        let least = self.span_refit_least();
        let Some(b) = self.refit.get_mut(j).filter(|b| b.span_passed(now, span)) else {
            return false;
        };
        // A span refit that ran and waits for its scale tries again on its
        // learned rows' count, not on an ageing row.
        if b.retrying() {
            return false;
        }
        if b.learned() >= least {
            return true;
        }
        b.abandon();
        let t = b.take();
        self.scale_from_held(j, &t);
        false
    }

    /// The count a buffer fills at, or [`crate::huber_refit::OPEN`] under a
    /// refit over a span of the clock.
    fn refit_cap(&self) -> u32 {
        if self.cfg.refit_clock.is_some() {
            crate::huber_refit::OPEN
        } else {
            self.cfg.refit_rows
        }
    }

    /// The bytes a refit over a span of the clock may hold a group.
    fn span_cap(&self) -> u64 {
        self.cap_for_test
            .or(self.cfg.max_state_bytes)
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// Hold a span's buffers to `bytes` in place of their cap, for a test.
    #[cfg(test)]
    pub(crate) fn set_cap_for_test(&mut self, bytes: u64) {
        self.cap_for_test = Some(bytes);
    }

    /// Target `j`'s buffer takes the learned row, under a refit over a span
    /// of the clock checked atomically before the row moved any state: true
    /// where its refit is due ([`RefitBuf::learn_scored`], [`RefitBuf::span_due`]).
    #[allow(clippy::too_many_arguments)]
    fn buffer_row(
        &mut self,
        j: usize,
        x: &[f64],
        yj: f64,
        e_abs: f64,
        weight: f64,
        lam: f64,
        lam_scale: f64,
        now: Option<crate::Stamp>,
    ) -> bool {
        let (span, cap) = (self.cfg.refit_clock, self.refit_cap());
        if span.is_some() && !self.refit.get(j).is_some_and(RefitBuf::open) {
            return false;
        }
        let least = self.span_refit_least();
        let Some(b) = self.refit.get_mut(j) else {
            return false;
        };
        let full = b.learn_scored(x, yj, e_abs, weight, lam, lam_scale, cap);
        match (span, now) {
            // A span refit trying again past its span: at its counts alone.
            (Some(_), Some(_)) if b.retrying() => full,
            (Some(d), Some(now)) => b.span_due(now, d, least),
            _ => full,
        }
    }

    /// The rows a refit over a span of the clock holds at least: more rows
    /// than coefficients, so its residuals are not all at the rounding of
    /// an interpolation (review 584 M19-8: a span closed on `k` rows fit
    /// them exactly, its scale near `1e-16`, and every later row's Huber
    /// weight near 0); and under the quantile loss three a coefficient, the
    /// rows its warm-up takes as least squares. The Huber refit then also
    /// waits for its scale to be identified ([`Self::refit_target`]).
    fn span_refit_least(&self) -> usize {
        let k = self.cfg.k_total();
        match self.cfg.loss {
            RobustLoss::Quantile { .. } => (WARM_ROWS * k as f64) as usize,
            _ => k + 1,
        }
    }

    /// Target `j`'s slots solved again after its refit rebuilt its sums,
    /// where a solve had fit it (`fitted_before`), every other slot as it
    /// stood: [`Self::solve_target`] into a copy of the fit, written into
    /// the table before the last.
    fn resolve_target(&mut self, j: usize, fitted_before: bool) {
        if fitted_before && let Some(prev) = self.beta.take() {
            let mut sc = std::mem::take(&mut self.scratch);
            let mut out = std::mem::take(&mut sc.beta);
            out.clone_from(&prev.0);
            self.solve_target(&mut sc, j, Some(prev.as_slice()), &mut out);
            self.beta = Some(Fit(out));
            sc.beta = prev.0;
            self.scratch = sc;
        }
    }

    /// Target `j`'s sums rebuilt from the buffered rows at weights
    /// `w_i · u_i`, in the order the stream took them: `step`'s fit arm, row
    /// for row, and an ageing run's rows one by one ([`Event::age_by`]; one
    /// decay by `λⁿ` past 65,536 rows). So at `u = 1` -- every Huber weight 1
    /// -- the replay is the sums the stream built, to the bit, unless a run
    /// of ageings was that long. It is that only when every row the stream
    /// learned had a Huber weight of 1; otherwise it is the sums at the
    /// refit's weights, which is what it is for.
    fn replay(&mut self, j: usize, rows: &Rows<'_>, u: &[f64], z: &mut [f64]) {
        self.replay_rows(j, rows, z, |i| RowUpdate::Fit {
            w: rows.w(i) * u[i],
            target: rows.y(i),
        });
    }

    /// Target `j`'s sums rebuilt from the buffered rows, each row doing what
    /// `row(i)` says: a least-squares row at a weight and a target, entered
    /// in the stream's order as `step`'s fit arm enters it, or a quantile
    /// row outside the band, a nudge into the cross-moment. The nudges,
    /// `Σ nudge_i · z_i` each decayed as the stream decays a row's weight,
    /// enter once after the last row, over the band's weight then: the raw
    /// step `E[z·y] += nudge·z/wj` summed, which in real arithmetic is the
    /// same as entering each in its place, and which needs no band weight
    /// before the first row inside the band (a nudge the stream drops,
    /// having nothing to step). The leverage bound the stream puts on a
    /// nudge is not applied: the refit is the batch fit, which has none. A
    /// replay without a nudge is [`Self::replay`]'s, to the bit.
    fn replay_rows(
        &mut self,
        j: usize,
        rows: &Rows<'_>,
        z: &mut [f64],
        row: impl Fn(usize) -> RowUpdate,
    ) {
        let k = self.cfg.k_total();
        let intercept = self.cfg.fit_intercept;
        self.cov[j] = EwCov::new(k).without_runs();
        self.cross[j].fill(0.0);
        self.ybar[j] = 0.0;
        self.ybar_lo[j] = 0.0;
        self.wj[j] = 0.0;
        if let Some(wb) = self.wband.get_mut(j) {
            *wb = 0.0;
        }
        // The nudges' sums, `Σ nudge_i` and `Σ nudge_i · z_i` decayed to the
        // row, `None` until the first.
        let mut nudged: Option<(f64, Vec<f64>)> = None;
        // The co-moments' steps are held and taken in blocks, to the bit of
        // taking each as its row arrives: nothing here reads the co-moments
        // before the last row ([`HeldSteps`]).
        let mut held = std::mem::take(&mut self.scratch.held);
        let fill = |z: &mut [f64], x: &[f64]| {
            if intercept {
                z[0] = 1.0;
                z[1..].copy_from_slice(x);
            } else {
                z.copy_from_slice(x);
            }
        };
        for e in rows.events_iter() {
            let i = match e {
                Event::Age { lam, count, .. } => {
                    let (cov, wj) = (&mut self.cov[j], &mut self.wj[j]);
                    let mut wband = self.wband.get_mut(j);
                    let sum = &mut nudged;
                    // Each sum takes the run's decays in order; the Gram
                    // takes them as one run.
                    Event::age_run(lam, count, |l, n| {
                        cov.decay_run(l, n);
                        for _ in 0..n {
                            *wj *= l;
                            if let Some(wb) = wband.as_deref_mut() {
                                *wb *= l;
                            }
                            if let Some((t, s)) = sum.as_mut() {
                                *t *= l;
                                s.iter_mut().for_each(|v| *v *= l);
                            }
                        }
                    });
                    continue;
                }
                Event::Row(i) => i,
            };
            let lam = rows.lam(i);
            let aged = lam * self.wj[j];
            if let Some((t, s)) = nudged.as_mut() {
                *t *= lam;
                s.iter_mut().for_each(|v| *v *= lam);
            }
            let (w, target) = match row(i) {
                RowUpdate::Fit { w, target } => (w, target),
                RowUpdate::Nudge { nudge } => {
                    self.cov[j].decay(lam);
                    self.wj[j] = aged;
                    if let Some(wb) = self.wband.get_mut(j) {
                        *wb *= lam;
                    }
                    if nudge != 0.0 && nudge.is_finite() {
                        fill(z, rows.x(i));
                        let (t, s) = nudged.get_or_insert_with(|| (0.0, vec![0.0; k]));
                        *t += nudge;
                        for (v, &zi) in s.iter_mut().zip(z.iter()) {
                            *v += nudge * zi;
                        }
                    }
                    continue;
                }
            };
            // A Huber weight of 0, from a residual of `inf`: the row ages the
            // sums alone (hard rule 9).
            if !w.is_finite() || w <= 0.0 {
                self.cov[j].decay(lam);
                self.wj[j] = aged;
                if let Some(wb) = self.wband.get_mut(j) {
                    *wb *= lam;
                }
                continue;
            }
            fill(z, rows.x(i));
            let wj_new = aged + w;
            let a = aged / wj_new;
            let bb = w / wj_new;
            let dy = crate::comp::dev(target, self.ybar[j], self.ybar_lo[j]);
            let ab_dy = a * bb * dy;
            let cov = &self.cov[j];
            for (i2, (ci, &zi)) in self.cross[j].iter_mut().zip(z.iter()).enumerate() {
                *ci = a * *ci + ab_dy * cov.deviation(i2, zi);
            }
            crate::comp::step_toward(&mut self.ybar[j], &mut self.ybar_lo[j], target, dy, a, bb);
            self.cov[j].update_held(z, lam, w, &mut held);
            self.wj[j] = wj_new;
            if let Some(wb) = self.wband.get_mut(j) {
                *wb = lam * *wb + rows.w(i);
            }
        }
        self.cov[j].merge_held(&mut held);
        self.scratch.held = held;
        // The nudges over the band's weight, centred: `ȳ += P₀/wj` and
        // `c_i += (P_i − P₀·m_i)/wj`, `P₀ = Σ nudge_i` and `P = Σ nudge_i·z_i`,
        // `m` the means (the module docs' nudge, summed). Without a row in the band
        // there is no weight to step over, and the sum is dropped, as the
        // stream drops a nudge then.
        let wj = self.wj[j];
        if let Some((total, sum)) = nudged
            && wj > 0.0
        {
            let cov = &self.cov[j];
            for (i2, (ci, &p)) in self.cross[j].iter_mut().zip(&sum).enumerate() {
                *ci += (p - total * cov.mean(i2)) / wj;
            }
            if total != 0.0 {
                crate::comp::add(&mut self.ybar[j], &mut self.ybar_lo[j], total / wj);
            }
        }
    }

    // Not inlined into `step`: a solve is `O(k³)`, a call costs it nothing,
    // and the row's own path keeps its size (task 272 (e), R5-4).
    #[inline(never)]
    fn solve(&mut self) {
        let k = self.cfg.k_total();
        // A target nothing solved has no fit, NaN, which predicts nothing
        // and which the bank writes as null: one with no weight in its
        // accumulators that no solve has fit yet, and one whose first solve
        // fails. Zeros, what `beta` started at, were predicted as exactly
        // 0.0 until the next solve once the target's rows arrived -- 56 rows
        // of 80 under `solve_every = 1000` -- since this solve spends the
        // first-solve trigger (review round 4, CC1). Such a target waits for
        // the next solve on the cadence. One a solve has fit is solved with
        // no weight too: its mean-form moments hold the history it was fit
        // from, which a gap ages and does not move (hard rule 8), and a
        // weight that underflows to 0 forgets as one just short of it does
        // (docs/PLAN.md task 115 (c)), where it took zeros too.
        // One slot per target and feature set, target-major
        // ([`RobustCfg::feature_sets`]), each solved from its target's sums.
        let nc = self.cfg.n_sets();
        let mut sc = std::mem::take(&mut self.scratch);
        // Every slot NaN to begin with, in the table before the last.
        let mut beta = std::mem::take(&mut sc.beta);
        beta.resize_with(self.cfg.n_targets * nc, Vec::new);
        for b in &mut beta {
            b.clear();
            b.resize(k, f64::NAN);
        }
        let prev = self.beta.take();
        for j in 0..self.cfg.n_targets {
            self.solve_target(&mut sc, j, prev.as_deref().map(Vec::as_slice), &mut beta);
        }
        self.beta = Some(Fit(beta));
        sc.beta = prev.map(|p| p.0).unwrap_or_default();
        self.scratch = sc;
        self.since_solve.restart();
        self.rows_since_solve = 0;
        self.weight_since_solve = 0.0;
    }

    /// Target `j`'s slots solved into `beta`, one per feature set, each from
    /// the target's sums ([`Self::solve`]'s loop body), in `sc`'s working
    /// space: `prev` is the fit before, which a slot whose solve fails keeps,
    /// and which says whether a slot with no weight has a fit to keep
    /// solving. The data shares move in place, slot by slot, as the fit
    /// does.
    fn solve_target(
        &mut self,
        sc: &mut SolveScratch,
        j: usize,
        prev: Option<&[Vec<f64>]>,
        beta: &mut [Vec<f64>],
    ) {
        self.flush_spread_scale_target(j);
        let k = self.cfg.k_total();
        let nc = self.cfg.n_sets();
        self.support.shape(self.cfg.n_targets * nc, k);
        let reuse_scales = nc > 1 && !self.cfg.ridge_scale;
        if reuse_scales {
            self.band_scales_into(j, &mut sc.s, &mut sc.base_keep);
        }
        sc.reuse_scales = reuse_scales;
        for c in 0..nc {
            let slot = j * nc + c;
            let fit_before = prev.is_some_and(|b| !b[slot].iter().any(|v| v.is_nan()));
            if self.wj[j] <= 0.0 && !fit_before {
                self.support.unfit(slot);
                continue;
            }
            // `None` is a solve that failed at every jitter: counted, and
            // the previous fit kept. It returned through `?` before the
            // count (review 2026-09-12, S13).
            let solved = if self.cfg.ridge_scale {
                self.solve_sum(sc, k, j, c, &mut beta[slot])
            } else if self.cfg.fit_intercept {
                self.solve_centred(sc, k, j, c, &mut beta[slot])
            } else {
                self.solve_through_origin(sc, j, c, &mut beta[slot])
            };
            match solved {
                Some(Some((f, lam))) => self.keep_shares(sc, slot, f, lam, k, c),
                Some(None) => {
                    // No column kept: nothing to invert, every slope 0.
                    if let Some(p) = self.support.pending[slot].take() {
                        sc.give(p.factor);
                    }
                    PendingShares::fill_base(
                        &mut self.support.stored[slot],
                        self.cfg.fit_intercept,
                        self.cfg.set_of(c),
                    );
                }
                None => {
                    self.solve_failures += 1;
                    if let Some(prev) = prev {
                        beta[slot].clone_from(&prev[slot]);
                    }
                    // The previous fit is kept, and its shares with it.
                }
            }
        }
        sc.reuse_scales = false;
    }

    /// Slot `slot`'s data shares, to be taken when something reads them
    /// ([`PendingShares`]): of the system `f` factorizes, `λ` the ridge plus
    /// the jitter the factor needed, since that is what it carries, and the
    /// coefficient slot each kept column's share goes to in `sc.to`. Written
    /// into the slot's pending shares where it holds some, whose factor goes
    /// back to `sc` as a spare: the same shares as new ones, without their
    /// lists.
    fn keep_shares(
        &mut self,
        sc: &mut SolveScratch,
        slot: usize,
        f: SpdFactor,
        lam: f64,
        k: usize,
        c: usize,
    ) {
        let set = self.cfg.set_of(c);
        let intercept = self.cfg.fit_intercept;
        match &mut self.support.pending[slot] {
            Some(p) => {
                sc.give(std::mem::replace(&mut p.factor, f));
                p.lam = lam;
                p.to.clone_from(&sc.to);
                p.k = k;
                p.intercept = intercept;
                match (set, &mut p.set) {
                    (Some(set), Some(held)) => {
                        held.clear();
                        held.extend_from_slice(set);
                    }
                    (set, held) => *held = set.map(<[usize]>::to_vec),
                }
                p.shares = OnceLock::new();
            }
            empty => {
                *empty = Some(PendingShares {
                    factor: f,
                    lam,
                    to: sc.to.clone(),
                    k,
                    intercept,
                    set: set.map(<[usize]>::to_vec),
                    shares: OnceLock::new(),
                });
            }
        }
    }

    /// The solve with an intercept, plain or standardized, on the centred
    /// system, as [`crate::EwRidge`]'s `solve_centred`: the slopes from the
    /// accumulator's centred co-moments over the features and the target's
    /// centred cross-moment, then `beta_0 = ȳ − m·beta`. Plain, nothing is
    /// scaled and nothing dropped, the estimator the raw normal equations
    /// with an unpenalized intercept define; standardized, the co-moments
    /// are scaled to correlation form and a ~zero-variance feature is
    /// dropped (coefficient 0). Nothing level-sized is subtracted from
    /// anything on the way (S2). `None` when every jitter failed.
    fn solve_centred(
        &mut self,
        sc: &mut SolveScratch,
        k: usize,
        j: usize,
        c: usize,
        out: &mut [f64],
    ) -> Option<Solved> {
        let kf = k - 1;
        self.band_system_into(j, c, sc);
        let kk = sc.keep.len();
        let mut jitter = 0u32;
        let mut solved = None;
        if kk > 0 {
            // The factor's own solve is `solve_spd`'s, to the bit; it is kept
            // for the nudges that follow (`Self::nudge_movement`).
            let spare = sc.spare(kk);
            let Some(f) = SpdFactor::of_in(&sc.a, kk, spare, &mut sc.chol) else {
                *self.systems.slot(self.cfg.n_targets, j) = None;
                return None;
            };
            out.fill(0.0);
            let (keep, s, cross) = (&sc.keep, &sc.s, &self.cross[j]);
            let sol = f.solve_one(col_of(&mut sc.cols, kk), |i2| {
                cross[keep[i2] + 1] / s[keep[i2]]
            });
            for (i2, &i) in keep.iter().enumerate() {
                out[i + 1] = sol[i2] / s[i];
            }
            jitter = f.attempts();
            sc.to.clear();
            sc.to.extend(sc.keep.iter().map(|&i| i + 1));
            self.keep_band_system(j, sc, Some(&f));
            let lam = self.cfg.ridge + f.jitter();
            solved = Some((f, lam));
        } else {
            out.fill(0.0);
            self.keep_band_system(j, sc, None);
        }
        let cov = &self.cov[j];
        let mut b0 = self.ybar[j];
        for i in 0..kf {
            b0 -= cov.mean(i + 1) * out[i + 1];
        }
        out[0] = b0;
        self.solve_failures += u64::from(jitter);
        Some(solved)
    }

    /// Take the data shares of every solve nothing has read yet, and drop
    /// the factors they wait on: what the stream calls at the end of each
    /// run, as it does `ewridge`'s (docs/PLAN.md task 140). The values are
    /// the ones a read would have given.
    pub fn settle_readiness(&mut self) {
        self.support.settle();
        // The solves' working space holds spare factors as large as the
        // ones just dropped: a stream at rest keeps neither.
        self.scratch = SolveScratch::default();
    }

    /// Targets whose data shares still hold the factor of the solve they
    /// come from: 0 once [`Self::settle_readiness`] has run.
    pub fn pending_readiness(&self) -> usize {
        self.support.pending.iter().flatten().count()
    }

    /// Keep target `j`'s band system from its solve for the nudges that
    /// follow: the kept columns and scales in `sc`, and a copy of the
    /// solve's factor, `None` where no column was kept. Only a quantile fit
    /// nudges, so only a quantile fit keeps one; a Huber fit's would be
    /// state that nothing reads (task 170). The system is written into the
    /// one the target holds, where it holds one, and a factor into its
    /// factor of the same order: the same system as a new one.
    fn keep_band_system(&mut self, j: usize, sc: &mut SolveScratch, factor: Option<&SpdFactor>) {
        let slot = self.systems.slot(self.cfg.n_targets, j);
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            *slot = None;
            return;
        }
        // Else into the lists of the one a band row last dropped.
        let sys = slot.get_or_insert_with(|| {
            sc.band.take().unwrap_or_else(|| BandSystem {
                factor: None,
                keep: Vec::new(),
                s: Vec::new(),
            })
        });
        sys.keep.clone_from(&sc.keep);
        sys.s.clone_from(&sc.s);
        match (factor, &mut sys.factor) {
            (Some(f), Some(held)) => held.clone_from(f),
            (f, held) => *held = f.cloned(),
        }
    }

    /// Whether the band systems a state holds fit the model (task 170):
    /// none, as a state written before schema 33 holds, or one slot per
    /// target. A system is built, kept or moved only from the Gram as it
    /// stands, and only a band row moves the Gram, moving or dropping the
    /// system with it, so a system's columns and scales are the ones
    /// [`Self::band_scales`] gives from the Gram it is saved beside, to the
    /// bit; and it holds a factor exactly when a column is kept, of their
    /// number. Nothing is factorized: the factor's own entries are checked
    /// where they are read ([`SpdFactor`]'s state form).
    fn band_systems_fit(&self) -> Result<(), String> {
        let n = self.cfg.n_targets;
        if !self.systems.0.is_empty() && self.systems.0.len() != n {
            return Err(format!(
                "it is damaged, since it saved quantile fits for {} targets where it has {n}. \
                 Load an undamaged copy of the state file, or rebuild it from its input.",
                self.systems.0.len()
            ));
        }
        for (j, sys) in self.systems.0.iter().enumerate() {
            let Some(sys) = sys else {
                continue;
            };
            let (s, keep) = self.band_scales(j);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            if !(keep == sys.keep && bits(&s) == bits(&sys.s)) {
                return Err(format!(
                    "it is damaged, since what it saved for the quantile fit of target {j} (counting \
                     from 0) does not match its running sums. Load an undamaged copy of the state file, \
                     or rebuild it from its input."
                ));
            }
            let fits = match &sys.factor {
                Some(f) => !keep.is_empty() && f.order() == keep.len(),
                None => keep.is_empty(),
            };
            if !fits {
                return Err(format!(
                    "it is damaged, since what it saved for the quantile fit of target {j} (counting \
                     from 0) does not match its {} columns. Load an undamaged copy of the state file, or \
                     rebuild it from its input.",
                    keep.len()
                ));
            }
        }
        Ok(())
    }

    /// Target `j`'s band system as its solve factorizes it, from the band
    /// Gram as it stands, written into `sc`: `A` row-major over the kept
    /// columns into `sc.a`, the columns kept into `sc.keep` and their scales
    /// into `sc.s`. With an intercept, the centred Gram over the features
    /// (column `i` is slot `i + 1`), scaled by the centred deviations under
    /// `standardize` and keeping the columns whose variance is usable;
    /// through the origin, the raw Gram over every slot, scaled by the raw
    /// second moments under `standardize` and keeping the columns with one.
    /// The ridge is on `A`'s diagonal either way. Under feature sets, set
    /// `c`'s columns alone (a quantile fit has none, and its nudges pass 0).
    /// `A`'s lower triangle alone: the strict upper is left as it stands,
    /// zeros in a new buffer and whatever the last system left in a kept
    /// one, since each caller hands the system to [`SpdFactor::of_in`],
    /// which reads nothing else, and keeps the factor, never the system.
    fn band_system_into(&self, j: usize, c: usize, sc: &mut SolveScratch) {
        let cov = &self.cov[j];
        if sc.reuse_scales {
            sc.keep.clear();
            if let Some(set) = self.cfg.set_of(c) {
                sc.keep
                    .extend(sc.base_keep.iter().copied().filter(|i| set.contains(i)));
            } else {
                sc.keep.extend_from_slice(&sc.base_keep);
            }
        } else {
            self.band_scales_into(j, &mut sc.s, &mut sc.keep);
            if let Some(set) = self.cfg.set_of(c) {
                sc.keep.retain(|i| set.contains(i));
            }
        }
        // Read straight from the Gram, where the centred block was copied
        // out first, one allocation and `k²` copies a system (task 170).
        // Its lower triangle alone (task 287).
        let (a, keep, s, inv_s) = (&mut sc.a, &sc.keep, &sc.s, &mut sc.inv_s);
        let kk = keep.len();
        a.resize(kk * kk, 0.0);
        let ridge = self.cfg.ridge;
        let contiguous_from = if kk == 0 {
            Some(0usize)
        } else if keep[kk - 1] - keep[0] == kk - 1 {
            Some(keep[0])
        } else {
            None
        };
        if self.ridge_relative && !self.cfg.standardize {
            inv_s.clear();
            inv_s.extend(keep.iter().map(|&i| 1.0 / s[i]));
            if self.cfg.fit_intercept {
                let packed = cov.comoments().packed();
                if let Some(start) = contiguous_from {
                    #[cfg(test)]
                    costs::count(costs::BLOCKS);
                    let mut at = crate::ewcov::row_at(start + 1);
                    for i2 in 0..kk {
                        let inv_si = inv_s[i2];
                        let row_c = &packed[at + start + 1..at + start + 2 + i2];
                        let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                        for ((dst, &g), &inv_sj) in row_a.iter_mut().zip(row_c).zip(&inv_s[..=i2]) {
                            *dst = (g * inv_si) * inv_sj;
                        }
                        row_a[i2] += ridge;
                        at += start + i2 + 2;
                    }
                } else {
                    for (i2, &i) in keep.iter().enumerate() {
                        let inv_si = inv_s[i2];
                        let row_c = &packed[crate::ewcov::row_at(i + 1)..];
                        let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                        for ((dst, &jj), &inv_sj) in
                            row_a.iter_mut().zip(&keep[..=i2]).zip(&inv_s[..=i2])
                        {
                            *dst = (row_c[jj + 1] * inv_si) * inv_sj;
                        }
                        row_a[i2] += ridge;
                    }
                }
            } else {
                for (i2, &i) in keep.iter().enumerate() {
                    let inv_si = inv_s[i2];
                    let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                    for ((dst, &jj), &inv_sj) in
                        row_a.iter_mut().zip(&keep[..=i2]).zip(&inv_s[..=i2])
                    {
                        *dst = (cov.raw(i, jj) * inv_si) * inv_sj;
                    }
                    row_a[i2] += ridge;
                }
            }
        } else if self.cfg.fit_intercept {
            let packed = cov.comoments().packed();
            if let Some(start) = contiguous_from {
                #[cfg(test)]
                costs::count(costs::BLOCKS);
                let mut at = crate::ewcov::row_at(start + 1);
                for i2 in 0..kk {
                    let si = s[start + i2];
                    let row_c = &packed[at + start + 1..at + start + 2 + i2];
                    let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                    for ((dst, &g), &sj) in row_a.iter_mut().zip(row_c).zip(&s[start..=start + i2])
                    {
                        *dst = g / (si * sj);
                    }
                    row_a[i2] += ridge;
                    at += start + i2 + 2;
                }
            } else {
                for (i2, &i) in keep.iter().enumerate() {
                    let si = s[i];
                    let row_c = &packed[crate::ewcov::row_at(i + 1)..];
                    let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                    for (dst, &jj) in row_a.iter_mut().zip(&keep[..=i2]) {
                        *dst = row_c[jj + 1] / (si * s[jj]);
                    }
                    row_a[i2] += ridge;
                }
            }
        } else {
            for (i2, &i) in keep.iter().enumerate() {
                let si = s[i];
                let row_a = &mut a[i2 * kk..i2 * kk + i2 + 1];
                for (dst, &jj) in row_a.iter_mut().zip(&keep[..=i2]) {
                    *dst = cov.raw(i, jj) / (si * s[jj]);
                }
                row_a[i2] += ridge;
            }
        }
    }

    /// [`Self::band_system_into`] into new lists: `A`, the kept columns and
    /// their scales.
    #[cfg(test)]
    fn band_system(&self, j: usize, c: usize) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
        let mut sc = SolveScratch::default();
        self.band_system_into(j, c, &mut sc);
        (sc.a, sc.keep, sc.s)
    }

    /// Target `j`'s band system's scales and kept columns, from the band
    /// Gram as it stands ([`Self::band_system_into`]): with an intercept, the
    /// centred deviations of the features under `standardize`, keeping the
    /// columns whose variance is usable; through the origin, the raw second
    /// moments' roots under `standardize`, keeping the columns with one;
    /// unstandardized, scales of 1 and every column. One rule for the
    /// system a nudge builds and the one a band row moves.
    fn band_scales(&self, j: usize) -> (Vec<f64>, Vec<usize>) {
        let (mut s, mut keep) = (Vec::new(), Vec::new());
        self.band_scales_into(j, &mut s, &mut keep);
        (s, keep)
    }

    /// [`Self::band_scales`] written into `s` and `keep`.
    fn band_scales_into(&self, j: usize, s: &mut Vec<f64>, keep: &mut Vec<usize>) {
        #[cfg(test)]
        costs::count(costs::SCALE_READS);
        let k = self.cfg.k_total();
        let cov = &self.cov[j];
        s.clear();
        keep.clear();
        // Under `standardize` or `ridge_relative`, each feature's scale over
        // every row the target is learned on (`spread`; REG-18) where that is
        // usable, and its scale in the band's Gram where it is not: checked
        // lazily so steady-state solves skip all `k` `cov` + `sqrt` reads.
        let dirty = self.spread_scale_dirty.get(j).copied().unwrap_or(false);
        let over_slice = if dirty {
            &[][..]
        } else {
            self.spread_scale.get(j).map(Vec::as_slice).unwrap_or(&[])
        };
        let over = |i: usize| -> Option<f64> {
            let val = if dirty {
                self.spread
                    .get(j)
                    .map(|d| self.spread_scale_of_diag(d, i))?
            } else {
                *over_slice.get(i)?
            };
            (val > 0.0 && val.is_finite()).then_some(val)
        };
        let scaled = self.scales_relative();
        if self.cfg.fit_intercept {
            let kf = k - 1;
            if scaled {
                if !dirty
                    && over_slice.len() == kf
                    && over_slice.iter().enumerate().all(|(i, &v)| {
                        if !(v > 0.0 && v.is_finite()) {
                            return false;
                        }
                        let var = cov.cov(i + 1, i + 1);
                        let m = cov.mean(i + 1);
                        crate::variance_is_usable(var, var + m * m)
                    })
                {
                    #[cfg(test)]
                    costs::count(costs::SCALE_FAST);
                    s.extend_from_slice(over_slice);
                    keep.extend(0..kf);
                    return;
                }
                for i in 0..kf {
                    let (v, raw) = (cov.cov(i + 1, i + 1), cov.raw(i + 1, i + 1));
                    let usable = crate::variance_is_usable(v, raw);
                    if let Some(scale) = over(i) {
                        s.push(scale);
                        if usable {
                            keep.push(i);
                        }
                    } else if usable {
                        s.push(v.sqrt());
                        keep.push(i);
                    } else {
                        s.push(v.max(0.0).sqrt());
                    }
                }
            } else {
                s.resize(kf, 1.0);
                keep.extend(0..kf);
            }
        } else if scaled {
            for i in 0..k {
                let raw = cov.raw(i, i);
                let usable = raw > 0.0 && raw.is_finite();
                let scale = over(i).unwrap_or_else(|| raw.max(0.0).sqrt());
                s.push(scale);
                if usable && scale > 0.0 {
                    keep.push(i);
                }
            }
        } else {
            s.resize(k, 1.0);
            keep.extend(0..k);
        }
    }

    /// Whether the band's own Gram lacks usable curvature on some feature that
    /// varies across the target's all-row moments (`spread`): used by
    /// `quantile`'s refit so a band that holds an active binary feature constant
    /// takes the majorizer's step (putting every buffered row in the Gram)
    /// rather than dropping the feature and freezing its slope at 0.
    pub(super) fn band_misses_active_feature(&self, j: usize) -> bool {
        if !self.scales_relative() {
            return false;
        }
        let Some(d) = self.spread.get(j) else {
            return false;
        };
        let cov = &self.cov[j];
        let nf = self.cfg.n_features;
        if self.cfg.fit_intercept {
            (0..nf).any(|i| {
                let spread_ok = self.spread_scale_of_diag(d, i) > 0.0;
                spread_ok
                    && !crate::variance_is_usable(cov.cov(i + 1, i + 1), cov.raw(i + 1, i + 1))
            })
        } else {
            (0..nf).any(|i| {
                let spread_ok = self.spread_scale_of_diag(d, i) > 0.0;
                let raw = cov.raw(i, i);
                spread_ok && !(raw > 0.0 && raw.is_finite())
            })
        }
    }

    #[inline]
    fn spread_scale_of_diag(&self, d: &crate::EwDiag, i: usize) -> f64 {
        if self.cfg.fit_intercept {
            let v = d.var(i);
            if crate::variance_is_usable(v, d.raw(i)) {
                v.sqrt()
            } else {
                0.0
            }
        } else {
            let raw = d.raw(i);
            if raw > 0.0 { raw.sqrt() } else { 0.0 }
        }
    }

    /// Read target `j`'s feature `i` spread scale (materialized or pending).
    #[cfg(test)]
    pub(crate) fn spread_scale_at(&self, j: usize, i: usize) -> f64 {
        if self.spread_scale_dirty.get(j).copied().unwrap_or(false) {
            self.spread_scale_of_diag(&self.spread[j], i)
        } else {
            self.spread_scale[j][i]
        }
    }

    /// Effective `spread_scale` with any lazily deferred targets materialized,
    /// borrowing without allocation when nothing is dirty.
    fn effective_spread_scale(&self) -> std::borrow::Cow<'_, [Vec<f64>]> {
        if !self.spread_scale_dirty.iter().any(|&d| d) {
            return std::borrow::Cow::Borrowed(&self.spread_scale);
        }
        let mut out = self.spread_scale.clone();
        for (j, dirty) in self.spread_scale_dirty.iter().enumerate() {
            if *dirty && let (Some(d), Some(slot)) = (self.spread.get(j), out.get_mut(j)) {
                slot.clear();
                slot.extend((0..d.k()).map(|i| self.spread_scale_of_diag(d, i)));
            }
        }
        std::borrow::Cow::Owned(out)
    }

    /// Materialize target `j`'s deferred `spread_scale` if marked dirty.
    #[inline]
    fn flush_spread_scale_target(&mut self, j: usize) {
        if let Some(flag) = self.spread_scale_dirty.get_mut(j)
            && *flag
        {
            *flag = false;
            self.refresh_spread_scale(j);
        }
    }

    /// Materialize all deferred `spread_scale` vectors.
    fn flush_spread_scale(&mut self) {
        for j in 0..self.spread_scale_dirty.len() {
            if self.spread_scale_dirty[j] {
                self.spread_scale_dirty[j] = false;
                self.refresh_spread_scale(j);
            }
        }
    }

    /// Mark target `j`'s `spread_scale` as matching `self.spread[j]` lazily.
    #[inline]
    fn mark_spread_scale_dirty(&mut self, j: usize) {
        if self.spread.is_empty() {
            return;
        }
        if self.spread_scale_dirty.len() < self.spread.len() {
            self.spread_scale_dirty.resize(self.spread.len(), false);
        }
        self.spread_scale_dirty[j] = true;
    }

    /// Target `j`'s scales from its moments over every row, as they stand
    /// ([`Self::spread_scale`]'s refresh, at a row that moves its band):
    /// with an intercept each feature's standard deviation where its
    /// variance is usable, through the origin each feature's root mean
    /// square where it is above 0, and 0 where not (a NaN would make the
    /// model unequal to itself).
    fn refresh_spread_scale(&mut self, j: usize) {
        let (Some(d), Some(out)) = (self.spread.get(j), self.spread_scale.get_mut(j)) else {
            return;
        };
        out.clear();
        if self.cfg.fit_intercept {
            out.extend((0..d.k()).map(|i| {
                let v = d.var(i);
                if crate::variance_is_usable(v, d.raw(i)) {
                    v.sqrt()
                } else {
                    0.0
                }
            }));
        } else {
            out.extend((0..d.k()).map(|i| {
                let raw = d.raw(i);
                if raw > 0.0 { raw.sqrt() } else { 0.0 }
            }));
        }
    }

    /// Kish's size of a target's rows, `(Σ λᵃ ω)²/Σ λᵃ ω²` from their
    /// decayed weight `present` and squares `squares`, each row counted at
    /// its decay `λᵃ` as a frequency: `rows`, their decayed count `Σ λᵃ`,
    /// where every weight is the same (to the bit at unit weights, where
    /// the three sums are the same numbers), and less where they differ,
    /// to 1 where one row holds the weight. Read as `rows` where the
    /// squares are not a positive number in the doubles (weights whose
    /// squares underflow or overflow), and never above it: Cauchy and
    /// Schwarz's bound, which rounding could pass by an ulp.
    fn kish_rows(present: f64, squares: f64, rows: f64) -> f64 {
        if !(squares > 0.0 && squares.is_finite()) {
            return rows;
        }
        let n = present * (present / squares);
        if n < rows { n } else { rows }
    }

    /// True decayed Kish effective sample size `(Σ v_i)^2 / Σ v_i^2` with
    /// `v_i = λ^{a_i} w_i`, falling back to `fallback` when `v_squares` is not
    /// positive and finite.
    fn true_kish(present: f64, v_squares: f64, fallback: f64) -> f64 {
        if !(v_squares > 0.0 && v_squares.is_finite()) {
            return fallback;
        }
        let n = present * (present / v_squares);
        if n > 0.0 && n.is_finite() {
            n
        } else {
            fallback
        }
    }

    /// Whether a quantile fit leans on its Hessian: the estimation variance
    /// of its predictions is at most the noise it fits. For `k`
    /// coefficients fitted by least squares from `n` rows, a row the fit has
    /// not seen is predicted with variance `σ² (1/n + (k − 1)/(n − k − 1))`
    /// in expectation (the intercept's `1/n`, and the slopes' Mahalanobis
    /// distance, `(k − 1) n/(n − k − 1)` for a row new to the covariance its
    /// rows estimate, Hotelling's), so the fit leans once that is at most
    /// `σ²`: about two rows a coefficient (seven at three coefficients, 23
    /// at eleven), where the in-sample leverage `k/n` reads 1 at one. Through
    /// the origin the `1/n` goes and the slopes are `k`. `n` is Kish's size
    /// of the target's rows ([`Self::kish_rows`]), the count whose
    /// reciprocal is a weighted mean's variance over one row's, `Σω²/(Σω)²`,
    /// each row counted at its share of the decay, `λᵃ`, as its frequency:
    /// a decayed count `Σ λᵃ` at unit weights, which is at most the
    /// decayed weights' own Kish size `(Σ λᵃ)²/Σ λ²ᵃ`, so the reading errs
    /// toward waiting; and at unequal weights no more rows than the
    /// weights carry, where the count read many rows of little weight
    /// beside one that held it as many rows. Under a decay the count tops out at `λ/(1 − λ)`:
    /// the three rows a coefficient this replaced was out of reach under a
    /// half-life of about `2.1 k` rows, and the fit stayed least squares for
    /// good (review X2-1); this one needs about `1.4 k`.
    fn leans(rows: f64, k: usize, intercept: bool) -> bool {
        let slopes = if intercept { k - 1 } else { k } as f64;
        let dof = rows - k as f64 - 1.0;
        if dof.is_nan() || dof <= 0.0 {
            return false;
        }
        let own = if intercept { 1.0 } else { 0.0 };
        own + slopes * rows / dof <= rows
    }

    /// The rows, by Kish's size, from which a quantile fit of `k`
    /// coefficients, an intercept among them or not, is served
    /// ([`Self::leans`]).
    pub fn quantile_rows_needed(k: usize, intercept: bool) -> f64 {
        quantile_band::need_rows(k, intercept)
    }

    /// How far a unit step moves the nudged row's prediction at the next
    /// solve, the row in `zbuf`: `1 + uᵀA⁻¹u` with an intercept, `u` the
    /// row's centred deviations over the kept columns, scaled, and `uᵀA⁻¹u`
    /// through the origin, `u` its scaled values -- the row's full leverage
    /// against the solve's own system (`Self::band_system_into`), ridge included,
    /// so a step bounded by it moves the row by no more than the bound. The
    /// diagonal's `Σ dᵢ²/vᵢ` read a row at (+1, −1) against features
    /// correlated at 0.999 at about 2, where its full leverage is about
    /// 2,000, and the solve threw such a row 6 to 13 times its residual
    /// past its target, 30 to 127 times at 0.9999 (review 2026-10-05,
    /// TC1b). The factor is kept, from the last solve or the last nudge
    /// that made one, and a nudge costs `O(k²)`. A row inside the band moves
    /// the Gram, and the factor with it in `O(k²)` where that is exact
    /// ([`Self::move_band_system`]); elsewhere it drops the factor, and the
    /// first nudge after it makes the `O(k³)` factorization again. A kept
    /// feature with no spread in the band, on which the row deviates, has no
    /// curvature to lean on: the movement is unbounded and the step 0 (G2),
    /// as for a system no jitter factorizes, and for a form that is not a
    /// number (task 181).
    fn nudge_movement(&mut self, j: usize) -> f64 {
        self.flush_spread_scale_target(j);
        let n = self.cfg.n_targets;
        if self.systems.slot(n, j).is_none() {
            // Built in the solves' working space, into the lists of the
            // system a band row last dropped and a spare factor of its
            // order where there are ones (`Self::move_band_system`).
            let mut sc = std::mem::take(&mut self.scratch);
            self.band_system_into(j, 0, &mut sc);
            let kk = sc.keep.len();
            let factor = if kk > 0 {
                let spare = sc.spare(kk);
                let Some(f) = SpdFactor::of_in(&sc.a, kk, spare, &mut sc.chol) else {
                    self.scratch = sc;
                    return f64::INFINITY;
                };
                Some(f)
            } else {
                None
            };
            let mut sys = sc.band.take().unwrap_or_else(|| BandSystem {
                factor: None,
                keep: Vec::new(),
                s: Vec::new(),
            });
            sys.factor = factor;
            sys.keep.clone_from(&sc.keep);
            sys.s.clone_from(&sc.s);
            *self.systems.slot(n, j) = Some(sys);
            self.scratch = sc;
        }
        let sys = self.systems.0[j]
            .as_ref()
            .expect("the system is built above");
        let cov = &self.cov[j];
        let intercept = self.cfg.fit_intercept;
        // The deviations and their form in the kept working space: a nudge
        // allocated both, and the form's matrix and vector, every row (task
        // 170).
        let u = &mut self.nudge.u;
        u.clear();
        for &i in &sys.keep {
            let (d, spread) = if intercept {
                (
                    cov.deviation(i + 1, self.zbuf[i + 1]),
                    cov.cov(i + 1, i + 1),
                )
            } else {
                (self.zbuf[i], cov.raw(i, i))
            };
            if (spread.is_nan() || spread <= 0.0) && d != 0.0 {
                return f64::INFINITY;
            }
            u.push(d / sys.s[i]);
        }
        let q = match &sys.factor {
            Some(f) => f.quad_form(u, &mut self.nudge.work),
            None => 0.0,
        };
        // A form that is not a number -- terms past the double's range at
        // `+∞` and `−∞` -- reads no leverage either: unbounded, the step 0.
        // `f64::max` took it to 0, a leverage of 1 with an intercept and 0
        // through the origin, and the step was bounded by the whole residual
        // or by nothing; NaN would bound nothing, `|r| / NaN` failing every
        // comparison (task 181).
        if q.is_nan() {
            return f64::INFINITY;
        }
        if intercept { 1.0 + q } else { q }
    }

    /// What the rows since the last solve have left of `resid`, a nudged
    /// row's residual at the fit it was scored with, for its own step.
    ///
    /// Those rows were all scored at that one fit, and each step was held to
    /// its own row's residual there. After a lasting shift of a feature they
    /// are the same row over again, every step the whole of the same
    /// residual, and the solve takes their sum: `m` rows bring the fit's
    /// error `e` to `(1 - m) e`, which grows without end from three rows a
    /// solve up. So the step is held to the residual at the fit the sums, as
    /// they stand, solve to,
    ///
    /// ```text
    /// y - (y_mean + u' A^-1 c)    (y - u' A^-1 (c + m y_mean) through the origin)
    /// ```
    ///
    /// `c` the scaled cross-moment, and to nothing where that fit is past the
    /// target already. A step so held is at most the projection, in `A`'s
    /// norm, of the fit as it stands onto the fits that meet the row's target:
    /// it brings its row to its target at most, however many rows the solve
    /// takes together. The caller reads it only where copies of the row's own
    /// step over the weight since the solve would pass the target. A row of a
    /// smaller step is one term of the score as before, though rows of greater
    /// leverage may have passed its target already
    /// (`copies_that_only_reach_the_target_leave_the_step_its_own`).
    ///
    /// `A^-1 u` is what [`Self::nudge_movement`] has just solved for.
    fn left_of_residual(&self, j: usize, y: f64, resid: f64) -> f64 {
        let Some(sys) = self.systems.0[j].as_ref() else {
            return resid.abs();
        };
        let (cov, cross) = (&self.cov[j], &self.cross[j]);
        let ybar = self.ybar[j];
        let solved = sys.keep.iter().zip(self.nudge.work.solution());
        let left = if self.cfg.fit_intercept {
            let slopes: f64 = solved.map(|(&i, &v)| v * (cross[i + 1] / sys.s[i])).sum();
            crate::comp::dev(y, ybar, self.ybar_lo[j]) - slopes
        } else {
            let fit: f64 = solved
                .map(|(&i, &v)| v * ((cross[i] + cov.mean(i) * ybar) / sys.s[i]))
                .sum();
            y - fit
        };
        let toward = if resid.is_sign_negative() {
            -left
        } else {
            left
        };
        // One that is not a number is a fit that cannot be read: no step.
        toward.max(0.0).min(resid.abs())
    }

    /// Whether the row in `zbuf`, entering at the weight `w` a Gram that holds
    /// `aged` of it, gives a feature of target `j` its first spread there: one
    /// whose variance in the band is 0 (through the origin, whose mean square
    /// is), which the row's deviation from its mean, past a rounding
    /// ([`crate::comp::resolved`]), brings above 0 in the doubles. So a row
    /// that could not is none, and no row does it twice.
    ///
    /// Such a feature has no slope: its column is left out of the solve, or
    /// held by the ridge alone. A row outside the band that moves one had no
    /// curvature to step against. It stepped as if the feature had not moved,
    /// or not at all, and where it stepped the feature's cross-moment grew with
    /// nothing beside it until a row fell inside the band and gave it a sliver
    /// of variance: an indicator of effect 5 that turned on for good got a
    /// slope of 209 (task 1129). So the row brings its own curvature, the check
    /// loss's secant: it enters as a least-squares row at its own target and
    /// the weight
    ///
    /// ```text
    /// v = w s |psi(r)| / |r|
    /// ```
    ///
    /// whose score at the fit it was scored with, `v r z`, is the nudge's, and
    /// whose least is at the row's own target, so that the row's fit moves
    /// toward its target and never past it. It is the loss's secant at that fit
    /// and not a bound on the loss: off the median the parabola of a row on the
    /// lighter side lies under the loss beyond the target. `|r| >= h`, so `v`
    /// is under twice a band row's weight. The target is then solved on that
    /// row, since every row until the next solve would be scored without the
    /// feature; from there on the feature has spread and the rules in place
    /// hold.
    fn gives_first_spread(&self, j: usize, aged: f64, w: f64) -> bool {
        let cov = &self.cov[j];
        let total = aged + w;
        // The Gram's own step, as `EwCov::update` rounds it.
        let ab = (aged / total) * (w / total);
        (usize::from(self.cfg.fit_intercept)..self.cfg.k_total()).any(|i| {
            let x = self.zbuf[i];
            let d = crate::comp::resolved(cov.deviation(i, x), x, cov.mean(i));
            self.still(j, i) && (ab * d) * d > 0.0
        })
    }

    /// Whether a column of target `j`'s kept system may have no spread, as
    /// [`Self::nudge_movement`] found it: one it left out, or one kept that
    /// makes the movement unbounded.
    fn may_lack_spread(&self, j: usize, movement: f64) -> bool {
        let whole = |sys: &BandSystem| sys.keep.len() == self.cfg.n_features;
        movement == f64::INFINITY || !self.systems.0[j].as_ref().is_some_and(whole)
    }

    /// Whether a feature of a quantile fit's target `j` may have stood still:
    /// what a row inside the band is asked before its features' variances are
    /// read. Where the solve leaves such a feature out its slope is exactly 0,
    /// which takes one pass with no branch in it. Under an absolute ridge the
    /// column is kept, and what a refit left in its cross-moment gives it a
    /// slope of that over the ridge.
    fn may_have_stood_still(&self, j: usize) -> bool {
        matches!(self.cfg.loss, RobustLoss::Quantile { .. })
            && self.beta.as_ref().is_some_and(|b| {
                !self.scales_relative()
                    || b[j][usize::from(self.cfg.fit_intercept)..]
                        .iter()
                        .fold(false, |none, b| none | (*b == 0.0))
            })
    }

    /// Whether slot `i` of target `j`'s Gram has no spread at all
    /// ([`Self::gives_first_spread`]).
    fn still(&self, j: usize, i: usize) -> bool {
        let cov = &self.cov[j];
        let spread = if self.cfg.fit_intercept {
            cov.cov(i, i)
        } else {
            cov.raw(i, i)
        };
        spread == 0.0
    }

    /// The cross-moments of the features target `j`'s band has no spread in
    /// set to 0, which is what rows inside it leave there. All else came from
    /// rows outside, with no curvature beside it: in a state saved before they
    /// entered the Gram ([`Self::gives_first_spread`]), or from the refit's
    /// last pass, which sums the nudges of every row it holds.
    fn clear_still_features(&mut self, j: usize) {
        for i in usize::from(self.cfg.fit_intercept)..self.cfg.k_total() {
            if self.still(j, i) {
                self.cross[j][i] = 0.0;
            }
        }
    }

    /// The step a row inside the band makes to target `j`'s kept band
    /// system, read before the Gram moves: `v` with `A' = a·A + v vᵀ` before
    /// any rescaling, or `None` where no move is exact or wanted (task 170).
    ///
    /// The row moves the mean-form Gram as `EwCov::update` does, with the
    /// row's `a` and `b` and its deviations `d` from the means before it:
    /// the centred `C' = a·C + a·b·d dᵀ`, and through the origin, where the
    /// system is the raw Gram `R = C + m mᵀ` and `m' = m + b·d`, `R' = a·R +
    /// b·z zᵀ`, since `a + b = 1`. The scaled system is `A = D⁻¹ C D⁻¹ + r·I`
    /// (`R` through the origin), `D` the scales, so with `ũ = D⁻¹d` (`D⁻¹z`)
    /// `A' = E (a·(A − r·I) + v vᵀ) E + r·I` with `v = √(a·b)·ũ` (`√b·ũ`)
    /// and `E = D'⁻¹D`, the scales' change, the identity unstandardized. A
    /// ridge `r > 0` leaves a diagonal shift `(1 − a)·r·I` over the move,
    /// which no `O(k²)` move makes, so the move is exact only at `r = 0`.
    /// It is wanted only by the quantile loss, whose nudges read the system;
    /// a Huber fit drops it, as every model did before.
    fn band_step(&self, j: usize, a: f64, b: f64) -> Option<Vec<f64>> {
        if self.cfg.ridge != 0.0 || !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            return None;
        }
        let sys = self.systems.0.get(j)?.as_ref()?;
        if !sys.factor.as_ref()?.can_move() {
            return None;
        }
        let cov = &self.cov[j];
        Some(if self.cfg.fit_intercept {
            let root = (a * b).sqrt();
            sys.keep
                .iter()
                .map(|&i| root * (cov.deviation(i + 1, self.zbuf[i + 1]) / sys.s[i]))
                .collect()
        } else {
            let root = b.sqrt();
            sys.keep
                .iter()
                .map(|&i| root * (self.zbuf[i] / sys.s[i]))
                .collect()
        })
    }

    /// Target `j`'s kept band system after a row inside the band moved its
    /// Gram, the row's step read before by [`Self::band_step`]: moved in
    /// `O(k²)` -- the factor updated by `a` and the step, then rescaled by
    /// the scales' change under `standardize` -- where the move is exact,
    /// else dropped for the next nudge to build again. Unstandardized the
    /// scales and columns cannot change; standardized, a column the Gram
    /// now keeps or no longer keeps changes the system's shape, which no
    /// move makes. A factor that refuses its move -- jittered, at its cap of
    /// moves, or left with a pivot that is not a positive number -- is
    /// dropped too (`SpdFactor::updated`).
    fn move_band_system(&mut self, j: usize, a: f64, step: Option<Vec<f64>>) {
        let n = self.cfg.n_targets;
        if step.is_some() && self.scales_relative() {
            self.flush_spread_scale_target(j);
        }
        let moved = step.and_then(|mut v| {
            let mut sys = self.systems.slot(n, j).take()?;
            let mut factor = sys.factor.take()?.updated(a, &mut v)?;
            if self.scales_relative() {
                let mut sc = std::mem::take(&mut self.scratch);
                self.band_scales_into(j, &mut sc.s, &mut sc.keep);
                let next_factor = if sc.keep != sys.keep {
                    None
                } else {
                    sc.inv_s.clear();
                    sc.inv_s.extend(sc.keep.iter().map(|&i| sys.s[i] / sc.s[i]));
                    factor.congruent(&sc.inv_s)
                };
                if let Some(f) = next_factor {
                    sys.s.clear();
                    sys.s.extend_from_slice(&sc.s);
                    self.scratch = sc;
                    factor = f;
                } else {
                    self.scratch = sc;
                    return None;
                }
            }
            sys.factor = Some(factor);
            Some(sys)
        });
        // A system the row dropped is the next build's: its factor a spare,
        // its lists the next system's.
        if let Some(mut old) = std::mem::replace(self.systems.slot(n, j), moved) {
            if let Some(f) = old.factor.take() {
                self.scratch.give(f);
            }
            self.scratch.band = Some(old);
        }
    }

    /// Target `j`'s rows' mean weight `m = Σ λ^a w / Σ λ^a` over the rows of
    /// weight above 0 it was present on (`wobs / nobs`, both decayed alike;
    /// [`crate::own_size`]): the size of the sum-scale ridge's pseudo-row,
    /// so that a factor on every weight moves no fit. Read from the weight
    /// column, not the Huber weights, which are the loss's own. 1 to the bit
    /// while every weight has been 0 or 1, where the two sums are the same
    /// arithmetic; 1 before the target's first such row.
    pub(crate) fn sum_unit(&self, j: usize) -> f64 {
        let (w, n) = (self.wobs[j], self.nobs[j]);
        let m = w / n;
        if m.is_finite() && m > 0.0 { m } else { 1.0 }
    }

    /// The solve under `ridge_scale` (`RobustCfg::ridge_scale`): RLS's
    /// system on the sum scale over the raw moments of the slots set `c`
    /// keeps, the intercept's among them, `(W·E[z zᵀ] + p·m·ridge·I) β =
    /// W·E[z·y]` (`m` the rows' mean weight, [`Self::sum_unit`]), with `E[z·y] = c + m·ȳ` one step from what is kept, as
    /// [`Self::solve_through_origin`] forms it. `ewridge`'s `ridge_scale`
    /// solve, on this target's own sums. The data shares read `λ = p·ridge`
    /// plus the factor's jitter, as `ewridge`'s do; the intercept's is NaN.
    /// `None` when every jitter failed.
    fn solve_sum(
        &mut self,
        sc: &mut SolveScratch,
        k: usize,
        j: usize,
        c: usize,
        out: &mut [f64],
    ) -> Option<Solved> {
        let cov = &self.cov[j];
        let w = cov.n_eff();
        let prior = cov.prior_scale() * self.cfg.ridge * self.sum_unit(j);
        let off = usize::from(self.cfg.fit_intercept);
        let set = self.cfg.set_of(c);
        sc.keep.clear();
        sc.keep
            .extend((0..k).filter(|&i| i < off || set.is_none_or(|set| set.contains(&(i - off)))));
        let kk = sc.keep.len();
        {
            // The lower triangle alone, as `Self::band_system_into` builds
            // its own.
            let (a, keep) = (&mut sc.a, &sc.keep);
            a.resize(kk * kk, 0.0);
            for (p, &i) in keep.iter().enumerate() {
                for (q, &jj) in keep[..=p].iter().enumerate() {
                    a[p * kk + q] = w * cov.raw(i, jj);
                }
                a[p * kk + p] += prior;
            }
        }
        let ybar = self.ybar[j];
        let spare = sc.spare(kk);
        let f = SpdFactor::of_in(&sc.a, kk, spare, &mut sc.chol)?;
        let (keep, cross) = (&sc.keep, &self.cross[j]);
        let sol = f.solve_one(col_of(&mut sc.cols, kk), |p| {
            let i = keep[p];
            w * (cross[i] + cov.mean(i) * ybar)
        });
        self.solve_failures += u64::from(f.attempts());
        out.fill(0.0);
        for (p, &i) in keep.iter().enumerate() {
            out[i] = sol[p];
        }
        sc.to.clone_from(&sc.keep);
        let lam = prior + f.jitter();
        Some(Some((f, lam)))
    }

    /// The solve through the origin, on the raw system: every slot is a
    /// slope and every slot is penalized, and the right-hand side is the
    /// uncentred `E[z·y] = c + m·ȳ`, one step from what is kept. Nothing is
    /// centred through the origin -- a level cannot be absorbed there -- so
    /// the raw form is the fit asked for, as `EwRidge`'s no-intercept branch
    /// has it. Standardized, the system is scaled by the raw second-moment
    /// diagonals (a slot with none is dropped): this centred the Gram and
    /// kept the raw right-hand side once, the hybrid system C8 found in
    /// `lasso`, least squares only when every feature has mean zero (review
    /// 2026-09-12, C11). `None` when every jitter failed.
    fn solve_through_origin(
        &mut self,
        sc: &mut SolveScratch,
        j: usize,
        c: usize,
        out: &mut [f64],
    ) -> Option<Solved> {
        let ybar = self.ybar[j];
        self.band_system_into(j, c, sc);
        let kk = sc.keep.len();
        let mut jitter = 0u32;
        let mut solved = None;
        if kk > 0 {
            // Kept for the nudges that follow, as in `Self::solve_centred`.
            let spare = sc.spare(kk);
            let Some(f) = SpdFactor::of_in(&sc.a, kk, spare, &mut sc.chol) else {
                *self.systems.slot(self.cfg.n_targets, j) = None;
                return None;
            };
            out.fill(0.0);
            // The right-hand side is the uncentred `E[z·y] = c + m·ȳ`, each
            // entry scaled as it is formed.
            let (keep, s, cross, cov) = (&sc.keep, &sc.s, &self.cross[j], &self.cov[j]);
            let sol = f.solve_one(col_of(&mut sc.cols, kk), |i2| {
                let i = keep[i2];
                (cross[i] + cov.mean(i) * ybar) / s[i]
            });
            for (i2, &i) in keep.iter().enumerate() {
                out[i] = sol[i2] / s[i];
            }
            jitter = f.attempts();
            sc.to.clone_from(&sc.keep);
            self.keep_band_system(j, sc, Some(&f));
            let lam = self.cfg.ridge + f.jitter();
            solved = Some((f, lam));
        } else {
            out.fill(0.0);
            self.keep_band_system(j, sc, None);
        }
        self.solve_failures += u64::from(jitter);
        Some(solved)
    }
}

impl OnlineModel for Robust {
    fn set_solve_share(&mut self, share: Option<f64>) {
        self.cfg.solve_share = share;
    }

    fn set_first_period_by_share(&mut self, on: bool) {
        self.first_period_by_share =
            on && crate::since::explicit_cadence(self.cfg.solve_share, self.cfg.solve_every);
    }

    fn solve_share(&self) -> Option<f64> {
        self.cfg.solve_share
    }

    /// The solve cadence measures its clock by the row's stamp (task 180),
    /// and a refit over a span of the clock its span (task 538).
    fn stamp_next(&mut self, stamp: crate::Stamp) {
        self.since_solve.stamp_next(stamp);
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
    }

    /// On the row clock the solve cadence counts from a row before the
    /// first, as `max_rows_between_solves` does (task 278, D13).
    fn stamp_next_on_rows(&mut self, stamp: crate::Stamp) {
        self.since_solve.stamp_next_on_rows(stamp);
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        let cap = self.span_cap();
        self.warning.take().map(|b| (b, cap))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|b| (b, self.span_cap()))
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

    /// The MAD's sketches, whose buckets the residuals' spread places
    /// within their band, and the refit's buffers as they hold their rows,
    /// over a count of rows or a span of the clock.
    fn grown_bytes(&self) -> Option<u64> {
        let mad = self.mad.iter().map(EwQuantile::held_bytes).sum::<u64>();
        let iqr = self
            .iqr
            .iter()
            .map(SignedEwQuantile::held_bytes)
            .sum::<u64>();
        let level = self.level.iter().map(LevelStore::held_bytes).sum::<u64>();
        let refit = self.refit.iter().map(RefitBuf::held_bytes).sum::<u64>();
        let sketches = mad.saturating_add(iqr).saturating_add(level);
        Some(sketches.saturating_add(refit))
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg.refit_clock.is_some().then(|| {
            let held = self.refit.iter().map(RefitBuf::held_bytes).sum();
            (held, self.span_cap())
        })
    }

    fn state_row_bytes(&self) -> Option<u64> {
        // A row a refit still open: its row, or its ageing run.
        self.cfg.refit_clock.is_some().then(|| {
            let per = (8 * (self.cfg.n_features + 4) as u64
                + 48 * u64::from(self.cfg.huber_scale == HuberScale::Mad))
            .max(32);
            per.saturating_mul(self.refit.iter().filter(|b| b.open()).count() as u64)
        })
    }

    /// Each coefficient's data share from the last solve, per target
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.2): `None` before the first solve.
    fn bread_penalty_into(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        self.bread_penalty(slot, w, out)
    }

    fn support_coef(&self) -> Option<Vec<Vec<f64>>> {
        self.beta.as_ref()?;
        Some(self.support.settled())
    }

    fn support_kish(&self) -> Option<Vec<Option<f64>>> {
        Some(self.cov.iter().map(EwCov::n_kish).collect())
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.wobs);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.min_weight_kish {
            return false;
        }
        out.extend((0..self.cfg.n_targets).map(|j| self.target_kish_obs(j)));
        true
    }

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): learned as a row of weight 0, so counted nowhere,
        // `n_eff` and the target's present weight included. A feature that
        // is not a number arrived at the loss as a least-squares row, with
        // no finite prediction, and was learned there (task 182, which then
        // refused it in that arm but counted it).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        let m = self.cfg.n_targets;
        let k = self.cfg.k_total();
        let decay = self.cfg.decay;
        let lam = self.decay_cache.get_or(d_clock, |d| decay.factor(d));
        // The scale's own clock (`huber_scale_decay`), the model's unless
        // given: the same factor, to the bit, where it is not.
        let lam_scale = match self.cfg.huber_scale_decay {
            Some(d) => self.scale_decay_cache.get_or(d_clock, |dt| d.factor(dt)),
            None => lam,
        };

        // The slot whose prediction weighs the row, per target: under
        // feature sets the largest set's, since the sets share the target's
        // sums and a row enters them at one weight (`RobustCfg::feature_sets`).
        let (nc, weighing) = (self.cfg.n_sets(), self.cfg.weighing_set());
        // The model's floor, read once for the row (`RobustCfg::floor_at`).
        let floor = self.cfg.floor_at(weighing);

        // ---- predict (state before the update) ----
        let any_withheld = self.predict_at_into(x, floor, out);
        // The fit learns from its own prediction, so `out` takes the level
        // it is served with last.
        let mut servings = Servings::default();
        if matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            std::mem::swap(&mut servings, &mut self.serving);
            if (0..self.level.len()).any(|j| self.level_reads_rows(j)) {
                self.hold_residuals();
            }
            self.servings(&out.pred, &mut servings.0);
        }
        // The fit learns from the prediction it makes, whether or not
        // `min_weight` withholds it from the output; only a state written
        // before schema 64 learns from the output's
        // (`RobustCfg::min_weight_holds_learning`). Built only on a
        // withheld row, so a row past the gate allocates nothing more.
        let own = (!self.cfg.min_weight_holds_learning && any_withheld)
            .then(|| self.slot_predictions(x, floor));
        let pred = own.as_deref().unwrap_or(&out.pred);
        // How a row withheld by `min_weight` would have been served.
        let own_servings = own.as_ref().filter(|_| !self.level.is_empty()).map(|own| {
            let mut to = Vec::new();
            self.servings(own, &mut to);
            to
        });
        // Each target's scale as this row's cut reads it, after its decay
        // and before its residual (`RobustCfg::emit_scale`).
        // The buffer `out` brought, where it holds one.
        let emit = self.cfg.emit_scale;
        let mut seen = match out.extra.take() {
            Some(crate::Extra::Huber { scale }) if emit => scale,
            _ => Vec::new(),
        };
        if emit {
            seen.clear();
            seen.resize(m, f64::NAN);
        }

        // Under a span refit, check the whole row's buffer growth atomically
        // before moving any clock, weight, moment, or target buffer.
        if self.over.is_some() {
            self.since_solve.discard_next();
            if let Some(p) = &mut self.place {
                p.discard_next();
            }
            if emit {
                for (j, s) in seen.iter_mut().enumerate() {
                    *s = self.scale_after_age(j, lam_scale).unwrap_or(f64::NAN);
                }
                out.extra = Some(crate::Extra::Huber { scale: seen });
            }
            self.serve_row(out, servings);
            return;
        }
        if self.cfg.refit_clock.is_some() && self.refit.iter().any(RefitBuf::open) {
            let delta = self.span_row_delta(x, y, pred, nc, weighing, weight, lam, lam_scale);
            if delta > 0 {
                let held: u64 = self.refit.iter().map(RefitBuf::held_bytes).sum();
                let limit = self.span_cap();
                let mut guard = crate::clock_span::HeldCap {
                    over: &mut self.over,
                    warned: &mut self.warned,
                    warning: &mut self.warning,
                };
                if !guard.admit(held + delta, limit) {
                    self.since_solve.discard_next();
                    if let Some(p) = &mut self.place {
                        p.discard_next();
                    }
                    if emit {
                        for (j, s) in seen.iter_mut().enumerate() {
                            *s = self.scale_after_age(j, lam_scale).unwrap_or(f64::NAN);
                        }
                        out.extra = Some(crate::Extra::Huber { scale: seen });
                    }
                    self.serve_row(out, servings);
                    return;
                }
                guard.note(held + delta, limit);
            }
        }

        if self.zbuf.len() != k {
            self.zbuf = RowBuf(vec![0.0; k]);
        }
        if self.cfg.fit_intercept {
            self.zbuf[0] = 1.0;
            self.zbuf[1..].copy_from_slice(x);
        } else {
            self.zbuf.copy_from_slice(x);
        }

        // ---- the solve schedule, decided before the targets learn the row:
        // it reads nothing they move, and a band row whose system the solve
        // at the end of the row rebuilds need not move it first (task 170) ----
        self.w_raw = lam * self.w_raw + weight;
        // The clock since the last solve, on the row's stamp (task 180).
        self.since_solve.step(d_clock);
        // The row's place, for a refit over a span of the clock (task 538).
        let now = self.place.as_mut().map(|p| p.step(d_clock));
        // A zero-weight row is clock alone (hard rule 9): no row of the row
        // cap, and never a solve. One the clock or the weight's share brings
        // due on it is due on the next row with weight too, so it waits for
        // that row, and the solves fall where they fall without it
        // (`ewridge`'s rule, docs/PLAN.md task 214: a clock-due solve fired
        // on the zero-weight row, and the fit read until the next solve
        // moved 8.4e-8 under `huber`, 1.0e-7 under `quantile`). Such a row
        // takes no band step either: it moves no target's Gram.
        // A weight here is usable, finite and `>= 0` (`OnlineModel::step`;
        // `refused_step` steps a row whose weight is not as a row of 0).
        let teaches = weight > 0.0;
        if teaches {
            self.rows_since_solve += 1;
            self.weight_since_solve += weight;
        }
        // The explicit cadence: the clock or the row cap since the last
        // solve, or, in its first period, since the model's start. Not read
        // under a weight share, whose rows it leaves as they were.
        let explicit = self.cfg.solve_share.is_none()
            && (crate::since::clock_due(&self.since_solve, self.cfg.solve_every)
                || self.rows_since_solve >= self.cfg.max_rows_between_solves);
        let first = self.first_period_by_share && self.cfg.solve_share.is_none();
        let by_share = |share: f64| self.weight_since_solve >= share * self.w_raw;
        let by_cadence = teaches
            && match self.cfg.solve_share {
                Some(share) => by_share(share),
                // Until the explicit cadence's first period has passed, the
                // default schedule's solves too (`since::FirstPeriod`).
                None => explicit || (first && by_share(crate::DEFAULT_SOLVE_SHARE)),
            };
        // A fresh model's first solve fires on its first row with weight,
        // and a target's first rows each solve it until it holds a row per
        // coefficient (`Self::own_solve`) -- a target that joins after the
        // first solve among them. It waited for the cadence's next solve,
        // null until then: under `solve_every = 1000` all 56 of its rows of
        // 80 (review round 4, CC1; docs/PLAN.md task 195, S9b). A state
        // written before schema 64 fires the first on the row the weight
        // reaches `min_weight`, and a late target's on the row its own
        // reaches its own, as it did then (`RobustCfg::first_solve_at`): the
        // gate held the fit back, and the fit moved with it (task 278, D10).
        let due = teaches
            && (by_cadence
                || self.rows_since_solve >= self.cfg.max_rows_between_solves
                || (self.beta.is_none() && self.w_raw >= self.cfg.first_solve_at())
                || (0..m).any(|j| self.own_solve(j, y[j].is_some(), lam, weight, floor)));

        // ---- update: Huber reweights the row, the quantile linearises it ----
        // Targets whose refit buffer this row fills (`RobustCfg::refit_rows`).
        let mut refits: Vec<usize> = Vec::new();
        // Targets whose level passes on this row from the rows held to its
        // store, the refit waiting for more ([`Self::level_reads_rows`]).
        let mut stores: Vec<usize> = Vec::new();
        // Targets solved on this row, alone, since it gives a feature its
        // first spread from outside the band ([`Self::gives_first_spread`]).
        let mut firsts: Vec<usize> = Vec::new();
        for j in 0..m {
            // `σ²`'s weight ages on every row, as `wj` does, and a row adds to
            // it only with a target, a weight and a prediction to measure the
            // residual from. A zero or NaN weight skipped the ageing, and so
            // did a row with no prediction (`min_weight` unmet after a clock
            // gap), so `σ²` -- the scale of every cut -- forgot less across
            // either than across a null (review 2026-09-12, S13; N6).
            self.wsig[j] *= lam_scale;
            if let Some(q) = self.mad.get_mut(j) {
                q.age(lam_scale);
            }
            if let Some(q) = self.iqr.get_mut(j) {
                q.age(lam_scale);
            }
            if let Some(q) = self.level.get_mut(j) {
                q.age(lam);
            }
            if emit {
                seen[j] = self.residual_scale(j).unwrap_or(f64::NAN);
            }
            let present = lam * self.wobs[j];
            let rows = lam * self.nobs[j];
            let Some(yj) = y[j] else {
                if self.age_refit(j, lam, lam_scale, now) {
                    refits.push(j);
                }
                self.cov[j].decay(lam);
                let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                features_learn(&mut self.spread, &mut self.level, j, (x, lam, 0.0), gram);
                self.wj[j] *= lam;
                self.wobs[j] = present;
                self.nobs[j] = rows;
                if let Some(q) = self.wsq.get_mut(j) {
                    *q *= lam;
                }
                if let Some(q) = self.vsq.get_mut(j) {
                    *q *= lam * lam;
                }
                if let Some(wb) = self.wband.get_mut(j) {
                    *wb *= lam;
                }
                continue;
            };
            // A history aged below the smallest normal double of the row's
            // weight is forgotten, as a decay that underflows to 0 forgets it
            // (`gaps::decay_into`, task 215): kept, it gave a standardized
            // solve of the row a spread of its own, and the solve read the
            // old fit back, which the fit now learns from (task 278, D10;
            // `Self::slot_predictions` predicts nothing from such a target).
            // A state written before schema 64 keeps it, as it did. The
            // refit's buffer keeps the model's factor, a factor of 0 (a gap
            // past the decay's underflow) among them (`RefitBuf::fits`):
            // the rows before it weigh nothing in its replay.
            let lam_t = if self.cfg.min_weight_holds_learning {
                lam
            } else {
                crate::gaps::decay_into(lam, self.wobs[j], weight)
            };
            // The band the row is drawn in, a history forgotten on it read as
            // none.
            let band = self.row_band(j, lam_t);
            let (present, rows) = (lam_t * self.wobs[j], lam_t * self.nobs[j]);
            // A row the target is present on counts at its raw weight, whatever
            // the loss then does with it (hard rule 8), and as one row.
            let counts = weight > 0.0 && weight.is_finite();
            self.wobs[j] = present + if counts { weight } else { 0.0 };
            let spread_w = if counts { weight } else { 0.0 };
            // A row learned late adds its decay, `λᵃ`, to the count and
            // `λᵃ ω²` to the squares below: `weight` holds one `λᵃ` already.
            let row = crate::own_size::aged(1.0, late);
            self.nobs[j] = rows + if counts { row } else { 0.0 };
            let own = crate::own_size::own(weight, late);
            // The squares of the same rows' weights, `Σ λᵃ ω²` and `Σ v²`.
            if let Some(q) = self.wsq.get_mut(j) {
                *q = lam_t * *q + if counts { weight * own } else { 0.0 };
            }
            if let Some(q) = self.vsq.get_mut(j) {
                *q = (lam_t * lam_t) * *q + if counts { weight * weight } else { 0.0 };
            }
            // The floor's count of the target's rows, which starts over
            // where its history is gone -- forgotten above, or aged to
            // nothing while it was absent -- as a fresh target's does.
            if let Some(n) = self.seen.get_mut(j)
                && counts
            {
                if present == 0.0 {
                    *n = 0;
                }
                if *n < floor {
                    *n += 1;
                }
            }
            let scale = self.residual_scale(j);
            let reads_rows = self.reads_level(j) && self.level_reads_rows(j);
            let aged = lam_t * self.wj[j];
            let aged_band = self.wband.get(j).map_or(aged, |&wb| lam_t * wb);
            let pj = pred[j * nc + weighing];
            // The residual the one-pass scale takes from the row, NaN where it
            // takes none: signed for schema-76+ `quantile`, `|e|` for `huber`
            // and pre-76 `quantile` buffers.
            let e_abs = if pj.is_finite() {
                let r = yj - pj;
                if self.refit.get(j).is_some_and(RefitBuf::is_signed) {
                    r
                } else {
                    r.abs()
                }
            } else {
                f64::NAN
            };
            // The share of the row's weight its level takes it at.
            let taken;
            let mut update = self.row_update(yj, pj, scale, weight, band);
            // The weight the row brings the band: none from outside it.
            let mut in_band = weight;
            // How far a unit step moves a row outside the band.
            let mut movement = f64::INFINITY;
            if teaches && aged > 0.0 {
                match update {
                    RowUpdate::Nudge { nudge } if nudge.is_finite() => {
                        movement = self.nudge_movement(j);
                        let w = nudge.abs() / (yj - pj).abs();
                        if self.may_lack_spread(j, movement) && self.gives_first_spread(j, aged, w)
                        {
                            self.clear_still_features(j);
                            update = RowUpdate::Fit { w, target: yj };
                            in_band = 0.0;
                            if !due {
                                firsts.push(j);
                            }
                        }
                    }
                    RowUpdate::Fit { w, .. }
                        if self.may_have_stood_still(j) && self.gives_first_spread(j, aged, w) =>
                    {
                        self.clear_still_features(j);
                    }
                    _ => {}
                }
            }
            match update {
                // NaN is `inf / inf` from an overflowed residual against an
                // overflowed scale; such a row cannot be learned from either.
                // It is a usable row that fails, and counted as present above;
                // a row holding a value that is not usable never gets here.
                RowUpdate::Fit { w, .. } if !w.is_finite() || w <= 0.0 => {
                    // Snapshot any pending `spread_scale` from the last band row
                    // before this rejected row moves `spread` (REG-18).
                    self.flush_spread_scale_target(j);
                    let row = (x, lam_t, spread_w);
                    let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                    taken = features_learn(&mut self.spread, &mut self.level, j, row, gram);
                    self.cov[j].decay(lam_t);
                    self.wj[j] = aged;
                    if let Some(wb) = self.wband.get_mut(j) {
                        *wb = aged_band;
                    }
                    // A positive-weight row rejected by a redescending norm
                    // (`w == 0.0` with finite `w`) contributes nothing to the
                    // Gram, but still enters the residual scale and the refit
                    // buffer so outliers are not hidden from MAD or IRLS.
                    if counts && !w.is_nan() {
                        if self.buffer_row(j, x, yj, e_abs, weight, lam, lam_scale, now) {
                            refits.push(j);
                        }
                    } else {
                        if self.age_refit(j, lam, lam_scale, now) {
                            refits.push(j);
                        }
                        continue;
                    }
                }
                RowUpdate::Fit { w, target } => {
                    // The features' moments over every row the target is learned on,
                    // at the row's weight, decayed as `wobs` is (REG-18).
                    let row = (x, lam_t, spread_w);
                    let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                    taken = features_learn(&mut self.spread, &mut self.level, j, row, gram);
                    // The same `a`/`b` as `EwCov::update` forms from the same
                    // weights, and the deviations from the means *before* the
                    // row, as it takes them -- so the cross-moment is read
                    // before the accumulator moves.
                    let wj_new = aged + w;
                    let a = aged / wj_new;
                    let bb = w / wj_new;
                    let dy = crate::comp::dev(target, self.ybar[j], self.ybar_lo[j]);
                    let ab_dy = a * bb * dy;
                    let cov = &self.cov[j];
                    for (i, (ci, &zi)) in self.cross[j].iter_mut().zip(self.zbuf.iter()).enumerate()
                    {
                        *ci = a * *ci + ab_dy * cov.deviation(i, zi);
                    }
                    crate::comp::step_toward(
                        &mut self.ybar[j],
                        &mut self.ybar_lo[j],
                        target,
                        dy,
                        a,
                        bb,
                    );
                    // The Gram moves: the band system kept from the last
                    // solve or nudge moves with it where that is exact, from
                    // the row's step read before the means move, and is
                    // dropped elsewhere, or where the solve at the end of
                    // the row builds it afresh (task 170).
                    let step = if due { None } else { self.band_step(j, a, bb) };
                    self.cov[j].update(&self.zbuf, lam_t, w);
                    self.wj[j] = wj_new;
                    if let Some(wb) = self.wband.get_mut(j) {
                        *wb = aged_band + in_band;
                    }
                    // Defer `refresh_spread_scale(j)` until a solve, nudge,
                    // rejected fit, refit, or save reads `spread_scale[j]`.
                    self.mark_spread_scale_dirty(j);
                    self.move_band_system(j, a, step);
                    if self.buffer_row(j, x, yj, e_abs, weight, lam, lam_scale, now) {
                        refits.push(j);
                    }
                }
                RowUpdate::Nudge { nudge } => {
                    // Snapshot any pending `spread_scale` from the last band row
                    // before this outside-band row moves `spread` (REG-18).
                    self.flush_spread_scale_target(j);
                    let row = (x, lam_t, spread_w);
                    let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                    taken = features_learn(&mut self.spread, &mut self.level, j, row, gram);
                    // Outside the band a row is one term of the score and none
                    // of the Hessian: no weight in the Gram, and `s * psi(r) * z`
                    // into the cross-moment, which is a mean over `wj` -- so a
                    // sum's worth of nudge enters divided by it (N9). Centred,
                    // that is `ȳ += nudge/wj` and `c += nudge·(z − m)/wj`.
                    self.cov[j].decay(lam_t);
                    self.wj[j] = aged;
                    if let Some(wb) = self.wband.get_mut(j) {
                        *wb = aged_band;
                    }
                    // A row of weight 0 learns nothing, the residual variance
                    // included, as the fit arm leaves it above: its nudge is
                    // 0, and `(wsig·σ² + 0)/(wsig + 0)` is not `σ²` to the bit
                    // (hard rule 9; review 2026-10-05, CC5). The refit's
                    // buffer takes it as an ageing, and a row of weight as a
                    // learned row, as the fit arm does: the refit scores
                    // every row afresh (task 278, D-Q2).
                    if weight.is_nan() || weight <= 0.0 {
                        if self.age_refit(j, lam, lam_scale, now) {
                            refits.push(j);
                        }
                        continue;
                    }
                    if self.buffer_row(j, x, yj, e_abs, weight, lam, lam_scale, now) {
                        refits.push(j);
                    }
                    if nudge.is_finite() && aged > 0.0 {
                        // The step moves the fit at this row by the step
                        // times the row's full leverage against the band
                        // system (`Self::nudge_movement`), unbounded for a
                        // row far outside the data's spread, where the Gram
                        // holds no curvature for it. The linearisation holds
                        // inside the band, so a step past the row's own
                        // residual overshoots what one term of the score can
                        // justify: bounded to it, the row is brought at most
                        // to its target, not thrown past it. A target of
                        // `1e100` and features of `1e100` at weights from
                        // `1e-100` moved a slope to `1e248` this way, and the
                        // prediction at `1e100` read `-inf` (review
                        // 2026-09-26, G2). The leverage was the Gram's
                        // diagonal reading, which correlated features take
                        // far below the solve's (review 2026-10-05, TC1b).
                        let raw = nudge / aged;
                        let resid = yj - pj;
                        // The rows since the last solve on this row's side of
                        // the fit each asked for this row's step, weight for
                        // weight. Where so many copies of it would pass the
                        // row's target, what they have moved is read off the
                        // sums (`Self::left_of_residual`): bounded one by
                        // one, they passed it together, and the fit grew
                        // from solve to solve after a feature's lasting
                        // shift (task 1017).
                        let copies = self.weight_since_solve / weight;
                        let left = if copies > 1.0 && copies * raw.abs() * movement > resid.abs() {
                            self.left_of_residual(j, yj, resid)
                        } else {
                            resid.abs()
                        };
                        let most = left / movement;
                        let cov = &self.cov[j];
                        let step = if raw.abs() > most {
                            most.copysign(raw)
                        } else {
                            raw
                        };
                        for (i, (ci, &zi)) in
                            self.cross[j].iter_mut().zip(self.zbuf.iter()).enumerate()
                        {
                            *ci += step * cov.deviation(i, zi);
                        }
                        // A step of nothing is not taken (`crate::comp::add`
                        // says why): a nudge from a row of weight 0.
                        if step != 0.0 {
                            crate::comp::add(&mut self.ybar[j], &mut self.ybar_lo[j], step);
                        }
                    }
                }
            }
            let read_rows = reads_rows && !self.level_reads_rows(j);
            if read_rows && self.refit[j].open() {
                stores.push(j);
            }
            if pj.is_finite() {
                let resid = yj - pj;
                if !reads_rows && j < self.level.len() {
                    let served = own_servings.as_ref().unwrap_or(&servings.0).get(j);
                    self.level_learns(j, (resid, weight), taken, served);
                }
                let ws_new = self.wsig[j] + weight;
                let s2 = (self.wsig[j] * self.sig2[j] + weight * resid * resid) / ws_new;
                // Skipped when it would not be finite: an `inf` scale makes
                // the Huber cut and the quantile band infinite, and every row
                // after it a plain least-squares one for good
                // (docs/IMPROVEMENTS.md C2).
                if s2.is_finite() {
                    self.sig2[j] = s2;
                    self.wsig[j] = ws_new;
                }
                // The MAD's sketch takes the same residual at the same raw
                // weight; a weight of 0 or an `|e|` that is not finite adds
                // nothing (`EwQuantile::add`), so a zero-weight row only
                // ages it (hard rule 9). Not while the refit's buffer holds
                // the `|e|` and the scale is read from them
                // (`RefitBuf::reads_resid`): the refit builds the sketch.
                if !self.refit.get(j).is_some_and(RefitBuf::reads_resid) {
                    if let Some(q) = self.iqr.get_mut(j) {
                        q.add(resid, weight);
                    } else if let Some(q) = self.mad.get_mut(j) {
                        q.add(resid.abs(), weight);
                    }
                }
            }
        }

        if due {
            let period = crate::since::FirstPeriod::keep(
                first && !explicit,
                &self.since_solve,
                self.rows_since_solve,
            );
            self.solve();
            (0..self.level.len()).for_each(|j| self.level_follows(j));
            self.first_period_by_share &= !(first && explicit);
            period.put_back(&mut self.since_solve, &mut self.rows_since_solve);
        }
        for &j in &firsts {
            self.resolve_target(j, self.fitted(j));
            self.level_follows(j);
        }
        // The refits, after the row's own update, scale and solve: the row
        // was predicted before any of them, so it stays out of sample (hard
        // rule 2), and each solves its own target alone (`refit_target`).
        for &j in &refits {
            self.refit_target(j);
        }
        for &j in &stores {
            if self.refit[j].open() && !refits.contains(&j) {
                let held = std::mem::replace(&mut self.refit[j], RefitBuf::new());
                self.level_from(j, &held.rows(self.cfg.n_features));
                self.refit[j] = held;
            }
        }
        self.serve_row(out, servings);
        out.extra = emit.then_some(crate::Extra::Huber { scale: seen });
    }

    /// The prediction at another `min_weight` floor, set for the read and
    /// put back ([`OnlineModel::predict_with_floor`]).
    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor_prev = std::mem::replace(&mut self.cfg.min_weight, floor);
        let own = std::mem::take(&mut self.target_min_weight);
        let kish_prev = std::mem::replace(&mut self.min_weight_kish, false);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor_prev;
        self.target_min_weight = own;
        self.min_weight_kish = kish_prev;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        self.predict_at(x, d_clock, self.cfg.floor())
    }

    fn state(&self) -> State {
        let mut copy = self.clone();
        copy.flush_spread_scale();
        State::new(ModelState::Robust(Box::new(copy)))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Robust(m) => {
                let mut m = (**m).clone();
                let kind = m.cfg.kind();
                crate::model::check_cfg(kind, m.cfg.validate())?;
                if m.ridge_relative {
                    crate::model::check_cfg(kind, m.validate_ridge_relative())?;
                }
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                // One fit per target and feature set (`RobustCfg::feature_sets`).
                let slots = n * m.cfg.n_sets();
                // One accumulator, one cross-moment row and one of each
                // scalar per target, all at the cfg's width; a short one
                // loaded and panicked on the first `step` (review
                // 2026-09-18, B3).
                // Every per-target vector, the row counts and the means' low
                // parts among them: a state written before either was
                // repaired, the counts from the weights and the low parts at
                // zero, and so was a damaged one (docs/PLAN.md task 198).
                // The squared weights (schema 73): one a target under the
                // quantile loss, or none, a quantile fit saved before them
                // that keeps reading its rows' count (rule 5's forty-ninth
                // exception, the user's: it goes on as it was saved, to the
                // bit); none under Huber.
                let quantile = matches!(m.cfg.loss, RobustLoss::Quantile { .. });
                if (!quantile && !m.wsq.is_empty())
                    || (!m.wsq.is_empty() && m.wsq.len() != n)
                    // Infinite where a weight's square passed the largest
                    // double (a weight past about `1e154`): read as the
                    // count from there, as `kish_rows` reads it.
                    || !m.wsq.iter().all(|q| *q >= 0.0)
                {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since its saved squared weights do not match \
                         its loss and targets. Load an undamaged copy of the state file, or \
                         rebuild it from its input."
                    )));
                }
                if (!quantile && !m.vsq.is_empty())
                    || (!m.vsq.is_empty() && m.vsq.len() != n)
                    || !m.vsq.iter().all(|q| *q >= 0.0)
                    || (quantile && s.schema_version >= 76 && !m.wsq.is_empty() && m.vsq.is_empty())
                {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since its saved decayed squared weights do not \
                         match its loss and targets. Load an undamaged copy of the state file, \
                         or rebuild it from its input."
                    )));
                }
                if quantile && s.schema_version < 76 && m.wband.is_empty() && m.wj.len() == n {
                    m.wband = m.wj.clone();
                }
                if (!quantile && !m.wband.is_empty())
                    || (!m.wband.is_empty() && m.wband.len() != n)
                    || !m.wband.iter().all(|w| w.is_finite() && *w >= 0.0)
                    || (quantile && s.schema_version >= 76 && m.wband.is_empty())
                {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since its saved band weights do not match \
                         its loss and targets. Load an undamaged copy of the state file, or \
                         rebuild it from its input."
                    )));
                }
                let per_target = [
                    &m.wj, &m.wobs, &m.nobs, &m.ybar, &m.ybar_lo, &m.sig2, &m.wsig,
                ];
                if m.cov.len() != n
                    || m.cov.iter().any(|c| !c.has_shape(k))
                    || m.cross.len() != n
                    || m.cross.iter().any(|c| c.len() != k)
                    || per_target.iter().any(|v| v.len() != n)
                    || m.beta
                        .as_ref()
                        .is_some_and(|b| b.len() != slots || b.iter().any(|v| v.len() != k))
                {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since its running sums have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input."
                    )));
                }
                // The features' moments over every row (REG-18): one per
                // target exactly under `standardize`. A state of schema 71
                // or earlier holds none and starts them here, empty, so
                // they hold the rows from the load on (rule 5's
                // twenty-ninth exception); until they give a feature a
                // scale, the band's stands in, as it did.
                if m.cfg.standardize && m.spread.is_empty() && s.schema_version <= 71 {
                    m.spread = vec![crate::EwDiag::new(m.cfg.n_features); n];
                    m.spread_scale = vec![Vec::new(); n];
                }
                let spread_fits = if m.scales_relative() {
                    m.spread.len() == n
                        && m.spread.iter().all(|d| d.k() == m.cfg.n_features)
                        && m.spread_scale.len() == n
                        && m.spread_scale
                            .iter()
                            .all(|v| v.is_empty() || v.len() == m.cfg.n_features)
                } else {
                    m.spread.is_empty() && m.spread_scale.is_empty()
                };
                if !spread_fits {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since the moments it saved for its standardize \
                         scales do not match its features and targets. Load an undamaged copy of \
                         the state file, or rebuild it from its input."
                    )));
                }
                // The band systems are state (task 170), held as they were
                // saved and never factorized again, so one that does not fit
                // its Gram is refused rather than read.
                if let Err(e) = m.band_systems_fit() {
                    return Err(StateError::Invalid(format!("{kind}: {e}")));
                }
                // Migrate pre-76 `quantile` band weights (`wj` and `cov`'s
                // total weight) from `2 * width`-scaled to unit-score units
                // after shape and band-system checks so post-load nudges and
                // in-band updates continue seamlessly without a step-size jump.
                if quantile && s.schema_version < 76 {
                    // Before the Gram's weights are scaled: they are the rows'.
                    m.squares_of_an_older_state();
                    let intercept = m.cfg.fit_intercept;
                    for j in 0..n {
                        if m.wj[j] > 0.0 {
                            let kish_j = m
                                .wsq
                                .get(j)
                                .map_or(m.nobs[j], |&q| Self::kish_rows(m.wobs[j], q, m.nobs[j]));
                            let warm_done = if m.warm_by_variance {
                                Self::leans(kish_j, k, intercept)
                            } else {
                                m.nobs[j] >= WARM_ROWS * k as f64
                            };
                            if warm_done {
                                let bw_n_j = m
                                    .vsq
                                    .get(j)
                                    .map_or(kish_j, |&q| Self::true_kish(m.wobs[j], q, kish_j));
                                let width = quantile_width(m.cfg.quantile_eps, k, bw_n_j);
                                let factor = 1.0 / (2.0 * width);
                                if factor.is_finite() && (m.wj[j] * factor).is_finite() {
                                    m.wj[j] *= factor;
                                    m.cov[j].scale_weight(factor);
                                }
                            }
                        }
                    }
                }
                if crate::model::check_target_min_weight(m.cfg.kind(), &m.target_min_weight, n)
                    .is_err()
                {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since its saved per-target min_weight values do \
                         not match its targets. Load an undamaged copy of the state file, or \
                         rebuild it from its input."
                    )));
                }
                // The data shares are a solve's: none before the first, and
                // a target's `k_total` each after it (docs/PLAN.md task 116).
                let shares_fit = match &m.beta {
                    None => m.support.stored.is_empty(),
                    Some(_) => {
                        m.support.stored.len() == slots
                            && m.support.stored.iter().all(|v| v.len() == k)
                    }
                };
                if !shares_fit {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since part of its saved fit has the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input."
                    )));
                }
                // Residual sketches: `huber` uses unsigned MAD sketches in `mad`
                // (`iqr` empty); schema-76+ `quantile` under `HuberScale::Mad`
                // uses signed IQR sketches in `iqr` (`mad` empty, or carrying
                // pre-76 fallback MAD sketches for states loaded from `<76`).
                if quantile && m.cfg.huber_scale == HuberScale::Mad {
                    if s.schema_version < 76 && m.iqr.is_empty() {
                        if !mad_sketches_fit(HuberScale::Mad, m.cfg.mad_anchor, n, &m.mad) {
                            return Err(StateError::Invalid(format!(
                                "{kind}: it is damaged, since its saved residual scale does not \
                                 match huber_scale. Load an undamaged copy of the state file, or \
                                 rebuild it from its input."
                            )));
                        }
                        if s.schema_version <= crate::stats::LAST_FIRST_VALUE_ANCHOR_SCHEMA {
                            m.mad
                                .iter_mut()
                                .for_each(EwQuantile::keep_first_value_anchor);
                        }
                        m.iqr = iqr_sketches(HuberScale::Mad, m.cfg.mad_anchor, n);
                    } else if !iqr_sketches_fit(HuberScale::Mad, m.cfg.mad_anchor, n, &m.iqr)
                        || (!m.mad.is_empty()
                            && !mad_sketches_fit(HuberScale::Mad, m.cfg.mad_anchor, n, &m.mad))
                    {
                        return Err(StateError::Invalid(format!(
                            "{kind}: it is damaged, since its saved residual scale does not match \
                             huber_scale. Load an undamaged copy of the state file, or rebuild it \
                             from its input."
                        )));
                    }
                } else {
                    if !m.iqr.is_empty()
                        || !mad_sketches_fit(m.cfg.huber_scale, m.cfg.mad_anchor, n, &m.mad)
                    {
                        return Err(StateError::Invalid(format!(
                            "{kind}: it is damaged, since its saved residual scale does not match \
                             huber_scale. Load an undamaged copy of the state file, or rebuild it \
                             from its input."
                        )));
                    }
                    if s.schema_version <= crate::stats::LAST_FIRST_VALUE_ANCHOR_SCHEMA {
                        m.mad
                            .iter_mut()
                            .for_each(EwQuantile::keep_first_value_anchor);
                    }
                }
                // The refit's buffers (`RobustCfg::refit_rows`): one per
                // target when it is on, each one this configuration writes,
                // and none when it is off.
                let refit_fits = if m.cfg.refit_rows == 0 && m.cfg.refit_clock.is_none() {
                    m.refit.is_empty()
                } else {
                    m.refit.len() == n
                        && m.refit.iter().all(|b| {
                            b.fits_signed(
                                m.cfg.n_features,
                                m.refit_cap(),
                                m.cfg.huber_scale == HuberScale::Mad,
                                quantile,
                            )
                        })
                    // A place on the clock exactly under a span, as `sgd`'s:
                    // a span without one never closed (review 2026-11-23,
                    // REG-16).
                } && m.place.is_some() == m.cfg.refit_clock.is_some()
                    && (m.over.is_none() || m.cfg.refit_clock.is_some());
                if !refit_fits {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since the rows it saved for its refit do not match {kind}_refit_rows. Load an undamaged copy of the state file, or rebuild it from its input."
                    )));
                }
                // The store each target's level is read from
                // ([`quantile_level`]): one a target under the MAD, none
                // otherwise. A state saved before it starts one from what it
                // holds ([`Self::level_of_an_older_state`]).
                if s.schema_version < 76 && m.level.is_empty() {
                    m.level_of_an_older_state();
                }
                let level_fits = if quantile && m.cfg.huber_scale == HuberScale::Mad {
                    let k = m.cfg.n_features;
                    m.level.len() == n && m.level.iter().all(|q| q.has_shape(k))
                } else {
                    m.level.is_empty()
                };
                if !level_fits {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since the residuals it saved for its level do \
                         not match its loss and targets. Load an undamaged copy of the state \
                         file, or rebuild it from its input."
                    )));
                }
                // Span cap on load (review 2026-11-23, STATE-3): once a span
                // holds any rows or ageing runs, its bytes must stay within
                // `max_state_bytes`.
                if m.cfg.refit_clock.is_some() && m.refit.iter().any(RefitBuf::has_held) {
                    let bytes: u64 = m
                        .refit
                        .iter()
                        .fold(0u64, |acc, b| acc.saturating_add(b.held_bytes()));
                    let cap = m.span_cap();
                    if bytes > cap {
                        return Err(crate::model::damaged(
                            kind,
                            format!("it holds {bytes} bytes, past max_state_bytes of {cap}"),
                        ));
                    }
                }
                // The held |e|'s tree is not state: reading each buffer
                // built it from the rows (`RefitBufFile`).
                // The floor's counts: one a target, none above the floor,
                // where the gate leaves learning alone; none where it held
                // learning back (`RobustCfg::min_weight_holds_learning`).
                let seen_fits = if m.cfg.min_weight_holds_learning {
                    m.seen.is_empty()
                } else {
                    m.seen.len() == n && m.seen.iter().all(|&c| c <= m.cfg.floor())
                };
                if !seen_fits {
                    return Err(StateError::Invalid(format!(
                        "{kind}: it is damaged, since part of its saved fit does not match its targets. Load an undamaged copy of the state file, or rebuild it from its input."
                    )));
                }
                // No window here: a state written before the runs' flag keeps
                // none from here (review 2026-09-26, C4).
                m.cov.iter_mut().for_each(crate::EwCov::set_runs_off);
                m.zbuf = RowBuf(vec![0.0; k]);
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "robust",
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

    /// One slot per target and feature set (`RobustCfg::feature_sets`).
    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * self.cfg.n_sets()
    }
}

#[path = "robust/quantile_refit.rs"]
mod quantile_refit;

#[cfg(test)]
#[path = "robust/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "robust/scale_tests.rs"]
mod scale_tests;

#[cfg(test)]
#[path = "robust/options_tests.rs"]
mod options_tests;

#[cfg(test)]
#[path = "robust/refit_tests.rs"]
mod refit_tests;

#[cfg(test)]
#[path = "robust/span_tests.rs"]
mod span_tests;

#[cfg(test)]
#[path = "robust/gate_tests.rs"]
mod gate_tests;

#[cfg(test)]
#[path = "robust/quantile_refit_tests.rs"]
mod quantile_refit_tests;

#[cfg(test)]
#[path = "robust/level_tests.rs"]
mod level_tests;

#[cfg(test)]
#[path = "robust/equivariance_tests.rs"]
mod equivariance_tests;
#[cfg(test)]
#[path = "robust/late_row_tests.rs"]
mod late_row_tests;

#[cfg(test)]
#[path = "robust/equality_tests.rs"]
mod equality_tests;

#[cfg(test)]
#[path = "robust/cfg_tests.rs"]
mod cfg_tests;

#[cfg(test)]
#[path = "robust/system_tests.rs"]
mod system_tests;

#[cfg(test)]
#[path = "robust/rho_tests.rs"]
mod rho_tests;

#[cfg(test)]
#[path = "robust/bank_reads_tests.rs"]
mod bank_reads_tests;

#[cfg(test)]
#[path = "robust/adaptive_tests.rs"]
mod adaptive_tests;

#[cfg(test)]
#[path = "robust/half_fit_tests.rs"]
mod half_fit_tests;

#[cfg(test)]
#[path = "robust/refit_norm_tests.rs"]
mod refit_norm_tests;

#[cfg(test)]
#[path = "robust/row_tests.rs"]
mod row_tests;

#[cfg(test)]
#[path = "robust/spread_tests.rs"]
mod spread_tests;

#[cfg(test)]
#[path = "robust/move_tests.rs"]
mod move_tests;

/// What a solve costs, held where an output cannot show it: a path taken
/// whole gives the same numbers as the one it shortcuts.
#[cfg(test)]
mod costs {
    /// [`super::Robust::band_scales_into`]'s calls.
    pub(super) const SCALE_READS: usize = 0;
    /// Those its fast path answered.
    pub(super) const SCALE_FAST: usize = 1;
    /// [`super::Robust::band_system_into`]'s systems read as one block of
    /// columns.
    pub(super) const BLOCKS: usize = 2;

    thread_local! {
        static COUNTS: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
    }

    pub(super) fn count(what: usize) {
        COUNTS.with(|c| {
            let mut n = c.get();
            n[what] += 1;
            c.set(n);
        });
    }

    pub(super) fn get(what: usize) -> usize {
        COUNTS.with(std::cell::Cell::get)[what]
    }
}

#[cfg(test)]
#[path = "robust/cost_tests.rs"]
mod cost_tests;

#[cfg(test)]
#[path = "robust/level_row_tests.rs"]
mod level_row_tests;
#[cfg(test)]
#[path = "robust/row_band_tests.rs"]
mod row_band_tests;
#[cfg(test)]
#[path = "robust/served_tests.rs"]
mod served_tests;
#[cfg(test)]
#[path = "robust/summed_steps_tests.rs"]
mod summed_steps_tests;

#[cfg(test)]
#[path = "robust/still_feature_tests.rs"]
mod still_feature_tests;
