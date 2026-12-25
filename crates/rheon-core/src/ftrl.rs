//! Online regression via FTRL-proximal (docs/PLAN.md §4.6).
//!
//! Per-coordinate adaptive learning rates following McMahan et al. (2013),
//! with the sums decayed on the model's clock -- which, for a closed form in
//! sums, is not the forgetting every other model here does (below).
//!
//! Two losses, which differ only in the link and the gradient:
//!
//! - [`FtrlLoss::Logistic`] for binary targets (direction, "signal accurate
//!   now"): `p = sigmoid(z·b)` and `g = (p − y)·z`. `pred` is a probability.
//! - [`FtrlLoss::Squared`] for continuous targets: `p = z·b` and the same
//!   `g = (p − y)·z`. This is the sparse linear regression river gets from
//!   `optim.FTRLProximal` with a squared loss — cheap (no solves) and L1-capable
//!   where `ewridge` is not.
//!
//! Per row (`z` includes the intercept when configured, `p` the predicted
//! probability, `g_i = (p - y) * z_i * w / u` the gradient, `u` the weights'
//! own size, *Row weights* below):
//!
//! ```text
//! predict: b_0 = -zz_0 / d_0                                               intercept, under a half_life
//!              = -zz_0 / ((beta + sqrt(n_0)) / alpha)                      intercept, without one
//!          b_i = 0 if |zz_i| <= l1                                         slopes (i >= 1, or all when no intercept)
//!              = -(zz_i - sign(zz_i) l1) / (d_i + l2)                      under a half_life
//!              = -(zz_i - sign(zz_i) l1) / ((beta + sqrt(n_i))/alpha + l2) without one
//!          p   = sigmoid(z . b)
//! decay:   n_i <- lam²·n_i ;  zz_i <- lam·zz_i ;  d_i <- lam·d_i
//!          (on a row that teaches the target, lam over the clock since the last one that did)
//! update:  s_i = (sqrt(n_i + g_i^2) - sqrt(n_i)) / alpha
//!          zz_i += g_i - s_i b_i ;  n_i += g_i^2 ;  d_i += s_i
//! ```
//!
//! **What a half-life does here** (review 2026-09-12, C24; review 2026-12-11,
//! GLM-01). The proximal weight is a closed form in sums, and the sums decay.
//! Without decay `d` (seeded at `beta/alpha` under decay) telescopes to
//! `(beta + sqrt(n))/alpha`, and the model is river's `FTRLProximal`,
//! computed as river computes it (T-R1, with `fit_intercept = false` or
//! `l1 = l2 = 0`). Under a half-life `d` starts at the round-0 proximal
//! weight `beta/alpha` and accumulates the discounted steps `s_i` themselves,
//! while `n` (a sum of *squared* gradients) decays by `lam²` so that `sqrt(n)`
//! ages by `lam` alongside `zz` and `d`. That keeps the telescoping identity
//! `d_t = p_t·(beta/alpha) + sqrt(n_t)/alpha` (with `p_t = Π lam_r`) at every
//! step, ensuring every single-row move stays bounded by `|Δb| ≤ alpha` across
//! gaps and extreme gradients alike. Leaving `beta/alpha` un-aged made it a
//! permanent ridge toward 0 that pulled rare-event rates toward 0.5 (1% read
//! 14.5% at `half_life = 100`).
//!
//! **The objective under a half-life** (docs/PLAN.md task 215; review
//! 2026-12-11, GLM-01). After a row that teaches the target at clock `t`
//! (with `t_0` the clock of the first row that taught it), its coefficients
//! minimize
//!
//! ```text
//! lam^(t − t_0)·(beta / (2 alpha))·|b|²
//!   + Σ_s lam^(t − t_s)·(g_s·b + σ_s/2·|b − b_s|²)
//!   + l1·|b_slopes|₁  +  (l2/2)·|b_slopes|²
//! ```
//!
//! over the rows `s` that taught it, `σ_s` a row's proximal step and `b_s`
//! the fit it was scored with: every round's proximal term (round 0's
//! `beta/alpha` included) is discounted by its age on the clock, and `l1` and
//! `l2` act on the slopes only, leaving the intercept unpenalized at every
//! half-life as `glm`, `expectile` and `ewridge` do. `zz = Σ lam^age·(g_s − σ_s·b_s)`,
//! `n` and `d = lam^(t − t_0)·(beta/alpha) + Σ lam^age·σ_s` are those sums.
//! Because `beta/alpha` ages out and the intercept is outside `l1`/`l2`, a
//! constant target or a rare binary event has no permanent shrinkage toward 0
//! (or 0.5); an explicit `l2 > 0` remains a fixed-mass ridge on the slopes,
//! equivalent in steady state to a mean-scale ridge of `(1 − lam)·l2`.
//!
//! **Following a break** (docs/PLAN.md task 278, D-F; review 2026-12-11,
//! GLM-01). All three sums decay, so the step's divisor forgets on the
//! half-life; what sets the pace is AdaGrad's normalised step. In steady state
//! `n ≈ G²/(1 − lam²) ≈ G²/(2(1 − lam))` and `d ≈ sqrt(n)/alpha ≈
//! G/(alpha·sqrt(2(1 − lam)))` for a coordinate's RMS gradient `G`, so once
//! the sums hold the break's gradients a step `g/d` closes a coefficient on it
//! at about `alpha·sqrt(2(1 − lam))` a row whatever the error, and a break
//! that moves it by `D` takes about `D/(alpha·sqrt(2(1 − lam)))` rows. That is
//! an estimate, not a bound: just after the break, before the sums grow, one
//! step can reach `alpha`. A larger `alpha` is faster and noisier; the trade
//! is the caller's, as the learning rate.
//!
//! A row that teaches the target nothing -- absent, at weight 0, a label
//! `strict_binary` refuses, or a gradient whose square would overflow --
//! minimizes nothing: the sums wait for the next row that teaches, with
//! the decay the clock owes them, so the fit read on every row between,
//! and that row's own prediction, is the one the last row that taught
//! left. That row ages the sums by the whole clock since and learns.
//! Because `zz` and `d` age together, the intercept (and any unpenalized
//! slope) stands across a gap rather than collapsing toward zero, and even
//! after a gap that empties the sums the next step is at most `alpha` from
//! the fit held before the gap; an explicit `l1` or `l2` on the slopes still
//! weighs at its fixed mass against the aged sums.
//! A row of weight 0 is clock alone, as in every model (hard rule 9), and
//! a null target is a weight of 0 for its target. Waiting, a gap of any
//! length cannot take the sums into the subnormal range. Without a half-life
//! the model with `fit_intercept = false` (or `l1 = l2 = 0`) is river's to
//! the bit, and Vowpal Wabbit's to its single precision.
//!
//! **Row weights** (docs/PLAN.md tasks 151 and 788). The gradient is
//! `(p − y)·z·w/u`, an importance weight as Vowpal Wabbit's read in the
//! stream's own unit,
//!
//! ```text
//! u = Σ λ^a w / Σ λ^a          over the rows that taught the target, the row in
//! ```
//!
//! the rows' decayed mean weight ([`crate::own_size`]): 1 to the bit at
//! weights of 0 and 1, `c` at weights all `c`. `beta/alpha`, `l1` and `l2` are a prior of fixed mass against
//! evidence that grows with the rows, so they are worth the same number of
//! rows at weights times any constant, and the fit is the same (times a
//! power of two, to the bit). Read in the weight's own units, as it was,
//! weights times `1e-3` made every gradient a thousandth, AdaGrad's
//! normalised step much the same but the prior a thousand times the rows'
//! worth. Under a half-life the effective slope penalty is `l1 / W` for the
//! rows' weight `W` the window holds, in those rows. The first row is the
//! stream's own size whatever its weight; a row far heavier than the rest
//! makes the rest light beside it until it fades. The mean-scale sparse
//! fit is `lasso`.
//!
//! **No centring without `standardize`** (docs/PLAN.md task 215). With
//! `standardize = false`, a coefficient's error reaches the prediction
//! multiplied by the feature, so a feature at a level `L` costs the squared
//! loss about `0.0129·L` of error on the stream of `tests/held_values.rs`
//! (12.9 at ±1e3, 1.29e6 at 1e8, 0.23 at 0.5).
//!
//! **`standardize`** (on by default from the bank; docs/PLAN.md task 569,
//! review 2026-12-11 GLM-01). `l1` zeroes a coefficient in the units it is
//! learned in, and AdaGrad's rate is not invariant to a feature's scale, so
//! on the features as they stand a feature measured in thousandths has
//! gradients a thousandth the size and never clears an `l1` that a feature
//! in thousands clears with noise alone. Under `standardize` the recursion
//! above runs unchanged on `z = [1, z_1, ..]`, `z_i = (x_i − m_i)/s_i`
//! (without an intercept `x_i/s_i`, `s_i` the root of the raw second
//! moment), the moments being `sgd`'s scaler's: the features' EW moments on
//! the model's clock with the row admitted, at one row's weight of the
//! stream (the scaler's weight over its weighted rows), the history keeping
//! at least `n/(n + 1)` of one row's weight into it, `n` Kish's count
//! ([`crate::Warmup::read_in_moments`], [`crate::SgdCfg::standardize`]). So
//! `l1`, `l2`, `alpha` and `beta` act on every feature in units of its
//! spread, and a coefficient is zeroed when its evidence in those units is
//! below `l1`. The fit is held in the standardized coordinates for good:
//! FTRL's weights are a closed form of its sums `z` and `n`, recomputed
//! from them every row, with no iterate of their own to map into the
//! caller's units as `sgd` and `pa` map theirs once their scaler has warmed
//! up. (`l1` alone would not stop it: `sgd`'s `l1`, held in the caller's
//! units, acts on the standardized slope `s_i·b_i` through the row's map.)
//! `coefficients()` reads it out with the moments as they stand,
//! `b_i = β_i/s_i` and `b_0 = β_0 − Σ m_i b_i`, so a slope `l1` zeroes is 0
//! in either. The cost is the one `sgd` paid before its fit was held: under
//! a finite half-life the moments wander, and a prediction moves with them
//! though no step was taken (248 noise variances of out-of-sample error at
//! R² 0.99998 and a half-life of 50, against 0.010 unstandardized), and a
//! row that teaches a target nothing still reads the moments as they now
//! stand. Without decay the moments settle and the
//! fit is plain FTRL on the standardized features
//! (`ftrl/standardize_tests.rs` holds it to that, standardized longhand).
//!
//! `pred` is the probability computed from the state *before* the update, so it
//! is out-of-sample like every other model; `resid = y - p`.
//!
//! Bank defaults: `alpha = 0.1`, `beta = 1.0`, `l1 = 0.0`, `l2 = 0.0`,
//! `standardize = true`.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::sgd::{standardized, unscale_in_place, unscaled};
use crate::{Decay, EwDiag, Warmup};

/// Which loss the FTRL updates follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FtrlLoss {
    /// Binary targets; `pred` is a probability in [0, 1].
    #[default]
    Logistic,
    /// Continuous targets; `pred` is the linear prediction.
    Squared,
}

/// Default per-coordinate step cap `|Δb_i|` for decayed logistic FTRL
/// (review 2026-12-11, GLF-01): Fisher-information normalization `p(1-p)z²`
/// removes label-correlation bias on rare events, and this cap bounds a single
/// rare-event or post-reversal step without clipping normal updates.
pub const DEFAULT_FTRL_MAX_STEP: f64 = 1.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FtrlCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// Learning-rate scale.
    pub alpha: f64,
    /// Learning-rate smoothing.
    pub beta: f64,
    pub l1: f64,
    pub l2: f64,
    pub min_weight: f64,
    /// A target that is not 0 or 1 is not learned from, where the default
    /// clamps it into [0, 1]. Logistic only. The bank never hands the model
    /// such a row: it refuses the chunk, naming the row (review 2026-09-12,
    /// S31).
    pub strict_binary: bool,
    /// Logistic (default) or squared loss.
    #[serde(default)]
    pub loss: FtrlLoss,
    /// Run FTRL on the features standardized against their own running
    /// moments, `sgd`'s scaler with the row admitted (the module docs,
    /// *Standardize*), so that `l1`, `l2`, `alpha` and `beta` act on every
    /// feature in units of its spread; under the squared loss, also scales the
    /// target by its running EW spread `s_y` so `alpha` is dimensionless in
    /// target standard deviations. Off by default. Written only when on, so a
    /// state without it keeps its bytes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub standardize: bool,
    /// Per-coordinate step limit `|Δb_i|` in working coordinates (standardized
    /// coordinates when `standardize` is on). `None` uses the default:
    /// [`DEFAULT_FTRL_MAX_STEP`] (1.0) under decayed logistic loss and
    /// unbounded (`inf`) elsewhere. `Some(f64::INFINITY)` disables the cap.
    /// Written only when explicitly set.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub max_step: Option<f64>,
}

impl FtrlCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("ftrl: {e}")));
        no.take(crate::model::check_dims(
            "ftrl",
            self.n_features,
            self.n_targets,
        ));
        // NaN compares false both ways, so each check says what it accepts;
        // all four took NaN, and every coefficient was NaN from the first
        // row (review 2026-09-12, S32).
        if self.alpha <= 0.0 || self.alpha.is_nan() {
            no.refuse(format!(
                "ftrl: alpha must be above 0, but it is {}. Set alpha to a positive learning \
                 rate, such as the default 0.1.",
                self.alpha
            ));
        }
        for (key, v, zero) in [
            ("beta", self.beta, "for no smoothing of the step"),
            ("l1", self.l1, "for no L1 penalty"),
            ("l2", self.l2, "for no L2 penalty"),
        ] {
            if v < 0.0 || v.is_nan() {
                no.refuse(format!(
                    "ftrl: {key} must be at least 0, but it is {v}. Set {key} to 0 {zero}, or \
                     to a positive value."
                ));
            }
        }
        if self.strict_binary && self.loss == FtrlLoss::Squared {
            no.refuse(
                "ftrl: strict_binary checks the targets of the logistic loss, but loss is \
                 \"squared\". Set loss=\"logistic\", or leave strict_binary out.",
            );
        }
        if let Some(c) = self.max_step
            && (c.is_nan() || c <= 0.0)
        {
            no.refuse(format!(
                "ftrl: max_step must be above 0, but it is {c}. Set max_step to a positive \
                 per-coordinate step limit, such as 1, or to inf for no cap."
            ));
        }
        no.finish()
    }
}

#[inline]
fn sigmoid(v: f64) -> f64 {
    // Numerically stable both ways.
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
    }
}

/// Logistic prediction from a linear predictor `eta`, clamped to `±ETA_CLIP`
/// (`±30`) so separable windows never saturate the sigmoid to exact `0.0` or
/// `1.0` and gradients / Fisher information remain strictly positive (GLF-02).
#[inline]
fn logistic_prob(eta: f64) -> f64 {
    sigmoid(eta.clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ftrl {
    cfg: FtrlCfg,
    /// Per target: squared-gradient accumulators and the FTRL `z` state.
    n: Vec<Vec<f64>>,
    zz: Vec<Vec<f64>>,
    /// Per target: the discounted sum of the proximal steps `s_i`, the rate's
    /// term under a half-life, where `sqrt(n)/alpha` is without one (C24).
    #[serde(default)]
    prox: Vec<Vec<f64>>,
    w_sum: f64,
    /// Per target, the weight of the rows that carried it, decayed: what its
    /// `min_weight` is checked against (hard rule 8, docs/PLAN.md task 115
    /// (d)). `w_sum` stood in for it, so ten rows with a null target met
    /// `min_weight = 10` with every coefficient at zero and `pred = 0.5`
    /// (review 2026-09-12, S31). A row that taught it nothing does not
    /// count: a label `strict_binary` refuses, and a row whose gradient
    /// would overflow, which is skipped (review 2026-10-05, CC3).
    w_target: Vec<f64>,
    /// Per target, the decay the clock has run since the last row that
    /// taught it, not yet applied to its sums: they stay as that row left
    /// them, so the fit read from them is that row's exactly, and a long gap
    /// cannot run them into the subnormal range (the module docs).
    pending: Vec<f64>,
    #[serde(skip)]
    zbuf: Vec<f64>,
    #[serde(skip)]
    coef: Vec<f64>,
    /// The raw row `[1, x]` the scaler learns, under `standardize`.
    #[serde(skip)]
    rawbuf: Vec<f64>,
    /// Running feature means and variances, exactly when `standardize` is
    /// on (docs/PLAN.md task 569). Skipped when absent, as `warmup` is, so a
    /// state without a scaler keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scaler: Option<EwDiag>,
    /// The scaler's unit of weight, one row's of the stream, and Kish's
    /// count of the rows it has learned ([`Warmup::read_in_moments`]).
    /// Default, and not written, without a scaler.
    #[serde(default, skip_serializing_if = "no_warmup")]
    warmup: Warmup,
    /// Per target, `[mean, var]` (or `[0, mean_sq]` when `fit_intercept = false`)
    /// for squared loss with `standardize = true`, so `alpha` acts in units of
    /// the target's spread `s_y = sqrt(var)` (GLF-05). Empty for logistic loss,
    /// `standardize = false`, or legacy schema-73 states (which continue in raw
    /// target units without reinterpreting saved sums).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    y_spread: Vec<[f64; 2]>,
    /// Transient 4-slot branchless cache for `cfg.decay.factor(d_clock)`:
    /// skipped in state and ignored in `PartialEq`.
    #[serde(skip)]
    decay_cache: crate::shrink::ExpCache,
    /// Per target, `Σw²` of the rows that taught it, aged as `w_target`
    /// by the square of the decay: kept while the default `min_weight`
    /// floor reads Kish's size `w_target² / Σw²`
    /// ([`OnlineModel::min_weight_kish`]), and empty, and not written,
    /// while the floor reads the weight (schema 75).
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the weights' own size `u` ([`crate::own_size`]) over the
    /// rows that taught it, aged as `w_target` is: the gradient reads a
    /// row's weight over it, `(p − y)·z·w/u`. Empty, and not written, while
    /// every one is 1, as at weights of 0 and 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
}

fn no_warmup(w: &Warmup) -> bool {
    *w == Warmup::default()
}

thread_local! {
    /// `predict`'s standardized row, as `sgd`'s.
    static PREDICT_Z: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The penalties as the weights read them ([`Ftrl::penalties`]): under a
/// half-life `beta/alpha` lives in `prox` and ages with the sums, so only
/// `l1` and `l2` enter the slopes; without decay `beta` enters river's
/// `(beta + sqrt(n)) / alpha`.
#[derive(Clone, Copy)]
struct Penalties {
    forgets: bool,
    l1: f64,
    beta: f64,
    l2: f64,
}

impl Ftrl {
    pub fn new(cfg: FtrlCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let m = cfg.n_targets;
        let forgets = match cfg.decay {
            Decay::Halflife(h) => h.is_finite(),
            Decay::Lam(l) => l != 1.0,
        };
        // Round 0's proximal weight `beta / alpha` enters the discounted
        // proximal sum under decay so it ages with the data rather than
        // acting as a permanent ridge toward 0 (review 2026-12-11, GLM-01).
        let init_prox = if forgets { cfg.beta / cfg.alpha } else { 0.0 };
        let y_spread = if cfg.standardize && cfg.loss == FtrlLoss::Squared {
            vec![[0.0, 0.0]; m]
        } else {
            Vec::new()
        };
        Ok(Self {
            n: vec![vec![0.0; k]; m],
            zz: vec![vec![0.0; k]; m],
            prox: vec![vec![init_prox; k]; m],
            w_sum: 0.0,
            w_target: vec![0.0; m],
            pending: vec![1.0; m],
            zbuf: vec![0.0; k],
            coef: vec![0.0; k],
            rawbuf: vec![0.0; k],
            scaler: cfg.standardize.then(|| EwDiag::new(k)),
            warmup: Warmup::default(),
            y_spread,
            decay_cache: crate::shrink::ExpCache::default(),
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &FtrlCfg {
        &self.cfg
    }

    /// Effective per-coordinate step limit for this configuration: explicit
    /// `max_step` when set, [`DEFAULT_FTRL_MAX_STEP`] (1.0) under decayed
    /// logistic loss, and `inf` elsewhere.
    #[inline]
    pub fn effective_max_step(&self) -> f64 {
        match self.cfg.max_step {
            Some(c) => c,
            None if self.cfg.loss == FtrlLoss::Logistic && self.forgets() => DEFAULT_FTRL_MAX_STEP,
            None => f64::INFINITY,
        }
    }

    /// Whether squared-loss updates and predictions operate in units of the
    /// target's running EW spread `s_y` (GLF-05).
    #[inline]
    fn scales_y(&self) -> bool {
        !self.y_spread.is_empty()
    }

    /// Target `j`'s `(mean, sd)` for target scaling (`mean = 0` without an
    /// intercept; `sd = 0` before a spread exists).
    #[inline]
    fn target_scale(&self, j: usize) -> (f64, f64) {
        let [my, vy] = self.y_spread[j];
        let sy = if vy > 0.0 && vy.is_finite() {
            vy.sqrt()
        } else {
            0.0
        };
        (if self.cfg.fit_intercept { my } else { 0.0 }, sy)
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Target `j`'s weights' own size `u` ([`crate::own_size`]): the
    /// gradient reads a row's weight over it. 1 at weights of 0 and 1.
    pub fn own_size(&self, j: usize) -> f64 {
        crate::own_size::of(&self.own_size, j)
    }

    /// Per target, the weight of the rows that carried it: what its
    /// `min_weight` is checked against.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// Proximal weights implied by the current FTRL state, per target, in
    /// the caller's units: under `standardize` the weights in the
    /// standardized coordinates read out with the moments as they stand,
    /// each slope over its feature's scale and the intercept absorbing the
    /// means, as `sgd`'s are while its scaler warms up. Under squared loss
    /// with `standardize`, also maps out of target spread `s_y` units. A slope
    /// `l1` zeroes is 0 in either.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let pen = self.penalties();
        let scales_y = self.scales_y();
        let beta: Vec<Vec<f64>> = (0..self.cfg.n_targets)
            .map(|j| {
                let mut row: Vec<f64> = (0..self.cfg.k_total())
                    .map(|i| self.weight(pen, j, i))
                    .collect();
                if scales_y {
                    let (my, sy) = self.target_scale(j);
                    for v in &mut row {
                        *v *= sy;
                    }
                    if self.cfg.fit_intercept && !row.is_empty() {
                        row[0] += my;
                    }
                }
                row
            })
            .collect();
        match &self.scaler {
            Some(sc) => unscaled(&beta, sc, self.cfg.fit_intercept),
            None => beta,
        }
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated: `false`, and `dst` untouched, where there is no row `j`
    /// or it is not `dst`'s length. The same numbers, to the bit.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        let k = self.cfg.k_total();
        let width = self.scaler.as_ref().map_or(k, EwDiag::k);
        if j >= self.cfg.n_targets || width != dst.len() || k < width {
            return false;
        }
        let pen = self.penalties();
        for (i, d) in dst.iter_mut().enumerate() {
            *d = self.weight(pen, j, i);
        }
        if self.scales_y() {
            let (my, sy) = self.target_scale(j);
            for d in dst.iter_mut() {
                *d *= sy;
            }
            if self.cfg.fit_intercept && !dst.is_empty() {
                dst[0] += my;
            }
        }
        if let Some(sc) = &self.scaler {
            unscale_in_place(dst, sc, self.cfg.fit_intercept);
        }
        true
    }

    #[inline]
    fn weight(&self, pen: Penalties, j: usize, i: usize) -> f64 {
        let is_intercept = self.cfg.fit_intercept && i == 0;
        self.weight_of(
            pen,
            self.zz[j][i],
            self.n[j][i],
            self.prox[j][i],
            is_intercept,
        )
    }

    /// The penalties as the weights read them, taken once for all of a
    /// row's coordinates.
    fn penalties(&self) -> Penalties {
        Penalties {
            forgets: self.forgets(),
            l1: self.cfg.l1,
            beta: self.cfg.beta,
            l2: self.cfg.l2,
        }
    }

    /// Whether the sums decay at all. Without a half-life the rate is river's
    /// `(beta + sqrt(n))/alpha`, computed as river computes it.
    fn forgets(&self) -> bool {
        match self.cfg.decay {
            Decay::Halflife(h) => h.is_finite(),
            Decay::Lam(l) => l != 1.0,
        }
    }

    /// The proximal weight for one coordinate's `(z, n, d)` -- the closed
    /// form of the FTRL-Proximal update, shared by `step` and `predict`.
    /// Under a half-life the rate's term is `d`, the discounted sum of the
    /// round-0 `beta/alpha` and the proximal steps `s_i`; without one it is
    /// `(beta + sqrt(n))/alpha`, which `d` telescopes to, and the penalties
    /// are river's (review 2026-09-12, C24; review 2026-12-11, GLM-01).
    /// The intercept is excluded from `l1` and `l2` at every half-life.
    fn weight_of(&self, pen: Penalties, zz: f64, n: f64, prox: f64, is_intercept: bool) -> f64 {
        let (l1, l2) = if is_intercept {
            (0.0, 0.0)
        } else {
            (pen.l1, pen.l2)
        };
        if pen.forgets {
            if zz.abs() <= l1 {
                return 0.0;
            }
            let sgn = if zz < 0.0 { -1.0 } else { 1.0 };
            let rate = prox + l2;
            // No evidence and no prior left -- a total gap takes both to 0 --
            // is no fit, not 0/0.
            return if rate > 0.0 {
                -(zz - sgn * l1) / rate
            } else {
                0.0
            };
        }
        if zz.abs() <= l1 {
            0.0
        } else {
            // Never zero here: `|zz| > l1 >= 0`, or `zz` is NaN, so `< 0` and
            // `<= 0` agree (scripts/mutants_equivalent/).
            let sgn = if zz < 0.0 { -1.0 } else { 1.0 };
            let rate = (pen.beta + n.sqrt()) / self.cfg.alpha + l2;
            // No evidence and no prior -- `beta = l2 = 0` and a gradient
            // whose square underflowed, which moves `z` and not `n` -- is
            // no fit, as under a half-life above: `-z / 0` was an infinite
            // weight, and every row after it skipped (review 2026-10-05,
            // CC2).
            if rate > 0.0 {
                -(zz - sgn * l1) / rate
            } else {
                0.0
            }
        }
    }

    fn ensure_buffers(&mut self) {
        let k = self.cfg.k_total();
        if self.zbuf.len() != k {
            self.zbuf = vec![0.0; k];
            self.coef = vec![0.0; k];
        }
        if self.scaler.is_some() && self.rawbuf.len() != k {
            self.rawbuf = vec![0.0; k];
        }
    }

    /// Learn target `j` from the row in `zbuf`, its prediction `p` read
    /// with the weights in `coef`, and say whether the row taught it. A row
    /// that teaches nothing -- the target absent, a weight of 0, a label
    /// `strict_binary` refuses, or a gradient whose square would overflow
    /// -- touches none of the target's state: its sums keep the decay they
    /// are owed, so the fit does not move (the module docs). The overflow
    /// skip came after the owed decay, which had moved as though the row
    /// taught, and the next prediction moved 2.2% (review 2026-10-05, CC3).
    fn teach(
        &mut self,
        j: usize,
        p: f64,
        y: Option<f64>,
        lam: f64,
        weight: f64,
        step_w: f64,
    ) -> bool {
        let Some(yj) = y else { return false };
        if weight <= 0.0 {
            return false;
        }
        let yb = match self.cfg.loss {
            FtrlLoss::Squared => yj,
            FtrlLoss::Logistic if self.cfg.strict_binary => {
                if yj != 0.0 && yj != 1.0 {
                    return false; // caller asked for strictness: skip, do not learn
                }
                yj
            }
            FtrlLoss::Logistic => yj.clamp(0.0, 1.0),
        };
        // Under squared loss with `standardize`, track target EW mean and spread
        // `s_y` so `alpha` acts in dimensionless target standard deviations
        // (GLF-05). Compute speculatively so an overflow skip below leaves the
        // target spread untouched.
        let mut next_y_spread: Option<[f64; 2]> = None;
        let err = if self.scales_y() {
            let [my, vy] = self.y_spread[j];
            // Forget history whose share is subnormal (`< f64::MIN_POSITIVE`),
            // matching `sgd::scaler_decay`: a subnormal share leaves `s_y` near
            // `1e-161` whose squared residual overflows `f64` across a 1074-HL gap.
            let w_prev_raw = lam * self.w_target[j];
            let w_prev =
                if w_prev_raw > 0.0 && w_prev_raw / (w_prev_raw + weight) >= f64::MIN_POSITIVE {
                    w_prev_raw
                } else {
                    0.0
                };
            let w_new = w_prev + weight;
            let (new_my, new_vy) = if self.cfg.fit_intercept {
                if w_prev <= 0.0 {
                    (yb, 0.0)
                } else {
                    let a = w_prev / w_new;
                    let b = weight / w_new;
                    let d = yb - my;
                    let v = (a * vy + a * b * d * d).max(0.0);
                    (my + b * d, v)
                }
            } else if w_prev <= 0.0 {
                (0.0, yb * yb)
            } else {
                let a = w_prev / w_new;
                let b = weight / w_new;
                (0.0, (a * vy + b * yb * yb).max(0.0))
            };
            if !(new_my.is_finite() && new_vy.is_finite()) {
                return false;
            }
            let sy_new = new_vy.sqrt();
            if !(sy_new > 0.0 && sy_new.is_finite()) {
                // First row with intercept or constant target: target mean is
                // learned cleanly without poisoning `n` by an unscaled error.
                self.y_spread[j] = [new_my, new_vy];
                return true;
            }
            next_y_spread = Some([new_my, new_vy]);
            (p - yb) / sy_new
        } else {
            p - yb
        };
        // The gradient reads the row's weight in the stream's own unit,
        // `w/u` (the module docs, *Row weights*); the target's spread above
        // reads it as a share of the weights, free of their unit already.
        let weight = step_w;
        // `n_i += ...` never decays an `inf` away, so a row whose increment
        // would overflow (a feature at the input bound with a comparable weight
        // or, under the squared loss, a comparable error) is skipped rather
        // than learned from (docs/IMPROVEMENTS.md C2, REG-9).
        let (z_max, n_max) = ftrl_max_abs_n(&self.zbuf, &self.n[j]);
        let owed = self.pending[j];
        let owed_sq = owed * owed;
        let use_fisher = self.cfg.loss == FtrlLoss::Logistic && self.forgets();
        let fisher_var = p * (1.0 - p);
        let (g_max, n_add_max) = if use_fisher {
            let zw_max = z_max * weight;
            (err.abs() * zw_max, fisher_var * zw_max * zw_max)
        } else {
            let gm = err.abs() * z_max * weight;
            (gm, gm * gm)
        };
        let n_bound = n_max * owed_sq + n_add_max;
        // A square past the largest double leaves the bound infinite, and
        // a NaN fails the test too.
        if !g_max.is_finite() || !(n_bound.sqrt() / self.cfg.alpha).is_finite() {
            return false;
        }
        if let Some(ys) = next_y_spread {
            self.y_spread[j] = ys;
        }
        let k = self.cfg.k_total();
        let alpha = self.cfg.alpha;
        let beta = self.cfg.beta;
        let l2 = self.cfg.l2;
        let forgets = self.forgets();
        let fit_intercept = self.cfg.fit_intercept;
        let max_step = self.effective_max_step();
        let apply_owed = owed != 1.0;
        if apply_owed {
            self.pending[j] = 1.0;
        }
        let zbuf = &self.zbuf[..k];
        let coef = &self.coef[..k];
        let n_j = &mut self.n[j][..k];
        let zz_j = &mut self.zz[j][..k];
        let prox_j = &mut self.prox[j][..k];
        if use_fisher {
            // Decayed logistic loss: normalize by predictable Fisher
            // information `p(1 - p) * (z * w)²` so rare events are not biased
            // low by label correlation in `n`, with per-coordinate step limit
            // `max_step` bounding rare-event / post-reversal jumps (GLF-01).
            let off = usize::from(fit_intercept);
            if off == 1 {
                let n_old = if apply_owed { n_j[0] * owed_sq } else { n_j[0] };
                let zz_old = if apply_owed { zz_j[0] * owed } else { zz_j[0] };
                let pr_old = if apply_owed {
                    prox_j[0] * owed
                } else {
                    prox_j[0]
                };
                let zw = zbuf[0] * weight;
                let g_raw = err * zw;
                let n_new = n_old + fisher_var * (zw * zw);
                let s = (n_new.sqrt() - n_old.sqrt()) / alpha;
                let pr_new = pr_old + s;
                let g = if max_step.is_finite() {
                    let g_cap = max_step * pr_new;
                    g_raw.clamp(-g_cap, g_cap)
                } else {
                    g_raw
                };
                zz_j[0] = zz_old + (g - s * coef[0]);
                n_j[0] = n_new;
                prox_j[0] = pr_new;
            }
            if k > off {
                let lanes = FtrlTeachFisherLanes {
                    err,
                    weight,
                    fisher_var,
                    alpha,
                    l2,
                    max_step,
                    owed,
                    owed_sq,
                    apply_owed,
                    zbuf: &zbuf[off..],
                    coef: &coef[off..],
                    n: &mut n_j[off..],
                    zz: &mut zz_j[off..],
                    prox: &mut prox_j[off..],
                };
                #[cfg(target_arch = "x86_64")]
                if k - off >= 8
                    && let Some(simd) = crate::sgd::x86_v3()
                {
                    pulp::Simd::vectorize(simd, lanes);
                    return true;
                }
                #[cfg(target_arch = "aarch64")]
                if k - off >= 8
                    && let Some(simd) = crate::shrink::aarch64_neon()
                {
                    pulp::Simd::vectorize(simd, lanes);
                    return true;
                }
                pulp::Simd::vectorize(pulp::Scalar::new(), lanes);
            }
            return true;
        }
        if max_step.is_finite() {
            // Explicit finite `max_step` on AdaGrad path (squared loss or no decay):
            // intercept (`l2 = 0`) followed by SIMD-vectorized slopes (`off..k`).
            let off = usize::from(fit_intercept);
            if off == 1 {
                let n_old = if apply_owed { n_j[0] * owed_sq } else { n_j[0] };
                let zz_old = if apply_owed { zz_j[0] * owed } else { zz_j[0] };
                let pr_old = if apply_owed {
                    prox_j[0] * owed
                } else {
                    prox_j[0]
                };
                let g_raw = err * zbuf[0] * weight;
                let n_new = n_old + g_raw * g_raw;
                let sqrt_new = n_new.sqrt();
                let s = (sqrt_new - n_old.sqrt()) / alpha;
                let pr_new = pr_old + s;
                let rate_new = if forgets {
                    pr_new
                } else {
                    (beta + sqrt_new) / alpha
                };
                let g_cap = max_step * rate_new;
                let g = g_raw.clamp(-g_cap, g_cap);
                zz_j[0] = zz_old + (g - s * coef[0]);
                n_j[0] = n_new;
                prox_j[0] = pr_new;
            }
            if k > off {
                let lanes = FtrlTeachCappedLanes {
                    err,
                    weight,
                    alpha,
                    beta,
                    l2,
                    max_step,
                    owed,
                    owed_sq,
                    apply_owed,
                    forgets,
                    zbuf: &zbuf[off..],
                    coef: &coef[off..],
                    n: &mut n_j[off..],
                    zz: &mut zz_j[off..],
                    prox: &mut prox_j[off..],
                };
                #[cfg(target_arch = "x86_64")]
                if k - off >= 8
                    && let Some(simd) = crate::sgd::x86_v3()
                {
                    pulp::Simd::vectorize(simd, lanes);
                    return true;
                }
                #[cfg(target_arch = "aarch64")]
                if k - off >= 8
                    && let Some(simd) = crate::shrink::aarch64_neon()
                {
                    pulp::Simd::vectorize(simd, lanes);
                    return true;
                }
                pulp::Simd::vectorize(pulp::Scalar::new(), lanes);
            }
            return true;
        }
        let lanes = FtrlTeachLanes {
            err,
            weight,
            alpha,
            owed,
            owed_sq,
            apply_owed,
            zbuf,
            coef,
            n: n_j,
            zz: zz_j,
            prox: prox_j,
        };
        #[cfg(target_arch = "x86_64")]
        if k >= 8
            && let Some(simd) = crate::sgd::x86_v3()
        {
            pulp::Simd::vectorize(simd, lanes);
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if k >= 8
            && let Some(simd) = crate::shrink::aarch64_neon()
        {
            pulp::Simd::vectorize(simd, lanes);
            return true;
        }
        pulp::Simd::vectorize(pulp::Scalar::new(), lanes);
        true
    }
}

/// The kernels [`count_lanes`] counts.
#[cfg(test)]
const LANE_KERNELS: usize = 5;

#[cfg(test)]
thread_local! {
    /// The calls this thread made of each kernel across vector lanes: the
    /// teach kernels (Fisher, capped, plain), the maximum's and the weights'.
    /// Their scalar twins give the same bits, so only the count shows which
    /// ran.
    static LANE_CALLS: std::cell::Cell<[usize; LANE_KERNELS]> =
        const { std::cell::Cell::new([0; LANE_KERNELS]) };
}

/// Count a call of kernel `i` where `S` has lanes.
#[cfg(test)]
fn count_lanes<S: pulp::Simd>(i: usize) {
    if !S::IS_SCALAR {
        LANE_CALLS.with(|c| {
            let mut calls = c.get();
            calls[i] += 1;
            c.set(calls);
        });
    }
}

/// Fused owed-decay + Fisher-information FTRL-Proximal coordinate update kernel
/// for decayed logistic slopes, executing every IEEE-754 operation unfused in
/// exact scalar order.
struct FtrlTeachFisherLanes<'a> {
    err: f64,
    weight: f64,
    fisher_var: f64,
    alpha: f64,
    l2: f64,
    max_step: f64,
    owed: f64,
    owed_sq: f64,
    apply_owed: bool,
    zbuf: &'a [f64],
    coef: &'a [f64],
    n: &'a mut [f64],
    zz: &'a mut [f64],
    prox: &'a mut [f64],
}

impl pulp::WithSimd for FtrlTeachFisherLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            err,
            weight,
            fisher_var,
            alpha,
            l2,
            max_step,
            owed,
            owed_sq,
            apply_owed,
            zbuf,
            coef,
            n,
            zz,
            prox,
        } = self;
        #[cfg(test)]
        count_lanes::<S>(0);
        let (zv, zt) = S::as_simd_f64s(zbuf);
        let (cv, ct) = S::as_simd_f64s(coef);
        let (nv, nt) = S::as_mut_simd_f64s(n);
        let (zzv, zzt) = S::as_mut_simd_f64s(zz);
        let (pv, pt) = S::as_mut_simd_f64s(prox);
        let verr = simd.splat_f64s(err);
        let vw = simd.splat_f64s(weight);
        let vfv = simd.splat_f64s(fisher_var);
        let valpha = simd.splat_f64s(alpha);
        let capped = max_step.is_finite();
        let unit_cap = capped && max_step == 1.0 && l2 == 0.0;
        let unit_w = weight == 1.0;
        let vl2 = simd.splat_f64s(l2);
        let vcap = simd.splat_f64s(max_step);
        let vzero = simd.splat_f64s(0.0);
        let v_owed = simd.splat_f64s(owed);
        let v_owed_sq = simd.splat_f64s(owed_sq);
        macro_rules! run_lanes {
            ($apply:expr, $unit_w:expr, $cap_mode:tt) => {{
                for i in 0..zv.len() {
                    let (n_old, zz_old, pr_old) = if $apply {
                        (
                            simd.mul_f64s(nv[i], v_owed_sq),
                            simd.mul_f64s(zzv[i], v_owed),
                            simd.mul_f64s(pv[i], v_owed),
                        )
                    } else {
                        (nv[i], zzv[i], pv[i])
                    };
                    let zw = if $unit_w {
                        zv[i]
                    } else {
                        simd.mul_f64s(zv[i], vw)
                    };
                    let g_raw = simd.mul_f64s(verr, zw);
                    let info = simd.mul_f64s(vfv, simd.mul_f64s(zw, zw));
                    let n_new = simd.add_f64s(n_old, info);
                    let s = simd.div_f64s(
                        simd.sub_f64s(simd.sqrt_f64s(n_new), simd.sqrt_f64s(n_old)),
                        valpha,
                    );
                    let pr_new = simd.add_f64s(pr_old, s);
                    let g = match $cap_mode {
                        0 => g_raw,
                        1 => {
                            let neg_cap = simd.sub_f64s(vzero, pr_new);
                            simd.min_f64s(simd.max_f64s(g_raw, neg_cap), pr_new)
                        }
                        _ => {
                            let g_cap = simd.mul_f64s(vcap, simd.add_f64s(pr_new, vl2));
                            let neg_cap = simd.sub_f64s(vzero, g_cap);
                            simd.min_f64s(simd.max_f64s(g_raw, neg_cap), g_cap)
                        }
                    };
                    zzv[i] = simd.add_f64s(zz_old, simd.sub_f64s(g, simd.mul_f64s(s, cv[i])));
                    nv[i] = n_new;
                    pv[i] = pr_new;
                }
                for i in 0..zt.len() {
                    let (n_old, zz_old, pr_old) = if $apply {
                        (nt[i] * owed_sq, zzt[i] * owed, pt[i] * owed)
                    } else {
                        (nt[i], zzt[i], pt[i])
                    };
                    let zw = if $unit_w { zt[i] } else { zt[i] * weight };
                    let g_raw = err * zw;
                    let n_new = n_old + fisher_var * (zw * zw);
                    let s = (n_new.sqrt() - n_old.sqrt()) / alpha;
                    let pr_new = pr_old + s;
                    let g = match $cap_mode {
                        0 => g_raw,
                        1 => g_raw.clamp(-pr_new, pr_new),
                        _ => {
                            let g_cap = max_step * (pr_new + l2);
                            g_raw.clamp(-g_cap, g_cap)
                        }
                    };
                    zzt[i] = zz_old + (g - s * ct[i]);
                    nt[i] = n_new;
                    pt[i] = pr_new;
                }
            }};
        }
        match (apply_owed, unit_w, capped, unit_cap) {
            (true, true, true, true) => run_lanes!(true, true, 1),
            (false, true, true, true) => run_lanes!(false, true, 1),
            (true, false, true, true) => run_lanes!(true, false, 1),
            (false, false, true, true) => run_lanes!(false, false, 1),
            (true, _, true, false) => run_lanes!(true, false, 2),
            (false, _, true, false) => run_lanes!(false, false, 2),
            (true, _, false, _) => run_lanes!(true, false, 0),
            (false, _, false, _) => run_lanes!(false, false, 0),
        }
    }
}

/// Fused owed-decay + finite-`max_step` AdaGrad FTRL-Proximal coordinate update
/// kernel for slopes (`off..k`), executing every IEEE-754 operation unfused in
/// exact scalar order.
struct FtrlTeachCappedLanes<'a> {
    err: f64,
    weight: f64,
    alpha: f64,
    beta: f64,
    l2: f64,
    max_step: f64,
    owed: f64,
    owed_sq: f64,
    apply_owed: bool,
    forgets: bool,
    zbuf: &'a [f64],
    coef: &'a [f64],
    n: &'a mut [f64],
    zz: &'a mut [f64],
    prox: &'a mut [f64],
}

impl pulp::WithSimd for FtrlTeachCappedLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            err,
            weight,
            alpha,
            beta,
            l2,
            max_step,
            owed,
            owed_sq,
            apply_owed,
            forgets,
            zbuf,
            coef,
            n,
            zz,
            prox,
        } = self;
        #[cfg(test)]
        count_lanes::<S>(1);
        let (zv, zt) = S::as_simd_f64s(zbuf);
        let (cv, ct) = S::as_simd_f64s(coef);
        let (nv, nt) = S::as_mut_simd_f64s(n);
        let (zzv, zzt) = S::as_mut_simd_f64s(zz);
        let (pv, pt) = S::as_mut_simd_f64s(prox);
        let verr = simd.splat_f64s(err);
        let vw = simd.splat_f64s(weight);
        let valpha = simd.splat_f64s(alpha);
        let vbeta = simd.splat_f64s(beta);
        let vl2 = simd.splat_f64s(l2);
        let vcap = simd.splat_f64s(max_step);
        let vzero = simd.splat_f64s(0.0);
        let v_owed = simd.splat_f64s(owed);
        let v_owed_sq = simd.splat_f64s(owed_sq);
        let unit_w = weight == 1.0;
        let unit_forgets_cap = forgets && max_step == 1.0 && l2 == 0.0;
        macro_rules! run_capped {
            ($apply:expr, $unit_w:expr, $mode:tt) => {{
                for i in 0..zv.len() {
                    let (n_old, zz_old, pr_old) = if $apply {
                        (
                            simd.mul_f64s(nv[i], v_owed_sq),
                            simd.mul_f64s(zzv[i], v_owed),
                            simd.mul_f64s(pv[i], v_owed),
                        )
                    } else {
                        (nv[i], zzv[i], pv[i])
                    };
                    let ez = simd.mul_f64s(verr, zv[i]);
                    let g_raw = if $unit_w { ez } else { simd.mul_f64s(ez, vw) };
                    let n_new = simd.add_f64s(n_old, simd.mul_f64s(g_raw, g_raw));
                    let sqrt_new = simd.sqrt_f64s(n_new);
                    let s = simd.div_f64s(simd.sub_f64s(sqrt_new, simd.sqrt_f64s(n_old)), valpha);
                    let pr_new = simd.add_f64s(pr_old, s);
                    let g_cap = match $mode {
                        0 => pr_new,
                        1 => simd.mul_f64s(vcap, simd.add_f64s(pr_new, vl2)),
                        _ => simd.mul_f64s(
                            vcap,
                            simd.add_f64s(
                                simd.div_f64s(simd.add_f64s(vbeta, sqrt_new), valpha),
                                vl2,
                            ),
                        ),
                    };
                    let neg_cap = simd.sub_f64s(vzero, g_cap);
                    let g = simd.min_f64s(simd.max_f64s(g_raw, neg_cap), g_cap);
                    zzv[i] = simd.add_f64s(zz_old, simd.sub_f64s(g, simd.mul_f64s(s, cv[i])));
                    nv[i] = n_new;
                    pv[i] = pr_new;
                }
                for i in 0..zt.len() {
                    let (n_old, zz_old, pr_old) = if $apply {
                        (nt[i] * owed_sq, zzt[i] * owed, pt[i] * owed)
                    } else {
                        (nt[i], zzt[i], pt[i])
                    };
                    let ez = err * zt[i];
                    let g_raw = if $unit_w { ez } else { ez * weight };
                    let n_new = n_old + g_raw * g_raw;
                    let sqrt_new = n_new.sqrt();
                    let s = (sqrt_new - n_old.sqrt()) / alpha;
                    let pr_new = pr_old + s;
                    let g_cap = match $mode {
                        0 => pr_new,
                        1 => max_step * (pr_new + l2),
                        _ => max_step * ((beta + sqrt_new) / alpha + l2),
                    };
                    let g = g_raw.clamp(-g_cap, g_cap);
                    zzt[i] = zz_old + (g - s * ct[i]);
                    nt[i] = n_new;
                    pt[i] = pr_new;
                }
            }};
        }
        match (apply_owed, unit_w, unit_forgets_cap, forgets) {
            (true, true, true, _) => run_capped!(true, true, 0),
            (false, true, true, _) => run_capped!(false, true, 0),
            (true, false, true, _) => run_capped!(true, false, 0),
            (false, false, true, _) => run_capped!(false, false, 0),
            (true, _, false, true) => run_capped!(true, false, 1),
            (false, _, false, true) => run_capped!(false, false, 1),
            (true, _, false, false) => run_capped!(true, false, 2),
            (false, _, false, false) => run_capped!(false, false, 2),
        }
    }
}

/// Fused owed-decay + FTRL-Proximal coordinate update kernel, executing every
/// IEEE-754 operation (`mul`, `add`, `sub`, `sqrt`, `div`) strictly unfused
/// in exact scalar order.
struct FtrlTeachLanes<'a> {
    err: f64,
    weight: f64,
    alpha: f64,
    owed: f64,
    owed_sq: f64,
    apply_owed: bool,
    zbuf: &'a [f64],
    coef: &'a [f64],
    n: &'a mut [f64],
    zz: &'a mut [f64],
    prox: &'a mut [f64],
}

impl pulp::WithSimd for FtrlTeachLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            err,
            weight,
            alpha,
            owed,
            owed_sq,
            apply_owed,
            zbuf,
            coef,
            n,
            zz,
            prox,
        } = self;
        #[cfg(test)]
        count_lanes::<S>(2);
        let (zv, zt) = S::as_simd_f64s(zbuf);
        let (cv, ct) = S::as_simd_f64s(coef);
        let (nv, nt) = S::as_mut_simd_f64s(n);
        let (zzv, zzt) = S::as_mut_simd_f64s(zz);
        let (pv, pt) = S::as_mut_simd_f64s(prox);
        let verr = simd.splat_f64s(err);
        let vw = simd.splat_f64s(weight);
        let valpha = simd.splat_f64s(alpha);
        if apply_owed {
            let v_owed = simd.splat_f64s(owed);
            let v_owed_sq = simd.splat_f64s(owed_sq);
            for i in 0..zv.len() {
                let n_old = simd.mul_f64s(nv[i], v_owed_sq);
                let zz_old = simd.mul_f64s(zzv[i], v_owed);
                let pr_old = simd.mul_f64s(pv[i], v_owed);
                let g = simd.mul_f64s(simd.mul_f64s(verr, zv[i]), vw);
                let n_new = simd.add_f64s(n_old, simd.mul_f64s(g, g));
                let s = simd.div_f64s(
                    simd.sub_f64s(simd.sqrt_f64s(n_new), simd.sqrt_f64s(n_old)),
                    valpha,
                );
                zzv[i] = simd.add_f64s(zz_old, simd.sub_f64s(g, simd.mul_f64s(s, cv[i])));
                nv[i] = n_new;
                pv[i] = simd.add_f64s(pr_old, s);
            }
            for i in 0..zt.len() {
                let n_old = nt[i] * owed_sq;
                let zz_old = zzt[i] * owed;
                let pr_old = pt[i] * owed;
                let g = err * zt[i] * weight;
                let n_new = n_old + g * g;
                let s = (n_new.sqrt() - n_old.sqrt()) / alpha;
                zzt[i] = zz_old + (g - s * ct[i]);
                nt[i] = n_new;
                pt[i] = pr_old + s;
            }
        } else {
            for i in 0..zv.len() {
                let n_old = nv[i];
                let g = simd.mul_f64s(simd.mul_f64s(verr, zv[i]), vw);
                let n_new = simd.add_f64s(n_old, simd.mul_f64s(g, g));
                let s = simd.div_f64s(
                    simd.sub_f64s(simd.sqrt_f64s(n_new), simd.sqrt_f64s(n_old)),
                    valpha,
                );
                zzv[i] = simd.add_f64s(zzv[i], simd.sub_f64s(g, simd.mul_f64s(s, cv[i])));
                nv[i] = n_new;
                pv[i] = simd.add_f64s(pv[i], s);
            }
            for i in 0..zt.len() {
                let n_old = nt[i];
                let g = err * zt[i] * weight;
                let n_new = n_old + g * g;
                let s = (n_new.sqrt() - n_old.sqrt()) / alpha;
                zzt[i] += g - s * ct[i];
                nt[i] = n_new;
                pt[i] += s;
            }
        }
    }
}

/// Vectorized `(max_i |z_i|, max_i n_i)` pre-scan for overflow checking in
/// [`Ftrl::teach`], bit-identical to the scalar `fold(0.0, f64::max)` on all
/// finite non-NaN inputs (and matching `f64::max` NaN semantics via lane
/// reduction).
#[inline]
fn ftrl_max_abs_n(zbuf: &[f64], n: &[f64]) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if zbuf.len() >= 8 && zbuf.len() == n.len() {
        struct MaxLanes<'a> {
            z: &'a [f64],
            n: &'a [f64],
        }
        impl pulp::WithSimd for MaxLanes<'_> {
            type Output = (f64, f64);
            #[inline(always)]
            fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
                #[cfg(test)]
                count_lanes::<S>(3);
                let (zv, zt) = S::as_simd_f64s(self.z);
                let (nv, nt) = S::as_simd_f64s(self.n);
                let mut vz = simd.splat_f64s(0.0);
                let mut vn = simd.splat_f64s(0.0);
                for i in 0..zv.len() {
                    vz = simd.max_f64s(vz, simd.abs_f64s(zv[i]));
                    vn = simd.max_f64s(vn, nv[i]);
                }
                let mut zm = simd.reduce_max_f64s(vz);
                let mut nm = simd.reduce_max_f64s(vn);
                for (&zi, &ni) in zt.iter().zip(nt) {
                    zm = zm.max(zi.abs());
                    nm = nm.max(ni);
                }
                (zm, nm)
            }
        }
        if let Some(simd) = crate::sgd::x86_v3() {
            return pulp::Simd::vectorize(simd, MaxLanes { z: zbuf, n });
        }
    }
    zbuf.iter()
        .zip(n)
        .fold((0.0_f64, 0.0_f64), |(zm, nm), (z, n)| {
            (zm.max(z.abs()), nm.max(*n))
        })
}

/// Vectorized FTRL-Proximal slope weight evaluation for forgetting models
/// (`pen.forgets == true`), matching `Ftrl::weight_of` bit-for-bit.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct FtrlWeightsForgetsLanes<'a> {
    l1: f64,
    l2: f64,
    zz: &'a [f64],
    prox: &'a [f64],
    coef: &'a mut [f64],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl pulp::WithSimd for FtrlWeightsForgetsLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            l1,
            l2,
            zz,
            prox,
            coef,
        } = self;
        #[cfg(test)]
        count_lanes::<S>(4);
        let (zzv, zzt) = S::as_simd_f64s(zz);
        let (pv, pt) = S::as_simd_f64s(prox);
        let (cv, ct) = S::as_mut_simd_f64s(coef);
        let zero = simd.splat_f64s(0.0);
        if l1 == 0.0 && l2 == 0.0 {
            for i in 0..zzv.len() {
                let z = zzv[i];
                let rate = pv[i];
                let ok = simd.and_m64s(
                    simd.greater_than_f64s(simd.abs_f64s(z), zero),
                    simd.greater_than_f64s(rate, zero),
                );
                cv[i] = simd.select_f64s(ok, simd.div_f64s(simd.sub_f64s(zero, z), rate), zero);
            }
            for i in 0..zzt.len() {
                let z = zzt[i];
                let rate = pt[i];
                ct[i] = if z.abs() > 0.0 && rate > 0.0 {
                    -z / rate
                } else {
                    0.0
                };
            }
            return;
        }
        let vl1 = simd.splat_f64s(l1);
        let vl2 = simd.splat_f64s(l2);
        let one = simd.splat_f64s(1.0);
        let neg_one = simd.splat_f64s(-1.0);
        for i in 0..zzv.len() {
            let z = zzv[i];
            let active = simd.greater_than_f64s(simd.abs_f64s(z), vl1);
            let sgn = simd.select_f64s(simd.less_than_f64s(z, zero), neg_one, one);
            let rate = simd.add_f64s(pv[i], vl2);
            let ok = simd.and_m64s(active, simd.greater_than_f64s(rate, zero));
            let num = simd.mul_f64s(neg_one, simd.sub_f64s(z, simd.mul_f64s(sgn, vl1)));
            cv[i] = simd.select_f64s(ok, simd.div_f64s(num, rate), zero);
        }
        for i in 0..zzt.len() {
            let z = zzt[i];
            if z.abs() <= l1 {
                ct[i] = 0.0;
            } else {
                let sgn = if z < 0.0 { -1.0 } else { 1.0 };
                let rate = pt[i] + l2;
                ct[i] = if rate > 0.0 {
                    -(z - sgn * l1) / rate
                } else {
                    0.0
                };
            }
        }
    }
}

impl OnlineModel for Ftrl {
    /// The scaler's warm-up and the weights' own sizes, each written from
    /// the first row that gives it something to hold.
    fn unsolved_fit_bytes(&self) -> u64 {
        let warmup = if !self.cfg.standardize {
            0
        } else if no_warmup(&self.warmup) {
            // Not written at all until its first row.
            let blank = crate::encoded_len::encoded_len_bound(&self.warmup);
            blank.saturating_add(self.warmup.unwritten_bytes(self.cfg.n_features))
        } else {
            self.warmup.unwritten_bytes(self.cfg.n_features)
        };
        warmup.saturating_add(crate::own_size::unwritten_bytes(
            &self.own_size,
            self.cfg.n_targets,
        ))
    }

    /// Each target's own weight, the rows that carried it, for the bank's
    /// per-target `min_weight` gate: without it the bank checked a list of
    /// thresholds against the shared `n_eff` (task 158, E14).
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.w_target);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &self.w_target);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&self.w_target, out)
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
        // (`OnlineModel`).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        self.ensure_buffers();
        let k = self.cfg.k_total();
        let m = self.cfg.n_targets;
        let lam = self
            .decay_cache
            .get_or(d_clock, |d| self.cfg.decay.factor(d));

        let off = usize::from(self.cfg.fit_intercept);
        if off == 1 {
            self.zbuf[0] = 1.0;
        }
        // Under `standardize` the row is `[1, z]`, standardized against the
        // moments with the row admitted at one row's weight of the stream
        // (`Warmup::read_in_moments`), and the raw row `[1, x]` updates the
        // scaler after the targets learn, at the row's own weight.
        // Once warm-up has switched and the admitted weight equals the row's
        // own weight, `standardize_z_learning` updates the scaler in place in
        // a single SIMD pass (nothing reads `scaler` during `teach`).
        let mut learned_scaler = false;
        let read = if let Some(sc) = self.scaler.as_mut() {
            let (admit, floor) = self.warmup.read_in_moments(sc.n_eff());
            if self.warmup.is_switched()
                && admit == weight
                && let Some(factor) = crate::sgd::standardize_z_learning(
                    sc,
                    off,
                    x,
                    lam,
                    weight,
                    floor,
                    &mut self.zbuf[off..k],
                )
            {
                self.warmup.count_row(factor, weight, late);
                learned_scaler = true;
            } else {
                crate::sgd::standardize_z_into(
                    sc,
                    off,
                    x,
                    lam,
                    admit,
                    floor,
                    &mut self.zbuf[off..k],
                );
                if off == 1 {
                    self.rawbuf[0] = 1.0;
                }
                self.rawbuf[off..k].copy_from_slice(x);
            }
            Some((admit, floor))
        } else {
            self.zbuf[off..k].copy_from_slice(x);
            None
        };

        // The accumulators forget on the model's clock. Each target's decay
        // waits in `pending` until a row teaches it, so every row until
        // then reads the fit from the sums as the last row that taught it
        // left them (the module docs). Before a target has ever been taught
        // (`w_target == 0` and `pending == 1`), its round-0 `beta/alpha` has
        // not yet started aging.
        if lam != 1.0 {
            for (p, &wt) in self.pending.iter_mut().zip(&self.w_target) {
                if wt > 0.0 || *p != 1.0 {
                    *p *= lam;
                }
            }
        }
        // Each target's `min_weight` reads its own weight.
        let n_eff = self.w_sum;

        let pred = &mut out.pred;
        pred.clear();
        pred.resize(m, f64::NAN);
        let pen = self.penalties();
        let alpha = self.cfg.alpha;
        for j in 0..m {
            // Proximal weights from the state before this row's update.
            let intercept_w = if off == 1 {
                self.weight_of(pen, self.zz[j][0], self.n[j][0], self.prox[j][0], true)
            } else {
                0.0
            };
            {
                let zz_j = &self.zz[j][..k];
                let n_j = &self.n[j][..k];
                let prox_j = &self.prox[j][..k];
                let coef = &mut self.coef[..k];
                if off == 1 {
                    coef[0] = intercept_w;
                }
                let n_slopes = k - off;
                if pen.forgets {
                    let mut done = false;
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    if n_slopes >= 8 {
                        let lanes = FtrlWeightsForgetsLanes {
                            l1: pen.l1,
                            l2: pen.l2,
                            zz: &zz_j[off..],
                            prox: &prox_j[off..],
                            coef: &mut coef[off..],
                        };
                        #[cfg(target_arch = "x86_64")]
                        if let Some(simd) = crate::sgd::x86_v3() {
                            pulp::Simd::vectorize(simd, lanes);
                            done = true;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if let Some(simd) = crate::shrink::aarch64_neon() {
                            pulp::Simd::vectorize(simd, lanes);
                            done = true;
                        }
                    }
                    if !done {
                        let (l1, l2) = (pen.l1, pen.l2);
                        for ((c, &z), &pr) in
                            coef[off..].iter_mut().zip(&zz_j[off..]).zip(&prox_j[off..])
                        {
                            if z.abs() <= l1 {
                                *c = 0.0;
                            } else {
                                let sgn = if z < 0.0 { -1.0 } else { 1.0 };
                                let rate = pr + l2;
                                *c = if rate > 0.0 {
                                    -(z - sgn * l1) / rate
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                } else {
                    let (l1, l2, beta) = (pen.l1, pen.l2, pen.beta);
                    for ((c, &z), &ni) in coef[off..].iter_mut().zip(&zz_j[off..]).zip(&n_j[off..])
                    {
                        if z.abs() <= l1 {
                            *c = 0.0;
                        } else {
                            let sgn = if z < 0.0 { -1.0 } else { 1.0 };
                            let rate = (beta + ni.sqrt()) / alpha + l2;
                            *c = if rate > 0.0 {
                                -(z - sgn * l1) / rate
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            let raw: f64 = self.zbuf[..k]
                .iter()
                .zip(&self.coef[..k])
                .map(|(z, b)| z * b)
                .sum();
            // The two losses share everything but the link; the gradient is
            // `(p - y) * z` either way.
            let p = match self.cfg.loss {
                FtrlLoss::Logistic => logistic_prob(raw),
                FtrlLoss::Squared if self.scales_y() => {
                    let (my, sy) = self.target_scale(j);
                    my + sy * raw
                }
                FtrlLoss::Squared => raw,
            };
            if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                pred[j] = p;
            }
            // The weights' own size with the row in, kept where the row
            // teaches: the gradient reads the row's weight over it.
            let unit = if weight > 0.0 && y[j].is_some() {
                crate::own_size::next(
                    crate::own_size::of(&self.own_size, j),
                    lam * self.w_target[j],
                    weight,
                    late,
                )
            } else {
                1.0
            };
            let step_w = if unit == 1.0 { weight } else { weight / unit };
            let taught = self.teach(j, p, y[j], lam, weight, step_w);
            if taught && weight > 0.0 {
                crate::own_size::set(&mut self.own_size, m, j, unit);
            }
            // The target's own weight, aged by the row and carrying it only
            // where it taught (`crate::model::age_target_weights`'
            // expression): read above, and in `teach`, as it stood before
            // the row, and by no other target.
            self.w_target[j] = lam * self.w_target[j] + if taught { weight } else { 0.0 };
            if self.kish.is_on() {
                self.kish.add_to(j, lam, if taught { weight } else { 0.0 });
            }
        }
        if !learned_scaler && let (Some(sc), Some((_, floor))) = (&mut self.scaler, read) {
            self.warmup
                .learn_row(sc, &self.rawbuf, off, lam, (weight, late), floor);
        }
        self.w_sum = lam * self.w_sum + weight;
        out.n_eff = n_eff;
        out.extra = None;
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
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    /// The row scored from the fit as the last row that taught each target
    /// left it: a row that teaches nothing does not move it, so the clock
    /// since does not either (the module docs).
    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let n_eff = self.w_sum;
        let m = self.cfg.n_targets;
        let mut pred = vec![f64::NAN; m];
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        let pen = self.penalties();
        let score = |x: &[f64], pred: &mut [f64]| {
            for (j, p) in pred.iter_mut().enumerate() {
                if !self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                    continue;
                }
                let raw: f64 = (0..k)
                    .map(|i| {
                        let z = if i < off { 1.0 } else { x[i - off] };
                        z * self.weight(pen, j, i)
                    })
                    .sum();
                *p = match self.cfg.loss {
                    FtrlLoss::Logistic => logistic_prob(raw),
                    FtrlLoss::Squared if self.scales_y() => {
                        let (my, sy) = self.target_scale(j);
                        my + sy * raw
                    }
                    FtrlLoss::Squared => raw,
                };
            }
        };
        match &self.scaler {
            None => score(x, &mut pred),
            // The row the step would see: standardized against the moments
            // with it admitted after the step's decay, at the weight the
            // step admits it at, so `predict` gives the step's number.
            Some(sc) => crate::scratch::with_borrow_mut(&PREDICT_Z, |z| {
                let lam = self.cfg.decay.factor(d_clock);
                let (admit, floor) = self.warmup.read_in_moments(sc.n_eff());
                z.clear();
                z.extend(standardized(sc, off, x, lam, admit, floor));
                score(z, &mut pred);
            }),
        }
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff,
            extra: None,
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::Ftrl(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Ftrl(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("ftrl", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                let rows = |v: &[Vec<f64>]| v.len() == n && v.iter().all(|r| r.len() == k);
                // The three per-target accumulators at the cfg's width.
                // `prox` is `serde(default)`, so a state without it loaded
                // as `[]` and `self.prox[j][i]` panicked on the first `step`
                // (review 2026-09-18, B3).
                if !rows(&m.n) || !rows(&m.zz) || !rows(&m.prox) {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "its running sums have the wrong shape",
                    ));
                }
                if m.w_target.len() != n
                    || !m.kish.fits(n)
                    || !crate::own_size::fits(&m.own_size, n)
                {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "its saved target weights have the wrong shape",
                    ));
                }
                // The squared gradients' sums and the weights are sums of
                // non-negative terms: a negative `n` read `sqrt(n)` as NaN
                // and zeroed its coordinate for good (review 2026-11-23,
                // STATE-3).
                let non_negative = |v: f64| v.is_finite() && v >= 0.0;
                // The proximal weight is a sum of steps over `alpha`, which
                // is infinite under an `alpha` near 0: its coordinate is
                // then held at 0. A NaN is neither.
                if !m.n.iter().flatten().all(|&v| non_negative(v))
                    || !m.prox.iter().flatten().all(|&v| v >= 0.0)
                    || !non_negative(m.w_sum)
                    || !m.w_target.iter().all(|&v| non_negative(v))
                {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "its running sums hold a value no stream writes",
                    ));
                }
                if m.pending.len() != n {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "the decay it has yet to apply has the wrong shape",
                    ));
                }
                // A scaler exactly when `standardize` is on, at the cfg's
                // width, and a warm-up only beside one, as `pa`'s and
                // `sgd`'s states are held to.
                if m.cfg.standardize != m.scaler.is_some()
                    || m.scaler.as_ref().is_some_and(|sc| sc.k() != k)
                    || (m.scaler.is_none() && !no_warmup(&m.warmup))
                {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "its saved feature scaler does not match its standardize setting",
                    ));
                }
                let y_spread_ok = m.y_spread.is_empty()
                    || (m.cfg.standardize
                        && m.cfg.loss == FtrlLoss::Squared
                        && m.y_spread.len() == n
                        && m.y_spread
                            .iter()
                            .all(|&[my, vy]| my.is_finite() && non_negative(vy)));
                if !y_spread_ok {
                    return Err(crate::model::damaged(
                        "ftrl",
                        "its saved target spread does not match its configuration",
                    ));
                }
                m.ensure_buffers();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "ftrl",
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step`: here the `serde(default)` case, a
    /// file without `prox` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Ftrl::new(cfg(2, 1)).unwrap();
        let mut s = m.state();
        let ModelState::Ftrl(inner) = &mut s.model else {
            unreachable!()
        };
        inner.prox.clear();
        match Ftrl::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }

    /// An `alpha` near 0 made the proximal weight infinite in the releases
    /// to 2.2.0, and the state they saved was refused as damaged: it loads
    /// and goes on, each row whose step is infinite unlearned.
    #[test]
    fn an_infinite_proximal_weight_restores() {
        use crate::OnlineModel;
        let mut m = Ftrl::new(FtrlCfg {
            alpha: 1e-320,
            ..cfg(2, 1)
        })
        .unwrap();
        m.step(&[1.0, -1.0], &[Some(1.0)], 1.0, 1.0);
        m.prox[0].fill(f64::INFINITY);
        let mut back = Ftrl::restore(&m.state()).unwrap();
        for y in [0.0, 1.0] {
            let want = m.step(&[0.5, 2.0], &[Some(y)], 1.0, 1.0);
            let got = back.step(&[0.5, 2.0], &[Some(y)], 1.0, 1.0);
            assert_eq!(format!("{got:?}"), format!("{want:?}"));
        }
        assert_eq!(format!("{:?}", back.state()), format!("{:?}", m.state()));
    }

    /// Review 2026-11-23, STATE-3: a squared gradients' sum below 0 loaded,
    /// and `sqrt` read it as NaN; so did a weight below 0.
    #[test]
    fn a_negative_sum_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let mut m = Ftrl::new(cfg(2, 1)).unwrap();
        m.step(&[1.0, -1.0], &[Some(1.0)], 1.0, 1.0);
        assert!(Ftrl::restore(&m.state()).is_ok());
        let edits: [fn(&mut Ftrl); 6] = [
            |f| f.n[0][1] = -4.0,
            |f| f.n[0][1] = f64::INFINITY,
            |f| f.prox[0][1] = -1.0,
            |f| f.prox[0][1] = f64::NAN,
            |f| f.w_sum = -1.0,
            |f| f.w_target[0] = f64::NAN,
        ];
        for (i, edit) in edits.into_iter().enumerate() {
            let mut s = m.state();
            let ModelState::Ftrl(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match Ftrl::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("no stream writes"), "{e}"),
                other => panic!("edit {i}: {other:?}"),
            }
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn sigmoid_is_stable_at_both_extremes() {
        // The two branches are algebraically identical, so only the extremes
        // distinguish them: taking the wrong one at a large magnitude gives
        // inf/inf = NaN rather than saturating.
        for v in [800.0, 80.0, 1.0, 0.0, -1.0, -80.0, -800.0] {
            let p = sigmoid(v);
            assert!(p.is_finite(), "sigmoid({v}) = {p}");
            assert!((0.0..=1.0).contains(&p), "sigmoid({v}) = {p}");
        }
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(800.0), 1.0);
        assert_eq!(sigmoid(-800.0), 0.0);
        // Symmetric about zero.
        for v in [0.3, 2.0, 17.0] {
            assert!((sigmoid(v) + sigmoid(-v) - 1.0).abs() < 1e-15, "{v}");
        }
    }

    /// A target's `min_weight` counts only the rows that carried it, and
    /// `n_eff` stays every row's (hard rule 8, docs/PLAN.md task 115 (d)):
    /// S31's ten rows with no target met `min_weight = 3` with every
    /// coefficient at zero, and `pred` was 0.5. A zero-weight row with the
    /// target (row 12) only ages it, and a label `strict_binary` refuses
    /// (the second target's 0.5) never counts.
    #[test]
    fn min_periods_counts_only_the_rows_that_carried_the_target() {
        let mut c = cfg(2, 2);
        c.min_weight = 3.0;
        c.strict_binary = true;
        let mut m = Ftrl::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..16usize {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y0 = (i >= 10).then(|| f64::from(u8::from(x[0] > x[1])));
            let out = m.step(&x, &[y0, Some(0.5)], 1.0, if i == 12 { 0.0 } else { 1.0 });
            assert_eq!(out.n_eff, (i - usize::from(i > 12)) as f64, "row {i}");
            assert_eq!(out.pred[0].is_nan(), i < 14, "row {i}");
            assert!(out.pred[1].is_nan(), "row {i}");
            let served = m.predict(&x, 1.0).pred;
            assert_eq!(served[0].is_nan(), i < 13, "row {i}");
            assert!(served[1].is_nan(), "row {i}");
        }
        assert_eq!(m.target_weights(), &[5.0, 0.0]);
    }

    /// A state without target weights, or without the decay each target is
    /// owed, is refused, where it loaded with each target at the shared
    /// weight -- the layouts before schema 20, which this build refuses by
    /// their version, and the repair a damaged file reached (docs/PLAN.md
    /// task 198).
    #[test]
    fn a_state_without_target_weights_is_refused() {
        use crate::{ModelState, State};
        let mut c = cfg(2, 2);
        c.decay = Decay::Halflife(50.0);
        let mut m = Ftrl::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..8 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[(i >= 5).then_some(1.0), None], 1.0, 1.0);
        }
        assert!(m.target_weights()[0] < m.n_eff() && m.target_weights()[1] == 0.0);
        for key in ["w_target", "pending"] {
            let mut v = serde_json::to_value(&m).unwrap();
            assert!(v.as_object_mut().unwrap().remove(key).is_some());
            let err = serde_json::from_value::<Ftrl>(v).unwrap_err().to_string();
            assert!(err.contains(&format!("missing field `{key}`")), "{err}");
            let mut short = serde_json::to_value(&m).unwrap();
            short[key] = serde_json::json!([]);
            let old: Ftrl = serde_json::from_value(short).unwrap();
            let err = Ftrl::restore(&State::new(ModelState::Ftrl(Box::new(old)))).unwrap_err();
            assert!(err.to_string().contains("wrong shape"), "{key}: {err}");
        }
    }

    /// The model alone skips such a row. The bank never hands it one: it
    /// refuses a chunk whose `strict_binary` target is not 0 or 1, naming the
    /// row, before any stream sees it (review 2026-09-12, S31).
    #[test]
    fn strict_binary_skips_a_non_binary_target_instead_of_clamping_it() {
        // Two policies for a target outside {0, 1}: clamp it (the default) or
        // refuse to learn from it. The difference is only visible in the state
        // afterwards, since both still predict.
        let fit = |strict: bool, y: f64| {
            let mut c = cfg(2, 1);
            c.strict_binary = strict;
            c.min_weight = 0.0;
            let mut m = Ftrl::new(c).unwrap();
            for i in 0..20 {
                m.step(
                    &[1.0, -1.0],
                    &[Some(1.0)],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
            }
            let before = m.zz[0].clone();
            m.step(&[1.0, -1.0], &[Some(y)], 1.0, 1.0);
            (before, m.zz[0].clone())
        };

        let (before, after) = fit(true, 0.7);
        assert_eq!(before, after, "strict_binary must not learn from y = 0.7");
        let (before, after) = fit(false, 0.7);
        assert_ne!(before, after, "the default clamps and learns");

        // Values inside {0, 1} are learned from under either policy.
        let (before, after) = fit(true, 0.0);
        assert_ne!(before, after, "y = 0 is binary and must be learned from");

        // Out-of-range values are clamped rather than extrapolated.
        let (_, clamped) = fit(false, 5.0);
        let (_, at_one) = fit(false, 1.0);
        assert_eq!(clamped, at_one, "y = 5 must behave exactly like y = 1");
    }

    /// `g = err * z * weight`: the weight multiplies the row's loss, so its
    /// gradient scales by `w` and its squared gradient, which sets the
    /// coordinate's learning rate, by `w²` -- river's and sklearn's
    /// convention. A row at weight 4 is therefore *not* four rows at weight
    /// 1, as a weight is for the accumulators elsewhere here: it moves `zz`
    /// four times as far only on the first row, where the coefficient is
    /// still 0, and slows its coordinate's rate more than four light rows
    /// would (review 2026-09-12, D10).
    ///
    /// The weight is read over the stream's own size `u` (PLAN 788): the
    /// first row is the stream's own size whatever its weight, and after a
    /// row of weight 1 a row of weight 4 makes `u = 5/2`, the rows' mean
    /// weight, and its gradient reads `4/u` of a unit row's.
    #[test]
    fn the_row_weight_scales_the_gradient() {
        let run = |w0: f64, w: f64, reps: usize| {
            let mut c = cfg(1, 1);
            c.loss = FtrlLoss::Squared;
            c.min_weight = 0.0;
            c.l1 = 0.0;
            c.l2 = 0.0;
            c.beta = 1e300;
            let mut m = Ftrl::new(c).unwrap();
            m.step(&[0.0], &[Some(0.0)], 0.0, w0);
            for _ in 0..reps {
                m.step(&[1.0], &[Some(1.0)], 0.0, w);
            }
            (m.zz[0][0], m.own_size(0))
        };
        // Zero weight is a no-op.
        assert_eq!(run(1.0, 0.0, 5).0, 0.0);
        // A heavier row moves further than a lighter one, in the same
        // direction: with `beta` that large the coefficient stays at 0, so the
        // gradient is linear in the row's weight over `u`.
        let (light, u1) = run(1.0, 1.0, 1);
        let (heavy, u4) = run(1.0, 4.0, 1);
        assert_eq!(u1, 1.0);
        assert!((u4 - 2.5).abs() < 1e-15, "{u4}");
        assert_eq!(heavy.signum(), light.signum());
        assert!(
            (heavy - 4.0 / 2.5 * light).abs() < 1e-12,
            "{heavy} vs {light}"
        );
        // Every weight times a constant moves no gradient.
        assert_eq!(run(4.0, 16.0, 1).0.to_bits(), heavy.to_bits());
    }

    #[test]
    fn shape_accessors_report_the_configured_shape() {
        let m = Ftrl::new(cfg(3, 2)).unwrap();
        assert_eq!(OnlineModel::n_features(&m), 3);
        assert_eq!(OnlineModel::n_targets(&m), 2);
        assert_eq!(m.cfg().k_total(), 4, "3 features plus an intercept");
    }

    #[test]
    fn cfg_validation_rejects_each_bad_field() {
        // One case per rejection in `FtrlCfg::validate`, matched on the message,
        // each paired with the nearest accepted config so a validator that
        // refuses everything fails too.
        let bad = |f: &dyn Fn(&mut FtrlCfg), want: &str| {
            let mut c = cfg(2, 1);
            f(&mut c);
            match c.validate() {
                Err(e) => assert!(e.contains(want), "wanted {want:?}, got {e:?}"),
                Ok(()) => panic!("expected rejection mentioning {want:?}"),
            }
        };
        let good = |f: &dyn Fn(&mut FtrlCfg)| {
            let mut c = cfg(2, 1);
            f(&mut c);
            c.validate().expect("should be accepted");
        };

        bad(
            &|c| c.n_features = 0,
            "needs at least one feature and one target",
        );
        bad(
            &|c| c.n_targets = 0,
            "needs at least one feature and one target",
        );

        // alpha divides the learning rate, so zero is as fatal as negative.
        bad(&|c| c.alpha = 0.0, "alpha must be above 0");
        bad(&|c| c.alpha = -1.0, "alpha must be above 0");
        good(&|c| c.alpha = 1e-9);

        // beta/l1/l2 may be zero -- only negative is meaningless.
        bad(&|c| c.beta = -1e-9, "must be at least 0");
        bad(&|c| c.l1 = -1e-9, "must be at least 0");
        bad(&|c| c.l2 = -1e-9, "must be at least 0");
        good(&|c| {
            c.beta = 0.0;
            c.l1 = 0.0;
            c.l2 = 0.0;
        });

        // NaN compares false both ways, so each check must say what it
        // accepts (review 2026-09-12, S32: all four took NaN, and every
        // coefficient was NaN from the first row).
        bad(&|c| c.alpha = f64::NAN, "alpha must be above 0");
        bad(&|c| c.beta = f64::NAN, "must be at least 0");
        bad(&|c| c.l1 = f64::NAN, "must be at least 0");
        bad(&|c| c.l2 = f64::NAN, "must be at least 0");

        // strict_binary checks that y is 0/1, which the squared loss does not require.
        bad(
            &|c| {
                c.strict_binary = true;
                c.loss = FtrlLoss::Squared;
            },
            "checks the targets of the logistic loss",
        );
        good(&|c| c.strict_binary = true);
        good(&|c| c.loss = FtrlLoss::Squared);

        cfg(2, 1).validate().expect("the baseline config is valid");

        // Every problem at once, each a line of its own.
        let mut two = cfg(2, 1);
        two.alpha = 0.0;
        two.l1 = -1.0;
        let e = two.validate().unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(
            lines[0].starts_with("ftrl: alpha must be above 0, but it is 0."),
            "{e}"
        );
        assert!(
            lines[1].starts_with("ftrl: l1 must be at least 0, but it is -1."),
            "{e}"
        );
    }

    /// A row whose update would take a sum past the largest double is
    /// skipped, as a row whose squared gradient would is (review
    /// 2026-11-23, REG-9): under the squared loss two rows of gradient
    /// `1.2·10^154` each pass the square's check, `1.44·10^308`, but their
    /// sum `n` is infinite, and the step `s = (√n' − √n)/α` with it made
    /// the coefficient NaN for good. A gradient formed in another order
    /// than the check's -- `(err·z)·w` past the largest double where
    /// `(|err|·w)·|z|` is not -- is refused by the same check. The fit
    /// stays finite and the next row of ordinary size is learned.
    #[test]
    fn a_row_that_would_overflow_a_sum_is_skipped() {
        let mut c = cfg(1, 1);
        c.loss = FtrlLoss::Squared;
        c.fit_intercept = false;
        c.min_weight = 0.0;
        c.l2 = 0.0;
        // A small rate, so the first row's coefficient reads the next
        // row's prediction far below its target.
        c.alpha = 1e-60;
        let mut m = Ftrl::new(c).unwrap();
        for _ in 0..4 {
            // A target `1.2e54` off the prediction, at a feature of `1e100`
            // (the input bound): a gradient of `1.2e154`.
            let p = m.coefficients()[0][0] * 1e100;
            m.step(&[1e100], &[Some(p - 1.2e54)], 1.0, 1.0);
            assert!(m.n[0].iter().all(|v| v.is_finite()), "{:?}", m.n);
            assert!(m.coef.iter().all(|v| v.is_finite()), "{:?}", m.coef);
        }
        let p = m.step(&[1.0], &[Some(0.0)], 1.0, 1.0).pred[0];
        assert!(p.is_finite(), "{p}");
    }

    fn cfg(k: usize, m: usize) -> FtrlCfg {
        FtrlCfg {
            n_features: k,
            n_targets: m,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            alpha: 0.1,
            beta: 1.0,
            l1: 0.0,
            l2: 1.0,
            min_weight: 10.0,
            strict_binary: false,
            loss: FtrlLoss::Logistic,
            standardize: false,
            max_step: None,
        }
    }

    #[test]
    fn squared_loss_fits_a_continuous_target() {
        let mut c = cfg(2, 1);
        c.loss = FtrlLoss::Squared;
        c.alpha = 0.5;
        c.l2 = 0.01;
        c.min_weight = 5.0;
        let mut m = Ftrl::new(c).unwrap();
        let mut s = 97u64;
        let mut last = 0.0;
        for i in 0..20000 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 1.5 * x[0] - 0.5 * x[1];
            let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i > 19000 && st.pred[0].is_finite() {
                last = (y - st.pred[0]).abs();
            }
        }
        assert!(
            last < 0.15,
            "squared-loss FTRL did not converge: |err| {last}"
        );
        let b = &m.coefficients()[0];
        assert!((b[1] - 1.5).abs() < 0.2, "slope0 {}", b[1]);
        assert!((b[2] + 0.5).abs() < 0.2, "slope1 {}", b[2]);
    }

    #[test]
    fn squared_loss_predictions_are_not_probabilities() {
        // The logistic link would squash these into [0, 1]; the squared loss
        // must not.
        let mut c = cfg(1, 1);
        c.loss = FtrlLoss::Squared;
        c.alpha = 0.5;
        c.l2 = 0.01;
        c.min_weight = 2.0;
        let mut m = Ftrl::new(c).unwrap();
        let mut s = 98u64;
        let mut seen_big = false;
        for i in 0..5000 {
            let x = [lcg(&mut s)];
            let y = 20.0 * x[0];
            let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if st.pred[0] > 1.5 {
                seen_big = true;
            }
        }
        assert!(
            seen_big,
            "squared-loss predictions were squashed into [0, 1]"
        );
    }

    #[test]
    fn strict_binary_is_rejected_for_the_squared_loss() {
        let mut c = cfg(1, 1);
        c.loss = FtrlLoss::Squared;
        c.strict_binary = true;
        assert!(Ftrl::new(c).is_err());
    }

    #[test]
    fn learns_a_separable_rule() {
        // y = 1 when x0 > 0. After training, predictions must be on the right
        // side of 0.5 for clear cases.
        let mut m = Ftrl::new(cfg(1, 1)).unwrap();
        let mut s = 91u64;
        for i in 0..5000 {
            let x = [lcg(&mut s)];
            let y = f64::from(x[0] > 0.0);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let pos = m.step(&[0.9], &[None], 1.0, 1.0).pred[0];
        let neg = m.step(&[-0.9], &[None], 1.0, 1.0).pred[0];
        assert!(pos > 0.6, "p(x=0.9) = {pos}");
        assert!(neg < 0.4, "p(x=-0.9) = {neg}");
    }

    #[test]
    fn predictions_are_probabilities() {
        let mut m = Ftrl::new(cfg(2, 1)).unwrap();
        let mut s = 92u64;
        for i in 0..500 {
            let x = [lcg(&mut s) * 100.0, lcg(&mut s) * 100.0];
            let y = f64::from(x[0] + x[1] > 0.0);
            let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if st.pred[0].is_finite() {
                assert!((0.0..=1.0).contains(&st.pred[0]), "{}", st.pred[0]);
            }
        }
    }

    #[test]
    fn base_rate_is_learned_by_the_intercept() {
        // Features carry no information; p must converge toward the base rate.
        let mut m = Ftrl::new(cfg(1, 1)).unwrap();
        let mut s = 93u64;
        let mut last = 0.0;
        for i in 0..20000 {
            let x = [lcg(&mut s)];
            let y = f64::from(lcg(&mut s) < 0.4); // base rate 0.7
            let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if st.pred[0].is_finite() {
                last = st.pred[0];
            }
        }
        assert!((last - 0.7).abs() < 0.15, "converged to {last}, want ~0.7");
    }

    #[test]
    fn l1_shrinks_noise_features_and_can_zero_everything() {
        // FTRL's L1 zeroes a coordinate only while |z_i| <= l1, and z_i grows
        // with the accumulated gradient, so a moderate penalty shrinks noise
        // features rather than pinning them at exactly zero forever.
        let run = |l1: f64| {
            let mut c = cfg(3, 1);
            c.l1 = l1;
            let mut m = Ftrl::new(c).unwrap();
            let mut s = 94u64;
            for i in 0..3000 {
                let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                let y = f64::from(x[0] > 0.0); // only x0 matters
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            m.coefficients()[0].clone()
        };
        let plain = run(0.0);
        let penalized = run(2.0);
        assert!(
            penalized[1].abs() > 5.0 * penalized[2].abs().max(penalized[3].abs()),
            "signal {} should dominate noise {:?}",
            penalized[1],
            &penalized[2..]
        );
        for i in 2..4 {
            assert!(
                penalized[i].abs() < plain[i].abs(),
                "L1 must shrink noise feature {i}"
            );
        }
        // A large enough penalty zeroes every slope exactly, leaving the
        // intercept free (review 2026-12-11, GLM-01).
        let huge = run(1e9);
        assert_eq!(&huge[1..], &[0.0; 3], "slopes should all be zero: {huge:?}");
        // Without an intercept, every coordinate takes l1 and is zeroed.
        let mut no_ic = cfg(3, 1);
        no_ic.fit_intercept = false;
        no_ic.l1 = 1e9;
        let mut m = Ftrl::new(no_ic).unwrap();
        let mut s = 94u64;
        for i in 0..3000 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = f64::from(x[0] > 0.0);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(m.coefficients()[0], vec![0.0; 3]);
    }

    #[test]
    fn forgets_on_the_clock() {
        // A regime flip: with a short half-life the model must follow it.
        let mut c = cfg(1, 1);
        c.decay = Decay::Halflife(200.0);
        let mut m = Ftrl::new(c).unwrap();
        let mut s = 95u64;
        for i in 0..3000 {
            let x = [lcg(&mut s)];
            let y = f64::from(x[0] > 0.0);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        // flip the rule
        for _ in 0..3000 {
            let x = [lcg(&mut s)];
            let y = f64::from(x[0] < 0.0);
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let p = m.step(&[0.9], &[None], 1.0, 1.0).pred[0];
        assert!(p < 0.4, "after the flip p(x=0.9) should be low, got {p}");
    }

    #[test]
    fn state_roundtrip() {
        let mut m1 = Ftrl::new(cfg(2, 1)).unwrap();
        let mut s = 96u64;
        let rows: Vec<([f64; 2], f64)> = (0..200)
            .map(|_| {
                let x = [lcg(&mut s), lcg(&mut s)];
                let y = f64::from(x[0] + x[1] > 0.0);
                (x, y)
            })
            .collect();
        for (i, (x, y)) in rows[..100].iter().enumerate() {
            m1.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m1.state()).unwrap();
        let mut m2 = Ftrl::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, y) in &rows[100..] {
            assert_eq!(
                m1.step(x, &[Some(*y)], 1.0, 1.0).pred,
                m2.step(x, &[Some(*y)], 1.0, 1.0).pred
            );
        }
    }

    /// The recursion under decay written out longhand, for the squared loss
    /// on an intercept alone, from the FTRL objective (the module docs):
    /// after a row that teaches the target at clock `t` (with `t_0` the first
    /// row that taught it), the coefficient is the minimizer of
    /// `λ^(t − t_0)·(β/(2α))·b² + Σ_s λ^(t − t_s)·(g_s·b + σ_s/2·(b − b_s)²)`
    /// (intercept outside `l1`/`l2`, review 2026-12-11 GLM-01; with
    /// `fit_intercept = false`, `l1·|b| + l2/2·b²` applies). `d` starts at
    /// `β/α` and ages together with `zz` and `n` from the first row that
    /// teaches the target. The gradient reads the row's weight over the
    /// rows' mean weight `u = Σλ^a w / Σλ^a` of the rows that taught
    /// it, the row in (PLAN 788), kept here as its two sums. Every row here
    /// is `(clock, target, weight)`.
    fn decayed_longhand(
        c: &FtrlCfg,
        rows: &[(f64, Option<f64>, f64)],
    ) -> (Vec<f64>, f64, f64, f64) {
        let (mut zz, mut n, mut d) = (0.0f64, 0.0f64, c.beta / c.alpha);
        let (l1, l2) = if c.fit_intercept {
            (0.0, 0.0)
        } else {
            (c.l1, c.l2)
        };
        // The clock since the last row that taught the target.
        let mut since = 0.0f64;
        let mut taught_any = false;
        let (mut u_num, mut u_den) = (0.0f64, 0.0f64);
        let mut preds = Vec::with_capacity(rows.len());
        for &(clock, y, weight) in rows {
            if taught_any {
                since += clock;
            }
            let b = if zz.abs() <= l1 {
                0.0
            } else {
                let rate = d + l2;
                if rate > 0.0 {
                    -(zz - zz.signum() * l1) / rate
                } else {
                    0.0
                }
            };
            preds.push(b);
            let Some(y) = y.filter(|_| weight > 0.0) else {
                continue;
            };
            if taught_any {
                let lam = c.decay.factor(since);
                since = 0.0;
                zz *= lam;
                n *= lam * lam;
                d *= lam;
                u_num *= lam;
                u_den *= lam;
            }
            taught_any = true;
            u_num += weight;
            u_den += 1.0;
            let g = (b - y) * weight / (u_num / u_den);
            let s = ((n + g * g).sqrt() - n.sqrt()) / c.alpha;
            zz += g - s * b;
            n += g * g;
            d += s;
        }
        (preds, zz, n, d)
    }

    /// `rows` rows of the constant target `y` at weight 1, a clock of 1
    /// between them, the first at 0.
    fn constant_rows(y: f64, rows: usize) -> Vec<(f64, Option<f64>, f64)> {
        (0..rows)
            .map(|i| (if i == 0 { 0.0 } else { 1.0 }, Some(y), 1.0))
            .collect()
    }

    fn intercept_only(decay: Decay) -> FtrlCfg {
        let mut c = cfg(1, 1);
        c.loss = FtrlLoss::Squared;
        c.decay = decay;
        c.min_weight = 0.0;
        c
    }

    /// A constant target, with the one feature at 0 so only the intercept
    /// learns.
    fn fit_constant(c: &FtrlCfg, y: f64, rows: usize) -> (Vec<f64>, Ftrl) {
        let mut m = Ftrl::new(c.clone()).unwrap();
        let preds = (0..rows)
            .map(|i| {
                let d = if i == 0 { 0.0 } else { 1.0 };
                m.step(&[0.0], &[Some(y)], d, 1.0).pred[0]
            })
            .collect();
        (preds, m)
    }

    /// Under a half-life the proximal term starts at `beta/alpha` and ages
    /// with the sums, and the intercept is outside `l1`/`l2` (review
    /// 2026-12-11, GLM-01). The fit is the longhand's on every row, and a
    /// constant target of 5 settles around 5 with no shrinkage bias (within a
    /// tiny period-2 step oscillation of ~`alpha * sqrt(1 - lam)`).
    #[test]
    fn a_decaying_state_keeps_its_proximal_sum() {
        let c = intercept_only(Decay::Halflife(100.0));
        let (preds, _) = fit_constant(&c, 5.0, 20_000);
        let (want, ..) = decayed_longhand(&c, &constant_rows(5.0, 20_000));
        for (i, (p, w)) in preds.iter().zip(&want).enumerate() {
            assert!(
                (p - w).abs() <= 1e-12 * w.abs().max(1.0),
                "row {i}: {p} vs {w}"
            );
        }
        let tail_mean: f64 = preds[18_000..].iter().sum::<f64>() / 2_000.0;
        assert!(
            (tail_mean - 5.0).abs() < 1e-3,
            "tail mean {tail_mean} vs 5.0"
        );
    }

    /// A row that teaches the target nothing leaves the fit where it was
    /// (docs/PLAN.md task 115 (d); the user, 2026-09-29: "Build it"): the
    /// sums wait for the next row that teaches, so the target absent, a
    /// zero weight, a clock of 100 or of a million, and a hundred thousand
    /// half-lives of rows without it all leave every coefficient and every
    /// prediction to the bit (task 215 keeps this without the penalty
    /// scale). Sums decayed on every row against constant penalties took
    /// the coefficient to 0.75 of itself in 100 clock units at
    /// `half_life = 100` (review 2026-09-12, C24).
    #[test]
    fn a_row_that_teaches_nothing_leaves_the_fit() {
        for l1 in [0.0, 0.5] {
            let mut c = intercept_only(Decay::Halflife(100.0));
            c.l1 = l1;
            let (_, mut m) = fit_constant(&c, 5.0, 5_000);
            let before = m.coefficients()[0][0].to_bits();
            let pred = m.predict(&[0.0], 1.0).pred[0].to_bits();
            assert_eq!(pred, before, "the next row is predicted with the fit");
            for (clock, y, w) in [(100.0, None, 1.0), (1.0, Some(5.0), 0.0), (1e6, None, 0.0)] {
                let step = m.step(&[0.0], &[y], clock, w);
                assert_eq!(step.pred[0].to_bits(), before, "{clock} {y:?} {w}");
                assert_eq!(
                    m.coefficients()[0][0].to_bits(),
                    before,
                    "{clock} {y:?} {w}"
                );
            }
            // After a total gap the next row that teaches is scored with the
            // frozen fit, and learns from there: the old sums are gone, and the
            // proximal step centres on that fit.
            let after = m.step(&[0.0], &[Some(5.0)], 1.0, 1.0).pred[0];
            assert_eq!(after.to_bits(), before, "the first row after a total gap");
            let next = m.coefficients()[0][0];
            assert!(next.is_finite() && (next - 5.0).abs() < 5.0, "{next}");
            // A row whose squared gradient would overflow -- a feature and a
            // target at the input bound -- is skipped, and a skipped row
            // teaches nothing: the fit, the target's weight and the decay it
            // is owed after it are those after the same row with the target
            // absent (review 2026-10-05, CC3: the skip came after the owed
            // decay, which had moved as though it taught).
            let mut c2 = intercept_only(Decay::Halflife(20.0));
            c2.l1 = l1;
            let (_, fitted) = fit_constant(&c2, 5.0, 300);
            let (mut skipped, mut absent) = (fitted.clone(), fitted);
            skipped.step(&[1e100], &[Some(1e100)], 1.0, 1.0);
            absent.step(&[1e100], &[None], 1.0, 1.0);
            assert_eq!(
                skipped.coefficients()[0][0].to_bits(),
                absent.coefficients()[0][0].to_bits(),
                "the overflow row moved the fit"
            );
            assert_eq!(skipped.target_weights(), absent.target_weights());
            assert_eq!(skipped.pending, absent.pending);
            assert_eq!(skipped.zz, absent.zz);
            let (a, b) = (
                skipped.step(&[0.5], &[Some(5.0)], 1.0, 1.0).pred[0],
                absent.step(&[0.5], &[Some(5.0)], 1.0, 1.0).pred[0],
            );
            assert_eq!(a.to_bits(), b.to_bits(), "the next prediction");
            let c_short = intercept_only(Decay::Halflife(1.0));
            let (_, mut short) = fit_constant(&c_short, 5.0, 200);
            let frozen = short.coefficients()[0][0].to_bits();
            for _ in 0..100_000 {
                short.step(&[0.0], &[None], 1.0, 1.0);
            }
            assert_eq!(short.coefficients()[0][0].to_bits(), frozen, "no underflow");
            assert_eq!(short.predict(&[0.0], 1.0).pred[0].to_bits(), frozen);
        }
    }

    /// The fit after rows that teach nothing, and after the rows that teach
    /// it again, is the longhand's: rows that teach nothing leave it, and
    /// the next row that teaches meets the sums aged by the whole clock
    /// since against the penalties at their fixed size (docs/PLAN.md task
    /// 215; task 115 (d)'s scale `W/W*` spared that row the meeting, and a
    /// zero-weight row moved its second clock). Gaps of one clock unit to
    /// 2,000 -- `2^-50` of the weight at `half_life = 40`, where the
    /// longhand's decayed sums are still normal numbers; a total gap is the
    /// test above -- a zero weight and weights of 0.3 to 2, under both
    /// penalties' settings.
    #[test]
    fn the_fit_is_the_longhands_across_gaps() {
        for l1 in [0.0, 0.2] {
            let mut c = intercept_only(Decay::Halflife(40.0));
            c.l1 = l1;
            let mut s = 29u64;
            let rows: Vec<(f64, Option<f64>, f64)> = (0..3_000)
                .map(|i| {
                    let clock = match i {
                        0 => 0.0,
                        _ if i % 500 == 250 => 2_000.0,
                        _ if i % 97 == 13 => 60.0,
                        _ => 1.0,
                    };
                    let y = (i % 5 != 2 && !(700..900).contains(&i)).then(|| 5.0 + lcg(&mut s));
                    let w = if i % 11 == 3 {
                        0.0
                    } else {
                        1.15 + 0.85 * lcg(&mut s)
                    };
                    (clock, y, w)
                })
                .collect();
            let (want, ..) = decayed_longhand(&c, &rows);
            let mut m = Ftrl::new(c).unwrap();
            for (i, &(clock, y, w)) in rows.iter().enumerate() {
                let got = m.step(&[0.0], &[y], clock, w).pred[0];
                assert!(
                    (got - want[i]).abs() <= 1e-12 * want[i].abs().max(1.0),
                    "l1 {l1}, row {i}: {got} vs {}",
                    want[i]
                );
            }
        }
    }

    /// Without decay the proximal term telescopes to `√n/α`, and the weight
    /// is river's closed form computed as river computes it (intercept
    /// outside `l1`/`l2`, slopes with `l1`/`l2`), so T-R1 holds to the bit.
    #[test]
    fn without_decay_the_weights_are_rivers_closed_form() {
        let c = intercept_only(Decay::Halflife(f64::INFINITY));
        let (_, m) = fit_constant(&c, 5.0, 500);
        let (zz, n) = (m.zz[0][0], m.n[0][0]);
        // Intercept excludes l2.
        let intercept_river = -zz / ((c.beta + n.sqrt()) / c.alpha);
        assert_eq!(m.coefficients()[0][0].to_bits(), intercept_river.to_bits());
        // A slope (or `fit_intercept = false`) keeps l2 in river's form.
        let mut cs = c;
        cs.fit_intercept = false;
        let mut ms = Ftrl::new(cs.clone()).unwrap();
        for i in 0..500 {
            ms.step(&[1.0], &[Some(5.0)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let (zz, n) = (ms.zz[0][0], ms.n[0][0]);
        let slope_river = -zz / ((cs.beta + n.sqrt()) / cs.alpha + cs.l2);
        assert_eq!(ms.coefficients()[0][0].to_bits(), slope_river.to_bits());
    }

    /// A decay given as a per-unit factor is the half-life it equals: at a
    /// clock of one unit a row `Lam(2^(-1/h))` and `Halflife(h)` age the
    /// sums by the same double, so the two models are one to the bit -- the
    /// forgetting form included, where `Lam(lam)` once read as "no decay"
    /// would have taken river's penalties. `Lam(1)` forgets nothing, as an
    /// infinite half-life does.
    #[test]
    fn a_decay_factor_is_the_half_life_it_equals() {
        let h = 7.0;
        // Opaque to the optimizer: folded at compile time, `exp2(-1/7)` is
        // correctly rounded, and the `Halflife` model's run-time call to
        // the platform's `exp2` need not be (on Windows it is not), so the
        // `Lam` twin must hold the factor that call gives.
        let lam = std::hint::black_box(Decay::Halflife(h)).factor(1.0);
        assert!(lam < 1.0 && Decay::Lam(lam).factor(1.0) == lam);
        for (a, b) in [
            (Decay::Lam(lam), Decay::Halflife(h)),
            (Decay::Lam(1.0), Decay::Halflife(f64::INFINITY)),
        ] {
            let mk = |decay: Decay| {
                let mut c = cfg(2, 2);
                c.decay = decay;
                c.l1 = 0.05;
                c.min_weight = 0.0;
                c.loss = FtrlLoss::Squared;
                Ftrl::new(c).unwrap()
            };
            let (mut ma, mut mb) = (mk(a), mk(b));
            let mut s = 31u64;
            for i in 0..60 {
                let x = [lcg(&mut s), lcg(&mut s)];
                let y = [Some(2.0 * x[0] - x[1]), (i % 3 != 0).then(|| x[1] + 0.5)];
                let d = if i == 0 { 0.0 } else { 1.0 };
                let (pa, pb) = (ma.step(&x, &y, d, 1.0), mb.step(&x, &y, d, 1.0));
                assert_eq!(pa, pb, "{a:?} against {b:?} at row {i}");
            }
            assert_eq!(ma.coefficients(), mb.coefficients(), "{a:?} against {b:?}");
            assert_eq!(ma.forgets(), mb.forgets(), "{a:?} against {b:?}");
        }
    }

    /// River's closed form without decay, `b = -(z - sign(z)·l1) /
    /// ((beta + sqrt(n))/alpha + l2)` (McMahan et al. 2013, Algorithm 1),
    /// after one row from zero: the squared loss on `y = 10` at `p = 0`
    /// gives `g = -10`, `n = 100`, `z = -10`. With `alpha = 0.1`, `beta =
    /// l1 = l2 = 1`: a slope (`fit_intercept = false`, `x = [1.0]`) is
    /// `9 / 111` (and `-9 / 111` for `y = -10`), while the intercept
    /// (`fit_intercept = true`, `x = [0.0]`) is outside `l1` and `l2`, so it
    /// is `10 / 110` (and `-10 / 110`).
    #[test]
    fn the_l1_shrinkage_pulls_toward_zero_from_either_side() {
        for (y, want_slope, want_ic) in [
            (10.0, 9.0 / 111.0, 10.0 / 110.0),
            (-10.0, -9.0 / 111.0, -10.0 / 110.0),
        ] {
            let mut cs = cfg(1, 1);
            cs.fit_intercept = false;
            cs.l1 = 1.0;
            cs.min_weight = 0.0;
            cs.loss = FtrlLoss::Squared;
            let mut ms = Ftrl::new(cs).unwrap();
            assert!(!ms.forgets());
            ms.step(&[1.0], &[Some(y)], 0.0, 1.0);
            assert_eq!(ms.zz[0][0], -y, "z after one row");
            let bs = ms.coefficients()[0][0];
            assert!(
                (bs - want_slope).abs() < 1e-12,
                "slope y = {y}: {bs} against {want_slope}"
            );

            let mut ci = cfg(1, 1);
            ci.l1 = 1.0;
            ci.min_weight = 0.0;
            ci.loss = FtrlLoss::Squared;
            let mut mi = Ftrl::new(ci).unwrap();
            mi.step(&[0.0], &[Some(y)], 0.0, 1.0);
            let bi = mi.coefficients()[0][0];
            assert!(
                (bi - want_ic).abs() < 1e-12,
                "intercept y = {y}: {bi} against {want_ic}"
            );
            assert_eq!(mi.coefficients()[0][1], 0.0, "a zero feature stays at zero");
        }
    }

    /// No prior and no curvature yet is no fit. With `beta = l2 = 0`, a
    /// target so small that its squared gradient underflows moves `z` but
    /// adds nothing to `n` or to the proximal sum, so the rate is 0: the
    /// weight is 0, not `-z / 0 = ±inf` -- under a half-life, and without
    /// one, where the rate is river's `(beta + √n)/alpha` (review
    /// 2026-10-05, CC2: there an infinite coefficient made every later
    /// prediction infinite and every later row a skipped one).
    #[test]
    fn a_rate_of_zero_is_no_fit() {
        for decay in [Decay::Halflife(50.0), Decay::Halflife(f64::INFINITY)] {
            let mut c = cfg(1, 1);
            c.decay = decay;
            c.beta = 0.0;
            c.l2 = 0.0;
            c.min_weight = 0.0;
            c.loss = FtrlLoss::Squared;
            let mut m = Ftrl::new(c).unwrap();
            m.step(&[0.0], &[Some(1e-170)], 0.0, 1.0);
            assert_eq!(m.forgets(), decay.factor(1.0) < 1.0, "{decay:?}");
            assert_eq!(m.zz[0][0], -1e-170, "{decay:?}: the row moved z");
            assert_eq!(
                (m.n[0][0], m.prox[0][0]),
                (0.0, 0.0),
                "{decay:?}: and no sum"
            );
            assert_eq!(m.coefficients(), vec![vec![0.0, 0.0]], "{decay:?}");
            let p = m.predict(&[1.0], 1.0).pred[0];
            assert_eq!(p, 0.0, "{decay:?}");
        }
    }

    /// A row of weight `1e-170` teaches a gradient whose square underflows,
    /// so after it the sums hold a `z` and no rate; the rows after it are
    /// ordinary and must be learned from. Without decay at `beta = l2 = 0`
    /// the weight read from such sums was `±inf`: every prediction after it
    /// infinite, and every row skipped by the overflow guard, for the rest
    /// of the stream (review 2026-10-05, CC2). The fit is held to the stream
    /// with a row of weight `1e-100` in its place, whose gradient squares:
    /// the two rows count alike in the rows' mean weight (PLAN 788), and
    /// the fits differ only by what gradients of `2e-170` and `2e-100`
    /// moved.
    #[test]
    fn a_row_too_light_to_square_leaves_the_rows_after_it_learning() {
        let mut c = cfg(1, 1);
        c.decay = Decay::Halflife(f64::INFINITY);
        c.beta = 0.0;
        c.l2 = 0.0;
        c.min_weight = 0.0;
        c.loss = FtrlLoss::Squared;
        let (mut light, mut without) = (Ftrl::new(c.clone()).unwrap(), Ftrl::new(c).unwrap());
        // A row of weight 1 first: the stream's own size is then 1, and the
        // light row is light beside it (a first row is the stream's own size
        // whatever its weight, PLAN 788).
        light.step(&[0.5], &[Some(2.0)], 0.0, 1.0);
        without.step(&[0.5], &[Some(2.0)], 0.0, 1.0);
        light.step(&[0.5], &[Some(2.0)], 0.0, 1e-170);
        without.step(&[0.5], &[Some(2.0)], 0.0, 1e-100);
        for i in 1..12 {
            let y = 2.0 + 0.1 * f64::from(i);
            let (a, b) = (
                light.step(&[0.5], &[Some(y)], 1.0, 1.0).pred[0],
                without.step(&[0.5], &[Some(y)], 1.0, 1.0).pred[0],
            );
            assert!(a.is_finite(), "row {i}: {a}");
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                "row {i}: {a} against {b}"
            );
        }
        let last = light.predict(&[0.5], 1.0).pred[0];
        assert!(
            last > 0.5,
            "the fit learned the rows after the light one: {last}"
        );
    }

    /// The bank's per-target `min_weight` gate reads each target's own
    /// weight through the trait: `true`, and one entry a target, the decayed
    /// weight of the rows that carried it -- a sparse second target its own
    /// rows only (task 158, E14; the mutation run of 2026-10-05 left the
    /// body replaced by `true` or `false` alive).
    #[test]
    fn the_trait_reports_each_targets_own_weight() {
        use crate::OnlineModel;
        let mut c = cfg(2, 2);
        c.decay = Decay::Halflife(10.0);
        c.loss = FtrlLoss::Squared;
        let mut m = Ftrl::new(c).unwrap();
        let lam = Decay::Halflife(10.0).factor(1.0);
        let (mut want0, mut want1) = (0.0f64, 0.0f64);
        let mut s = 3u64;
        for i in 0..30 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let w = 0.5 + lcg(&mut s).abs();
            let y1 = (i % 4 == 1).then_some(x[1]);
            m.step(&x, &[Some(x[0]), y1], if i == 0 { 0.0 } else { 1.0 }, w);
            let f = if i == 0 { 1.0 } else { lam };
            want0 = f * want0 + w;
            want1 = f * want1 + if y1.is_some() { w } else { 0.0 };
        }
        let mut out = vec![7.0; 5];
        assert!(m.target_n_eff_into(&mut out));
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(
            (out[0] - want0).abs() <= 1e-12 * want0,
            "{out:?} against {want0}"
        );
        assert!(
            (out[1] - want1).abs() <= 1e-12 * want1,
            "{out:?} against {want1}"
        );
        assert!(
            out[1] < 0.5 * out[0],
            "the sparse target's own weight: {out:?}"
        );
    }

    /// One corruption per accumulator and of the decay each target is owed,
    /// each refused alone.
    #[test]
    fn each_part_of_a_state_is_checked_alone() {
        use crate::{ModelState, StateError};
        let mut c = cfg(2, 2);
        c.decay = Decay::Halflife(20.0);
        let mut m = Ftrl::new(c).unwrap();
        m.step(&[0.5, -1.0], &[Some(1.0), Some(0.0)], 0.0, 1.0);
        m.step(&[1.5, 0.2], &[None, Some(1.0)], 1.0, 1.0);
        let restored = |f: &dyn Fn(&mut Ftrl)| {
            let mut s = m.state();
            let ModelState::Ftrl(inner) = &mut s.model else {
                unreachable!()
            };
            f(inner);
            Ftrl::restore(&s)
        };
        assert_eq!(restored(&|_| {}).unwrap(), m);
        type Corruption<'a> = (&'a str, &'a dyn Fn(&mut Ftrl));
        let parts: [Corruption; 5] = [
            ("a target short in n", &|f: &mut Ftrl| {
                f.n.pop();
            }),
            ("a coordinate short in n", &|f: &mut Ftrl| {
                f.n[1].pop();
            }),
            ("a target short in zz", &|f: &mut Ftrl| {
                f.zz.pop();
            }),
            ("no prox", &|f: &mut Ftrl| f.prox.clear()),
            ("no pending decay", &|f: &mut Ftrl| f.pending.clear()),
        ];
        for (what, corrupt) in parts {
            match restored(corrupt) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
                other => panic!("{what}: {other:?}"),
            }
        }
    }

    /// Review 2026-12-11, GLM-01: under a finite half-life, round 0's
    /// `beta/alpha` ages with `prox`, so a settled level survives a multi-
    /// half-life gap without collapsing toward zero, and leading null targets
    /// do not prematurely decay `beta/alpha` before a target sees its first
    /// label.
    #[test]
    fn aged_prior_preserves_level_across_gap_and_leading_nulls() {
        let c = intercept_only(Decay::Halflife(100.0));
        let (_, mut m) = fit_constant(&c, 5.0, 5_000);
        let before = m.coefficients()[0][0];
        assert!((before - 5.0).abs() < 0.02, "pre-gap level: {before}");
        // A zero-residual teaching row after a 5-HL gap must leave the level
        // unchanged (aged beta/alpha cancels with aged zz; un-aged beta/alpha
        // would collapse the level by ~32x toward 0).
        let mut m_exact = m.clone();
        let step_exact = m_exact.step(&[0.0], &[Some(before)], 500.0, 1.0);
        assert_eq!(step_exact.pred[0].to_bits(), before.to_bits());
        let after_exact = m_exact.coefficients()[0][0];
        assert!(
            (after_exact - before).abs() < 1e-12,
            "zero-residual row after 5-HL gap moved level: {before} -> {after_exact}"
        );
        // 5-half-life gap then teaching rows at y = 5.0: prediction preserves
        // the level and the single-row move stays bounded by `alpha` instead
        // of collapsing toward 0.
        let step = m.step(&[0.0], &[Some(5.0)], 500.0, 1.0);
        assert_eq!(step.pred[0].to_bits(), before.to_bits());
        let b0 = m.coefficients()[0][0];
        assert!(
            (b0 - before).abs() <= c.alpha + 1e-12,
            "step exceeded alpha after 5-HL gap: {before} -> {b0}"
        );
        assert!((b0 - 5.0).abs() < 0.15, "collapsed after 5-HL gap: {b0}");
        for _ in 0..20 {
            m.step(&[0.0], &[Some(5.0)], 1.0, 1.0);
        }
        let b_rec = m.coefficients()[0][0];
        assert!((b_rec - 5.0).abs() < 0.05, "did not settle back: {b_rec}");

        // Leading null targets on target 1 do not decay its initial beta/alpha.
        let mut c2 = cfg(1, 2);
        c2.decay = Decay::Halflife(50.0);
        c2.min_weight = 0.0;
        let mut delayed = Ftrl::new(c2).unwrap();
        let mut c1 = cfg(1, 1);
        c1.decay = Decay::Halflife(50.0);
        c1.min_weight = 0.0;
        let mut fresh = Ftrl::new(c1).unwrap();
        for i in 0..500 {
            delayed.step(
                &[0.5],
                &[Some(1.0), None],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        for i in 0..30 {
            let x = [(i as f64 - 15.0) * 0.1];
            let y = f64::from(i % 3 != 0);
            let pd = delayed.step(&x, &[Some(1.0), Some(y)], 1.0, 1.0).pred[1];
            let pf = fresh
                .step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0)
                .pred[0];
            assert_eq!(pd.to_bits(), pf.to_bits(), "row {i}: {pd} vs {pf}");
        }
    }

    /// GLF-01: decayed logistic FTRL uses predictable Fisher information
    /// `p(1 - p)(z w)²` + `max_step` (default 1.0), so rare events track the
    /// realized event rate cleanly instead of reading 2-16× low; `max_step`
    /// refuses `<= 0` and `NaN`, accepts `inf`.
    #[test]
    fn glf01_decayed_logistic_rare_events_and_max_step_validation() {
        for bad in [0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
            let mut c = cfg(1, 1);
            c.max_step = Some(bad);
            let e = Ftrl::new(c).unwrap_err();
            assert!(e.contains("max_step"), "{bad}: {e}");
        }
        let mut ok_inf = cfg(1, 1);
        ok_inf.max_step = Some(f64::INFINITY);
        assert!(Ftrl::new(ok_inf).is_ok());

        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let next_u01 = |state: &mut u64| -> f64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        // ~1.5% rare event rate with a real feature slope (`logit = -4.5 + 0.8 x`).
        let n = 16_000;
        let data: Vec<(f64, f64)> = (0..n)
            .map(|_| {
                let u1 = next_u01(&mut rng).max(1e-12);
                let u2 = next_u01(&mut rng);
                let x = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                let p = sigmoid(-4.5 + 0.8 * x);
                let y = if next_u01(&mut rng) < p { 1.0 } else { 0.0 };
                (x, y)
            })
            .collect();
        for hl in [60.0, 200.0, 1000.0] {
            let mut c = cfg(1, 1);
            c.decay = Decay::Halflife(hl);
            c.l2 = 0.0;
            c.standardize = true;
            c.min_weight = 5.0;
            let mut m = Ftrl::new(c).unwrap();
            let (mut sum_p, mut sum_y, mut cnt) = (0.0, 0.0, 0usize);
            for (t, &(x, y)) in data.iter().enumerate() {
                let p = m
                    .step(&[x], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0)
                    .pred[0];
                if t >= n / 2 && p.is_finite() {
                    sum_p += p;
                    sum_y += y;
                    cnt += 1;
                }
            }
            let ratio = sum_p / sum_y;
            assert!(
                (0.75..=1.30).contains(&ratio),
                "hl={hl}: mean_p={:.5} mean_y={:.5} ratio={ratio:.3} (cnt={cnt})",
                sum_p / cnt as f64,
                sum_y / cnt as f64
            );
        }
    }

    /// GLF-02: clamping the linear predictor to `±30` keeps predictions
    /// strictly inside `(0, 1)` on separable windows and enables prompt
    /// recovery after a regime reversal.
    #[test]
    fn glf02_separable_window_never_saturates_and_recovers_on_reversal() {
        let mut c = cfg(1, 1);
        c.decay = Decay::Halflife(100.0);
        c.l2 = 0.0;
        c.standardize = true;
        c.min_weight = 0.0;
        let mut m = Ftrl::new(c).unwrap();
        for t in 0..1000 {
            let x = if t % 2 == 0 { 1.0 } else { -1.0 };
            let y = if x > 0.0 { 1.0 } else { 0.0 };
            let p = m
                .step(&[x], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0)
                .pred[0];
            assert!(p > 0.0 && p < 1.0, "saturated at t={t}: p={p}");
        }
        // Regime reverses: y = 1 when x < 0.
        let mut recovered = None;
        for t in 0..300 {
            let x = if t % 2 == 0 { 1.0 } else { -1.0 };
            let y = if x < 0.0 { 1.0 } else { 0.0 };
            let p = m.step(&[x], &[Some(y)], 1.0, 1.0).pred[0];
            assert!(p > 0.0 && p < 1.0, "saturated on reversal t={t}: p={p}");
            if x < 0.0 && p > 0.5 && recovered.is_none() {
                recovered = Some(t);
            }
        }
        assert!(
            recovered.is_some_and(|t| t < 100),
            "slow reversal recovery: {recovered:?}"
        );
    }
}

#[cfg(test)]
#[path = "ftrl/standardize_tests.rs"]
mod standardize_tests;

#[cfg(test)]
#[path = "ftrl/survivor_tests.rs"]
mod survivor_tests;

#[cfg(test)]
#[path = "ftrl/late_row_tests.rs"]
mod late_row_tests;

#[cfg(test)]
#[path = "ftrl/edge_tests.rs"]
mod edge_tests;

#[cfg(test)]
#[path = "ftrl/reference_tests.rs"]
mod reference_tests;
