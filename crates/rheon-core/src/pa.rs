//! Passive-aggressive regression (docs/ENHANCEMENTS.md E17).
//!
//! Crammer et al. (2006). Each row poses a constraint — "get within `eps` of
//! this target" — and the update makes the *smallest* change to the
//! coefficients that satisfies it. Passive when the constraint already holds,
//! aggressive when it does not; there is no learning rate to tune.
//!
//! With `p = z·b`, `loss = max(0, |y − p| − eps·σ_y)` and `s = ||z||²`:
//!
//! ```text
//! PA    tau = loss / s                    (unbounded step)
//! PA-I  tau = min(C, loss / s)            (step capped at C)
//! PA-II tau = loss / (s + 1 / (2C))       (step damped by C)
//! u     = Σλ^a w / Σλ^a                (the rows' mean weight, row in)
//! b    += min(w / u, 1) * tau * sign(y − p) * z
//! ```
//!
//! With an intercept, `z` carries it as a constant 1, so it is inside
//! `s = ||z||²` -- Crammer et al.'s augmented form -- where river's
//! `PARegressor` and sklearn keep the intercept outside the norm: the one
//! difference T-S18 has to map (review 2026-09-12, D10).
//!
//! **The tube is in units of `σ_y`**, the target's own EW standard
//! deviation as the row arrives: the spread of `y` around its EW mean, over
//! the rows that carried the target with a weight above 0, on the model's
//! clock, the row's own `y` joining after it is judged, its squared
//! deviation held to what the rows before it add up to ([`crate::spread`],
//! *The tube's spread*). Until the target has a spread -- fewer than two
//! weighted rows, or every `y` the same -- the tube has no width and every
//! row teaches. A tube in the target's own units left a target in
//! hundredths inside it on every row, passive for ever: every prediction
//! 0.0 and R² -0.051 where the unscaled target scored 0.961 (docs/PLAN.md
//! task 195, review round 4 CC4). Under the unbounded step a target scaled
//! by `c` then fits as the unscaled one, scaled by `c`; `C` caps `tau` in
//! the target's units over `s`'s. The tube was drawn in the residual's
//! spread at first, as `huber`'s cut is, and a fit from zero coefficients
//! has the target's whole level for its first residuals: a target at 1,000
//! in a spread of 2 drew a tube of `eps = 0.1` about 100 wide, held every
//! later row in it, and without decay never narrowed it, R² −52 at a
//! half-life of 1e9 (docs/PLAN.md task 202). `y`'s own spread does not read the fit.
//!
//! **`C` is in the target's units** (review round 5, G5). Under PA-I it caps
//! `tau`, in the target's units over `s`'s, so the same `C` binds on every
//! row of a target in thousands and on none of one in thousandths, and the
//! figures below are for a target of spread about 2. Under PA-II `C` enters
//! as `1/(2C)` beside `s`, in `s`'s units, so it is free of the target's:
//! under PA and PA-II a target scaled by `k` fits as the unscaled one,
//! scaled by `k`, and under PA-I only while the cap does not bind.
//!
//! **In units of the noise**, on a target a fit predicts to `R²`, `σ_y =
//! σ_noise / √(1 − R²)`: the tube is `eps / √(1 − R²)` noise standard
//! deviations wide, at `eps = 0.01` 0.014 of them at R² 0.5, 0.067 at
//! 0.978, 0.2 at 0.9975, 0.71 at 0.9998 and 2.2 at 0.99998. A tube well
//! inside the noise damps nothing, since every row outside it is projected
//! onto its edge; only a cap that binds damps then. A wider tube damps too
//! while the cap does not bind: the fit moves only on the rows in the
//! noise's tails, and they keep pulling it back. A tube many noise standard
//! deviations wide holds the fit wherever it first lands inside it. Task
//! 207's sweep (PA-I, one feature, a target of spread about 2, no decay;
//! the out-of-sample error above the noise, in noise variances, median over
//! seeds): at R² 0.978 the defaults (`eps = 0.01`, `C = 1`) leave 1.15,
//! `C = 0.1` 0.33, `eps = 0.1` 0.57 and `eps = 0.5` 0.06; at R² 0.99998 the
//! defaults and `C = 0.1` leave 0.14, `eps = 0.1` 65 (25 to 347 over 20
//! seeds) and `eps = 0.5` 1,496 (re-measured on 2026-12-02 with the warm-up
//! by its condition: 1.16, 0.34, 0.59, 0.07; 0.14, 0.14, 36 (21 to 335) and
//! 1,195; the `pa` docstring's Notes hold these). The sweep kept `eps = 0.01` by the
//! smallest worst regret over 108 streams and the three modes. The
//! residual's spread capped by the target's, measured beside `σ_y`, kept a
//! start-up residual in its spread for ever without decay, and under PA-II
//! left a target at a level of 1,000 at R² 0.76 to 0.80.
//!
//! **`standardize`** reads `z` as the features standardized against their
//! EW moments with the row admitted, `sgd`'s scaler, its rule, its unit
//! of weight (one row's of the stream) and its warm-up ([`crate::Sgd`],
//! [`crate::SgdCfg::standardize`],
//! [`crate::Warmup`]; docs/PLAN.md task 206), so `s` and `C` stop being in
//! the features' units: `z = M x̃`, `x̃ = [1, x]`, `z_0 = 1` and `z_i = (x_i −
//! m_i) / s_i` (`z_i = x_i / s_i`, the root of the raw second moment,
//! without an intercept).
//!
//! - **While the scaler warms up**, until every feature's variance is known
//!   to a relative standard error of 0.3 ([`crate::Warmup`]), `b` is in the
//!   coordinates of the moments, `p =
//!   z·b`, the step is the one above, and the coefficients are read out in
//!   the caller's units through the moments as they stand; a box or a sum is
//!   projected in the standardized coordinates, the bounds scaled as `sgd`
//!   scales them.
//! - **On the row every scale is known** the coefficients are read out so
//!   once and held in the caller's units; **after it** `p = x̃·b`, and the
//!   step is mapped by the row's map:
//!
//! ```text
//! Δβ   = min(w/u, 1) · tau · sign(y − p) · z    the step in the row's coordinates
//! Δb   = Mᵀ Δβ:   Δb_i = Δβ_i / s_i,   Δb_0 = Δβ_0 − Σ_i m_i Δb_i
//! ```
//!
//! The projection survives the map: `x̃ᵀΔb = (M x̃)ᵀΔβ = zᵀΔβ = min(w/u, 1)·
//! tau·sign·||z||²`, so an uncapped step at the stream's own size still puts
//! the row on its tube's edge, `|y − x̃ᵀ(b + Δb)| = eps·σ_y`, and a lighter
//! one goes `w/u` of the way, where read through the scaler after it
//! learned the row at its weight the fraction was not that (review
//! 2026-09-12, D5). A prediction reads no moment, so it never moves because
//! the scaler did; read through the moments as they stood it moved with
//! their wander under a finite half-life, 31.8 noise variances of
//! out-of-sample error at R² 0.99998 and a half-life of 50 where the
//! unstandardized fit paid 0.18 (review round 5, G1). A box or a sum bounds
//! the coefficients in the caller's units and is projected in the metric of
//! the row's standardized coordinates after each step, as `sgd`'s is
//! ([`crate::SgdCfg::constraint`]). A step whose `Δb` is not finite
//! teaches nothing.
//!
//! **Weight note.** A weight says how much a row counts against the
//! others, so it is read in the stream's own unit: `u = Σλ^a w / Σλ^a`
//! over the rows of weight above 0 that carried the target, with the row
//! in, the rows' decayed mean weight ([`crate::own_size`]; 1 to the bit at
//! weights of 0 and 1, `c` at weights all `c`). A row lighter
//! than `u` takes `w/u` of its step; one heavier counts as one of `u`'s. The
//! update is a projection onto the row's constraint, and repeating a
//! projection changes nothing, so there is no "two observations" to emulate
//! -- scaling past the projection would overshoot it. Read in the weights'
//! own units, as it was, a stream at weights times `1e-3` took a thousandth
//! of every step, and one at weights times `1e3` the whole step on every row,
//! however the weights varied; in the stream's own unit weights times any
//! constant give the same fit (times a power of two, to the bit). The first
//! row is the stream's own size and takes its whole step, whatever its
//! weight. A row far heavier than the rest makes the rest light beside it
//! until it fades: it is most of the stream's weight. sklearn's
//! `sample_weight` scales the step uncapped and river's `PARegressor` takes
//! no weight, so a comparison with either holds at weights of 1 (T-S18;
//! D10).
//!
//! **Decay note.** The coefficients keep no accumulators, so there is
//! nothing in them for the clock to decay: each step fully satisfies the
//! current row's constraint and older rows survive only through the
//! coefficients they left behind. The clock decays `n_eff`, so
//! `min_weight` means the same thing as elsewhere, and it decays each
//! target's own weight, the scaler under `standardize` and the target's
//! spread the tube is drawn in. The coefficients have no half-life -- so after
//! a gap `min_weight` can withhold a fit exactly as good as the one before
//! it, which is `ewridge`'s behaviour too (a mean-form fit does not move on
//! a gap either): the library's convention rather than `pa`'s (CLAUDE.md
//! rule 8; D10). Use PA-I/PA-II (a finite `c`) when that aggressiveness is
//! a problem: an outlier otherwise moves the fit as far as it takes to
//! satisfy the outlier.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::sgd::{
    scales_of, standardize_row, standardize_row_learning, standardized, unscale_in_place, unscaled,
};
use crate::solve::{dot_aug, dot_aug_inline};
use crate::spread::{Hold, Repeats, TargetSpread, YoungSpreads};
use crate::{Constraint, Decay, EwDiag, Warmup};

/// The intercept's slot of the row `[1, x]`, read in place of a copy.
const INTERCEPT: [f64; 1] = [1.0];

/// The row a step reads, as its intercept part and its slopes' part: `[1]`
/// and `x` where they stand when `direct` (no scaler), else `zbuf` split at
/// `off`. The same values in the same order as one `[1, x]` slice, so a sum
/// that folds the first part and then the second forms the same bits.
fn row_parts<'a>(
    direct: bool,
    off: usize,
    x: &'a [f64],
    zbuf: &'a [f64],
) -> (&'a [f64], &'a [f64]) {
    if direct {
        (&INTERCEPT[..off], x)
    } else {
        zbuf.split_at(off)
    }
}

/// Which passive-aggressive variant (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaMode {
    /// Unbounded step: satisfies the constraint exactly.
    Pa,
    /// Step capped at `c`.
    #[default]
    Pa1,
    /// Step damped by `c`.
    Pa2,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    pub mode: PaMode,
    /// Aggressiveness. Under [`PaMode::Pa1`] a cap on `tau`, which is in the
    /// target's units over `||z||²`'s: the features' own, or standardized
    /// ones under `standardize`. Under [`PaMode::Pa2`] the damping `1/(2c)`
    /// beside `||z||²`, in its units and free of the target's (the module
    /// docs). Ignored by [`PaMode::Pa`]; `inf` caps nothing, so either
    /// bounded mode is [`PaMode::Pa`] exactly.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub c: f64,
    /// Half-width of the insensitive tube, in units of the target's own EW
    /// standard deviation: rows already this close are passive. The module
    /// docs give its width in units of the noise.
    pub eps: f64,
    pub min_weight: f64,
    /// Box and/or sum constraint on the slopes, imposed by Euclidean
    /// projection after each update (ENHANCEMENTS E40); the intercept is
    /// free. The initial `0` is projected too. A projected step no longer
    /// satisfies the row's margin exactly -- it is the closest feasible
    /// coefficient to the one that would. Under `standardize` the
    /// projection is taken in the standardized coordinates, as `sgd`'s is:
    /// while the scaler warms up on the coefficients held there, and after
    /// it on the coefficients in the caller's units, in the metric of the
    /// row's coordinates (the module docs).
    #[serde(default)]
    pub constraint: Option<Constraint>,
    /// Standardize the features against their EW moments, `sgd`'s scaler
    /// and its warm-up, past which the coefficients are held in the
    /// caller's units (the module docs; docs/PLAN.md tasks 195, U2, and
    /// 206).
    #[serde(default)]
    pub standardize: bool,
    /// Decay-weighted Polyak–Ruppert averaging of the live iterates.
    /// When true, predictions and [`Pa::coefficients`] serve the running
    /// decay-weighted average while the live iterate continues updating from
    /// its own predictions.
    #[serde(default, skip_serializing_if = "is_false")]
    pub average: bool,
    /// The least distance from its running mean, in the target's running
    /// standard deviations, at which a far target is held in the spread `eps`
    /// is a multiple of: `max(√(W'/w), t)` of them, `W'/w` the memory's
    /// weight in rows of this one's ([`crate::spread`], *The tube's spread*).
    /// Above 0; `inf` holds none, and the state then keeps nothing for it.
    /// Written where it is not the default. A state of schema 78 without it is
    /// at the default; one saved earlier held no target and goes on at `inf`
    /// ([`Pa::restore`]).
    #[serde(
        default = "crate::spread::threshold_default",
        with = "crate::humanfloat::f64_or_tag",
        skip_serializing_if = "crate::spread::is_threshold_default"
    )]
    pub eps_outlier_threshold: f64,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl PaCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("pa: {e}")));
        no.take(crate::model::check_dims(
            "pa",
            self.n_features,
            self.n_targets,
        ));
        if self.c <= 0.0 || self.c.is_nan() {
            no.refuse(format!(
                "pa: c must be above 0, but it is {}. Set c to a positive value: the larger it \
                 is, the further one row can move the coefficients.",
                self.c
            ));
        }
        if self.eps < 0.0 || self.eps.is_nan() {
            no.refuse(format!(
                "pa: eps must be at least 0, but it is {}. Set eps to how far a prediction may \
                 miss before the model steps, in standard deviations of the target, such as \
                 the default 0.01, or to 0 to step at every miss.",
                self.eps
            ));
        }
        no.take(crate::spread::check_threshold(
            "pa",
            self.eps_outlier_threshold,
        ));
        if let Some(c) = &self.constraint {
            no.take(c.validate(self.n_features, "pa"));
        }
        no.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pa {
    cfg: PaCfg,
    /// Running feature means and variances, under `standardize`.
    scaler: Option<EwDiag>,
    /// The scaler's warm-up count, and whether it has switched the fit to
    /// the caller's units (the module docs; schema 47). Untouched without a
    /// scaler.
    warmup: Warmup,
    /// Coefficients per target: in the standardized coordinates of the
    /// moments as they stand while a scaler warms up, in the caller's
    /// units without one or after it (docs/PLAN.md task 206).
    beta: Vec<Vec<f64>>,
    w_sum: f64,
    /// Per target, the weight of the rows that carried it, decayed: what its
    /// `min_weight` is checked against (hard rule 8, docs/PLAN.md task 115
    /// (d)). `w_sum` stood in for it, so ten rows with a null target met
    /// `min_weight = 10` with every coefficient at zero.
    w_target: Vec<f64>,
    /// Per target, the EW mean and variance of the target itself: the unit
    /// `eps` is in (the module docs; docs/PLAN.md task 202).
    spread: TargetSpread,
    /// Per target, the first rows of `spread`, held until it is known
    /// ([`crate::spread`], *The tube's spread*): none once every target's
    /// is, and then not written, and none where no far target is held.
    #[serde(default, skip_serializing_if = "YoungSpreads::is_empty")]
    young_spread: YoungSpreads,
    /// Per target, its last value and the weight of its rows that repeat
    /// ([`crate::spread`]): none before a first row, and where no far target
    /// is held.
    #[serde(default, skip_serializing_if = "Repeats::is_empty")]
    repeats: Repeats,
    /// Decay-weighted Polyak–Ruppert average of the live iterates when
    /// [`PaCfg::average`] is true; `None` otherwise, and then not written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    avg: Option<crate::sgd::variants::AvgState>,
    /// The row the model sees, `[1, z]`: the features as they stand, or
    /// standardized under a scaler.
    #[serde(skip)]
    zbuf: Vec<f64>,
    /// Once the fit is held in the caller's units, the rest of the row's
    /// map: the mean `m_i` and scale `s_i` each feature is standardized by.
    #[serde(skip)]
    mbuf: Vec<f64>,
    #[serde(skip)]
    sbuf: Vec<f64>,
    /// The step in the caller's units, `Δb`, formed whole before any
    /// coefficient moves; the slopes before a projection after it.
    #[serde(skip)]
    dbuf: Vec<f64>,
    /// The raw row `[1, x]` the scaler is updated with.
    #[serde(skip)]
    rawbuf: Vec<f64>,
    /// Scratch for the projection.
    #[serde(skip)]
    pbuf: crate::constraint::Scratch,
    /// Which targets stepped this row (kept under a constraint only).
    #[serde(skip)]
    learned: Vec<bool>,
    /// Under `average`, which targets' iterates the row counts, for the
    /// fold after the targets' loop.
    #[serde(skip)]
    avg_taught: Vec<bool>,
    /// Per target, `Σw²` of the rows that carried it, aged as `w_target`
    /// by the square of the decay: kept while the default `min_weight`
    /// floor reads Kish's size `w_target² / Σw²`
    /// ([`OnlineModel::min_weight_kish`]), and empty, and not written,
    /// while the floor reads the weight (schema 75).
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the weights' own size `u` ([`crate::own_size`]): the
    /// rows' decayed mean weight over the rows of weight above 0 that
    /// carried it, aged as `w_target` is. A row's step reads its weight over
    /// it, `min(w/u, 1)`. Empty, and not written, while every one is 1, as
    /// at weights of 0 and 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
}

// The held rows the scaler learned as they were read, counted for the tests.
#[cfg(test)]
thread_local! {
    static LEARNED_BY_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// `predict`'s standardized row, as `sgd`'s.
    static PREDICT_Z: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Pa {
    pub fn new(cfg: PaCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let m = cfg.n_targets;
        let mut beta = vec![vec![0.0; k]; m];
        if let Some(c) = &cfg.constraint {
            let off = usize::from(cfg.fit_intercept);
            let mut scratch = crate::constraint::Scratch::default();
            for b in beta.iter_mut() {
                c.project(&mut b[off..], None, &mut scratch);
            }
        }
        let avg = cfg
            .average
            .then(|| crate::sgd::variants::AvgState::new(&beta));
        Ok(Self {
            scaler: cfg.standardize.then(|| EwDiag::new(k)),
            warmup: Warmup::default(),
            beta,
            w_sum: 0.0,
            w_target: vec![0.0; m],
            spread: TargetSpread::new(m),
            young_spread: YoungSpreads::default(),
            repeats: Repeats::default(),
            avg,
            zbuf: vec![0.0; k],
            mbuf: vec![0.0; k],
            sbuf: vec![1.0; k],
            dbuf: vec![0.0; k],
            rawbuf: vec![0.0; k],
            pbuf: crate::constraint::Scratch::default(),
            learned: Vec::new(),
            avg_taught: Vec::new(),
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &PaCfg {
        &self.cfg
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated: `false`, and `dst` untouched, where there is no row `j`
    /// or it is not `dst`'s length. The same numbers, to the bit.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        let coef = self.avg.as_ref().map_or(&self.beta, |a| &a.beta);
        let Some(row) = coef.get(j) else {
            return false;
        };
        match &self.scaler {
            Some(sc) if !self.warmup.switched() => {
                if sc.k() != dst.len() || row.len() < dst.len() {
                    return false;
                }
                dst.copy_from_slice(&row[..dst.len()]);
                unscale_in_place(dst, sc, self.cfg.fit_intercept);
            }
            _ => {
                if row.len() != dst.len() {
                    return false;
                }
                dst.copy_from_slice(row);
            }
        }
        true
    }

    /// Coefficients in the caller's units: while a scaler warms up, the
    /// slopes over each feature's scale as it stands, the intercept
    /// absorbing the means, as `sgd`'s are read out; without one, or once
    /// it has, the state itself (the module docs). When [`PaCfg::average`]
    /// is true, returns the averaged coefficients.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let coef = self.avg.as_ref().map_or(&self.beta, |a| &a.beta);
        match &self.scaler {
            Some(sc) if !self.warmup.switched() => unscaled(coef, sc, self.cfg.fit_intercept),
            _ => coef.clone(),
        }
    }

    /// The scaler's warm-up ([`crate::Warmup`]): how many rows it has
    /// learned, and whether the fit is held in the caller's units.
    pub fn warmup(&self) -> &Warmup {
        &self.warmup
    }

    /// Whether the fit is still the warm-up's: a scaler that has not yet
    /// switched the fit to the caller's units. `false` without one.
    pub fn scaler_warming(&self) -> bool {
        self.scaler.is_some() && !self.warmup.switched()
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Target `j`'s weights' own size `u` ([`crate::own_size`]): the weight
    /// a row takes its whole step at. 1 at weights of 0 and 1.
    pub fn own_size(&self, j: usize) -> f64 {
        crate::own_size::of(&self.own_size, j)
    }

    /// Per target, the weight of the rows that carried it: what its
    /// `min_weight` is checked against.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// Per target, the EW variance of the target itself, `σ_y²`: the
    /// square of the unit `eps` is in (the module docs).
    pub fn target_variance(&self) -> Vec<f64> {
        self.spread.vars()
    }

    /// Target `j`'s tube half-width: `eps·σ_y` once `σ_y²` is finite and
    /// above 0, and no width before -- fewer than two weighted rows, or
    /// every `y` the same ([`crate::spread`]).
    fn tube(&self, j: usize) -> f64 {
        self.spread.band(j, self.cfg.eps)
    }

    fn ensure_buffers(&mut self) {
        let k = self.cfg.k_total();
        if self.zbuf.len() != k {
            self.zbuf = vec![0.0; k];
        }
        if self.mbuf.len() != k {
            self.mbuf = vec![0.0; k];
            self.sbuf = vec![1.0; k];
            self.dbuf = vec![0.0; k];
        }
        if self.rawbuf.len() != k {
            self.rawbuf = vec![0.0; k];
        }
    }

    /// Target `j`'s step once the fit is held in the caller's units (the
    /// module docs): `Δβ = step · z` in the row's standardized coordinates,
    /// mapped by the row's map, `Δb_i = Δβ_i / s_i` and `Δb_0 = Δβ_0 −
    /// Σ_i m_i Δb_i`. Formed whole before anything moves; a step that would
    /// make a coefficient infinite -- `Δβ_i / s_i` for a feature of all but
    /// no spread -- teaches nothing, and `false` says so.
    fn step_mapped(&mut self, j: usize, off: usize, step: f64) -> bool {
        let Self {
            beta,
            zbuf,
            mbuf,
            sbuf,
            dbuf,
            ..
        } = self;
        let b = beta[j].as_mut_slice();
        let n = b.len();
        let (zs, ss, ms, ds) = (&zbuf[..n], &sbuf[..n], &mbuf[..n], &mut dbuf[..n]);
        let mut shift = 0.0;
        for ((((&bi, &zi), &si), &mi), di) in b[off..]
            .iter()
            .zip(&zs[off..])
            .zip(&ss[off..])
            .zip(&ms[off..])
            .zip(&mut ds[off..])
        {
            let db = step * zi / si;
            if !(bi + db).is_finite() {
                return false;
            }
            *di = db;
            shift += mi * db;
        }
        if off == 1 {
            let db = step - shift;
            if !(b[0] + db).is_finite() {
                return false;
            }
            ds[0] = db;
        }
        for (bi, di) in b.iter_mut().zip(ds.iter()) {
            *bi += di;
        }
        true
    }

    /// Project target `j`'s slopes, held in the caller's units, on the
    /// constraint ([`PaCfg::constraint`]): in the metric of the row's
    /// standardized coordinates, the intercept keeping its standardized
    /// value `b_0 + Σ m_i b_i`, as `sgd`'s does.
    fn project_mapped(&mut self, j: usize, off: usize) {
        let Self {
            cfg,
            beta,
            pbuf,
            mbuf,
            sbuf,
            dbuf,
            ..
        } = self;
        let c = cfg.constraint.as_ref().expect("a constraint to project on");
        let b = &mut beta[j];
        dbuf[off..].copy_from_slice(&b[off..]);
        c.project_in_units(&mut b[off..], &sbuf[off..], pbuf);
        if off == 1 {
            let mut shift = 0.0;
            for i in 1..b.len() {
                shift += mbuf[i] * (dbuf[i] - b[i]);
            }
            b[0] += shift;
        }
    }
}

impl Pa {
    #[cold]
    #[inline(never)]
    fn predict_avg_target(&self, j: usize, held: bool, direct: bool, off: usize, x: &[f64]) -> f64 {
        let avg = self.avg.as_ref().expect("checked above");
        if held {
            dot_aug(&avg.beta[j], x, self.cfg.fit_intercept)
        } else {
            let (b0, slopes) = avg.beta[j].split_at(off);
            let (head, tail) = row_parts(direct, off, x, &self.zbuf);
            if tail.len() >= 4 {
                dot_aug(&avg.beta[j], tail, self.cfg.fit_intercept)
            } else {
                head.iter()
                    .zip(b0)
                    .map(|(z, b)| z * b)
                    .chain(tail.iter().zip(slopes).map(|(z, b)| z * b))
                    .sum()
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn update_avg(&mut self, avg_taught: &[bool], lam: f64, weight: f64) {
        if let Some(avg) = self.avg.as_mut() {
            for (j, &taught) in avg_taught.iter().enumerate().take(self.cfg.n_targets) {
                if taught {
                    avg.learn(j, lam, weight, &self.beta[j]);
                } else {
                    avg.age(j, lam);
                }
            }
        }
    }
}

impl OnlineModel for Pa {
    /// The scaler's warm-up, the weights' own sizes and a young spread's
    /// rows, each written from the first row that gives it something to
    /// hold: a spread that holds no far target keeps none.
    fn unsolved_fit_bytes(&self) -> u64 {
        let warmup = if self.cfg.standardize {
            self.warmup.unwritten_bytes(self.cfg.n_features)
        } else {
            0
        };
        let tube = if self.cfg.eps_outlier_threshold == f64::INFINITY {
            0
        } else {
            self.spread
                .unheld_young_bytes(&self.young_spread, "young_spread")
                .saturating_add(self.repeats.unheld_bytes(self.cfg.n_targets, "repeats"))
        };
        warmup
            .saturating_add(crate::own_size::unwritten_bytes(
                &self.own_size,
                self.cfg.n_targets,
            ))
            .saturating_add(tube)
    }

    /// A young spread's rows ([`crate::spread`]).
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.young_spread.held_bytes())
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

    /// The step, into the caller's buffer (task 270, M-4). One copy of the
    /// step with and without `average`, whose prediction and fold are cold
    /// calls beside it (review 584, M6-7).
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
        let m = self.cfg.n_targets;
        let lam = self.cfg.decay.factor(d_clock);
        let off = usize::from(self.cfg.fit_intercept);

        // The row the model sees: `[1, x]`, or `[1, z]` standardized
        // against the moments with the row admitted, `sgd`'s rule; the raw
        // row updates the scaler afterwards, at the row's weight.
        //
        // Once the scaler has warmed up ([`crate::Warmup`]) the fit is held
        // in the caller's units: the prediction reads `x`, and the row's map
        // -- each feature's mean and scale beside `z` -- maps the step into
        // the caller's units (the module docs, docs/PLAN.md task 206).
        //
        // Without a scaler the row is `[1, x]` itself, read from `x` where
        // it stands rather than copied into `zbuf` (task 250): the same
        // values in the same order, so every sum below is formed to the
        // same bits.
        let held = self.warmup.switched();
        // As `sgd`: the weight the row is read at and the weight the
        // scaler's history keeps into it (`Warmup::read`).
        let (admit, floor) = self
            .warmup
            .read(self.scaler.as_ref().map_or(0.0, EwDiag::n_eff), weight);
        let direct = self.scaler.is_none();
        if !direct {
            if off == 1 {
                self.zbuf[0] = 1.0;
                self.rawbuf[0] = 1.0;
            }
            self.rawbuf[off..].copy_from_slice(x);
        }
        // As `sgd`'s: a held row read at its own weight is learned by its
        // read, and the scaler's update after the steps is not run.
        let mut learned = None;
        match &mut self.scaler {
            Some(sc) if held && admit == weight => {
                learned = standardize_row_learning(
                    sc,
                    off,
                    &self.rawbuf,
                    lam,
                    weight,
                    floor,
                    &mut self.zbuf[off..],
                    &mut self.mbuf[off..],
                    &mut self.sbuf[off..],
                );
                #[cfg(test)]
                LEARNED_BY_READ.with(|n| n.set(n.get() + usize::from(learned.is_some())));
            }
            Some(sc) if held => standardize_row(
                sc,
                off,
                x,
                lam,
                admit,
                floor,
                &mut self.zbuf[off..],
                &mut self.mbuf[off..],
                &mut self.sbuf[off..],
            ),
            Some(sc) => {
                for (z, v) in self.zbuf[off..]
                    .iter_mut()
                    .zip(standardized(sc, off, x, lam, admit, floor))
                {
                    *z = v;
                }
            }
            None => {}
        }

        // Before this row's update and before its decay -- the convention
        // every model reports and gates on, each target on its own weight.
        let n_eff = self.w_sum;
        let (head, tail) = row_parts(direct, off, x, &self.zbuf);
        let sq_norm: f64 = head.iter().chain(tail).map(|z| z * z).sum();

        out.pred.clear();
        out.pred.resize(m, f64::NAN);
        let pred = &mut out.pred;
        if self.cfg.constraint.is_some() {
            self.learned.clear();
            self.learned.resize(m, false);
        }
        // Under `average`, which targets' iterates this row counts -- every
        // learned row's, a passive one's too -- for the fold after the
        // loop; the model's own scratch, so a row allocates nothing.
        let track_avg = self.avg.is_some();
        let mut avg_taught = std::mem::take(&mut self.avg_taught);
        avg_taught.clear();
        if track_avg {
            avg_taught.resize(m, false);
        }
        for j in 0..m {
            let p: f64 = if held {
                // `x̃ᵀb`, in the caller's units: no moment is read.
                dot_aug_inline(&self.beta[j], x, self.cfg.fit_intercept)
            } else {
                // The intercept's product, then the slopes', folded in
                // that order: a `Chain`'s sum folds its halves in turn.
                let (b0, slopes) = self.beta[j].split_at(off);
                let (head, tail) = row_parts(direct, off, x, &self.zbuf);
                if tail.len() >= 4 {
                    dot_aug_inline(&self.beta[j], tail, self.cfg.fit_intercept)
                } else {
                    head.iter()
                        .zip(b0)
                        .map(|(z, b)| z * b)
                        .chain(tail.iter().zip(slopes).map(|(z, b)| z * b))
                        .sum()
                }
            };
            if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                pred[j] = if track_avg {
                    self.predict_avg_target(j, held, direct, off, x)
                } else {
                    p
                };
            }
            // The tube is drawn in the target's spread as the row arrives;
            // the row's own `y` joins it afterwards, whatever the fit, and
            // a row without the target or of weight 0 only ages it (the
            // module docs).
            let tube = self.tube(j);
            self.spread.learn(
                j,
                y[j],
                lam,
                weight,
                Hold {
                    threshold: self.cfg.eps_outlier_threshold,
                    young: &mut self.young_spread,
                    repeats: &mut self.repeats,
                },
            );
            // The weights' own size with the row in, over the rows that
            // carry the target, as `w_target` ages them below.
            let unit = if weight > 0.0 && y[j].is_some_and(f64::is_finite) {
                crate::own_size::learn(
                    &mut self.own_size,
                    m,
                    j,
                    lam * self.w_target[j],
                    weight,
                    late,
                )
            } else {
                1.0
            };
            let Some(yj) = y[j] else { continue };
            // `p` overflows when a feature at the input bound meets a large
            // coefficient; a step from an infinite loss would be permanent.
            if weight <= 0.0 || !yj.is_finite() || !p.is_finite() {
                continue;
            }
            let err = yj - p;
            if sq_norm <= 0.0 {
                if track_avg {
                    avg_taught[j] = true;
                }
                continue;
            }
            let loss = (err.abs() - tube).max(0.0);
            if loss == 0.0 {
                // Passive: the constraint already holds.
                if track_avg {
                    avg_taught[j] = true;
                }
                continue;
            }
            // The weight is read in the stream's own unit `u`: a row of the
            // stream's own size takes the whole projection, a lighter one its
            // share, so a half-weight row moves the fit half as far, and no
            // factor on every weight moves the fit (PLAN 788). A row heavier
            // than `u` counts as one of it: the update is a projection onto
            // this row's constraint, and a projection repeated is the same
            // projection -- scaling past it would overshoot (a constant
            // weight of 2 made plain PA oscillate for ever) and, since nothing
            // here decays, a weight at the input bound would move the fit by
            // 1e100 with no way back (docs/IMPROVEMENTS.md C2).
            let tau = (weight / unit).min(1.0)
                * match self.cfg.mode {
                    PaMode::Pa => loss / sq_norm,
                    PaMode::Pa1 => (loss / sq_norm).min(self.cfg.c),
                    PaMode::Pa2 => loss / (sq_norm + 0.5 / self.cfg.c),
                };
            let step = tau * err.signum();
            if held {
                // Mapped into the caller's units by the row's map, and
                // projected there.
                if self.step_mapped(j, off, step) {
                    if self.cfg.constraint.is_some() {
                        self.project_mapped(j, off);
                    }
                    if track_avg {
                        avg_taught[j] = true;
                    }
                }
                continue;
            }
            let (head, tail) = row_parts(direct, off, x, &self.zbuf);
            let (b0, slopes) = self.beta[j].split_at_mut(off);
            for (b, z) in b0.iter_mut().zip(head) {
                *b += step * z;
            }
            for (b, z) in slopes.iter_mut().zip(tail) {
                *b += step * z;
            }
            if let Some(l) = self.learned.get_mut(j) {
                *l = true;
            }
            if track_avg {
                avg_taught[j] = true;
            }
        }
        // The scaler learns the row, and the warm-up with it
        // (`Warmup::learn_row`): `true` on the row that switches the fit.
        let switches = match (&mut self.scaler, learned) {
            (Some(_), Some(factor)) => {
                self.warmup.count_row(factor, weight, late);
                false
            }
            (Some(sc), None) => {
                self.warmup
                    .learn_row(sc, &self.rawbuf, off, lam, (weight, late), floor)
            }
            (None, _) => false,
        };
        // Project after the scaler moved, as `sgd` does: the bounds live in
        // the caller's units, and in standardized coordinates they move with
        // the scales, so every target is re-projected when the scales
        // changed (a positive weight), otherwise only the ones this row
        // stepped. Without a scaler that is each stepped target, where its
        // step left it. Once the fit is held in the caller's units each
        // target was projected after its own step, and the scales move none
        // of it.
        if let Some(c) = self.cfg.constraint.as_ref().filter(|_| !held) {
            let scales = self.scaler.as_ref().map(|sc| scales_of(sc, off));
            let rescaled = self.scaler.is_some() && weight > 0.0;
            for (j, b) in self.beta.iter_mut().enumerate() {
                if rescaled || self.learned[j] {
                    c.project(
                        &mut b[off..],
                        scales.as_deref().map(|s| &s[off..]),
                        &mut self.pbuf,
                    );
                }
            }
            if rescaled && let Some(avg) = self.avg.as_mut() {
                for b in avg.beta.iter_mut() {
                    c.project(
                        &mut b[off..],
                        scales.as_deref().map(|s| &s[off..]),
                        &mut self.pbuf,
                    );
                }
            }
        }
        if track_avg {
            self.update_avg(&avg_taught, lam, weight);
        }
        self.avg_taught = avg_taught;
        // The warm-up: the scaler has learned the row. On the row that
        // completes it the coefficients are read out once, with the moments
        // as they stand -- the numbers `coefficients()` gave until now --
        // and held in the caller's units from then on.
        if switches && let Some(sc) = &self.scaler {
            self.beta = unscaled(&self.beta, sc, self.cfg.fit_intercept);
            if let Some(avg) = self.avg.as_mut() {
                avg.beta = unscaled(&avg.beta, sc, self.cfg.fit_intercept);
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        crate::model::age_target_weights(
            &mut self.w_target,
            |j| y[j].is_some_and(f64::is_finite),
            lam,
            weight,
        );
        if self.kish.is_on() {
            self.kish
                .age(|j| y[j].is_some_and(f64::is_finite), lam, weight);
        }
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

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let n_eff = self.w_sum;
        let mut pred = vec![f64::NAN; self.cfg.n_targets];
        let fit_intercept = self.cfg.fit_intercept;
        let coef = self.avg.as_ref().map_or(&self.beta, |a| &a.beta);
        let predict_with = |z: &[f64], pred: &mut [f64]| {
            for (j, ((p, beta), w)) in pred.iter_mut().zip(coef).zip(&self.w_target).enumerate() {
                if self.kish.meets(j, *w, self.cfg.min_weight) {
                    *p = dot_aug(beta, z, fit_intercept);
                }
            }
        };
        match &self.scaler {
            // Without a scaler, or once the fit is held in the caller's
            // units: `x̃ᵀb`, which reads no moment, so it is the next step's
            // number whatever the clock.
            None => predict_with(x, &mut pred),
            Some(_) if self.warmup.switched() => predict_with(x, &mut pred),
            // The row the step would see, standardized against the moments
            // with it admitted after the step's decay, so `predict` gives
            // the step's number exactly, as `sgd`'s does.
            Some(sc) => crate::scratch::with_borrow_mut(&PREDICT_Z, |z| {
                let off = usize::from(fit_intercept);
                let lam = self.cfg.decay.factor(d_clock);
                let (admit, floor) = self.warmup.read(sc.n_eff(), f64::INFINITY);
                z.clear();
                z.extend(standardized(sc, off, x, lam, admit, floor));
                predict_with(z, &mut pred);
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
        State::new(ModelState::Pa(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Pa(m) => {
                let mut m = (**m).clone();
                if s.schema_version < crate::spread::HELD_FROM_SCHEMA {
                    m.cfg.eps_outlier_threshold = f64::INFINITY;
                }
                crate::model::check_cfg("pa", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                // One coefficient row per target at the cfg's width; a
                // short one loaded and panicked on the first `step` (review
                // 2026-09-18, B3).
                if m.beta.len() != n || m.beta.iter().any(|b| b.len() != k) {
                    return Err(StateError::Invalid(
                        "pa: its saved coefficients have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.".into(),
                    ));
                }
                if m.w_target.len() != n
                    || !m.kish.fits(n)
                    || !crate::own_size::fits(&m.own_size, n)
                {
                    return Err(StateError::Invalid(
                        "pa: its saved target weights have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.".into(),
                    ));
                }
                if !m.spread.has_shape(n) {
                    return Err(StateError::Invalid(
                        "pa: its saved target spreads have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.".into(),
                    ));
                }
                // A spread that holds no far target keeps nothing for it.
                let held = if m.cfg.eps_outlier_threshold == f64::INFINITY {
                    0
                } else {
                    n
                };
                if !m.young_spread.fits(held) {
                    return Err(crate::model::damaged(
                        "pa",
                        "the first rows it holds for a target's spread are ones no stream writes",
                    ));
                }
                if !m.repeats.fits(held) {
                    return Err(crate::model::damaged(
                        "pa",
                        "its count of a target's repeated values is one no stream writes",
                    ));
                }
                // A scaler exactly when `standardize` is on, at the cfg's
                // width, as `sgd`'s state is held to (S16).
                if m.cfg.standardize != m.scaler.is_some()
                    || m.scaler.as_ref().is_some_and(|sc| sc.k() != k)
                {
                    return Err(StateError::Invalid(
                        "pa: its saved feature scaler does not match its standardize setting. \
                         Load an undamaged copy of the state file, or rebuild it from its input."
                            .into(),
                    ));
                }
                // A warm-up is a scaler's: without one it counts nothing
                // (docs/PLAN.md task 206).
                if m.scaler.is_none() && m.warmup != Warmup::default() {
                    return Err(StateError::Invalid(
                        "pa: its saved warm-up does not match its standardize setting. Load an \
                         undamaged copy of the state file, or rebuild it from its input."
                            .into(),
                    ));
                }
                // Sums of non-negative terms, as `ftrl`'s are (review 584,
                // M6-4): a NaN `w_target` failed `min_weight` for ever.
                let non_negative = |v: f64| v.is_finite() && v >= 0.0;
                if !non_negative(m.w_sum) || !m.w_target.iter().all(|&v| non_negative(v)) {
                    return Err(crate::model::damaged(
                        "pa",
                        "its running sums hold a value no stream writes",
                    ));
                }
                if m.cfg.average != m.avg.is_some()
                    || m.avg.as_ref().is_some_and(|a| !a.has_shape(n, k))
                {
                    return Err(StateError::Invalid(
                        "pa: its saved averaged coefficients do not match its average setting. \
                         Load an undamaged copy of the state file, or rebuild it from its input."
                            .into(),
                    ));
                }
                m.ensure_buffers();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "pa",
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

    /// A target's `min_weight` counts only the rows that carried it, and
    /// `n_eff` stays every row's (hard rule 8, docs/PLAN.md task 115 (d)):
    /// ten rows with no target met `min_weight = 3` with every coefficient
    /// at zero, and `pred` was 0. A zero-weight row with the target (row 12)
    /// only ages it.
    #[test]
    fn min_periods_counts_only_the_rows_that_carried_the_target() {
        use crate::OnlineModel;
        let mut c = cfg(2, PaMode::Pa1);
        c.min_weight = 3.0;
        let mut m = Pa::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..16usize {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = (i >= 10).then(|| x[0] - x[1]);
            let out = m.step(&x, &[y], 1.0, if i == 12 { 0.0 } else { 1.0 });
            assert_eq!(out.n_eff, (i - usize::from(i > 12)) as f64, "row {i}");
            assert_eq!(out.pred[0].is_nan(), i < 14, "row {i}");
            assert_eq!(m.predict(&x, 1.0).pred[0].is_nan(), i < 13, "row {i}");
        }
        assert_eq!(m.target_weights(), &[5.0]);
    }

    /// A state without target weights is refused, where it loaded with each
    /// target at the shared weight -- the layout of schema 19, which this
    /// build refuses by its version, and the repair a damaged file reached
    /// (docs/PLAN.md task 198).
    #[test]
    fn a_state_without_target_weights_is_refused() {
        use crate::{ModelState, OnlineModel, State};
        let mut m = Pa::new(cfg(2, PaMode::Pa1)).unwrap();
        let mut s = 7u64;
        for i in 0..8 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[(i >= 5).then(|| x[0])], 1.0, 1.0);
        }
        assert_eq!(m.target_weights(), &[3.0]);
        let mut v = serde_json::to_value(&m).unwrap();
        assert!(v.as_object_mut().unwrap().remove("w_target").is_some());
        let err = serde_json::from_value::<Pa>(v).unwrap_err().to_string();
        assert!(err.contains("missing field `w_target`"), "{err}");
        let mut short = serde_json::to_value(&m).unwrap();
        short["w_target"] = serde_json::json!([]);
        let old: Pa = serde_json::from_value(short).unwrap();
        let err = Pa::restore(&State::new(ModelState::Pa(Box::new(old)))).unwrap_err();
        assert!(err.to_string().contains("wrong shape"), "{err}");
    }

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Pa::new(cfg(2, PaMode::Pa1)).unwrap();
        let mut s = m.state();
        let ModelState::Pa(inner) = &mut s.model else {
            unreachable!()
        };
        inner.beta[0].pop();
        match Pa::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn cfg(k: usize, mode: PaMode) -> PaCfg {
        PaCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            mode,
            c: 1.0,
            eps: 0.01,
            min_weight: 5.0,
            constraint: None,
            standardize: false,
            average: false,
            eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
        }
    }

    /// Without a scaler the step reads `[1, x]` from `x` where it stands
    /// (task 250) rather than from a copy in `zbuf`: the predictions and
    /// coefficients are the copied row's to the bit, under every mode, with
    /// and without an intercept -- a zero-weight first row, rows of weight
    /// 0 and above 1, an all-zero row (no step without an intercept), and
    /// without an intercept a prediction that is `-0.0` (each product
    /// `0·(-x)`), whose sign a sum begun anywhere but the copied row's way
    /// would lose. `eps = 0`, so no tube enters.
    #[test]
    fn a_row_read_in_place_steps_as_the_copied_row_did() {
        let mut checked = [0usize; 2];
        for fit_intercept in [true, false] {
            for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
                let mut c = cfg(3, mode);
                c.fit_intercept = fit_intercept;
                c.eps = 0.0;
                c.c = 0.3;
                c.min_weight = 0.0;
                let mut m = Pa::new(c.clone()).unwrap();
                assert!(m.scaler.is_none());
                let off = usize::from(fit_intercept);
                let mut beta = vec![0.0; c.k_total()];
                let (mut u, mut w_t) = (1.0, 0.0);
                let mut s = 11u64;
                for r in 0..200 {
                    let mut x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
                    let w = match r {
                        0 | 7 => 0.0,
                        1 => 1.0,
                        13 => 2.5,
                        _ => 0.5 + 0.5 * lcg(&mut s).abs(),
                    };
                    if r == 1 {
                        // Negative features against all-zero coefficients.
                        x = vec![-1.0, -2.0, -0.5];
                    }
                    if r == 20 {
                        x = vec![0.0; 3];
                    }
                    let y = 1.0 + 2.0 * x[0] - x[2] + 0.1 * lcg(&mut s);
                    let z: Vec<f64> = [1.0][..off].iter().chain(&x).copied().collect();
                    let sq_norm: f64 = z.iter().map(|z| z * z).sum();
                    let p: f64 = z.iter().zip(&beta).map(|(z, b)| z * b).sum();
                    let got = m
                        .step(&x, &[Some(y)], if r == 0 { 0.0 } else { 1.0 }, w)
                        .pred[0];
                    assert_eq!(
                        got.to_bits(),
                        p.to_bits(),
                        "{fit_intercept} {mode:?} row {r}"
                    );
                    if r == 1 && !fit_intercept {
                        assert_eq!(got.to_bits(), (-0.0f64).to_bits(), "{mode:?}");
                        checked[0] += 1;
                    }
                    let loss = (y - p).abs();
                    u = crate::own_size::after(u, w_t, w);
                    w_t += w;
                    if w > 0.0 && sq_norm > 0.0 && loss > 0.0 {
                        let tau = (w / u).min(1.0)
                            * match mode {
                                PaMode::Pa => loss / sq_norm,
                                PaMode::Pa1 => (loss / sq_norm).min(0.3),
                                PaMode::Pa2 => loss / (sq_norm + 0.5 / 0.3),
                            };
                        let step = tau * (y - p).signum();
                        for (b, z) in beta.iter_mut().zip(&z) {
                            *b += step * z;
                        }
                        checked[1] += 1;
                    }
                    let held = m.coefficients()[0].clone();
                    assert_eq!(
                        held.iter().map(|b| b.to_bits()).collect::<Vec<_>>(),
                        beta.iter().map(|b| b.to_bits()).collect::<Vec<_>>(),
                        "{fit_intercept} {mode:?} row {r}"
                    );
                }
            }
        }
        // The signed zero was read under each mode, and most rows stepped.
        assert_eq!(checked[0], 3);
        assert!(checked[1] > 6 * 190, "{checked:?}");
    }

    #[test]
    fn cfg_validation_rejects_each_bad_field() {
        let bad = |f: &dyn Fn(&mut PaCfg), want: &str| {
            let mut c = cfg(2, PaMode::Pa1);
            f(&mut c);
            match c.validate() {
                Err(e) => assert!(e.contains(want), "wanted {want:?}, got {e:?}"),
                Ok(()) => panic!("expected rejection mentioning {want:?}"),
            }
        };
        bad(
            &|c| c.n_features = 0,
            "needs at least one feature and one target",
        );
        bad(
            &|c| c.n_targets = 0,
            "needs at least one feature and one target",
        );
        // c is a divisor in PA-2 and a cap in PA-1, so zero is as bad as negative.
        bad(&|c| c.c = 0.0, "c must be above 0");
        bad(&|c| c.c = -1.0, "c must be above 0");
        bad(&|c| c.c = f64::NAN, "c must be above 0");
        // eps is an insensitivity band, so zero is legal (fit exactly).
        bad(&|c| c.eps = -1e-9, "eps must be at least 0");
        bad(&|c| c.eps = f64::NAN, "eps must be at least 0");
        // Every problem at once, each a line of its own.
        let mut two = cfg(2, PaMode::Pa1);
        two.c = 0.0;
        two.eps = -1.0;
        let e = two.validate().unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(
            lines[0].starts_with("pa: c must be above 0, but it is 0."),
            "{e}"
        );
        assert!(
            lines[1].starts_with("pa: eps must be at least 0, but it is -1."),
            "{e}"
        );
        let mut ok = cfg(2, PaMode::Pa1);
        ok.eps = 0.0;
        ok.validate().unwrap();
        cfg(2, PaMode::Pa1).validate().unwrap();
    }

    #[test]
    fn the_three_modes_take_the_step_their_formula_prescribes() {
        // tau is `loss / |z|^2` capped or damped by `c`, and the update is
        // `beta += tau * sign(err) * z`. On the first learning row the state is
        // known exactly, so each mode's step can be computed by hand.
        let one_step = |mode: PaMode, c: f64, y: f64| {
            let mut cfg = cfg(1, mode);
            cfg.c = c;
            cfg.eps = 0.1;
            cfg.min_weight = 0.0;
            let mut m = Pa::new(cfg).unwrap();
            m.step(&[2.0], &[Some(y)], 0.0, 1.0);
            m.coefficients()[0].clone()
        };
        // z = [1, 2] (intercept first), so |z|^2 = 5. beta starts at 0, so
        // err = y; and the target has no spread yet, so the tube has no
        // width and loss = |y| (the module docs; docs/PLAN.md task 202).
        let (y, sq_norm) = (3.0, 5.0);
        let loss = y;

        let pa = one_step(PaMode::Pa, 1.0, y);
        let tau = loss / sq_norm;
        assert!((pa[0] - tau).abs() < 1e-12, "intercept {pa:?}");
        assert!((pa[1] - 2.0 * tau).abs() < 1e-12, "slope {pa:?}");

        // PA-1 caps tau at c: with c above the uncapped value nothing changes,
        // with c below it the step is exactly c * z.
        let pa1_loose = one_step(PaMode::Pa1, 10.0, y);
        assert!(
            (pa1_loose[1] - pa[1]).abs() < 1e-12,
            "uncapped: {pa1_loose:?}"
        );
        let pa1_tight = one_step(PaMode::Pa1, 0.05, y);
        assert!(
            (pa1_tight[1] - 2.0 * 0.05).abs() < 1e-12,
            "capped: {pa1_tight:?}"
        );

        // PA-2 damps the denominator by 1/(2c) rather than capping.
        let c = 0.5;
        let pa2 = one_step(PaMode::Pa2, c, y);
        let tau2 = loss / (sq_norm + 0.5 / c);
        assert!((pa2[1] - 2.0 * tau2).abs() < 1e-12, "{pa2:?}");
        assert!(tau2 < tau, "PA-2 must take a smaller step than PA");

        // The step follows the sign of the error.
        let down = one_step(PaMode::Pa, 1.0, -y);
        assert!((down[1] + pa[1]).abs() < 1e-12, "{down:?} vs {pa:?}");
    }

    #[test]
    fn inside_the_insensitivity_band_nothing_moves() {
        // `loss == 0.0 => continue`: an error smaller than eps of the
        // target's std leaves the coefficients untouched, which is the
        // "passive" half of the name. Two rows, 4 and 6, give the target a
        // spread of 1, `((4 - 5)² + (6 - 5)²) / 2`; before it, no band, so
        // both teach.
        let mut c = cfg(1, PaMode::Pa);
        c.eps = 0.5;
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        m.step(&[1.0], &[Some(4.0)], 0.0, 1.0);
        assert_eq!(m.target_variance(), vec![0.0], "one row: no spread");
        let first = m.coefficients()[0].clone();
        m.step(&[1.0], &[Some(6.0)], 1.0, 1.0);
        let moved = m.coefficients()[0].clone();
        assert!(moved != first, "the second row teaches: no band yet");
        assert_eq!(m.target_variance(), vec![1.0]);

        // Now feed a row it already predicts to within eps·σ_y = 0.5.
        let p: f64 = moved[0] + moved[1];
        assert_eq!(p, 6.0, "the unbounded step lands on the row");
        m.step(&[1.0], &[Some(p + 0.4)], 1.0, 1.0);
        assert_eq!(m.coefficients()[0], moved, "inside the band: passive");
        // The third row joined the spread: `σ_y²` is the variance of 4, 6
        // and 6.4 about their mean, written out below.
        let ys = [4.0, 6.0, 6.4];
        let mean = ys.iter().sum::<f64>() / 3.0;
        let var = ys.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / 3.0;
        let band = 0.5 * m.target_variance()[0].sqrt();
        assert!((band - 0.5 * var.sqrt()).abs() < 1e-12, "{band}");
        m.step(&[1.0], &[Some(p + band + 0.01)], 1.0, 1.0);
        assert_ne!(m.coefficients()[0], moved, "outside the band: aggressive");
    }

    fn fit(
        cfg: PaCfg,
        n: usize,
        seed: u64,
        mut f: impl FnMut(&[f64], &mut u64) -> f64,
    ) -> Vec<f64> {
        let k = cfg.n_features;
        let mut m = Pa::new(cfg).unwrap();
        let mut s = seed;
        for i in 0..n {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
            let y = f(&x, &mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        m.coefficients()[0].clone()
    }

    #[test]
    fn recovers_a_noiseless_relationship() {
        for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
            let b = fit(cfg(2, mode), 5000, 1, |x, _| 1.5 * x[0] - 0.5 * x[1] + 0.25);
            assert!((b[0] - 0.25).abs() < 0.05, "{mode:?} intercept {}", b[0]);
            assert!((b[1] - 1.5).abs() < 0.05, "{mode:?} slope0 {}", b[1]);
            assert!((b[2] + 0.5).abs() < 0.05, "{mode:?} slope1 {}", b[2]);
        }
    }

    #[test]
    fn passive_inside_the_tube() {
        // With a wide tube and a target already inside it, nothing moves
        // after the first two rows, which have no spread to draw a tube in
        // and so teach; their two values, 0.4 and 0.6, give the target a
        // spread every later row is well inside. The later rows are as spread
        // out as those two: among rows far closer together both would be wild,
        // and the tube narrows once it is drawn without them.
        let mut c = cfg(1, PaMode::Pa1);
        c.eps = 10.0;
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        m.step(&[1.0], &[Some(0.4)], 0.0, 1.0);
        let first = m.coefficients()[0].clone();
        assert_ne!(first, vec![0.0, 0.0], "the first row teaches");
        m.step(&[1.0], &[Some(0.6)], 1.0, 1.0);
        let second = m.coefficients()[0].clone();
        assert_ne!(second, first, "and so does the second");
        for i in 0..100 {
            m.step(&[1.0], &[Some(0.45 + 0.05 * f64::from(i % 3))], 1.0, 1.0);
        }
        assert_eq!(m.coefficients()[0], second);
    }

    #[test]
    fn plain_pa_satisfies_the_constraint_exactly() {
        // One aggressive step must land the prediction on the tube edge.
        let mut c = cfg(1, PaMode::Pa);
        c.eps = 0.0;
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        m.step(&[2.0], &[Some(7.0)], 0.0, 1.0);
        let b = &m.coefficients()[0];
        let p = b[0] + 2.0 * b[1];
        assert!(
            (p - 7.0).abs() < 1e-12,
            "pa did not satisfy the constraint: {p}"
        );
    }

    #[test]
    fn c_caps_the_aggressiveness() {
        // PA-1 with a small c must move far less than plain PA on the same row.
        let step = |mode, c| {
            let mut cf = cfg(1, mode);
            cf.c = c;
            cf.eps = 0.0;
            cf.min_weight = 0.0;
            let mut m = Pa::new(cf).unwrap();
            m.step(&[1.0], &[Some(100.0)], 0.0, 1.0);
            m.coefficients()[0][1]
        };
        let unbounded = step(PaMode::Pa, 1.0);
        let capped = step(PaMode::Pa1, 0.1);
        let damped = step(PaMode::Pa2, 0.1);
        assert!(capped < unbounded, "PA-1 {capped} !< PA {unbounded}");
        assert!(damped < unbounded, "PA-2 {damped} !< PA {unbounded}");
    }

    #[test]
    fn bounded_variants_resist_an_outlier() {
        let mut row = 0u64;
        let contaminated = move |x: &[f64], s: &mut u64| {
            row += 1;
            if row.is_multiple_of(25) {
                500.0 * lcg(s)
            } else {
                2.0 * x[0]
            }
        };
        let mut c1 = cfg(1, PaMode::Pa1);
        c1.c = 0.05;
        let capped = fit(c1, 5000, 3, contaminated);
        let mut row2 = 0u64;
        let unbounded = fit(
            cfg(1, PaMode::Pa),
            5000,
            3,
            move |x: &[f64], s: &mut u64| {
                row2 += 1;
                if row2.is_multiple_of(25) {
                    500.0 * lcg(s)
                } else {
                    2.0 * x[0]
                }
            },
        );
        assert!(
            (capped[1] - 2.0).abs() < (unbounded[1] - 2.0).abs(),
            "PA-1 {} should beat PA {} under contamination (truth 2.0)",
            capped[1],
            unbounded[1]
        );
    }

    /// A row's step is its weight's share of the stream's own size `u`
    /// (PLAN 788): after a row of weight 1, a row of weight 0.5 makes `u`
    /// the rows' mean weight 0.75 and takes `0.5/u = 2/3` of the projection, and
    /// the first row of any weight is the stream's own size and takes all
    /// of it.
    #[test]
    fn row_weight_scales_the_step() {
        let step_for = |w0: f64, w: f64| {
            let mut c = cfg(1, PaMode::Pa);
            c.eps = 0.0;
            c.min_weight = 0.0;
            let mut m = Pa::new(c).unwrap();
            m.step(&[0.0], &[Some(0.0)], 0.0, w0);
            m.step(&[1.0], &[Some(4.0)], 0.0, w);
            (m.coefficients()[0][1], m.own_size(0))
        };
        let (full, u) = step_for(1.0, 1.0);
        assert_eq!(u, 1.0);
        let (part, u) = step_for(1.0, 0.5);
        assert!((u - 0.75).abs() < 1e-15, "{u}");
        assert!(
            (part - 2.0 / 3.0 * full).abs() < 1e-12,
            "{part} against {full}"
        );
        assert_eq!(step_for(0.5, 0.5).0.to_bits(), full.to_bits());
        assert_eq!(step_for(1e-3, 1e-3).0.to_bits(), full.to_bits());
    }

    /// A weight above the stream's own size counts as one of it, `min(w/u,
    /// 1)`: the step is a projection onto the row's constraint, and a
    /// projection repeated is the same projection. A row at weight 2 in a
    /// stream of 1s moves every coefficient as the same row at weight 1 does,
    /// to the bit, in each mode, where `row_weight_scales_the_step`'s
    /// half-weight row holds of a step with no cap as well (review
    /// 2026-10-06, CC10). The row is no passive one: at weight 0.5 it moves
    /// the fit elsewhere. Read on the row itself: the rows after it are read
    /// at the stream's own size it moved.
    #[test]
    fn a_weight_above_one_steps_as_a_weight_of_one() {
        for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
            let fit = |w: f64| {
                let mut c = cfg(2, mode);
                c.eps = 0.0;
                c.min_weight = 0.0;
                let mut m = Pa::new(c).unwrap();
                let mut s = 11u64;
                for i in 0..8 {
                    let x = [lcg(&mut s), lcg(&mut s)];
                    let y = 1.5 * x[0] - 0.5 * x[1] + 0.3;
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    m.step(&x, &[Some(y)], d, if i == 7 { w } else { 1.0 });
                }
                m.coefficients()[0].clone()
            };
            let bits = |b: &[f64]| b.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let one = fit(1.0);
            assert_eq!(bits(&fit(2.0)), bits(&one), "{mode:?}");
            assert_eq!(
                bits(&fit(1e100)),
                bits(&one),
                "{mode:?}: at the input bound"
            );
            assert_ne!(
                bits(&fit(0.5)),
                bits(&one),
                "{mode:?}: the row moves the fit"
            );
        }
    }

    #[test]
    fn null_target_is_predict_only() {
        let mut c = cfg(1, PaMode::Pa1);
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..50 {
            let x = [lcg(&mut s)];
            m.step(&x, &[Some(2.0 * x[0])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let before = m.coefficients()[0].clone();
        let st = m.step(&[0.5], &[None], 1.0, 1.0);
        assert!(st.pred[0].is_finite());
        assert_eq!(m.coefficients()[0], before);
    }

    fn constrained(k: usize, lo: f64, hi: f64, sum: Option<f64>) -> PaCfg {
        let mut c = cfg(k, PaMode::Pa1);
        c.constraint = Some(Constraint {
            lo: vec![lo; k],
            hi: vec![hi; k],
            sum,
        });
        c
    }

    #[test]
    fn a_constraint_is_validated_by_name() {
        let c = constrained(2, 1.0, 0.0, None);
        assert_eq!(
            c.validate().unwrap_err(),
            "pa: coef_min must be at most coef_max, but for features 0 and 1, counting from \
             0, coef_min is above coef_max, as at feature 0, where they are 1 and 0. Set each \
             feature's coef_min at or below its coef_max."
        );
    }

    #[test]
    fn the_projection_follows_every_update() {
        // Slopes on the simplex after every row, including the start, and a
        // truth on it is recovered; the fit is no longer exact on each row.
        let mut m = Pa::new(constrained(3, 0.0, f64::INFINITY, Some(1.0))).unwrap();
        for b in &m.coefficients()[0][1..] {
            assert!((b - 1.0 / 3.0).abs() <= 1e-15);
        }
        let mut s = 5u64;
        for i in 0..5000 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = 0.2 * x[0] + 0.5 * x[1] + 0.3 * x[2];
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            let b = &m.coefficients()[0][1..];
            assert!(b.iter().all(|v| *v >= 0.0), "row {i}: {b:?}");
            assert!(
                (b.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
                "row {i}: {b:?}"
            );
        }
        let b = &m.coefficients()[0];
        for (got, want) in b[1..].iter().zip([0.2, 0.5, 0.3]) {
            assert!((got - want).abs() < 0.03, "{b:?}");
        }
    }

    #[test]
    fn a_box_holds_where_the_truth_lies_outside_it() {
        // A truth outside the box is never realizable, so PA keeps stepping;
        // the projection keeps every step inside the box, and with a small
        // cap `c` the fit sits against the walls the truth is behind.
        let mut c = constrained(2, 0.0, 0.5, None);
        c.c = 0.01;
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        let mut s = 3u64;
        let mut bound = 0;
        for i in 0..5000 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = -0.4 * x[0] + 0.9 * x[1];
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            let b = &m.coefficients()[0][1..];
            assert!(b.iter().all(|v| (0.0..=0.5).contains(v)), "row {i}: {b:?}");
            bound += usize::from(b[0] == 0.0 || b[1] == 0.5);
        }
        let b = &m.coefficients()[0];
        assert!(b[1] < 0.05 && b[2] > 0.45, "{b:?}");
        assert!(bound > 4000, "the box bound on {bound} of 5000 rows");
    }

    #[test]
    fn a_constrained_state_roundtrips() {
        let mut m1 = Pa::new(constrained(2, -1.0, 1.0, Some(0.5))).unwrap();
        let mut s = 31u64;
        for i in 0..60 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m1.step(&x, &[Some(x[0])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m1.state()).unwrap();
        let mut m2 = Pa::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(m2.cfg().constraint, m1.cfg().constraint);
        for _ in 0..60 {
            let x = [lcg(&mut s), lcg(&mut s)];
            assert_eq!(
                m1.step(&x, &[Some(x[0])], 1.0, 1.0).pred,
                m2.step(&x, &[Some(x[0])], 1.0, 1.0).pred
            );
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut m1 = Pa::new(cfg(2, PaMode::Pa2)).unwrap();
        let mut s = 11u64;
        let rows: Vec<([f64; 2], f64)> = (0..120)
            .map(|_| {
                let x = [lcg(&mut s), lcg(&mut s)];
                (x, x[0] - 0.5 * x[1])
            })
            .collect();
        for (i, (x, y)) in rows[..60].iter().enumerate() {
            m1.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m1.state()).unwrap();
        let mut m2 = Pa::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, y) in &rows[60..] {
            assert_eq!(
                m1.step(x, &[Some(*y)], 1.0, 1.0).pred,
                m2.step(x, &[Some(*y)], 1.0, 1.0).pred
            );
        }
    }

    #[test]
    fn rejects_bad_config() {
        let mut c = cfg(1, PaMode::Pa1);
        c.c = 0.0;
        assert!(Pa::new(c).is_err());
        let mut c = cfg(1, PaMode::Pa1);
        c.eps = -1.0;
        assert!(Pa::new(c).is_err());
    }

    /// Rows that teach nothing move nothing, to the bit. Under a sum
    /// constraint that holds only if such a row is never projected: the
    /// projection is not idempotent in the last bits (projecting its own
    /// output moves a coordinate by an ulp about two times in five). So: a
    /// zero-weight row however far off the fit (hard rule 9), and a target
    /// that is not finite.
    #[test]
    fn a_row_that_teaches_nothing_moves_nothing() {
        use crate::OnlineModel;
        let bits = |m: &Pa| {
            m.coefficients()
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let mut c = cfg(3, PaMode::Pa1);
        c.min_weight = 0.0;
        c.constraint = Some(Constraint {
            lo: vec![f64::NEG_INFINITY; 3],
            hi: vec![f64::INFINITY; 3],
            sum: Some(1.0),
        });
        let mut m = Pa::new(c).unwrap();
        let mut s = 11u64;
        for i in 0..40 {
            let x = [3.0 * lcg(&mut s), 3.0 * lcg(&mut s), 3.0 * lcg(&mut s)];
            let y = x[0] - 2.0 * x[1] + 0.5 * lcg(&mut s);
            m.step(&x, &[Some(y)], 1.0, 1.0);
            let before = bits(&m);
            m.step(&x, &[Some(y + 10.0)], 1.0, 0.0);
            assert_eq!(bits(&m), before, "row {i}: a zero weight");
            m.step(&x, &[Some(f64::INFINITY)], 1.0, 1.0);
            assert_eq!(bits(&m), before, "row {i}: an infinite target");
        }
    }

    /// A row whose prediction overflows takes no step: its loss is infinite,
    /// and a step from it would be permanent. One tiny feature makes a
    /// coefficient of `1e204`; a coefficient of `1e300` takes a feature at
    /// [`crate::INPUT_BOUND`] past `f64::MAX`. That one is written into the
    /// state: a step of the size that makes it overflows `tau` first, and a
    /// feature of `1e300`, which reached the same overflow from `1e204`, is
    /// past the bound and refused before it is read (task 183).
    #[test]
    fn an_overflowing_prediction_takes_no_step() {
        use crate::OnlineModel;
        let mut c = cfg(1, PaMode::Pa);
        c.fit_intercept = false;
        c.min_weight = 0.0;
        let mut m = Pa::new(c).unwrap();
        m.step(&[1e-104], &[Some(1e100)], 1.0, 1.0);
        let big = m.coefficients()[0][0];
        assert!(big > 1e200 && big.is_finite(), "{big}");
        m.beta[0][0] = 1e300;
        let p = m.predict(&[crate::INPUT_BOUND], 1.0).pred[0];
        assert!(p.is_infinite(), "the prediction overflows: {p}");
        m.step(&[crate::INPUT_BOUND], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.coefficients()[0][0], 1e300);
        // A feature past the bound is refused, and moves nothing either.
        m.step(&[1e300], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.coefficients()[0][0], 1e300);
    }

    /// The bank's per-target `min_weight` gate reads each target's own
    /// weight through the trait: `true`, and one entry a target, the decayed
    /// weight of the rows that carried it -- a sparse second target its own
    /// rows only (task 158, E14; the mutation run of 2026-10-05 left the
    /// body replaced by `true` or `false` alive).
    #[test]
    fn the_trait_reports_each_targets_own_weight() {
        use crate::OnlineModel;
        let mut c = cfg(2, PaMode::Pa1);
        c.n_targets = 2;
        c.decay = Decay::Halflife(10.0);
        let mut m = Pa::new(c).unwrap();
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

    /// `eps` is in units of the target's own EW standard deviation, and
    /// that unit scales with the target: a target scaled by a power of two
    /// fits as the unscaled one does, scaled by it, to the bit, under the
    /// unbounded step, whose `tau = loss / |z|²` scales with the target, and
    /// under PA-II, whose `c` sits beside `|z|²` in its units (a finite `c`
    /// caps PA-I's step in the target's units; review round 5, G5). The
    /// stream sits at a level of 1,000 in a spread of 2, with and without
    /// the scaler. In the target's units a target in thousandths sat inside
    /// the tube on every row, passive for ever, and one in thousands never
    /// did (review round 4, CC4; docs/PLAN.md task 195, U1, and task 202).
    #[test]
    fn the_band_scales_with_the_target() {
        let modes = [(PaMode::Pa, 1.0), (PaMode::Pa2, 1.0), (PaMode::Pa2, 0.05)];
        for (standardize, (mode, cap)) in [false, true]
            .into_iter()
            .flat_map(|s| modes.map(|m| (s, m)))
        {
            let run = |c: f64| -> Vec<u64> {
                let mut cf = cfg(2, mode);
                cf.c = cap;
                cf.eps = 0.1;
                cf.min_weight = 0.0;
                cf.standardize = standardize;
                let mut m = Pa::new(cf).unwrap();
                let mut s = 5u64;
                (0..400)
                    .map(|i| {
                        let x = [lcg(&mut s), lcg(&mut s)];
                        let y = c * (1000.5 + 2.0 * x[0] - x[1] + 0.3 * lcg(&mut s));
                        let d = if i == 0 { 0.0 } else { 1.0 };
                        let p = m.step(&x, &[Some(y)], d, 1.0).pred[0] / c;
                        if p.is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            p.to_bits()
                        }
                    })
                    .collect()
            };
            let one = run(1.0);
            for c in [2f64.powi(-10), 2f64.powi(10)] {
                let scaled = run(c);
                let differ = scaled.iter().zip(&one).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differ, 0,
                    "{mode:?}, c {cap}, standardize {standardize}, at scale {c}: \
                     {differ} of 400 rows differ"
                );
            }
        }
    }

    /// `y = level + 0.5 + 2x + 0.3·noise`, `x` and the noise of unit
    /// variance: a spread of about 2 around `level`. Rows of `(x, y)`.
    fn level_stream(level: f64, n: usize, seed: u64) -> Vec<(f64, f64)> {
        let mut s = seed;
        let root3 = 3f64.sqrt();
        (0..n)
            .map(|_| {
                let x = root3 * lcg(&mut s);
                (x, level + 0.5 + 2.0 * x + 0.3 * root3 * lcg(&mut s))
            })
            .collect()
    }

    /// R² of the predictions of rows `from..` against their targets.
    fn r2_from(preds: &[f64], ys: &[f64], from: usize) -> f64 {
        let (p, y) = (&preds[from..], &ys[from..]);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let sse: f64 = p.iter().zip(y).map(|(p, y)| (y - p) * (y - p)).sum();
        let sst: f64 = y.iter().map(|y| (y - mean) * (y - mean)).sum();
        1.0 - sse / sst
    }

    /// `pa` at the builder's defaults -- `pa1`, `c = 1`, `eps = 0.01`, the
    /// scaler on, `min_weight` 2 -- on a target at a level of 1,000 in a
    /// spread of about 2 fits rows 10,000 to 20,000 as it fits the same
    /// target at 0, with or without decay, and so does the old default
    /// `eps = 0.1` (docs/PLAN.md task 203). The fit starts from zero
    /// coefficients, so its first residuals are the whole level: a band of
    /// `eps = 0.1` in units of the residual's spread learned from them was
    /// about 100 wide, every later row inside it, and without decay nothing
    /// ever narrowed it: R² -52 at a half-life of 1e9 against +0.954 at 500 (task 195's
    /// report; docs/PLAN.md task 202). The target's own spread is about 2
    /// from its second row on, whatever the fit.
    #[test]
    fn a_target_far_from_zero_is_learned_with_or_without_decay() {
        for (eps, half_life) in [(0.01, 1e9), (0.01, 500.0), (0.1, 1e9), (0.1, 500.0)] {
            for level in [0.0, 1000.0] {
                let mut m = Pa::new(PaCfg {
                    n_features: 1,
                    n_targets: 1,
                    fit_intercept: true,
                    decay: Decay::Halflife(half_life),
                    mode: PaMode::Pa1,
                    c: 1.0,
                    eps,
                    min_weight: 2.0,
                    constraint: None,
                    standardize: true,
                    average: false,
                    eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
                })
                .unwrap();
                let rows = level_stream(level, 20_000, 2);
                let preds: Vec<f64> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, (x, y))| {
                        let d = if i == 0 { 0.0 } else { 1.0 };
                        m.step(&[*x], &[Some(*y)], d, 1.0).pred[0]
                    })
                    .collect();
                let ys: Vec<f64> = rows.iter().map(|(_, y)| *y).collect();
                let r2 = r2_from(&preds, &ys, 10_000);
                assert!(
                    r2 > 0.9,
                    "eps {eps}, half-life {half_life}, level {level}: R² of rows 10k-20k {r2:.3}"
                );
            }
        }
    }

    /// The band does not shrink as the fit improves, so a fit stops wherever
    /// every residual is inside it (docs/PLAN.md task 203). `y = 2x` plus
    /// noise of up to 0.01, `x` in `[-1, 1]`, so the target's spread is
    /// about `2/√3 = 1.155` and the noise's standard deviation `0.01/√3 =
    /// 0.0058` -- a band of 0.1 is 20 noise standard deviations wide, one of
    /// 0.01 two (task 207): a fit with every residual inside `eps` of it is
    /// off by `|b0| + |b1 − 2| ≤ 1.155·eps − 0.01` at most. At 0.01 that is
    /// 0.0016, and the fit ends within 0.005 (the scaler still moves the
    /// coefficients a little); at 0.1 it is 0.105, and the fit stopped more
    /// than 0.01 off.
    #[test]
    fn a_band_two_noise_stds_wide_reaches_the_slope() {
        let off = |eps: f64| {
            let mut cf = cfg(1, PaMode::Pa1);
            cf.eps = eps;
            cf.min_weight = 2.0;
            cf.standardize = true;
            let mut m = Pa::new(cf).unwrap();
            let mut s = 19u64;
            for i in 0..20_000 {
                let x = [lcg(&mut s)];
                let y = 2.0 * x[0] + 0.01 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let b = &m.coefficients()[0];
            b[0].abs() + (b[1] - 2.0).abs()
        };
        let (inside, outside) = (off(0.01), off(0.1));
        assert!(inside < 0.005, "eps 0.01: {inside}");
        assert!(outside > 0.01, "eps 0.1: {outside}");
    }

    /// A target held at one value has no spread, so no band: every row
    /// teaches, and the fit reaches the value, from zero, in every mode: at
    /// a level of 1,000 under the default cap of 1, which takes a thousand
    /// rows to climb, and at 1e8 under a cap that does not bind. A band in
    /// the residual's spread was drawn from the climb's residuals, the
    /// level itself, and without decay the capped fit stopped short of the
    /// value by a share of it for good (docs/PLAN.md task 202).
    #[test]
    fn a_target_held_constant_is_learned() {
        for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
            for (level, c) in [(1000.0, 1.0), (1e8, 1e9)] {
                let mut cf = cfg(1, mode);
                cf.c = c;
                cf.eps = 0.1;
                cf.min_weight = 2.0;
                cf.standardize = true;
                let mut m = Pa::new(cf).unwrap();
                let mut s = 3u64;
                let mut last = f64::NAN;
                for i in 0..4000 {
                    let x = [lcg(&mut s)];
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    last = m.step(&x, &[Some(level)], d, 1.0).pred[0];
                }
                assert!(
                    (last - level).abs() <= 1e-9 * level,
                    "{mode:?} at {level}: the last prediction {last}"
                );
            }
        }
    }

    /// Under `standardize` the step reads the features standardized against
    /// `sgd`'s scaler, so features scaled by a power of two predict the same
    /// numbers, to the bit, in every mode, and the coefficients come back
    /// in each scale's own units, a slope scaled by the inverse; `predict`
    /// is the next step's number exactly; and a state round-trips mid-stream
    /// (docs/PLAN.md task 195, U2). The raw step is the control.
    #[test]
    fn standardize_makes_the_fit_free_of_the_features_units() {
        for mode in [PaMode::Pa, PaMode::Pa1, PaMode::Pa2] {
            let run = |c: f64, standardize: bool| {
                let mut cf = cfg(2, mode);
                cf.standardize = standardize;
                cf.eps = 0.1;
                let mut m = Pa::new(cf).unwrap();
                let mut s = 5u64;
                let mut preds = Vec::new();
                for i in 0..300 {
                    let x = [c * lcg(&mut s), c * (3.0 + lcg(&mut s))];
                    let y = 0.5 + 2.0 * x[0] / c - x[1] / c + 0.2 * lcg(&mut s);
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    let ahead = m.predict(&x, d).pred[0];
                    let p = m.step(&x, &[Some(y)], d, 1.0).pred[0];
                    assert_eq!(ahead.to_bits(), p.to_bits(), "{mode:?}, row {i}");
                    preds.push(p.to_bits());
                }
                let back = Pa::restore(&m.state()).unwrap();
                assert_eq!(back.coefficients(), m.coefficients(), "{mode:?}");
                (preds, m.coefficients()[0].clone())
            };
            let (one, coef) = run(1.0, true);
            let (scaled, scaled_coef) = run(128.0, true);
            assert_eq!(scaled, one, "{mode:?}");
            for i in 1..3 {
                assert!(
                    (scaled_coef[i] * 128.0 - coef[i]).abs() <= 1e-12 * coef[i].abs(),
                    "{mode:?}: {scaled_coef:?} against {coef:?}"
                );
            }
            assert!(
                (coef[1] - 2.0).abs() < 0.2 && (coef[2] + 1.0).abs() < 0.2,
                "{coef:?}"
            );
            assert_ne!(run(128.0, false).0, run(1.0, false).0, "{mode:?}: raw");
        }
    }

    /// The tube's unit is its definition: target `j`'s EW variance around
    /// its EW mean, `Σ ωᵢ (yᵢ − m)² / Σ ωᵢ` with `m = Σ ωᵢ yᵢ / Σ ωᵢ`, over
    /// the rows that carried the target with a weight above 0 -- those before
    /// `min_weight` and those the fit got wrong included, since it does not
    /// read the fit -- `ωᵢ` aged by the model's decay over every row since,
    /// rebuilt from the history at every row in two passes, not by the
    /// recursion. Irregular steps and weights, null targets and rows of
    /// weight 0, at a level of 1,000 (docs/PLAN.md task 202).
    #[test]
    fn the_target_variance_is_the_ew_variance_of_the_target() {
        use crate::OnlineModel;
        let mut c = cfg(2, PaMode::Pa1);
        c.decay = Decay::Halflife(20.0);
        c.min_weight = 3.0;
        c.standardize = true;
        let mut m = Pa::new(c.clone()).unwrap();
        let mut seen: Vec<(f64, f64)> = Vec::new();
        let mut s = 7u64;
        for i in 0..200 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = (i % 9 != 4).then(|| 1000.0 + x[0] - 2.0 * x[1] + 0.2 * lcg(&mut s));
            let w = if i % 13 == 6 {
                0.0
            } else {
                0.5 + lcg(&mut s).abs()
            };
            let d = if i == 0 { 0.0 } else { 1.0 + lcg(&mut s).abs() };
            let lam = c.decay.factor(d);
            m.step(&x, &[y], d, w);
            for (_, wi) in seen.iter_mut() {
                *wi *= lam;
            }
            if let Some(v) = y
                && w > 0.0
            {
                seen.push((v, w));
            }
            let total: f64 = seen.iter().map(|(_, wi)| wi).sum();
            let want = if seen.len() < 2 {
                0.0
            } else {
                let mean = seen.iter().map(|(v, wi)| v * wi).sum::<f64>() / total;
                seen.iter()
                    .map(|(v, wi)| wi * (v - mean) * (v - mean))
                    .sum::<f64>()
                    / total
            };
            let got = m.target_variance()[0];
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "row {i}: σ_y² {got} against {want}"
            );
            assert_eq!(m.tube(0), c.eps * got.sqrt(), "row {i}");
        }
        assert!(seen.len() > 150, "{} rows taught it", seen.len());
    }

    /// Past the warm-up the step is still the projection onto the row's
    /// band, in the caller's units (the module docs; docs/PLAN.md task 206):
    /// `Δb = Mᵀ Δβ` with `M` the row's map, so `x̃ᵀ Δb = zᵀ Δβ = τ·sign·||z||²`,
    /// and an uncapped step (`Pa`) leaves the row on its band's edge, `|y −
    /// x̃ᵀ b'| = eps·σ_y`; one lighter than the stream's own size `u` goes
    /// `w/u` of the way (rows of 0.5 between rows of 1, `u` about 0.75).
    /// Read through the coefficients the model reports, at weights 1 and 0.5,
    /// with an intercept and without, under a decay, on every row past the
    /// switch that misses by a thousandth or more. Before task 206 the
    /// coefficients were read through the scaler after it learned the row
    /// at the row's weight, while the step was taken with the row admitted
    /// at unit weight, so at 0.5 the two differed (review 2026-09-12, D5):
    /// on that build the step closed 0.084 of the miss at row 31, not 0.5.
    #[test]
    fn past_the_warm_up_an_uncapped_step_puts_the_row_on_its_bands_edge() {
        for fit_intercept in [true, false] {
            for w in [1.0, 0.5] {
                let mut c = cfg(2, PaMode::Pa);
                c.standardize = true;
                c.fit_intercept = fit_intercept;
                c.decay = Decay::Lam(0.95);
                c.eps = 0.1;
                c.min_weight = 0.0;
                let mut m = Pa::new(c.clone()).unwrap();
                let mut s = 47u64;
                let mut checked = 0;
                for i in 0..300 {
                    let x = [3.0 + lcg(&mut s), 0.01 * lcg(&mut s)];
                    let y = 0.5 + 2.0 * x[0] - 40.0 * x[1] + 0.3 * lcg(&mut s);
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    let tube = m.tube(0);
                    let held = i > 30;
                    if held {
                        assert!(m.warmup().switched(), "row {i}");
                    }
                    let wi = if i % 2 == 0 { w } else { 1.0 };
                    let p = m.step(&x, &[Some(y)], d, wi).pred[0];
                    let miss = (y - p).abs() - tube;
                    if !held || miss <= 1e-3 {
                        continue;
                    }
                    let b = &m.coefficients()[0];
                    let after = if fit_intercept {
                        b[0] + b[1] * x[0] + b[2] * x[1]
                    } else {
                        b[0] * x[0] + b[1] * x[1]
                    };
                    // The fraction of the miss the step closed: the row's
                    // weight over the stream's own size with the row in.
                    let closed = (p - after).abs() / miss;
                    let share = (wi / m.own_size(0)).min(1.0);
                    assert!(w == 1.0 || i % 2 == 1 || share < 0.75, "row {i}: {share}");
                    assert!(
                        (closed - share).abs() <= 1e-9,
                        "intercept {fit_intercept}, w {w}, row {i}: closed {closed}"
                    );
                    assert_eq!((after - p).signum(), (y - p).signum());
                    checked += 1;
                }
                assert!(checked > 100, "{checked} rows stepped");
            }
        }
    }

    /// The warm-up ends on the row after whose scaler update every
    /// feature's variance is known to a relative standard error of 0.3, read
    /// from the rows' own terms of it (`crate::Warmup`): computed here by
    /// hand, the running mean's deviation `d` before each row and the
    /// history's share `a` of the moments with the row in, `t = w·a·d²`, and
    /// `(n / n_t − 1) / (n − 1) <= 0.09`, `n` Kish's count of the rows and
    /// `n_t` the terms', and the normal law's `2 / (n − 1)` too. Rows of
    /// weight 0 count nothing. Without a scaler
    /// there is no warm-up. (`tests/standardized_fit.rs` holds the rows up
    /// to the switch to the build before it, to the bit.)
    #[test]
    fn the_warm_up_ends_on_the_row_that_knows_every_scale() {
        let mut c = cfg(2, PaMode::Pa1);
        c.standardize = true;
        let mut m = Pa::new(c.clone()).unwrap();
        let mut s = 3u64;
        let (mut w1, mut w2) = (0.0f64, 0.0f64);
        let (mut mean, mut wsum) = ([0.0f64; 2], 0.0f64);
        let mut terms = [(0.0f64, 0.0f64); 2];
        let mut switch = None;
        for i in 0..200 {
            let x = [lcg(&mut s), 2.0 + lcg(&mut s)];
            let w = [1.0, 2.5, 0.0, 0.5][i % 4];
            if switch.is_none() && w > 0.0 {
                w1 += w;
                w2 += w * w;
                let a = wsum / (wsum + w);
                for f in 0..2 {
                    let d = x[f] - mean[f];
                    let t = w * a * d * d;
                    terms[f].0 += t;
                    terms[f].1 += t * t;
                    mean[f] += (w / (wsum + w)) * d;
                }
                wsum += w;
            }
            m.step(&x, &[Some(x[0] - x[1])], 1.0, w);
            let n = if w2 > 0.0 { w1 * w1 / w2 } else { 0.0 };
            let now = switch.is_some()
                || (n > 1.0
                    && 2.0 / (n - 1.0) <= 0.09
                    && terms.iter().all(|&(s1, s2)| {
                        s1 > 0.0 && (n / (s1 * s1 / s2) - 1.0) / (n - 1.0) <= 0.09
                    }));
            assert_eq!(m.warmup().switched(), now, "row {i}");
            assert_eq!(m.scaler_warming(), !now, "row {i}");
            if now && switch.is_none() {
                switch = Some(i);
            }
        }
        assert!(switch.is_some_and(|r| r > 22), "{switch:?}");
        c.standardize = false;
        let mut raw = Pa::new(c).unwrap();
        raw.step(&[1.0, 2.0], &[Some(1.0)], 0.0, 1.0);
        assert_eq!(raw.warmup(), &Warmup::default());
        assert!(!raw.scaler_warming(), "no scaler, no warm-up");
    }

    /// A step held in the caller's units is formed whole before anything
    /// moves: one that would make any coefficient infinite -- a slope's
    /// `Δβ_i / s_i`, or the intercept's -- teaches nothing, leaves every
    /// coefficient's bits and says so; one that leaves each finite is
    /// taken, however large (`Pa::step_mapped`; docs/PLAN.md task 220).
    /// The row's map is written in by hand: `z`, the means (0 here) and
    /// the scales (1).
    #[test]
    fn a_mapped_step_that_would_make_a_coefficient_infinite_teaches_nothing() {
        let mut c = cfg(2, PaMode::Pa);
        c.standardize = true;
        let mut m = Pa::new(c).unwrap();
        m.ensure_buffers();
        m.mbuf.fill(0.0);
        m.sbuf.fill(1.0);
        let big = 1.5e308;
        // (what, b, z, step, taken, b after)
        type Case = (&'static str, [f64; 3], [f64; 3], f64, bool, [f64; 3]);
        let cases: [Case; 4] = [
            (
                "a slope past the range",
                [0.0, big, 0.0],
                [1.0, 1.0, 0.0],
                1e308,
                false,
                [0.0, big, 0.0],
            ),
            (
                "the intercept past it",
                [big, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                1e308,
                false,
                [big, 1.0, 0.0],
            ),
            (
                "a slope down past it",
                [0.0, -big, 0.0],
                [1.0, 1.0, 0.0],
                -1e308,
                false,
                [0.0, -big, 0.0],
            ),
            (
                "large and finite",
                [1e200, 1e200, 0.0],
                [1.0, 1.0, 0.0],
                1e200,
                true,
                [2e200, 2e200, 0.0],
            ),
        ];
        for (what, b, z, step, taken, after) in cases {
            m.beta[0] = b.to_vec();
            m.zbuf.copy_from_slice(&z);
            assert_eq!(m.step_mapped(0, 1, step), taken, "{what}");
            assert_eq!(m.beta[0], after, "{what}");
        }
    }

    /// Task 252: a state whose target spreads are not one per target, and
    /// one without a scaler that carries a scaler's warm-up, are each
    /// refused by name with every other part in shape.
    #[test]
    fn a_state_with_stray_spreads_or_a_stray_warm_up_is_refused() {
        let plain = Pa::new(cfg(2, PaMode::Pa1)).unwrap();
        let mut scaled = Pa::new(PaCfg {
            standardize: true,
            ..cfg(2, PaMode::Pa1)
        })
        .unwrap();
        scaled.step(&[0.5, -1.0], &[Some(1.0)], 0.0, 1.0);
        assert_ne!(
            scaled.warmup,
            Warmup::default(),
            "the scaler counted the row"
        );
        let refused = |edit: &dyn Fn(&mut Pa), want: &str| {
            let mut st = plain.state();
            let ModelState::Pa(inner) = &mut st.model else {
                unreachable!()
            };
            edit(inner);
            match Pa::restore(&st) {
                Err(StateError::Invalid(e)) => assert!(e.contains(want), "{e}"),
                Err(e) => panic!("{want}: {e}"),
                Ok(_) => panic!("{want}: loaded"),
            }
        };
        assert!(Pa::restore(&plain.state()).is_ok(), "the control");
        refused(
            &|inner| inner.spread = TargetSpread::new(2),
            "pa: its saved target spreads have the wrong shape",
        );
        refused(
            &|inner| inner.warmup = scaled.warmup.clone(),
            "pa: its saved warm-up does not match its standardize setting",
        );
    }

    /// M6-4 (review 584): `pa`'s weights are held to finite and at least 0
    /// on load, as `ftrl`'s are: a NaN `w_target` failed `min_weight` for
    /// ever with no notice.
    #[test]
    fn state_3_a_weight_no_stream_writes_is_refused_on_load() {
        let mut m = Pa::new(cfg(2, PaMode::Pa1)).unwrap();
        for i in 0..20 {
            let x = [f64::from(i).sin(), f64::from(i).cos()];
            m.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
        }
        assert!(Pa::restore(&m.state()).is_ok());
        type Edit = (&'static str, fn(&mut Pa, f64));
        let edits: [Edit; 2] = [
            ("w_sum", |m, v| m.w_sum = v),
            ("w_target", |m, v| m.w_target[0] = v),
        ];
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            for (name, edit) in edits {
                let mut damaged = m.clone();
                edit(&mut damaged, bad);
                match Pa::restore(&damaged.state()) {
                    Err(StateError::Invalid(e)) => {
                        assert!(e.contains("running sums"), "{name} {bad}: {e}");
                    }
                    other => panic!("{name} = {bad}: expected refusal, got {other:?}"),
                }
            }
        }
    }

    /// M6-10 (review 584): `average` reads the averaged fit and folds the
    /// row's iterate in, and moves nothing else: beside the same
    /// configuration without it the live fit is the same to the bit on
    /// every row, through the warm-up and the held path, under a constraint
    /// and on rows of weight 0.
    #[test]
    fn average_moves_nothing_but_the_average() {
        let live = |m: &Pa| {
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?}",
                m.beta, m.scaler, m.warmup, m.w_target, m.w_sum, m.spread
            )
        };
        for (standardize, constraint) in [(true, false), (false, false), (true, true)] {
            let mut c = if constraint {
                constrained(3, -1.0, 2.0, None)
            } else {
                cfg(3, PaMode::Pa1)
            };
            c.standardize = standardize;
            c.n_targets = 2;
            c.decay = Decay::Halflife(60.0);
            let mut plain = Pa::new(c.clone()).unwrap();
            let mut avg = Pa::new(PaCfg {
                average: true,
                ..c.clone()
            })
            .unwrap();
            let mut s = 3u64;
            for i in 0..200 {
                let x = [1.0 + lcg(&mut s), 4.0 * lcg(&mut s), -2.0 + lcg(&mut s)];
                let y = 0.5 + x[0] - 0.3 * x[1] + 0.7 * x[2] + 0.1 * lcg(&mut s);
                let w = if i % 13 == 4 { 0.0 } else { 1.0 };
                let ys = [Some(y), (i % 5 != 2).then_some(2.0 * y)];
                let a = plain.step(&x, &ys, 1.0, w);
                let b = avg.step(&x, &ys, 1.0, w);
                assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
                assert_eq!(
                    live(&plain),
                    live(&avg),
                    "{standardize} {constraint} row {i}"
                );
            }
            assert_eq!(plain.warmup().switched(), standardize);
        }
    }

    #[test]
    fn pa_predict_matches_step_across_dot_aug_threshold() {
        for &k in &[3usize, 4, 8, 20] {
            for &fit_intercept in &[false, true] {
                for &standardize in &[false, true] {
                    for &average in &[false, true] {
                        let mut c = cfg(k, PaMode::Pa1);
                        c.fit_intercept = fit_intercept;
                        c.standardize = standardize;
                        c.average = average;
                        c.min_weight = 0.0;
                        let mut m = Pa::new(c).unwrap();
                        let mut s = 6660u64 + k as u64;
                        for i in 0..40 {
                            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s) * 2.0).collect();
                            let y = 0.5 + x[0] - 0.4 * x[k - 1] + 0.1 * lcg(&mut s);
                            let dt = if i == 0 { 0.0 } else { 1.0 };
                            let pred = m.predict(&x, dt);
                            let step = m.step(&x, &[Some(y)], dt, 1.0);
                            assert_eq!(
                                pred.pred[0].to_bits(),
                                step.pred[0].to_bits(),
                                "k={k} int={fit_intercept} std={standardize} avg={average} row={i}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A state whose feature scaler is missing under `standardize`, or kept
    /// without it, is refused by that name.
    #[test]
    fn a_state_whose_scaler_does_not_match_standardize_is_refused() {
        let mut scaled = Pa::new(PaCfg {
            standardize: true,
            ..cfg(2, PaMode::Pa1)
        })
        .unwrap();
        scaled.step(&[0.5, -1.0], &[Some(1.0)], 0.0, 1.0);
        let mut plain = Pa::new(cfg(2, PaMode::Pa1)).unwrap();
        plain.step(&[0.5, -1.0], &[Some(1.0)], 0.0, 1.0);
        let mut missing = scaled.clone();
        missing.scaler = None;
        let mut stray = plain.clone();
        stray.scaler.clone_from(&scaled.scaler);
        for damaged in [missing, stray] {
            match Pa::restore(&damaged.state()) {
                Err(StateError::Invalid(e)) => {
                    assert!(e.contains("feature scaler does not match"), "{e}");
                }
                other => panic!("expected a refusal, got {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod behaviour_tests;
#[cfg(test)]
#[path = "pa/late_row_tests.rs"]
mod late_row_tests;
