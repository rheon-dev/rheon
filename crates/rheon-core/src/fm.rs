//! Factorization machines (Rendle 2010), and field-aware factorization
//! machines (Juan, Zhuang, Chin and Lin 2016), fitted by one stochastic
//! gradient step a row on features the model standardizes itself: a linear
//! model with every pairwise interaction of the features, each interaction's
//! weight the inner product of two low-rank latent vectors.
//!
//! **The score.** With `p` features, `F` fields (1 for the plain machine),
//! feature `i` in field `f_i`, `k` factors, and `a` the row as the model
//! reads it (below),
//!
//! ```text
//! r = w_0 + Σ_i w_i a_i + σ_0 Σ_{i<j} ⟨v_{i,f_j}, v_{j,f_i}⟩ a_i a_j
//! Σ_{i<j} … = ½ [ Σ_{g,h} ⟨S_{g,h}, S_{h,g}⟩ − Σ_i |v_{i,f_i}|² a_i² ],
//!             S_{g,h} = Σ_{i in g} v_{i,h} a_i                         O(pFk)
//! ```
//!
//! `σ_0` puts the latents in the target's units: the target's standard
//! deviation on the row that makes it known, and 1 under the logistic loss.
//! No pair is read before. It is known by the test a feature's scale takes
//! below, `n · mad_y² / s_y² >= 1/0.3²`, with `n` the target's rows counted
//! without decay: a count under a short memory never gets there, and `σ_0`
//! is taken once. The first spread above 0 is no unit: two first targets a
//! rounding apart, or far apart, gave one that slowed the pairs for good. The prediction is `r` under the squared
//! loss and `1/(1 + e^−r)` under the logistic, and `e = prediction − y` is
//! the loss's derivative in `r` for both, a label clamped into `[0, 1]`
//! under the logistic.
//!
//! **Standardization.** Each feature has an exponentially weighted mean
//! `m_i` and variance `s_i²`, and a centre `c_i` near the mean. A row is read
//! against the moments that include it at one row's weight of the stream,
//! and the history's weight is never decayed below one row's, so that no gap
//! leaves a row read against itself alone. Then
//!
//! ```text
//! a_i = x_i − c_i             once the scale s_i is known
//! a_i = (x_i − m_i) / s_i     until then, the moments as they stand
//! ```
//!
//! The first form's coefficients are per unit of `x_i`, so the running
//! scale moves no prediction. The second keeps a coefficient finite while a
//! scale from a few rows can be wrong by orders of magnitude. When a scale
//! becomes known the feature's coefficients are divided by it, once. It is
//! known when `n · mad_i² / s_i² >= 1/0.3²`, `n` Kish's count of the rows
//! and `mad_i` the feature's mean absolute deviation: for a feature of two
//! values, any one-hot column, the left side bounds the inverse square of
//! the scale's relative standard error, `n · 4q(1 − q)`, and for a normal
//! one it understates it. A scale is known no longer when that error doubles
//! and `s_i` has shrunk since. That is a category rarer than the memory:
//! between its rows `s_i²` decays towards 0 while the step below divides by
//! it, and the coefficients ran away (past 1e6 noise standard deviations at
//! a half-life of 10 rows and 40 one-hot columns).
//!
//! **The centre.** A pair's product depends on where its factors are
//! measured from, so a slope is the effect at the other features' centres.
//! `c_i` moves to the mean when `|m_i − c_i| > s_i/10`, and the move changes
//! no prediction: with `κ` the move of every centre,
//!
//! ```text
//! U_i = σ_0 Σ_{j≠i} ⟨v_{i,f_j}, v_{j,f_i}⟩ κ_j
//! w_0 ← w_0 + Σ_i κ_i (w_i + U_i/2),     w_i ← w_i + U_i
//! ```
//!
//! What is stored is `m_i − c_i`, small beside `s_i`, so a feature at a
//! level of 1e9 is read as exactly as one about 0. Without an intercept
//! nothing is centred: `c_i = m_i = 0` and `s_i²` is the mean square.
//!
//! **The step.** `ω = w/u` is the row's weight in the stream's own unit
//! ([`crate::own_size`]), `λW` the target's decayed weight, and
//!
//! ```text
//! g = learning_rate / (1 + λW/u)^power            η = g, or 4g for the logistic
//! z_i = (x_i − m_i)/s_i                            m_i, s_i with the row in them
//! C_{i,h} = Σ_{j≠i, f_j=h} v_{j,f_i} a_j           T_{i,h} = Σ_{j≠i, f_j=h} |v_{j,f_i}|² s_j²
//! D_{i,h} = s_y + σ_0 T_{i,h}                      s_y the target's spread, 1 for the logistic
//!
//! w_i     ← w_i     − γ η (ω e z_i/s_i + l2 w_i)                    = w_i + Δ_i
//! w_0     ← w_0     − γ α e − Σ_i (m_i − c_i) Δ_i
//! v_{i,h} ← v_{i,h} − γ η ρ (ω e (z_i/s_i) C_{i,h} + l2_latent s_y v_{i,h}) / D_{i,h}
//! ```
//!
//! At the defaults, `learning_rate` and `power` 1, `g` is one row's share of
//! the memory, the gain of a decayed mean. Dividing by `s_i²` and `D` gives
//! every parameter a curvature near 1 whatever the units: `T s_i²` is the
//! mean square of what multiplies the latent, `σ_0` its unit, and `s_y`
//! keeps the step finite while the latents are near 0. `4` is the inverse of
//! the logistic loss's largest curvature. `ρ`, the `latent_rate`, is 8: a
//! latent starts at a saddle and has to outrun the falling rate. It also
//! shortens the pairs' memory to about `1/ρ` of the weights'. The intercept
//! steps at the features' means and is held at their centres. A field-aware
//! latent that no pair reads takes no step.
//!
//! `α` is the intercept's gain, `η ω`, and under the squared loss at least
//! the running mean's `w / Σw`, undecayed: a target at a level is then at it
//! from its first row, whatever the rate. That first row gives the intercept
//! its value and moves nothing else.
//!
//! **The cap.** `q` is the share of the row's own error its step takes away
//! at first order in the step, the penalties' contraction added; above 1 it
//! would overshoot, and the whole step is scaled by
//!
//! ```text
//! γ = min(1, 1/q),   q = κ α + κ ω η [ Σ_i z_i² + Σ_{i,h} ρ σ_0 z_i² |C_{i,h}|² / D_{i,h} ]
//!                        + η max(l2, ρ l2_latent)          κ = 1, or 1/4 for the logistic
//! ```
//!
//! **The penalties.** `l2` is a ridge on the standardized slope `w_i s_i`,
//! taken once a row, as `sgd`'s: `½ l2 (w_i s_i)²` beside the row's mean
//! loss. `l2_latent` is the ridge `½ l2_latent s_y σ_0 |v_i|² s_i²`, so a
//! pair's strength in units of `s_y` is shrunk alike in any units.
//!
//! **Initial latents** are drawn once, when the model is built, from the
//! counter-based Philox stream (lane [`crate::LANE_FM_LATENT`], one stream a
//! target, keyed by the seed, the group's hash and the spec's name), so a
//! fit is the same in one chunk or many and on every platform:
//!
//! ```text
//! v ~ N(0, τ²),   τ⁴ = init_scale² / (k · max(p(p − 1)/2, 1)),
//! ```
//!
//! at which the pairs' sum has a standard deviation of `init_scale` target
//! spreads on independent standardized features. The weights start at 0. At
//! latents of exactly 0 their gradient is 0 for ever (a saddle), so
//! `init_scale` must be above 0.
//!
//! **Approximate.** This is SGD on a loss that is not convex in the latents:
//! no batch answer exists for it to equal, and the fit depends on the seed
//! and on the rows' order. What it gives up is any guarantee of a global
//! optimum; what it keeps is one pass in a state of `8(9 + p + pFk)` bytes a
//! target and at most `8(6 + 6p)` a group for the features' moments, where the
//! `p(p − 1)/2` interactions as columns of an exact fit would need a Gram of
//! their square.
//!
//! **Decay.** The weights decay, `n_eff` (hard rule 8) and each target's,
//! and with them the rate and the moments. The coefficients do not, as
//! `sgd`'s do not: an online gradient method forgets by stepping, not by
//! shrinking.
//!
//! **The target's bound**, under the squared loss. With `m_y`, `s_y²` and
//! `mad_y` the target's moments before the row, `h` their history's weight
//! and `u` one row's, `ν = w'/(h + w')` and `w' = min(w, u)`. `h` is never
//! under `u`, or under all the weight the target has had where that is less,
//! so that a row after a gap or an absence is read against half of what came
//! before it. A target with
//! `ν (y − m_y)² > s_y²` alone would more than double the variance, and is
//! read, in the moments and the step alike, at
//!
//! ```text
//! ỹ = m_y + sign(y − m_y) s_y / √ν',      ν' = w/(h + w),
//! ```
//!
//! where the variance at most doubles, `N mad_y² / s_y²` (below) left as it
//! was. A lone outlier then moves the intercept by about one standard error.
//! `w'` keeps a sound row of large weight whole. If the target's next row is
//! past the bound too, the run is held to twice the square each time, by the
//! features' rule below: until a row is within that, it moves neither the
//! target's moments nor its coefficients. Learned at the bound row after row,
//! as if each were alone, a run let in its 13th row whole at a half-life of
//! 30, once `s_y` was no longer known. A real change of level is followed
//! after the rows that takes.
//!
//! The bound holds once `s_y` is known, by the features' test
//! `N mad_y² / s_y² >= 1/0.3²`, here over Kish's decayed count `N` of the
//! target's rows: those the moments are read from. (Counted without decay, a
//! short memory's rare events, each far out against a spread that forgot the
//! last, would be read as outliers for ever.) A spread under `√ε |m_y|` is the
//! level's rounding, which a target that stands still leaves, and is not
//! known: against it every row that moves again would be far. Below a
//! half-life of about 6 rows a normal target's spread is never known, and
//! every row is whole. The emitted residual is against the target itself.
//!
//! **A feature's bound.** The rows tell a pair's weight, a product, and not
//! how long each of its two latents is. One value of 1e6 spreads asks the row
//! to explain an error of that size. The cap keeps the products the step
//! leaves ordinary, but not the lengths: a partner of the far feature, whose
//! gradient is the far value times a short latent, was left with a length
//! `σ_0 |v|² s²` of 1e3 to 1e5 where the pairs need about `s_y`. That length
//! is its partners' whole divisor, so their pairs step at the full rate
//! `ρ g`, and fit noise where the truth has no pair. Its own divisor is about
//! `s_y`, so the length falls by only about `2 ρ² g² σ² / s_y` a row, `σ²` the
//! noise's variance: from 1e4 at a half-life of 100 rows, millions of rows.
//! So such a row teaches no coefficient. With `m_i` and `s_i²` before the
//! row, `H` their history's weight, never under one row's `u`, and `λW` the
//! weight of each target the row carries, a row where
//!
//! ```text
//! ν (x_i − m_i)² > s_i²            for a feature i whose N mad_i² / s_i² >= 1/0.3²
//! ν = min( u/(H + u),  w/(min(H, λW) + w) )
//! ```
//!
//! would alone more than double that feature's variance, which the step
//! divides by: it is read against a spread mostly its own. It moves no
//! target's coefficients, and is predicted as given. The other features'
//! moments, the targets' and every weight take it as any row.
//!
//! `ν` is the larger of the row's shares of the features' moments and of the
//! targets', and at most an ordinary row's of the first, so that no row is
//! held to less than one of weight `u`. A step is a share of a target's own
//! memory, and that one decays to nothing in a gap or while the target is
//! absent, where `H` does not. The first row after 60 half-lives takes a step
//! as whole at a weight of 1e-6 as at 1, and one 1e3 spreads off, weighed
//! against `H` alone, was inside the bound and ran the fit away.
//!
//! Feature `i`'s own moments take the first such row at
//! `m_i + sign(x_i − m_i) s_i / √ν'`, `ν' = w/(H + w)` its share of them,
//! where the variance at most doubles, or at `x_i` where that is nearer; a
//! column of rare events is then learned, each one raising the variance the
//! next is held to. `N mad_i² / s_i²` is left as it was, the value being the
//! bound's and no evidence of the spread. If the next row is past the bound
//! too, the feature is at a new level or the run goes on, and only its length
//! can tell them apart. The run is let in on its `r`-th row, from the second
//! on, once
//!
//! ```text
//! ν (x_i − m_i)² <= 2^(r−1) s_i²,             s_i from before the run,
//! ```
//!
//! and until then its rows enter none of feature `i`'s moments. That is the
//! variance the feature would show had each row of the run doubled it, which
//! is all that a row at the bound says; no held row's value is in it, so what
//! is held back cannot let the next one in. A run `L` spreads out is held
//! back for about `1 + log2(ν L²)` rows, at a half-life of 30 for 8 rows at
//! 100 spreads and for 35 at 1e6. A shorter one leaves the fit where it was,
//! and a longer one is learned. A row inside the bound ends a run, and so does
//! a gap that leaves the history less than one row's weight, whose spread is
//! then forgotten; a row of weight 0 does not. Below a half-life of about 6
//! rows a normal feature's scale is never known; it is then read in its
//! running moments, where no value is further than `1/√ν`.
//!
//! Far values that recur among ordinary rows start a run each, and a rare
//! category's rows look the same, so they are learned: the variance grows
//! with each, and past about `log2(ν L²)` of them one is let in. Late labels
//! learned between a run's rows put it in that order too. The cost, as the
//! error over the clean stream's in blocks of 10 half-lives after the last,
//! one ordinary row between two: 20 feature values 1e6 spreads off at a
//! half-life of 30: 3, 96, 22, 1; 10 at 100 spreads and a half-life of 100:
//! 17, 2.6, 2.4, 2.5; 5 at 100 spreads and no decay: 20 to 36 for good; 20
//! far targets: 968, then clean, at a half-life of 30, about 2,000 for good
//! with none. Mostly no worse than with no rule.
//!
//! The bound is a leverage of a half in the feature's own sum of squares, and
//! a heavy-tailed feature passes it with nothing wrong: `s_i/√ν` is only 3.9
//! spreads at a half-life of 10 and 6.6 at 30. The rows held back are counted
//! ([`Fm::rows_passed_over`]).
//!
//! **Starting again.** An error far past the pairs' terms leaves long
//! latents, and the steps after it turn them until their products cancel but
//! never shorten them. Once `σ_0 Σ T > s_y / √ε`, `ε` a double's precision,
//! half the digits of the pairs' sum are gone at the target's spread and no
//! step brings them back: the target starts again from its draws, in the
//! features' present units, with its intercept at its mean and gaining as the
//! running mean of the rows that mean rests on. So it does where a usable
//! row's score or step is not finite. Both take values many orders of
//! magnitude past the stream's own, or a target whose spread falls that far
//! for good.
//!
//! The test is of the latents and not of the row, which the step's divisor
//! has in `s_i²` at one row's weight, whatever its own. A value `d` spreads
//! out on a row of weight `w` adds `d²/H` there, up to `u/w` times its worth,
//! and a row of weight 1e-12, which teaches nothing, started the target
//! again. So a sum past the bound is read once more with the row at the share
//! `ν` its step takes of target `j`'s memory, the `ν` above with that one
//! target in it, and the target starts again where both are past. A row of
//! weight `u` and over is not read twice: the two are one, as they are for a
//! value past its feature's bound at that share, `ν (x_i − m_i)² > s_i²`. A
//! row the bound holds never comes here. But a few rows after a gap a scale is
//! in use that too few rows bear on for a bound, and there a target back after
//! an absence takes a step of such a value that is not small, however light
//! the row.
//!
//! The spread has to be known to say so (the test above, by Kish's count of
//! the rows in the moments), and to be more than rounding: `s_y >= √ε |m_y|`.
//! Under a target that stands still at a level, `s_y` does not fall to 0. The
//! decayed mean stops moving some ulps short of the level, where a step is
//! under half an ulp, and every row then deviates by those ulps alike, which
//! looks like a spread known perfectly. Below `√ε |m_y|` half the digits are
//! gone in the target itself, and a new start would win none back. Where
//! either fails, the bound is at `max(s_y, σ_0) / √ε`.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_FM_LATENT};
use crate::{Decay, LearningRate};

#[cfg(test)]
mod bound_tests;
#[cfg(test)]
mod far_tests;
mod kernels;
#[cfg(test)]
mod mutant_shift_tests;
#[cfg(test)]
mod mutant_state_tests;
mod scaler;
#[cfg(test)]
mod tests;

use scaler::{Held, Moves, Row, Scaler};

/// The logistic loss's rate multiplier, the inverse of its largest
/// curvature `p(1 − p) <= 1/4`.
const LOGISTIC: f64 = 4.0;

/// The loss, and with it the link (the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FmLoss {
    /// `½(r − y)²`: a regression, the prediction the raw score.
    Squared,
    /// The Bernoulli log loss: a binary classifier, the prediction
    /// `σ(r)`, a label outside `[0, 1]` clamped into it.
    Logistic,
}

/// The settings of an [`Fm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FmCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    /// The decay the rows' weights and the features' moments take (the
    /// module docs); the coefficients take none.
    pub decay: Decay,
    pub loss: FmLoss,
    /// `k`, the latent vectors' length.
    pub n_factors: usize,
    /// The rate's numerator (the module docs); 1 is one row's share of the
    /// memory.
    pub learning_rate: f64,
    /// `inv_scaling` or `constant`; `optimal` and `adagrad` are refused.
    pub schedule: LearningRate,
    /// `ρ`, the latents' rate over the weights'.
    pub latent_rate: f64,
    /// Ridge on the standardized weights `w_i s_i`; the intercept is never
    /// penalised.
    pub l2: f64,
    /// Ridge on the latents, in the target's spread (the module docs).
    pub l2_latent: f64,
    /// The pairs' share of the score before any row, in target spreads.
    pub init_scale: f64,
    /// The Philox stream's coordinates (the module docs).
    pub seed: u64,
    pub group_hash: u64,
    pub slot: u64,
    /// Field-aware: the field of each feature, `0..F`, every field used.
    /// `None` is the plain FM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<u32>>,
    pub min_weight: f64,
    /// The bytes a group's state may hold; `None` is
    /// [`crate::DEFAULT_STATE_BYTES`]. The state's size is fixed by the
    /// settings, so it is checked once, when the model is built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl Default for FmCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            loss: FmLoss::Squared,
            n_factors: 10,
            learning_rate: 1.0,
            schedule: LearningRate::InvScaling { power: 1.0 },
            latent_rate: 8.0,
            l2: 0.0,
            l2_latent: 0.0,
            init_scale: 0.01,
            seed: 0,
            group_hash: 0,
            slot: 0,
            fields: None,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

impl FmCfg {
    /// The intercept and the weights: `[w_0, w_1 … w_p]`, or `[w_1 … w_p]`.
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// `F`: 1 for the plain FM.
    pub fn n_fields(&self) -> usize {
        self.fields
            .as_ref()
            .map_or(1, |f| f.iter().map(|&g| g as usize + 1).max().unwrap_or(1))
    }

    /// A target's latent numbers, `p·F·k`.
    pub fn latent_len(&self) -> usize {
        self.n_features * self.n_fields() * self.n_factors
    }

    /// The initial latents' standard deviation `τ` (the module docs).
    fn init_std(&self) -> f64 {
        let p = self.n_features as f64;
        let pairs = (p * (p - 1.0) / 2.0).max(1.0);
        (self.init_scale / (self.n_factors as f64 * pairs).sqrt()).sqrt()
    }

    /// Target `t`'s initial latents (the module docs).
    fn draws(&self, t: usize) -> Vec<f64> {
        let std = self.init_std();
        let mut r = DrawStream::new(self.seed, self.group_hash, self.slot).reader(
            LANE_FM_LATENT,
            t as u64,
            0,
        );
        (0..self.latent_len())
            .map(|_| std * r.next_normal())
            .collect()
    }

    /// The state's bytes a group: a target's `k_total + pFk` coefficients
    /// and 8 more numbers (its weight and [`Target`]'s; 1 under the logistic
    /// loss), the features' moments (5 numbers each, 3 without an intercept),
    /// one more each while a bound holds rows back, and 6 shared; `None` past
    /// 64 bits.
    pub fn state_bytes(&self) -> Option<u64> {
        let fields = self.fields.as_ref().map_or(1u64, |f| {
            f.iter().map(|&g| u64::from(g) + 1).max().unwrap_or(1)
        });
        let p = self.n_features as u64;
        let latent = p.checked_mul(fields)?.checked_mul(self.n_factors as u64)?;
        let own = match self.loss {
            FmLoss::Squared => 8,
            FmLoss::Logistic => 1,
        };
        let target = (self.k_total() as u64)
            .checked_add(latent)?
            .checked_add(own)?;
        let moments = p.checked_mul(if self.fit_intercept { 6 } else { 4 })?;
        (self.n_targets as u64)
            .checked_mul(target)?
            .checked_add(moments)?
            .checked_add(6)?
            .checked_mul(8)
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("fm: {e}")));
        if self.n_targets == 0 {
            no.refuse("fm: the model needs at least one target, but it has none. Name a column in targets.");
        }
        if self.n_features == 0 {
            no.refuse(
                "fm: the model needs at least one feature, whose pairs it learns, but it has \
                 none. Name the feature columns in features.",
            );
        }
        if self.n_factors == 0 {
            no.refuse(
                "fm: n_factors must be at least 1, but it is 0, which leaves no latent vector \
                 to pair the features by. Set n_factors to the latent vectors' length, such as 10.",
            );
        }
        for (name, v, such) in [
            ("learning_rate", self.learning_rate, "the default 1"),
            ("latent_rate", self.latent_rate, "the default 8"),
        ] {
            if !(v.is_finite() && v > 0.0) {
                no.refuse(format!(
                    "fm: {name} must be finite and above 0, but it is {v}. Set {name} to a \
                     positive multiple of the step, such as {such}."
                ));
            }
        }
        match self.schedule {
            LearningRate::Optimal => no.refuse(
                "fm: schedule \"optimal\" is Bottou's rate for a convex loss, and a \
                 factorization machine's loss is not convex in its latents. Use \"inv_scaling\" \
                 or \"constant\".",
            ),
            LearningRate::AdaGrad => no.refuse(
                "fm: schedule \"adagrad\" is not available: the model already divides each \
                 parameter's step by its own curvature, which is what AdaGrad's sums estimate. \
                 Use \"inv_scaling\" or \"constant\".",
            ),
            LearningRate::InvScaling { power } if !(power.is_finite() && power >= 0.0) => {
                no.refuse(format!(
                    "fm: power must be finite and at least 0, but it is {power}. Set power to \
                     the inverse scaling's exponent, such as the default 1."
                ));
            }
            _ => {}
        }
        for (name, v) in [("l2", self.l2), ("l2_latent", self.l2_latent)] {
            if !(v.is_finite() && v >= 0.0) {
                no.refuse(format!(
                    "fm: {name} must be finite and at least 0, but it is {v}. Set {name} to 0 \
                     for no penalty, or to a finite positive value."
                ));
            }
        }
        if !(self.init_scale.is_finite() && self.init_scale > 0.0) {
            no.refuse(format!(
                "fm: init_scale must be finite and above 0, but it is {}: latents that start at \
                 exactly 0 have a gradient of 0 for ever and learn no interaction. Set init_scale \
                 to the pairs' share of the score at the start, such as the default 0.01.",
                self.init_scale
            ));
        }
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "fm: min_weight must be at least 0, but it is {}. Set min_weight to 0 or more.",
                self.min_weight
            ));
        }
        if let Some(f) = &self.fields {
            if f.len() != self.n_features {
                no.refuse(format!(
                    "fm: fields must name one field per feature, but it has {} for {} features. \
                     Give each feature's field, in the features' order.",
                    f.len(),
                    self.n_features
                ));
            } else {
                let n = self.n_fields();
                let mut seen = vec![false; n];
                for &g in f {
                    seen[g as usize] = true;
                }
                if let Some(g) = seen.iter().position(|s| !s) {
                    no.refuse(format!(
                        "fm: fields must number the fields 0 to {} with every one used, but \
                         field {g} has no feature. Give each field a feature, or renumber the fields without a gap.",
                        n - 1
                    ));
                }
            }
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "fm",
            self.max_state_bytes,
        ));
        if self.n_factors > 0 && self.n_features > 0 && self.n_targets > 0 {
            let cap = self.cap();
            match self.state_bytes() {
                Some(b) if b <= cap => {}
                need => {
                    let need = need.map_or_else(|| "more than 2^64".to_string(), |b| b.to_string());
                    let raise = self
                        .state_bytes()
                        .map(|b| format!(", or {}", crate::cap_words::raise_at_least_clause(b)))
                        .unwrap_or_default();
                    no.refuse(format!(
                        "fm: the state takes {need} bytes a group ({} targets, {} features, \
                         {} fields, n_factors {}), above {}. Lower n_factors or the fields' \
                         count{raise}.",
                        self.n_targets,
                        self.n_features,
                        self.n_fields(),
                        self.n_factors,
                        crate::cap_words::cap_of(cap)
                    ));
                }
            }
        }
        no.finish()
    }
}

/// A target's level and spread under the squared loss.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Target {
    /// Its decayed mean and variance `s_y²`.
    mean: f64,
    var: f64,
    /// Its decayed mean absolute deviation, which says when `s_y` is known.
    mad: f64,
    /// `Σπ²` over its rows, `π` each one's share of their decayed weight: one
    /// over Kish's count of the rows the moments are read from. Shares, so a
    /// null target's row, which ages every weight alike, leaves it as it is.
    crowd: f64,
    /// `σ_0`, 0 until the target's spread is known.
    pair: f64,
    /// `Σw`, undecayed: the intercept's gain while it is a running mean's,
    /// and over one row's weight the rows `s_y` was read from.
    level: f64,
    /// Where the target's last row was past its bound, the square the next
    /// has to pass to be held back; 0 otherwise.
    run: f64,
}

impl Target {
    /// Whether the spread is known, over the decayed rows, and more than the
    /// rounding of the level: under half the digits of the target's own mean
    /// it is that, or as good.
    fn known(&self) -> bool {
        self.var > 0.0
            && scaler::borne(self.mad * self.mad / self.crowd, self.var)
            && self.var >= f64::EPSILON * self.mean * self.mean
    }
}

/// A factorization machine, one per target (the module docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fm {
    cfg: FmCfg,
    /// Per target, `[w_0, w_1 … w_p]` (`w_0` under `fit_intercept`), about
    /// the centres, in each feature's units where its scale is known and in
    /// its standard deviations where it is not.
    beta: Vec<Vec<f64>>,
    /// Per target, the latents feature by feature, field by field:
    /// `v_{i,g,q}` at `(i·F + g)·k + q`, in `beta`'s units.
    latent: Vec<Vec<f64>>,
    /// The features' moments and the centres.
    scaler: Scaler,
    /// Per target, its level and spread; empty under the logistic loss.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    target: Vec<Target>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// Per target, the weight of the rows that carried it: what its
    /// `min_weight` is checked against.
    w_target: Vec<f64>,
    /// Per target, `Σw²` of those rows, while the default floor reads
    /// Kish's size; empty, and not written, otherwise.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the weights' own size `u` ([`crate::own_size`]); empty,
    /// and not written, while every one is 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// Whether latent `v_{i,g}` is read by some pair, by `i * F + g`: some
    /// other feature is in field `g`. Of the settings alone.
    #[serde(skip)]
    read: Vec<bool>,
}

/// Equal states: a held age and what follows from the settings are no part
/// of one.
impl PartialEq for Fm {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.beta == o.beta
            && self.latent == o.latent
            && self.scaler == o.scaler
            && self.target == o.target
            && self.w_sum == o.w_sum
            && self.w_target == o.w_target
            && self.kish == o.kish
            && self.own_size == o.own_size
    }
}

/// The row's numbers, a thread's own: no state of the model.
#[derive(Default)]
struct Work {
    row: Row,
    /// The row as the moments take it past a feature's bound.
    held: Held,
    pairs: kernels::Pairs,
    /// `|C_{i,h}|²` or a bound on it, then what the step multiplies each block by.
    partners: Vec<f64>,
    keep: Vec<f64>,
    step: Vec<f64>,
    /// The weights after the step.
    beta: Vec<f64>,
    moves: Moves,
    slopes: Vec<f64>,
    scale: Vec<f64>,
}

thread_local! {
    static WORK: std::cell::RefCell<Work> = std::cell::RefCell::default();
}

/// The logistic link, `sgd`'s form: no `exp` of a large positive number.
#[inline]
fn sigmoid(r: f64) -> f64 {
    if r >= 0.0 {
        1.0 / (1.0 + (-r).exp())
    } else {
        let e = r.exp();
        e / (1.0 + e)
    }
}

/// One target's step, beside the row and the coefficients.
struct Gains {
    /// The loss's derivative in the score.
    e: f64,
    /// `η`, `ω`, `α` and `κ` (the module docs).
    eta: f64,
    omega: f64,
    level: f64,
    curvature: f64,
    /// `s_y` and `σ_0`.
    sy: f64,
    pair: f64,
    /// The spread the pairs' sum has to resolve: `s_y` where it is known and
    /// more than the rounding of the target's level, the larger of the two
    /// where it is not.
    digits: f64,
}

/// Whether the pairs' sum, of terms of size `span`, keeps half a double's
/// digits at a spread of `digits`.
#[inline]
fn resolves(span: f64, digits: f64) -> bool {
    span * f64::EPSILON.sqrt() <= digits
}

/// Which blocks of the latents some pair reads.
fn read_blocks(cfg: &FmCfg) -> Vec<bool> {
    let nf = cfg.n_fields();
    let Some(f) = &cfg.fields else {
        return vec![cfg.n_features > 1; cfg.n_features];
    };
    let mut count = vec![0usize; nf];
    for &g in f {
        count[g as usize] += 1;
    }
    f.iter()
        .flat_map(|&fi| (0..nf).map(move |g| (fi, g)))
        .map(|(fi, g)| count[g] > usize::from(fi as usize == g))
        .collect()
}

impl Fm {
    pub fn new(cfg: FmCfg) -> Result<Self, String> {
        cfg.validate()?;
        let m = cfg.n_targets;
        let latent = (0..m).map(|t| cfg.draws(t)).collect();
        let target = match cfg.loss {
            FmLoss::Squared => vec![Target::default(); m],
            FmLoss::Logistic => Vec::new(),
        };
        Ok(Self {
            beta: vec![vec![0.0; cfg.k_total()]; m],
            latent,
            scaler: Scaler::new(cfg.n_features, cfg.fit_intercept),
            target,
            w_sum: 0.0,
            w_target: vec![0.0; m],
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            read: read_blocks(&cfg),
            cfg,
        })
    }

    pub fn cfg(&self) -> &FmCfg {
        &self.cfg
    }

    fn shape(&self) -> kernels::Shape<'_> {
        kernels::Shape {
            f: self.read.len() / self.cfg.n_features,
            k: self.cfg.n_factors,
            field: self.cfg.fields.as_deref().unwrap_or(&[]),
            read: &self.read,
        }
    }

    /// `σ_0` of target `j`.
    fn pair(&self, j: usize) -> f64 {
        self.target.get(j).map_or(1.0, |t| t.pair)
    }

    /// Per target, `[w_0, w_1 … w_p]`, the intercept and the weights, in the
    /// caller's units and about 0: the effect of each feature where every
    /// other is 0. A feature that has not varied has a weight of 0.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        self.beta
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let mut out = vec![0.0; b.len()];
                self.coefficient_row_into(j, &mut out);
                out
            })
            .collect()
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated once the thread has its buffers: `false`, and `dst`
    /// untouched, where there is no row `j` or it is not `dst`'s length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        let Some(beta) = self.beta.get(j).filter(|b| b.len() == dst.len()) else {
            return false;
        };
        dst.copy_from_slice(beta);
        let off = usize::from(self.cfg.fit_intercept);
        crate::scratch::with_borrow_mut(&WORK, |work| {
            let Work {
                pairs,
                moves,
                slopes,
                scale,
                ..
            } = work;
            scale.clear();
            scale.extend((0..self.cfg.n_features).map(|i| self.to_caller(i)));
            for (b, s) in dst[off..].iter_mut().zip(&*scale) {
                *b *= s;
            }
            if off == 1 {
                moves.shift.clear();
                moves.shift.extend(
                    self.scaler
                        .center
                        .iter()
                        .zip(&self.scaler.offset)
                        .enumerate()
                        // The moments' own form is about the mean.
                        .map(|(i, (c, o))| {
                            if self.scaler.is_known(i) {
                                -c
                            } else {
                                -(c + o)
                            }
                        }),
                );
                self.shift(j, &moves.shift, scale, &mut pairs.s, slopes, dst);
            }
        });
        true
    }

    /// What feature `i`'s coefficients are multiplied by to be in the
    /// caller's units.
    fn to_caller(&self, i: usize) -> f64 {
        if self.scaler.is_known(i) {
            return 1.0;
        }
        let s = self.scaler.sd(i);
        if s > 0.0 { 1.0 / s } else { 0.0 }
    }

    /// Per target, the latents in the caller's units, `v_{i,g,q}` at
    /// `(i·F + g)·k + q`: their inner products are the pairs' weights.
    pub fn latents(&self) -> Vec<Vec<f64>> {
        let block = self.cfg.latent_len() / self.cfg.n_features;
        self.latent
            .iter()
            .enumerate()
            .map(|(j, v)| {
                let unit = self.pair(j).sqrt();
                v.chunks_exact(block)
                    .enumerate()
                    .flat_map(|(i, v)| {
                        let by = unit * self.to_caller(i);
                        v.iter().map(move |v| by * v)
                    })
                    .collect()
            })
            .collect()
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Per target, the weight of the rows that carried it.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// Target `j`'s weights' own size `u` ([`crate::own_size`]).
    pub fn own_size(&self, j: usize) -> f64 {
        crate::own_size::of(&self.own_size, j)
    }

    /// The rows held back so far: predicted, and learned by no target, a
    /// feature being past its bound, or not by one in a run past its own (the
    /// module docs).
    pub fn rows_passed_over(&self) -> u64 {
        self.scaler.passed
    }

    fn link(&self, r: f64) -> f64 {
        match self.cfg.loss {
            FmLoss::Squared => r,
            FmLoss::Logistic => sigmoid(r),
        }
    }

    /// Target `j`'s raw score of the row read in `row`: what `predict` and
    /// the step both call, so the two agree to the bit.
    fn score(&self, j: usize, row: &Row, pairs: &mut kernels::Pairs) -> f64 {
        let off = usize::from(self.cfg.fit_intercept);
        let beta = &self.beta[j];
        let mut r = if off == 1 { beta[0] } else { 0.0 };
        r += kernels::sum(&beta[off..], &row.a, |b, a| b * a);
        let pair = self.pair(j);
        if pair > 0.0 {
            r += pair
                * crate::shrink::dispatch_simd(kernels::Score {
                    shape: self.shape(),
                    v: &self.latent[j],
                    a: &row.a,
                    u2: &row.u2,
                    out: pairs,
                });
        }
        r
    }

    /// Target `j`'s machine as a stream begins it, at the target's mean: its
    /// coefficients no longer give a usable row a finite score or step, or a
    /// pairs' sum a double resolves, and no step would bring them back. The
    /// moments are kept, and the draws are taken in the units they give.
    #[cold]
    #[inline(never)]
    fn restart(&mut self, j: usize) {
        self.beta[j].fill(0.0);
        let mut v = self.cfg.draws(j);
        let block = v.len() / self.cfg.n_features;
        for (i, v) in v.chunks_exact_mut(block).enumerate() {
            if self.scaler.is_known(i) {
                let sd = self.scaler.sd(i);
                v.iter_mut().for_each(|v| *v /= sd);
            }
        }
        self.latent[j] = v;
        let unit = self.own_size(j);
        if let Some(t) = self.target.get_mut(j) {
            t.pair = 0.0;
            if t.crowd > 0.0 {
                // The mean is a running mean of this many rows, and the
                // intercept goes on from it as one.
                t.level = unit / t.crowd;
                if self.cfg.fit_intercept {
                    self.beta[j][0] = t.mean;
                }
            }
        }
    }

    /// `beta`, target `j`'s weights, after every centre moved by `shift`
    /// (the module docs), its latents read times `scale`; left as it is
    /// where that is not finite.
    fn shift(
        &self,
        j: usize,
        shift: &[f64],
        scale: &[f64],
        s: &mut Vec<f64>,
        slopes: &mut Vec<f64>,
        beta: &mut [f64],
    ) {
        let pair = self.pair(j);
        slopes.clear();
        slopes.resize(shift.len(), 0.0);
        if pair > 0.0 {
            crate::shrink::dispatch_simd(kernels::Slopes {
                shape: self.shape(),
                v: &self.latent[j],
                shift,
                scale,
                s,
                out: slopes,
            });
        }
        let mut level = beta[0];
        let mut finite = true;
        for ((w, &by), u) in beta[1..].iter().zip(shift).zip(slopes.iter_mut()) {
            *u *= pair;
            level += by * (w + 0.5 * *u);
            *u += w;
            finite &= u.is_finite();
        }
        if finite && level.is_finite() {
            beta[0] = level;
            beta[1..].copy_from_slice(slopes);
        }
    }

    /// `η`, `ω`, `α` and the target's spread for a row of target `j`, its
    /// weights' size and its level learned; `None` where the row is the
    /// target's first and is its intercept, or is held back in a run past the
    /// target's bound, which `held_back` then says.
    #[allow(clippy::too_many_arguments)]
    fn gains(
        &mut self,
        j: usize,
        prediction: f64,
        y: f64,
        lam: f64,
        weight: f64,
        late: Option<f64>,
        held_back: &mut bool,
    ) -> Option<Gains> {
        let held = lam * self.w_target[j];
        let one = if held > 0.0 { self.own_size(j) } else { weight };
        let unit = crate::own_size::learn(
            &mut self.own_size,
            self.cfg.n_targets,
            j,
            held,
            weight,
            late,
        );
        let lr = self.cfg.learning_rate;
        let rate = match self.cfg.schedule {
            LearningRate::InvScaling { power: 1.0 } => {
                #[cfg(test)]
                {
                    BY_ONE.with(|c| c.set(c.get() + 1));
                }
                lr / (1.0 + held / unit)
            }
            LearningRate::InvScaling { power } => lr / (1.0 + held / unit).powf(power),
            _ => lr,
        };
        let omega = weight / unit;
        let y = match self.cfg.loss {
            FmLoss::Squared => y,
            FmLoss::Logistic => {
                return Some(Gains {
                    e: prediction - y.clamp(0.0, 1.0),
                    eta: LOGISTIC * rate,
                    omega,
                    level: LOGISTIC * rate * omega,
                    curvature: 1.0 / LOGISTIC,
                    sy: 1.0,
                    pair: 1.0,
                    digits: 1.0,
                });
            }
        };
        let t = &mut self.target[j];
        let own = crate::own_size::own(weight, late);
        let first = t.level == 0.0;
        let had = t.level;
        t.level += own;
        // The spread's history keeps one row's weight, as the features', or
        // all the target has had where that is less: not what is left of it,
        // which an absence, or a light row after a gap, takes to nothing.
        let aged = held;
        let held = aged.max(unit.min(had));
        let (old, new) = (held / (held + weight), weight / (held + weight));
        let (mut y, mut d) = (y, y - t.mean);
        let mut spread = crate::comp::resolved(d, y, t.mean);
        let share = weight.min(one) / (held + weight.min(one));
        let square = share * spread * spread;
        // A gap that leaves its history under one row's weight ends a run.
        let bar = std::mem::take(&mut t.run) * f64::from(aged >= unit);
        // The count of the rows in the moments, decayed without their floor:
        // after a gap it says one row where the spread is still half of what
        // came before, so the target's bound waits for new rows to bear on
        // it. `σ_0`'s below runs without decay, as it is taken once.
        let (past, now) = (aged / (aged + weight), weight / (aged + weight));
        let crowd = past * past * t.crowd + now * now;
        let was = (t.var, t.mad / t.crowd.sqrt());
        if t.var > 0.0 && square > t.var {
            if bar > 0.0 {
                if square > bar {
                    (t.run, t.crowd, *held_back) = (2.0 * bar, crowd, true);
                    return None;
                }
            } else if t.known() {
                t.run = 2.0 * t.var;
                spread = (t.var / new).sqrt().copysign(spread);
                (y, d) = (t.mean + spread, spread);
            }
        }
        t.crowd = crowd;
        t.mean += new * d;
        t.var = old * t.var + old * new * spread * spread;
        t.mad = old * t.mad + old * new * spread.abs();
        if t.run > 0.0 {
            // As a feature's: how well the spread is known is kept.
            t.mad = (was.1 * (t.var / was.0 * crowd).sqrt()).min(t.var.sqrt());
        }
        if first && self.cfg.fit_intercept {
            self.beta[j][0] = y;
            return None;
        }
        let sy = t.var.sqrt();
        // Over the rows counted without decay: a short memory's count never
        // gets there, and `σ_0` is a unit, which a rough spread serves.
        if t.pair == 0.0 && t.var > 0.0 && scaler::borne(t.level / unit * t.mad * t.mad, t.var) {
            t.pair = sy;
        }
        Some(Gains {
            e: prediction - y,
            eta: rate,
            omega,
            level: (rate * omega).max(own / t.level),
            curvature: 1.0,
            sy,
            pair: t.pair,
            // Where the spread is the level's rounding, a new start would win
            // nothing back.
            digits: if t.known() { sy } else { sy.max(t.pair) },
        })
    }

    /// Target `j`'s step (the module docs) from the row in `work` and the
    /// score's sums beside it: every parameter or, where one would not be
    /// finite or the pairs' sum is lost to rounding, none and `false`.
    #[must_use]
    fn descend(
        &mut self,
        j: usize,
        g: &Gains,
        scored: bool,
        lam: f64,
        weight: f64,
        work: &mut Work,
    ) -> bool {
        let Work {
            row,
            pairs,
            partners,
            keep,
            step,
            beta: next,
            ..
        } = work;
        let (l2, l2v, rho) = (self.cfg.l2, self.cfg.l2_latent, self.cfg.latent_rate);
        let held = lam * self.w_target[j];
        let shape = kernels::Shape {
            f: self.read.len() / self.cfg.n_features,
            k: self.cfg.n_factors,
            field: self.cfg.fields.as_deref().unwrap_or(&[]),
            read: &self.read,
        };
        let latents = scored && g.pair > 0.0;
        let own = kernels::sum(&row.ac, &row.r, |a, r| a * r);
        let whole = |pairs: f64, penalty: f64| {
            g.curvature * (g.level + g.omega * g.eta * (own + rho * g.pair * pairs))
                + g.eta * penalty
        };
        let mut q = whole(0.0, l2);
        let mut resolved = true;
        if latents {
            // The latents' lengths are judged, not the row's: in `T` a light
            // row is at one row's weight, as the step divides by it, and a
            // far one would be nearly all of it. Either reading is enough. At
            // one row's weight and over they are one number summed in two
            // orders, and `T` alone decides.
            resolved = resolves(g.pair * pairs.t.iter().sum::<f64>(), g.digits)
                || weight < self.scaler.one()
                    && resolves(
                        g.pair * self.scaler.span(lam, weight, held, row, &pairs.n),
                        g.digits,
                    );
            let mut steep = |bound, partners: &mut Vec<f64>| {
                crate::shrink::dispatch_simd(kernels::Steep {
                    shape,
                    row,
                    pairs,
                    sy: g.sy,
                    pair: g.pair,
                    bound,
                    partners,
                    d: keep,
                    term: step,
                })
            };
            // The cap is 1 on most rows, and a bound on `|C|²` shows it.
            let penalty = l2.max(rho * l2v);
            q = whole(steep(true, partners), penalty);
            if q > 1.0 || !q.is_finite() {
                #[cfg(test)]
                {
                    EXACT.with(|c| c.set(c.get() + 1));
                }
                crate::shrink::dispatch_simd(kernels::Partners {
                    shape,
                    v: &self.latent[j],
                    a: &row.a,
                    s: &pairs.s,
                    out: partners,
                });
                q = whole(steep(false, partners), penalty);
            }
        }
        let cap = if q > 1.0 { 1.0 / q } else { 1.0 };
        let (eta, slope) = (cap * g.eta, cap * g.eta * g.omega * g.e);

        let off = usize::from(self.cfg.fit_intercept);
        let beta = &self.beta[j];
        next.clear();
        next.extend_from_slice(beta);
        let (lift, mut size) = crate::shrink::dispatch_simd(kernels::Weights {
            row,
            slope,
            shrink: eta * l2,
            w: &mut next[off..],
        });
        if off == 1 {
            // The intercept steps at the mean, and is held at the centre.
            next[0] = beta[0] - cap * g.level * g.e + lift;
            size += next[0].abs();
        }
        if latents {
            size += crate::shrink::dispatch_simd(kernels::Blocks {
                shape,
                row,
                n: &pairs.n,
                partners,
                rate: rho * slope,
                shrink: rho * eta * l2v * g.sy,
                keep,
                step,
            });
        }
        let finite = resolved && (q + slope + size).is_finite();
        if !finite {
            return false;
        }
        self.beta[j].copy_from_slice(next);
        if latents {
            crate::shrink::dispatch_simd(kernels::Update {
                shape,
                v: &mut self.latent[j],
                s: &pairs.s,
                keep,
                step,
            });
        }
        true
    }

    /// Hold every target's coefficients in the coordinates the features'
    /// moments moved to.
    #[inline(never)]
    fn follow(&mut self, work: &mut Work) {
        let Work {
            pairs,
            moves,
            slopes,
            ..
        } = work;
        let off = usize::from(self.cfg.fit_intercept);
        let block = self.cfg.latent_len() / self.cfg.n_features;
        for j in 0..self.cfg.n_targets {
            if moves.shifted {
                let mut beta = std::mem::take(&mut self.beta[j]);
                self.shift(j, &moves.shift, &[], &mut pairs.s, slopes, &mut beta);
                self.beta[j] = beta;
            }
            let mut finite = true;
            for &(i, by) in &moves.rescaled {
                self.beta[j][off + i] *= by;
                finite &= self.beta[j][off + i].is_finite();
                for v in &mut self.latent[j][i * block..][..block] {
                    *v *= by;
                    finite &= v.is_finite();
                }
            }
            if !finite {
                self.restart(j);
            }
        }
    }

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (m, kt, nl) = (cfg.n_targets, cfg.k_total(), cfg.latent_len());
        let squared = cfg.loss == FmLoss::Squared;
        if self.beta.len() != m
            || self.beta.iter().any(|b| b.len() != kt)
            || self.latent.len() != m
            || self.latent.iter().any(|v| v.len() != nl)
            || !self.scaler.fits(cfg.n_features, cfg.fit_intercept)
            || self.target.len() != if squared { m } else { 0 }
            || self.w_target.len() != m
            || !self.kish.fits(m)
            || !crate::own_size::fits(&self.own_size, m)
        {
            return Err(crate::model::damaged(
                "fm",
                "its running sums have the wrong shape",
            ));
        }
        let non_negative = |v: &f64| v.is_finite() && *v >= 0.0;
        if !self.beta.iter().flatten().all(|v| v.is_finite())
            || !self.latent.iter().flatten().all(|v| v.is_finite())
            || !self.scaler.is_valid()
            || !self.target.iter().all(|t| {
                t.mean.is_finite()
                    && [t.var, t.mad, t.crowd, t.pair, t.level, t.run]
                        .iter()
                        .all(non_negative)
            })
            || !non_negative(&self.w_sum)
            || !self.w_target.iter().all(non_negative)
        {
            return Err(crate::model::damaged(
                "fm",
                "its running sums hold a value no stream writes",
            ));
        }
        Ok(())
    }
}

impl OnlineModel for Fm {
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
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        let m = self.cfg.n_targets;
        let lam = self.cfg.decay.factor(d_clock);
        let n_eff = self.w_sum;
        out.pred.clear();
        out.pred.resize(m, f64::NAN);
        crate::scratch::with_borrow_mut(&WORK, |work| {
            self.scaler.read(x, lam, &mut work.row);
            // Past a feature's bound the row teaches the moments alone; the
            // score reads the values as given.
            let far = weight > 0.0 && (work.row.far || self.scaler.runs()) && {
                let present = y.iter().zip(&self.w_target);
                let lightest = present
                    .filter(|(y, _)| y.is_some_and(f64::is_finite))
                    .fold(f64::INFINITY, |least, (_, w)| least.min(lam * w));
                self.scaler
                    .bound(x, lam, weight, lightest, &mut work.row, &mut work.held)
            };
            let mut held_back = false;
            for (j, &yj) in y.iter().enumerate().take(m) {
                let r = self.score(j, &work.row, &mut work.pairs);
                let p = self.link(r);
                if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                    out.pred[j] = p;
                }
                let Some(yj) = yj.filter(|v| v.is_finite()) else {
                    continue;
                };
                if weight <= 0.0 {
                    continue;
                }
                let scored = self.pair(j) > 0.0;
                if let Some(g) = self.gains(j, p, yj, lam, weight, late, &mut held_back)
                    && !far
                    && !(r.is_finite() && self.descend(j, &g, scored, lam, weight, work))
                {
                    self.restart(j);
                }
            }
            if weight > 0.0 {
                let more = u64::from(far || held_back);
                self.scaler.passed = self.scaler.passed.saturating_add(more);
                let held = far.then_some(&work.held);
                self.scaler
                    .learn(x, &work.row, lam, weight, late, held, &mut work.moves);
                if work.moves.shifted || !work.moves.rescaled.is_empty() {
                    self.follow(work);
                }
            } else {
                self.scaler.age(lam);
            }
        });
        self.w_sum = lam * self.w_sum + weight;
        let carried = |j: usize| y[j].is_some_and(f64::is_finite);
        crate::model::age_target_weights(&mut self.w_target, carried, lam, weight);
        if self.kish.is_on() {
            self.kish.age(carried, lam, weight);
        }
        out.n_eff = n_eff;
        out.extra = None;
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
        let lam = self.cfg.decay.factor(d_clock);
        let pred = crate::scratch::with_borrow_mut(&WORK, |work| {
            self.scaler.read(x, lam, &mut work.row);
            (0..self.cfg.n_targets)
                .map(|j| {
                    if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                        self.link(self.score(j, &work.row, &mut work.pairs))
                    } else {
                        f64::NAN
                    }
                })
                .collect()
        });
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.w_sum,
            extra: None,
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::Fm(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Fm(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("fm", m.cfg.validate())?;
                m.check_restored()?;
                m.read = read_blocks(&m.cfg);
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "fm",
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

// Under test, how many times this thread took `inv_scaling`'s rate at power 1
// without `powf` (which gives the same bits), and ran the pass that reads each
// `|C|²` (`fm/mutant_shift_tests.rs`).
#[cfg(test)]
thread_local! {
    static BY_ONE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EXACT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod ct_tests;
