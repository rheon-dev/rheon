//! EW-ridge on sufficient statistics (docs/PLAN.md §4.1) — the workhorse.
//!
//! Math (per row, decay factor `lam = decay.factor(d_clock)`, weight `w`,
//! `z = [1, x]` when the intercept is configured):
//!
//! ```text
//! W'   = lam W + w                          (n_eff, over every row)
//! S'   = (lam W_S S + w z z^T) / W_S'       (EW mean of z z^T over its Gram's rows)
//! W_j' = lam W_j + w                        (only when y_j present)
//! r_j' = (lam W_j r_j + w z y_j) / W_j'     (per target: EW mean of z y_j)
//! ```
//!
//! Which rows a Gram `S` learns is `target_gaps` (docs/PLAN.md task 81,
//! [`TargetGaps`]). Under `own_rows`, the default, a target's Gram learns
//! exactly the rows the target is present on and ages over the rest, so its
//! fit is the fit of its rows; targets present on the same rows share one.
//! Under `pairwise` one Gram learns every row. A target present on every row
//! reads the same Gram either way (`crate::gaps` has the bookkeeping).
//!
//! `S` is kept centred, as [`EwCov`] keeps it, and so is each `r_j` (review
//! 2026-09-12, N1): over the rows target `j` was present on, the EW mean
//! `ȳ_j`, the mean `m_j` of `z` there, and `c_j = E[(z − m_j)(y_j − ȳ_j)]`,
//! each by the weighted Welford step with `a = lam W_j / W_j'` and
//! `b = w / W_j'`, so that `r_j = c_j + m_j ȳ_j` (`crate::gaps::Cross`).
//!
//! Solve (per grid combo = feature set x ridge value), scheduled by
//! `solve_every` clock units / `max_rows_between_solves`, one system per
//! Gram for the targets that read it:
//! - plain:        `(S + ridge D) beta = r_j`, D = I minus the intercept slot;
//! - standardized: the same system scaled to correlation form, solved,
//!   unscaled; ~zero-variance features dropped;
//! - ridge_scale:  `(W_S S + prior_scale * ridge * m_j I) beta = W_S r_j` — a
//!   decaying prior on the sum scale, penalizing the intercept: exactly
//!   classic RLS regularization (used by the RLS agreement test, task 9),
//!   `ridge` rows of the target's decayed mean weight `m_j = Σ λ^a w / Σ
//!   λ^a` ([`crate::own_size`], PLAN 788), so a factor on every weight moves
//!   no fit.
//!
//! With an intercept, and without `ridge_scale`, the unpenalized intercept is
//! eliminated and the slopes are solved on the centred system
//!
//! ```text
//! (C + ridge I) beta = c_j        beta_0 = ȳ_j − m_j · beta
//! ```
//!
//! `C` the centred co-moments of the target's Gram. Under `own_rows` that is
//! the plain system exactly, with nothing in it the size of `level²`: the raw
//! normal equations, or a right-hand side formed as `E[z y] − m ȳ`, lose
//! `level²·ε`, which at `1e8` is the whole fit. Under `pairwise` it is the
//! same formula on the Gram of every row. Through the origin, and under
//! `ridge_scale`, there is no intercept to eliminate and the raw system is
//! solved: the Gram's `E[z zᵀ]` against the target's `E[z·y_j]`.
//!
//! Predictions use the last solved coefficients (out-of-sample by construction:
//! the solve happens after the row's update, the pred before it).
//!
//! A solve a weight share brings due while the weight is below `(1 − s)` of
//! the lowest floor any read of the fit uses is not run: every row until
//! the next solve comes due is then below that floor, so nothing reads it.
//! The schedule and the Gram's block move as after it, so every served
//! number is the same to the bit; `coef` there is the last fit solved
//! (`unread`'s module docs have the argument).

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use crate::constraint::Constraint;
use crate::gaps::{Acc, AccSnap, AccView, Cross, gram_parts};
use crate::lincon::{ConstraintProj, LinearConstraints, system_constraint_matrix};
use crate::model::{Fit, ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::qp::QpWork;
use crate::since::Since;
use crate::solve::{FactorWork, OverMoments, QuadWork, SpdFactor, WIDE_SHARES, dot_aug};
use crate::{Decay, EwCov, GramPart, TargetGaps, TargetMoments};

#[derive(Debug, PartialEq, Deserialize)]
pub struct EwRidgeCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// Ridge grid, expanded at solve time; length >= 1.
    pub ridge: Vec<f64>,
    /// Named subsets of feature indices (0-based, excluding the intercept).
    /// Empty means one full set named "all".
    pub feature_sets: Vec<(String, Vec<usize>)>,
    pub standardize: bool,
    /// Decaying sum-scale prior (classic RLS regularization), `ridge` rows of
    /// each target's decayed mean weight. Incompatible with `standardize`
    /// and with grids; the intercept is penalized.
    pub ridge_scale: bool,
    /// Shrink toward these coefficients instead of toward zero
    /// (ENHANCEMENTS E15): the solve becomes `(S + ridge·D)β = r + ridge·D·β₀`.
    /// One vector per target, each `k_total` long, in the features' original
    /// units. The intercept slot is read only under `ridge_scale`, the one
    /// solve that penalizes the intercept; elsewhere it is unpenalized and
    /// the slot is ignored.
    ///
    /// **Whether the prior fades depends on `ridge_scale`, and the difference
    /// matters.** `S` here is a weighted *mean*, not a sum, so it does not grow
    /// with the sample: a plain `ridge` is a fixed per-observation penalty and
    /// its pull toward `coef_prior` is **permanent** — "always stay near this
    /// belief". With `ridge_scale` the prior sits on the sum scale and its
    /// weight decays with the data, which is the usual warm start: "begin at
    /// yesterday's fit and let evidence take over".
    #[serde(default)]
    pub coef_prior: Option<Vec<Vec<f64>>>,
    /// Blend toward a slow-moving twin on a session change, instead of the
    /// all-or-nothing choice between `session_gap` and a full reset
    /// (ENHANCEMENTS E6, PLAN §12 open question 1).
    ///
    /// A second accumulator runs alongside the main one with `long_half_life`,
    /// representing the long-run relationship. On a session boundary the main
    /// accumulators' moments become a mixture of the two data sets, `1 − f` of
    /// today's and `f` of the long run's, with `f = session_shrink`:
    ///
    /// ```text
    /// m' = (1−f)·m_fast + f·m_slow
    /// C' = (1−f)·C_fast + f·C_slow + f·(1−f)·(m_fast − m_slow)(m_fast − m_slow)ᵀ
    /// ```
    ///
    /// for the means and the centred moments, the cross-moments with the
    /// targets alike. The weight, the Kish sums and the `ridge_scale` prior
    /// scale stay today's, so `n_eff`, the warm-up gates and the solve
    /// schedule do not move: `0` keeps today's fit, `1` takes the long run's
    /// moments at today's weight, and `f` between fits on that share of the
    /// long run (docs/PLAN.md task 145). Unlike `session_gap` this changes
    /// *what the model believes*, not how confident it is.
    ///
    /// The blend moves the moments only. The coefficients stay as last
    /// solved until the next solve the schedule brings due, which reads the
    /// blended moments with every row learned since; the schedule counts
    /// from the last solve as it would without the blend (task 278). So the
    /// output is continuous in `f`, and `0` is no blend to the bit.
    /// `max_rows_between_solves = 1` solves on the open's row, and the next
    /// row reads the blend.
    #[serde(default)]
    pub session_shrink: Option<f64>,
    /// Half-life of the slow twin. Required by `session_shrink`.
    #[serde(default, with = "crate::humanfloat::opt_f64_or_tag")]
    pub long_half_life: Option<f64>,
    /// Outputs are null until `n_eff` (before the row's update) reaches this.
    pub min_weight: f64,
    /// Solve cadence in clock units; <= 0 solves every row. Measured from
    /// the last solve on the rows' stamps, the decayed clock held exactly,
    /// where the caller hands them (`since::Since`, docs/PLAN.md task 180).
    /// A row of weight 0 never solves: a solve due on one waits for the next
    /// row with weight (hard rule 9, docs/PLAN.md task 214).
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub solve_every: f64,
    /// Row cap between solves, counted on the rows with weight; 1 brings a
    /// solve due on every such row. Under a weight share, one it brings due
    /// below the floor is not run, as the share's is not (`unread`'s item 8,
    /// docs/PLAN.md task 364).
    pub max_rows_between_solves: u32,
    /// The default cadence (docs/PLAN.md task 115 (b)): solve once the weight
    /// learned since the last solve reaches this share of the weight the fit
    /// holds, in place of `solve_every`'s clock. In steady state that is the
    /// clock's own `half_life / 50` at a share of `ln 2 / 50`; where they part
    /// -- warm-up, after a gap, a half-life far longer than the stream -- it
    /// keeps the fit that close to its data, where the clock solved once and
    /// never again. `None` keeps the clock. Under a share of at most `1/2`,
    /// a due solve no row can read before the next comes due -- the weight
    /// below `(1 − share)(1 − 2⁻¹⁶)` of the lowest floor a read uses -- is
    /// not run, and the schedule moves on as after it (`unread`'s module
    /// docs); above `1/2` every due solve runs.
    #[serde(default)]
    pub solve_share: Option<f64>,
    /// Rows of the Gram update held back and merged as one block
    /// (docs/ENHANCEMENTS.md E51, docs/PLAN.md task 71). `0`, the default,
    /// updates the `k×k` matrix on every row. With `B` here, a row's `z` is
    /// buffered and the matrix is brought up to date once per `B` rows by a
    /// `k×B` times `B×k` product, `6.6×` faster than the rank-one updates at
    /// `k = 1,000` with `B = 256`; the four scalars still run per row, so
    /// `n_eff` and `min_weight` are unchanged to the bit. Each target's
    /// centred cross-moments and feature means wait with the block too,
    /// merged from the same pass over its rows (`gaps::Held`, docs/PLAN.md
    /// task 257), while its weight, its mean and its moments take every row.
    ///
    /// The matrix is also brought up to date before every solve, so the
    /// effective block is `min(B, rows between solves)` and the option pays
    /// only with a solve cadence: it is refused with `solve_every <= 0` or
    /// `max_rows_between_solves <= 1`, and with `window`, which reads the
    /// matrix on every row. A row a Gram skips under `target_gaps =
    /// "own_rows"` is held as a zero-weight row rather than flushing the
    /// block. Memory: `B × k_total` floats per Gram -- one, or under
    /// `own_rows` one per pattern of missing targets -- and `B` per target,
    /// twice with `session_shrink`'s twin, held in the state file mid-block,
    /// and refused over 256 MiB in all, counting under `own_rows` a block
    /// for each target, the most Grams there can be. The block's product is a floating-point sum in a
    /// different order from the per-row one, so a blocked fit is not
    /// bit-identical to an unblocked one and its last bits may differ across
    /// CPUs; it is identical whichever way the stream is chunked.
    #[serde(default)]
    pub gram_block_rows: usize,
    /// Which rows a target's Gram is taken over where the target is null on
    /// some (docs/PLAN.md task 81; [`TargetGaps`]): its own, the default, or
    /// every row.
    #[serde(default)]
    pub target_gaps: TargetGaps,
    /// Clock units of history the fit is computed from, with a *hard* cutoff:
    /// a row older than this contributes nothing to the Gram, where the
    /// exponential weight alone would leave `0.5^(age/half_life)` of it
    /// (docs/PLAN.md §13). Inside the window the weights are still
    /// exponential. A half-life grid is one model instance per entry, so each
    /// carries its own ring.
    ///
    /// Written even when absent (as nil), as `window_every` is; the row cap
    /// skips when absent ([`EwRidgeCfg`]'s `Serialize`), the layout every
    /// saved state holds.
    #[serde(default)]
    pub window: Option<f64>,
    /// Clock units between the snapshots the window is computed from, as
    /// `solve_every` is between solves (docs/PLAN.md task 162): `0` is every
    /// row. With `max_rows_between_snapshots` too, whichever comes first;
    /// with neither, every row, the tightest boundary. A coarser cadence
    /// divides the memory and only ever shortens the effective window, to
    /// no less than `window - window_every`. The clock is the one the model
    /// is stepped on, so a gap capped at `gap_cap` counts as the cap.
    #[serde(default)]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots, as
    /// `max_rows_between_solves` is between solves, counted on every row the
    /// model is stepped with, rows of weight zero included; `1` is every
    /// row, and `0` is refused (docs/PLAN.md tasks 162 and 196).
    #[serde(default)]
    pub max_rows_between_snapshots: Option<usize>,
    /// Linear equality constraints `R β = r` on the slope coefficients
    /// (never the intercept). Refused beside `feature_sets`, `evidence`, and
    /// `constraint`.
    ///
    /// **Serialization rule:** Custom `Serialize` uses a monotonic trailing
    /// field chain (`max_rows_between_snapshots` -> `constraints` -> `evidence`
    /// -> `constraint`), skipping trailing `None` fields so pre-existing states
    /// keep bit-identical bytes. The chain once kept the positional encoding
    /// from shifting a later field into an earlier slot; a state is read by
    /// name now (review 584, CC3), and the chain stays because it sets the
    /// bytes saved states hold.
    #[serde(default)]
    pub constraints: Option<LinearConstraints>,
    /// Empirical-Bayes (MacKay) evidence maximization at solve time, with
    /// posterior predictive uncertainty `pred_std`. `None` fits plain ridge.
    #[serde(default)]
    pub evidence: Option<EvidenceCfg>,
    /// Box bounds and/or fixed sum on the slope coefficients (never the
    /// intercept). Refused beside `constraints`, `evidence`, and `feature_sets`.
    #[serde(default)]
    pub constraint: Option<Constraint>,
    /// Positive finite shrinkage weight (sum-scale pseudo-observation count)
    /// pulling coefficients toward a dynamic parent/column prior.
    #[serde(default)]
    pub prior_weight: Option<f64>,
    /// Whether `prior_weight` pools the intercept alongside the slopes
    /// (default `true`).
    #[serde(default = "default_true")]
    pub prior_include_intercept: bool,
}

crate::clone_fields!(EwRidgeCfg {
    n_features,
    n_targets,
    fit_intercept,
    decay,
    ridge,
    feature_sets,
    standardize,
    ridge_scale,
    coef_prior,
    session_shrink,
    long_half_life,
    min_weight,
    solve_every,
    max_rows_between_solves,
    solve_share,
    gram_block_rows,
    target_gaps,
    window,
    window_every,
    max_rows_between_snapshots,
    constraints,
    evidence,
    constraint,
    prior_weight,
    prior_include_intercept
});

fn default_true() -> bool {
    true
}

impl Serialize for EwRidgeCfg {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use crate::humanfloat::{F64 as HumanF64, OptF64 as HumanOptF64};
        use serde::ser::SerializeStruct;
        let len = if self.prior_weight.is_some() || !self.prior_include_intercept {
            25
        } else if self.constraint.is_some() {
            23
        } else if self.evidence.is_some() {
            22
        } else if self.constraints.is_some() {
            21
        } else if self.max_rows_between_snapshots.is_some() {
            20
        } else {
            19
        };
        let mut st = serializer.serialize_struct("EwRidgeCfg", len)?;
        st.serialize_field("n_features", &self.n_features)?;
        st.serialize_field("n_targets", &self.n_targets)?;
        st.serialize_field("fit_intercept", &self.fit_intercept)?;
        st.serialize_field("decay", &self.decay)?;
        st.serialize_field("ridge", &self.ridge)?;
        st.serialize_field("feature_sets", &self.feature_sets)?;
        st.serialize_field("standardize", &self.standardize)?;
        st.serialize_field("ridge_scale", &self.ridge_scale)?;
        st.serialize_field("coef_prior", &self.coef_prior)?;
        st.serialize_field("session_shrink", &self.session_shrink)?;
        st.serialize_field("long_half_life", &HumanOptF64(self.long_half_life))?;
        st.serialize_field("min_weight", &self.min_weight)?;
        st.serialize_field("solve_every", &HumanF64(self.solve_every))?;
        st.serialize_field("max_rows_between_solves", &self.max_rows_between_solves)?;
        st.serialize_field("solve_share", &self.solve_share)?;
        st.serialize_field("gram_block_rows", &self.gram_block_rows)?;
        st.serialize_field("target_gaps", &self.target_gaps)?;
        st.serialize_field("window", &self.window)?;
        st.serialize_field("window_every", &self.window_every)?;
        if len >= 20 {
            st.serialize_field(
                "max_rows_between_snapshots",
                &self.max_rows_between_snapshots,
            )?;
        }
        if len >= 21 {
            st.serialize_field("constraints", &self.constraints)?;
        }
        if len >= 22 {
            st.serialize_field("evidence", &self.evidence)?;
        }
        if len >= 23 {
            st.serialize_field("constraint", &self.constraint)?;
        }
        if len >= 25 {
            st.serialize_field("prior_weight", &self.prior_weight)?;
            st.serialize_field("prior_include_intercept", &self.prior_include_intercept)?;
        }
        st.end()
    }
}

/// The most a held Gram block may take before the model refuses to build,
/// on the pattern of `marginal`'s bins: `k` can be 10,000 here, and silently
/// allocating gigabytes is a worse outcome than an error that names the
/// number.
const GRAM_BLOCK_BUDGET: usize = 256 << 20;

impl EwRidgeCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// (feature-set index, ridge index) pairs in output order, written into
    /// `out`.
    fn combos_into(&self, out: &mut Vec<(usize, usize)>) {
        let nf = self.feature_sets.len().max(1);
        let nr = self.ridge.len();
        out.clear();
        out.extend((0..nf).flat_map(|f| (0..nr).map(move |r| (f, r))));
    }

    pub fn n_combos(&self) -> usize {
        self.feature_sets.len().max(1) * self.ridge.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("ewridge: {e}")));
        no.take(crate::model::check_solve_share("ewridge", self.solve_share));
        no.take(crate::model::check_dims(
            "ewridge",
            self.n_features,
            self.n_targets,
        ));
        if self.ridge.is_empty() {
            no.refuse(
                "ewridge: ridge must list at least one value, but it lists none. Set ridge to \
                 0 for no shrinkage, or to one or more positive values.",
            );
        }
        // What the spec layer refuses, refused here too, so the Rust API and
        // a state file are held to it (review 2026-10-06, CA6): a negative
        // ridge makes the system indefinite, and NaN or inf poisons every
        // solve; a NaN `min_weight` is never reached.
        let bad: Vec<String> = self
            .ridge
            .iter()
            .filter(|r| !(r.is_finite() && **r >= 0.0))
            .map(f64::to_string)
            .collect();
        if let [r] = bad.as_slice() {
            no.refuse(if self.ridge.len() == 1 {
                format!(
                    "ewridge: ridge must be finite and at least 0, but it is {r}. Set ridge \
                     to 0 for no shrinkage, or to a finite positive value."
                )
            } else {
                format!(
                    "ewridge: ridge must be finite and at least 0, but one of its values is \
                     {r}. Set that value to 0 for no shrinkage, or to a finite positive value."
                )
            });
        } else if !bad.is_empty() {
            no.refuse(format!(
                "ewridge: ridge must be finite and at least 0, but its values {} are not. Set \
                 those values to 0 for no shrinkage, or to finite positive values.",
                crate::model::listed(&bad)
            ));
        }
        no.take(crate::model::check_min_weight("ewridge", self.min_weight));
        // A NaN cadence never comes due on the clock, and left the row cap
        // alone to schedule the solves, with no word (review round 5, C6).
        // `<= 0` solves every row and `inf` leaves the cadence to the row
        // cap on purpose.
        no.take(crate::model::check_solve_every("ewridge", self.solve_every));
        if let Some(w) = self.window {
            if !w.is_finite() || w <= 0.0 {
                no.refuse(format!(
                    "ewridge: window_size must be finite and above 0, but it is {w}. Set \
                     window_size to the age, in clock units, past which a row counts for \
                     nothing, or leave it out for no hard window."
                ));
            }
            if self.ridge_scale {
                no.refuse(
                    "ewridge: window_size and ridge_scale=\"sum\" cannot both be set: under \
                     ridge_scale=\"sum\" the ridge fades with every decay the stream applies, \
                     and a hard window drops rows without restoring it. Leave out window_size, \
                     or ridge_scale.",
                );
            }
            if self.session_shrink.is_some() {
                no.refuse(
                    "ewridge: window_size and session_shrink cannot both be set: \
                     session_shrink blends in the long-run running sums, which the hard \
                     window would not cut. Leave out window_size, or session_shrink.",
                );
            }
        }
        no.take(crate::window::check_cadence(
            "ewridge",
            self.window,
            self.window_every,
            self.max_rows_between_snapshots,
        ));
        if self.gram_block_rows > 0 {
            if self.window.is_some() {
                no.refuse(
                    "ewridge: gram_block_rows and window_size cannot both be set: a hard \
                     window keeps its Gram whole for its snapshots and holds no rows back. \
                     Leave out gram_block_rows, or window_size.",
                );
            }
            if self.solve_every <= 0.0 {
                // The default named only under the decay the reader set.
                let default = match self.decay {
                    crate::Decay::Lam(_) => ", as the default under lam does",
                    crate::Decay::Halflife(h) if h.is_infinite() => {
                        ", as the default under half_life=inf does"
                    }
                    crate::Decay::Halflife(_) => "",
                };
                no.refuse(format!(
                    "ewridge: gram_block_rows holds rows back until the next solve, but \
                     solve_every is {}, which solves every row{default}. Set solve_every \
                     above 0, or leave gram_block_rows out.",
                    self.solve_every
                ));
            }
            if self.max_rows_between_solves <= 1 {
                no.refuse(format!(
                    "ewridge: gram_block_rows holds rows back until the next solve, but \
                     max_rows_between_solves is {}, which solves every row. Set \
                     max_rows_between_solves above 1, or leave gram_block_rows out.",
                    self.max_rows_between_solves
                ));
            }
            // Held rows: `B × k_total` per accumulator, the slow twin
            // included, and per Gram: under `own_rows` each pattern of
            // missing rows has a Gram of its own holding its own block, and
            // Grams only ever split, a target to one, so `n_targets` of them
            // at most (docs/PLAN.md task 270, review round 9 A-1: one block
            // was counted, and ten targets held ten times the budget).
            let twins = 1 + usize::from(self.session_shrink.is_some());
            let grams = match self.target_gaps {
                TargetGaps::OwnRows => self.n_targets,
                TargetGaps::Pairwise => 1,
            };
            let per_row = self
                .k_total()
                .saturating_mul(twins)
                .saturating_mul(grams)
                .saturating_mul(std::mem::size_of::<f64>());
            let bytes = self.gram_block_rows.saturating_mul(per_row);
            if bytes > GRAM_BLOCK_BUDGET {
                let most = GRAM_BLOCK_BUDGET / per_row.max(1);
                let pairwise = if grams > 1 {
                    ", or set target_gaps=\"pairwise\" to hold one block for every target"
                } else {
                    ""
                };
                no.refuse(if most == 0 {
                    format!(
                        "ewridge: gram_block_rows = {} would hold {:.1} GiB of rows, over the \
                         {} MiB limit, and even one row is over it. Leave gram_block_rows \
                         out, or use fewer features{pairwise}.",
                        self.gram_block_rows,
                        bytes as f64 / (1u64 << 30) as f64,
                        GRAM_BLOCK_BUDGET >> 20,
                    )
                } else {
                    format!(
                        "ewridge: gram_block_rows = {} would hold {:.1} GiB of rows, over the \
                         {} MiB limit. Lower gram_block_rows to {most} or below, or use fewer \
                         features{pairwise}.",
                        self.gram_block_rows,
                        bytes as f64 / (1u64 << 30) as f64,
                        GRAM_BLOCK_BUDGET >> 20,
                    )
                });
            }
        }
        // Each cause its own problem, both where both hold.
        if self.ridge_scale && self.standardize {
            no.refuse(
                "ewridge: ridge_scale=\"sum\" fits one ridge on unscaled features, but \
                 standardize is set. Leave out ridge_scale, or set standardize=False.",
            );
        }
        if self.ridge_scale && self.n_combos() > 1 {
            no.refuse(
                "ewridge: ridge_scale=\"sum\" fits one ridge on unscaled features, but the \
                 spec has a grid of ridges or feature sets. Leave out ridge_scale, or give one \
                 ridge and one feature set.",
            );
        }
        // Each check of its own, so a bad session_shrink does not hide a bad
        // long_half_life.
        if let Some(f) = self.session_shrink.filter(|f| !(0.0..=1.0).contains(f)) {
            no.refuse(format!(
                "ewridge: session_shrink must be from 0 to 1, but it is {f}. Set \
                 session_shrink to the share of the long-run running sums to blend in at \
                 each session change: 0 for none, 1 for all of them."
            ));
        }
        match (self.session_shrink, self.long_half_life) {
            (Some(_), None) => {
                no.refuse(
                    "ewridge: session_shrink blends in the long-run running sums, but \
                     long_half_life, their half-life, is not set. Set long_half_life, or \
                     leave session_shrink out.",
                );
            }
            (None, Some(_)) => {
                no.refuse(
                    "ewridge: long_half_life sets the half-life of the long-run running sums \
                     session_shrink blends in, but session_shrink is not set. Set \
                     session_shrink, or leave long_half_life out.",
                );
            }
            _ => {}
        }
        if let Some(h) = self.long_half_life.filter(|h| *h <= 0.0 || h.is_nan()) {
            no.refuse(format!(
                "ewridge: long_half_life must be above 0, but it is {h}. Set long_half_life \
                 to a positive number of clock units, or to inf for long-run running sums of \
                 every row."
            ));
        }
        if let Some(c) = &self.coef_prior {
            no.take(crate::model::check_coef_prior(
                "ewridge",
                c,
                self.n_targets,
                self.k_total(),
                self.fit_intercept,
            ));
        }
        for (name, idx) in &self.feature_sets {
            // Empty is its own message: an empty set has no index to be out
            // of range (review 2026-09-12, S7).
            no.take(crate::model::check_feature_set(
                "ewridge",
                name,
                idx,
                self.n_features,
                false,
            ));
        }
        if let Some(lc) = &self.constraints {
            no.take(lc.validate("ewridge", self.n_features));
            if !self.feature_sets.is_empty() {
                no.refuse(
                    "ewridge: constraints cannot be combined with feature_sets: constraints \
                     specify one column per entry of features, while feature_sets fit subsets \
                     of them. Fit on the desired features directly, or leave out feature_sets.",
                );
            }
        }
        if let Some(ev) = self.evidence {
            no.take(ev.validate());
            if self.constraints.is_some() {
                no.refuse(
                    "ewridge: evidence=True cannot be combined with linear constraints. Leave \
                     constraints out, or set evidence=False.",
                );
            }
            if self.constraint.is_some() {
                no.refuse(
                    "ewridge: evidence=True cannot be combined with coef_min, coef_max or \
                     coef_sum. Leave out coef_min, coef_max and coef_sum, or set evidence=False.",
                );
            }
            if self.prior_weight.is_some() || !self.prior_include_intercept {
                no.refuse(
                    "ewridge: evidence=True cannot be combined with prior_weight or \
                     prior_include_intercept=False. Leave them out, or set evidence=False.",
                );
            }
            if self.ridge_scale {
                no.refuse(
                    "ewridge: evidence=True chooses the regularization from the data, so \
                     ridge_scale=\"sum\" cannot also be set. Leave out ridge_scale, or set \
                     evidence=False.",
                );
            }
            if self.coef_prior.is_some() {
                no.refuse(
                    "ewridge: evidence=True shrinks toward zero with an inferred prior precision, \
                     so coef_prior cannot also be set. Leave out coef_prior, or set \
                     evidence=False.",
                );
            }
            if self.ridge.len() > 1 || self.ridge.iter().any(|&r| r != 0.0) {
                no.refuse(
                    "ewridge: evidence=True estimates the ridge penalty from the data, so an \
                     explicit ridge cannot also be set. Leave ridge out when evidence=True, or \
                     set evidence=False.",
                );
            }
        }
        if let Some(con) = &self.constraint {
            no.take(con.validate(self.n_features, "ewridge"));
            if self.constraints.is_some() {
                no.refuse(
                    "ewridge: constraints cannot be combined with coef_min, coef_max or \
                     coef_sum. Use constraints for general linear equalities, or use coef_min, \
                     coef_max and coef_sum for slope bounds and a fixed sum.",
                );
            }
            if !self.feature_sets.is_empty() {
                no.refuse(
                    "ewridge: coef_min, coef_max and coef_sum cannot be combined with \
                     feature_sets: each feature set drops a different subset of columns, so one \
                     set of slope bounds cannot apply to every set. Leave out feature_sets, or \
                     leave out coef_min, coef_max and coef_sum.",
                );
            }
        }
        if let Some(pw) = self.prior_weight {
            if !(pw.is_finite() && pw > 0.0) {
                no.refuse(format!(
                    "ewridge: prior_weight must be finite and above 0, but it is {pw}. Set \
                     prior_weight to a positive pseudo-observation count, or leave it out."
                ));
            }
            if !self.feature_sets.is_empty() {
                no.refuse(
                    "ewridge: prior_weight cannot be combined with feature_sets: each feature \
                     set drops a different subset of columns, so one parent coefficient vector \
                     cannot apply to every subset. Leave out feature_sets, or leave out \
                     prior_weight.",
                );
            }
        }
        if !self.prior_include_intercept {
            if self.prior_weight.is_none() {
                no.refuse(
                    "ewridge: prior_include_intercept=False has no effect without prior_weight. \
                     Leave prior_include_intercept at True, or set prior_weight.",
                );
            }
            if !self.fit_intercept {
                no.refuse(
                    "ewridge: prior_include_intercept=False requires fit_intercept=True, because \
                     there is no intercept to exclude from the prior. Leave \
                     prior_include_intercept at True, or set fit_intercept=True.",
                );
            }
        }
        no.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EwRidge {
    /// Model configuration, held behind an `Arc` so high-group-count callers
    /// can share one configuration across every group ([`EwRidge::new_shared`])
    /// and every clone avoids deep-copying the config vectors. Serializes and
    /// deserializes identically to inline `EwRidgeCfg`.
    cfg: Arc<EwRidgeCfg>,
    /// The Grams, and per target its weight, centred cross-moments and
    /// moments (see `crate::gaps::Acc`).
    acc: Acc,
    /// Per-target EW residual variance and its weight sum.
    wsig: Vec<f64>,
    sig2: Vec<f64>,
    /// Last solved coefficients per output slot (target-major, then combo),
    /// each of length `k_total` (zeros outside a combo's feature set; NaN
    /// in a slot no solve gave a fit).
    beta: Option<Fit<Vec<Vec<f64>>>>,
    /// Slow-moving twin for `session_shrink`: the same accumulators under
    /// `long_half_life`, representing the long-run relationship.
    #[serde(default)]
    slow: Option<Box<Acc>>,
    /// Where `solve_every`'s clock stands: the stamp of the last solve, the
    /// decayed clock held exactly (docs/PLAN.md task 180).
    since_solve: Since,
    rows_since_solve: u32,
    /// Weight learned since the last solve, for `solve_share`.
    #[serde(default)]
    weight_since_solve: f64,
    pub solve_failures: u64,
    /// What the last solve left for the readiness statistics
    /// (docs/WARMUP-AND-CONVERGENCE.md §2): the effective degrees of freedom
    /// and each coefficient's data share per slot, and -- under
    /// `keep_factor` -- the systems the per-row leverage is read against.
    /// A solve's shares wait until something reads them, and a save writes
    /// them as a read would (`Pending`, `serialize_settled`).
    #[serde(default, serialize_with = "serialize_settled")]
    ready: Readiness,
    /// Keep each solve's system so the per-row leverage can be answered
    /// ([`EwRidge::set_keep_factor`]). Configuration that travels with the
    /// state, since the systems it keeps do.
    #[serde(default)]
    keep_factor: bool,
    /// Per target, the threshold its own weight is checked against, as a
    /// bank checks it on the output (hard rule 8): the weight at which a
    /// target no solve has fit has its own first solve (docs/PLAN.md task
    /// 195, S9b; [`EwRidge::set_target_min_weight`]). Empty: `min_weight`
    /// for every target.
    #[serde(default)]
    target_min_weight: Vec<f64>,
    /// Whether `min_weight` withholds the output alone
    /// ([`EwRidge::set_min_weight_output_only`]; task 278): the residual
    /// variance folds the model's prediction at its own floor
    /// ([`EwRidge::own_floor`]) on the rows `min_weight` withholds, and the
    /// first solve, a fresh model's or a late target's, falls on the row the
    /// weight reaches that floor, so the state is the same at any
    /// `min_weight` above it. A spec that gives `min_weight` sets it. Schema
    /// 64; `false` in a state written before it, which goes on holding both
    /// back to `min_weight`, to the bit. Always written ([`Self::win`] says
    /// what the encoding does with a field that skips).
    #[serde(default)]
    min_weight_output_only: bool,
    /// Whether the explicit cadence's first period runs on the default
    /// weight-share schedule ([`EwRidge::set_first_period_by_share`]; task
    /// 278): set by a spec with a `solve_every` of its own, and cleared on
    /// the row that period ends. Schema 64; `false` in a state written
    /// before it, and in one of 64 saved before the rule, which go on with
    /// the explicit cadence from their first solve, to the bit. Always
    /// written, for the reason [`Self::min_weight_output_only`] gives.
    #[serde(default)]
    first_period_by_share: bool,
    /// The hard-cutoff window, when the spec asks for one (docs/PLAN.md §13).
    /// Absent otherwise, so an ordinary fit writes no ring.
    ///
    /// **The encoding.** A state file is written with
    /// `rmp_serde::to_vec_named`, which writes a struct as a map: its fields
    /// are read back by name, and `skip_serializing_if` decides only whether
    /// this key is written, so where a field sits does not move the file's
    /// layout (review round 10, S4-1; the v63 fixtures open with field-name
    /// keys). The positional form, `rmp_serde::to_vec`, is not supported
    /// (`crate::State`).
    #[serde(default)]
    win: Option<Box<Windowed>>,
    /// Posterior precision and covariance kept from the last evidence solve
    /// when `cfg.evidence.is_some()`; `None` otherwise (zero bytes serialized
    /// when off). Boxed so plain fits pay one pointer (8 B).
    #[serde(default)]
    evidence: Option<Box<evidence::EvidenceState>>,
    /// Latest causal dynamic prior coefficients per target (`n_targets` x
    /// `k_total`, in original units), persisted so resuming mid-stream matches
    /// an uninterrupted run to the bit. Trailing optional field: omitted when
    /// `None` so pre-existing states keep byte-identical serialization. Boxed
    /// so fits without `prior_weight` pay one pointer (8 B).
    #[serde(default)]
    dynamic_prior: Option<Box<Fit<Vec<Vec<f64>>>>>,
    /// Where the fit stands against the window's or decaying prior's rows
    /// ([`crate::FitAge`]): `None` without either, and in older states.
    #[serde(default)]
    fit_age: Option<crate::FitAge>,
    /// Clock and last-solved weight state for `prior_weight` under finite
    /// decay: omitted when empty so non-prior states serialize zero extra bytes.
    #[serde(default)]
    prior_clock: Option<Box<settle::PriorClock>>,
    /// The identification rule's limit ([`EwRidge::set_identify_limit`]):
    /// a row whose `sqrt(1 + h(x))` reaches it is withheld as
    /// `not_identified`, and the model has no floor of weight. `None` in a
    /// state saved before it, which keeps the floor of a weight per
    /// coefficient it was saved with. Written only when set.
    #[serde(default)]
    identify_limit: Option<f64>,
    /// The noise gate's statistic, the first solve's floor and the spread's
    /// fold ([`crate::InflationForm`]; [`EwRidge::set_inflation_form`]):
    /// `InSample` in a state saved before the bound, which goes on as it
    /// was fitted. Written only when not `InSample`.
    #[serde(default)]
    inflation_form: crate::InflationForm,
    /// Variance-relative default ridge ([`EwRidge::set_ridge_relative`]):
    /// each feature's diagonal penalty is `ridge * c_ii`. Absent / `false`
    /// in states saved before schema 74, which go on under absolute `ridge`.
    #[serde(default)]
    ridge_relative: bool,
    /// Under `ridge_scale`, each target's rows' mean weight `m = Σ λ^a w /
    /// Σ λ^a` over the rows of weight above 0 its Gram learned
    /// ([`crate::own_size`]; [`EwRidge::sum_unit`]): the sum-scale prior is
    /// `ridge` pseudo-rows of that size, so that a factor on every weight
    /// moves no fit. Empty, and not written, while every one is 1, which is
    /// every stream of weights 0 and 1. A state saved without it reads 1
    /// for its history and starts the mean at its first row of weight above
    /// 0 after the load. Boxed, so a fit at weights of 0 and 1, or without
    /// `ridge_scale`, keeps one pointer.
    #[serde(default)]
    #[allow(clippy::box_collection)]
    own_size: Option<Box<Vec<f64>>>,
    /// Row buffer for wide models (`k_total > STACK_Z`); narrow models build
    /// `z` on the stack with zero heap allocation per group. Not state.
    #[serde(skip)]
    zbuf: Vec<f64>,
    /// The factors of `ready.systems`, rebuilt from them on load.
    #[serde(skip)]
    factors: Factors,
    /// The storage of the fit before the last, which the next solve writes
    /// its fit over: the fit's lists, the last solve's staying the model's
    /// until then. Not state, and boxed with the rest of what a model
    /// keeps that way ([`crate::window::Kept`]).
    #[serde(skip)]
    spare_fit: crate::window::Kept<Vec<Vec<f64>>>,
    /// The solves this model has run since it was built or loaded
    /// ([`EwRidge::solves`]). Not state.
    #[serde(skip)]
    solves: SolveCount,
    /// The next step's prediction teaches `sig2` nothing
    /// ([`EwRidge::hold_residual`]). Not state: the caller sets it before
    /// each step it applies to, and the step clears it.
    #[serde(skip)]
    residual_held: ResidualHeld,
    /// Transient per-step pre/post dynamic priors armed by the stream layer
    /// before a step and cleared after it. Not state.
    #[serde(skip)]
    step_prior: StepPrior,
    /// The next step neither settles nor reads a settled fit
    /// ([`OnlineModel::hold_settle`]). Not state.
    #[serde(skip)]
    settle_held: settle::SettleHeld,
    /// Whether every slot in `beta` has a finite (non-NaN) fit: maintained on
    /// solve, [`Self::forget_coefficients`] and [`Self::restore_owned`] so
    /// hot-path warm-up checks skip scanning `beta` once every slot is fit.
    /// Not state; rebuilt on load.
    #[serde(skip)]
    all_fit: bool,
}

impl Serialize for EwRidge {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        struct Settled<'a>(&'a Readiness);
        impl Serialize for Settled<'_> {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                serialize_settled(self.0, s)
            }
        }
        let has_prior_clock = self.prior_clock.as_deref().is_some_and(|pc| !pc.is_empty());
        let len = if self.dynamic_prior.is_some() {
            18
        } else if self.evidence.is_some() {
            17
        } else if self.win.is_some() {
            16
        } else {
            15
        } + usize::from(self.fit_age.is_some())
            + usize::from(self.identify_limit.is_some())
            + usize::from(self.inflation_form.is_bound())
            + usize::from(self.ridge_relative)
            + usize::from(self.own_size.is_some())
            + usize::from(has_prior_clock);
        let mut st = serializer.serialize_struct("EwRidge", len)?;
        st.serialize_field("cfg", &self.cfg)?;
        st.serialize_field("acc", &self.acc)?;
        st.serialize_field("wsig", &self.wsig)?;
        st.serialize_field("sig2", &self.sig2)?;
        st.serialize_field("beta", &self.beta)?;
        st.serialize_field("slow", &self.slow)?;
        st.serialize_field("since_solve", &self.since_solve)?;
        st.serialize_field("rows_since_solve", &self.rows_since_solve)?;
        st.serialize_field("weight_since_solve", &self.weight_since_solve)?;
        st.serialize_field("solve_failures", &self.solve_failures)?;
        st.serialize_field("ready", &Settled(&self.ready))?;
        st.serialize_field("keep_factor", &self.keep_factor)?;
        st.serialize_field("target_min_weight", &self.target_min_weight)?;
        st.serialize_field("min_weight_output_only", &self.min_weight_output_only)?;
        st.serialize_field("first_period_by_share", &self.first_period_by_share)?;
        if self.win.is_some() || self.evidence.is_some() || self.dynamic_prior.is_some() {
            st.serialize_field("win", &self.win)?;
        }
        if self.evidence.is_some() || self.dynamic_prior.is_some() {
            st.serialize_field("evidence", &self.evidence)?;
        }
        if self.dynamic_prior.is_some() {
            st.serialize_field("dynamic_prior", &self.dynamic_prior)?;
        }
        // Read by name, so written last and only when set (PLAN 688).
        if let Some(age) = &self.fit_age {
            st.serialize_field("fit_age", age)?;
        }
        if has_prior_clock {
            st.serialize_field("prior_clock", &self.prior_clock)?;
        }
        // Read by name too, written only when set (PLAN 538 Q6).
        if let Some(limit) = &self.identify_limit {
            st.serialize_field("identify_limit", limit)?;
        }
        if self.inflation_form.is_bound() {
            st.serialize_field("inflation_form", &self.inflation_form)?;
        }
        if self.ridge_relative {
            st.serialize_field("ridge_relative", &self.ridge_relative)?;
        }
        if let Some(v) = &self.own_size {
            st.serialize_field("own_size", v)?;
        }
        st.end()
    }
}

/// Maximum `k_total` for which `step_row_into` constructs `z` on the stack
/// instead of keeping a per-model heap `zbuf`.
const STACK_Z: usize = 32;

/// Transient per-step dynamic priors armed by the caller before a row's
/// readiness checks and step: not state, so copies start empty and two models
/// compare equal regardless of its contents. Boxed so models without
/// `prior_from` pay one pointer (8 B) instead of 56 B.
#[derive(Debug, Default)]
struct StepPrior(Option<Box<StepPriorInner>>);

#[derive(Debug, Default)]
struct StepPriorInner {
    /// Whether `pre` was explicitly supplied for this step (distinguishing an
    /// explicit `prior_from` pre-row slice from an unset direct Rust call).
    has_pre: bool,
    pre: Vec<f64>,
    /// Whether `post` was armed for this step (committed into `dynamic_prior`
    /// only after `weight > 0` passes).
    has_post: bool,
    post: Vec<f64>,
}

impl StepPrior {
    #[inline]
    fn has_any(&self) -> bool {
        self.0.as_deref().is_some_and(|p| p.has_pre || p.has_post)
    }

    #[inline]
    fn pre(&self) -> Option<&[f64]> {
        let p = self.0.as_deref()?;
        p.has_pre.then_some(p.pre.as_slice())
    }

    fn set(&mut self, pre: Option<&[f64]>, post: Option<&[f64]>, expected: usize) {
        let pre_ok = pre.filter(|s| s.len() == expected);
        let post_ok = post.filter(|s| s.len() == expected);
        if pre_ok.is_none() && post_ok.is_none() {
            self.clear();
            return;
        }
        let inner = self.0.get_or_insert_with(Box::default);
        match pre_ok {
            Some(s) => {
                inner.has_pre = true;
                inner.pre.clear();
                inner.pre.extend_from_slice(s);
            }
            None => {
                inner.has_pre = false;
                inner.pre.clear();
            }
        }
        match post_ok {
            Some(s) => {
                inner.has_post = true;
                inner.post.clear();
                inner.post.extend_from_slice(s);
            }
            None => {
                inner.has_post = false;
                inner.post.clear();
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        if let Some(inner) = self.0.as_deref_mut() {
            inner.has_pre = false;
            inner.pre.clear();
            inner.has_post = false;
            inner.post.clear();
        }
    }
}

impl Clone for StepPrior {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for StepPrior {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A count of solves that is not state: a load starts it at 0, and two
/// models compare equal whatever it holds. A model built on a fit, as
/// [`crate::VectorAr`] is, reads it before and after a step to know whether
/// the step solved.
#[derive(Debug, Default, Clone, Copy)]
struct SolveCount(u64);

impl PartialEq for SolveCount {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// [`EwRidge::hold_residual`]'s flag for the next step: not state, so two
/// models compare equal whatever it holds.
#[derive(Debug, Default, Clone, Copy)]
struct ResidualHeld(bool);

impl PartialEq for ResidualHeld {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// What a window needs beyond the accumulators: where the clock has got to,
/// and the snapshots to subtract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Windowed {
    clock: f64,
    snaps: crate::Snapshots<RidgeMoments>,
    /// The window's view a solve reads, kept between solves and written over
    /// ([`EwRidge::view_into`]). Not state.
    #[serde(skip)]
    view: crate::window::Kept<RidgeView>,
}

/// Every accumulator a fit is read from, as it stood before a row and decayed
/// to that row's clock. The Grams and the per-target cross-moments are what
/// the solve reads; the residual variance is what `sigma` and `zscore` read,
/// and truncating one without the other would report a windowed fit beside an
/// unwindowed spread.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct RidgeMoments {
    acc: AccSnap,
    wsig: Vec<f64>,
    sig2: Vec<f64>,
}

crate::clone_fields!(RidgeMoments { acc, wsig, sig2 });

impl RidgeMoments {
    /// Take a row learned late (PLAN 670): its accumulators
    /// ([`crate::gaps::AccSnap::absorb`]) and, per target with a residual,
    /// its squared residual into the residual variance at weight `w`, as
    /// the step takes it: `σ²' = (W σ² + w r²)/(W + w)`.
    fn absorb(
        &mut self,
        z: &[f64],
        y: &[Option<f64>],
        resid: &[Option<f64>],
        w: f64,
        gaps: crate::gaps::TargetGaps,
    ) {
        if w <= 0.0 || w.is_nan() {
            return;
        }
        self.acc.absorb(z, y, w, gaps);
        for ((ws, s2), r) in self.wsig.iter_mut().zip(self.sig2.iter_mut()).zip(resid) {
            let Some(r) = *r else { continue };
            let ws_new = *ws + w;
            let next = (*ws * *s2 + w * r * r) / ws_new;
            if next.is_finite() {
                *s2 = next;
                *ws = ws_new;
            }
        }
    }
}

crate::pack_fields!(RidgeMoments { acc, wsig, sig2 });

/// The window's snapshot as a view: [`RidgeMoments`]' words, written
/// straight from the model's accumulators ([`crate::Offer`]).
#[derive(Clone, Copy)]
struct RidgeOf<'a> {
    acc: crate::gaps::AccSnapOf<'a>,
    wsig: &'a [f64],
    sig2: &'a [f64],
}

impl crate::Offer<RidgeMoments> for RidgeOf<'_> {
    fn bytes(&self) -> usize {
        self.acc.bytes() + crate::window::floats(self.wsig) + crate::window::floats(self.sig2)
    }

    fn write(&self, out: &mut crate::Packer) {
        self.acc.write(out);
        out.dim(self.wsig.len());
        for w in self.wsig {
            out.f64(w * self.acc.lam);
        }
        out.dim(self.sig2.len());
        out.f64s(self.sig2);
    }

    fn into_snapshot(self) -> RidgeMoments {
        RidgeMoments {
            acc: self.acc.owned(),
            wsig: self.wsig.iter().map(|w| w * self.acc.lam).collect(),
            sig2: self.sig2.to_vec(),
        }
    }
}

impl crate::Footprint for RidgeMoments {
    fn footprint(&self) -> usize {
        crate::Footprint::footprint(&self.acc)
            + crate::window::floats(&self.wsig)
            + crate::window::floats(&self.sig2)
    }
}

impl RidgeMoments {
    /// Whether a snapshot is the shape of `n` targets over `k` slots, as the
    /// live accumulators are: what [`EwRidge::view`] reads of the boundary.
    fn has_shape(&self, n: usize, k: usize) -> bool {
        self.acc.has_shape(n, k) && self.wsig.len() == n && self.sig2.len() == n
    }
}

/// One target's system as its fit reads it, borrowed: the Gram it is
/// solved against, its centred cross-moments and their means, its weight
/// and the target's own moments. What [`EwRidge::gram_parts`] reports for
/// the target, read in place rather than copied.
pub(crate) struct FitSystem<'a> {
    pub(crate) cov: &'a EwCov,
    pub(crate) cross_c: &'a [f64],
    pub(crate) mj: &'a [f64],
    pub(crate) my: f64,
    pub(crate) wj: f64,
    pub(crate) tm: Option<&'a TargetMoments>,
}

/// The working space [`EwRidge::system`] writes a window's view into, kept
/// by the caller so a row allocates none: not state.
#[derive(Default)]
pub(crate) struct SystemKept(RidgeView);

impl std::fmt::Debug for SystemKept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SystemKept")
    }
}

impl Clone for SystemKept {
    /// Working space: a copy starts empty.
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for SystemKept {
    /// Working space holds nothing of the model's.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The accumulators a windowed fit reads, with everything older than the
/// window subtracted off.
#[derive(Default)]
struct RidgeView {
    /// A target with no row left in the window has weight 0 here, and then
    /// reports nothing (review 2026-09-12, C2).
    acc: AccView,
    sig2: Vec<f64>,
}

impl EwRidge {
    /// The most bytes the first solve adds to a state that has not solved
    /// yet, as the compact encoding counts them at most (9 a number, 5 a
    /// header), so a fresh model is counted at what it will hold: per slot
    /// (a target and a combo) the coefficients, the readiness statistics'
    /// support and `edf`, and the slot's system index; under `evidence` each
    /// slot's posterior covariance, `k_total²` at most; under a kept factor
    /// each system's matrix. 0 once a solve has run and they are in the
    /// state.
    pub(crate) fn unsolved_fit_bytes(&self) -> u64 {
        if self.beta.is_some() {
            return 0;
        }
        let k = self.cfg.k_total() as u64;
        let nc = self.cfg.n_combos() as u64;
        let slots = (self.cfg.n_targets as u64).saturating_mul(nc);
        let square = k.saturating_mul(k);
        let mut per_slot = k
            .saturating_mul(2)
            .saturating_add(2)
            .saturating_mul(9)
            .saturating_add(2 * 5);
        if self.cfg.evidence.is_some() {
            per_slot = per_slot
                .saturating_add(square.saturating_add(3 * k + 4).saturating_mul(9))
                .saturating_add(5 * 5);
        }
        let mut total = slots.saturating_mul(per_slot).saturating_add(5 * 5);
        if self.keep_factor {
            let groups = self.acc.grams.grams.len().max(self.cfg.n_targets) as u64;
            let per_system = square
                .saturating_add(3 * k + 4)
                .saturating_mul(9)
                .saturating_add(5 * 5);
            total = total.saturating_add(groups.saturating_mul(nc).saturating_mul(per_system));
        }
        total
    }

    /// The snapshot the window's ring would take of the model as it
    /// stands, undecayed: what its shadow sizes the next snapshot by.
    fn next_snapshot(&self) -> RidgeMoments {
        RidgeMoments {
            acc: self.acc.snapshot(1.0),
            wsig: self.wsig.clone(),
            sig2: self.sig2.clone(),
        }
    }

    pub fn new(cfg: EwRidgeCfg) -> Result<Self, String> {
        Self::new_shared(Arc::new(cfg))
    }

    /// Build an `EwRidge` sharing an [`Arc<EwRidgeCfg>`] across groups so
    /// high-group-count callers pay one config allocation per spec rather
    /// than per group.
    pub fn new_shared(cfg: Arc<EwRidgeCfg>) -> Result<Self, String> {
        cfg.validate()?;
        let k_total = cfg.k_total();
        let m = cfg.n_targets;
        // Blocked or not, the twin runs the same accumulators as the main
        // ones: its update is the same cost, and its matrices are read only at
        // a blend.
        let block = cfg.gram_block_rows;
        let windowed = cfg.window.is_some();
        let acc = move || Acc::new(m, k_total, block, windowed);
        let slow = cfg.session_shrink.map(|_| Box::new(acc()));
        let cadence = crate::Cadence::of(cfg.window_every, cfg.max_rows_between_snapshots);
        let win = match cfg.window {
            Some(w) => Some(Box::new(Windowed {
                clock: 0.0,
                snaps: crate::Snapshots::with_cadence(w, cadence)?,
                view: crate::window::Kept::default(),
            })),
            None => None,
        };
        let evidence = cfg
            .evidence
            .map(|_| Box::new(evidence::EvidenceState::default()));
        let zbuf = if !cfg.fit_intercept || k_total <= STACK_Z {
            Vec::new()
        } else {
            vec![0.0; k_total]
        };
        Ok(Self {
            acc: acc(),
            slow,
            wsig: vec![0.0; m],
            sig2: vec![0.0; m],
            beta: None,
            since_solve: Since::default(),
            rows_since_solve: 0,
            weight_since_solve: 0.0,
            solve_failures: 0,
            win,
            evidence,
            dynamic_prior: None,
            prior_clock: None,
            zbuf,
            ready: Readiness::default(),
            keep_factor: false,
            target_min_weight: Vec::new(),
            min_weight_output_only: false,
            first_period_by_share: false,
            factors: Factors::default(),
            spare_fit: crate::window::Kept::default(),
            solves: SolveCount::default(),
            residual_held: ResidualHeld::default(),
            step_prior: StepPrior::default(),
            fit_age: None,
            identify_limit: None,
            inflation_form: crate::InflationForm::InSample,
            ridge_relative: false,
            own_size: None,
            settle_held: settle::SettleHeld::default(),
            all_fit: false,
            cfg,
        })
    }

    /// Set or clear the dynamic prior coefficients (`n_targets` x `k_total`,
    /// in original units) used when `prior_weight` is configured.
    pub fn set_dynamic_prior(&mut self, prior: Option<Vec<Vec<f64>>>) -> Result<(), String> {
        let Some(p) = prior else {
            self.dynamic_prior = None;
            return Ok(());
        };
        if self.cfg.prior_weight.is_none() {
            return Err(
                "ewridge: cannot set a dynamic prior without prior_weight configured. Set \
                 prior_weight to a positive finite number first."
                    .into(),
            );
        }
        let (m, k) = (self.cfg.n_targets, self.cfg.k_total());
        if p.len() != m || p.iter().any(|v| v.len() != k) {
            return Err(format!(
                "ewridge: dynamic prior has the wrong shape for {m} targets and {k} coefficients. \
                 Pass {m} vectors, each of length {k}."
            ));
        }
        self.dynamic_prior = Some(Box::new(Fit(p)));
        Ok(())
    }

    /// Update the persisted dynamic prior from a flat `n_targets * k_total`
    /// slice (or clear when `None`), reusing existing storage.
    pub fn set_dynamic_prior_flat(&mut self, flat: Option<&[f64]>) {
        let (m, k) = (self.cfg.n_targets, self.cfg.k_total());
        let Some(flat) = flat else {
            self.dynamic_prior = None;
            return;
        };
        debug_assert_eq!(flat.len(), m * k);
        if flat.len() != m * k {
            return;
        }
        let dst = self
            .dynamic_prior
            .get_or_insert_with(|| Box::new(Fit(Vec::with_capacity(m))));
        dst.0.resize_with(m, Vec::new);
        for (j, row) in dst.0.iter_mut().enumerate() {
            row.clear();
            row.extend_from_slice(&flat[j * k..(j + 1) * k]);
        }
    }

    /// Current persisted dynamic prior coefficients per target, if any.
    pub fn dynamic_prior(&self) -> Option<&[Vec<f64>]> {
        self.dynamic_prior.as_deref().map(|f| f.0.as_slice())
    }

    /// Arm transient per-step pre/post dynamic prior slices (`n_targets * k_total`)
    /// before calling readiness gates and `step_into`. `pre` is used only for
    /// cold-start (`W_j == 0`) reads before the row is learned; `post` is
    /// committed into `dynamic_prior` only if the row has positive weight
    /// (preserving zero-weight immutability).
    pub fn set_step_priors_flat(&mut self, pre: Option<&[f64]>, post: Option<&[f64]>) {
        let expected = self.cfg.n_targets * self.cfg.k_total();
        self.step_prior.set(pre, post, expected);
    }

    /// Clear any armed per-step dynamic prior slices.
    pub fn clear_step_priors(&mut self) {
        self.step_prior.clear();
    }

    /// Resolve target `j`'s cold-start prior vector (`k_total` finite floats)
    /// from an explicit override `prior_pre`, an armed `step_prior.pre`, or
    /// the persisted `dynamic_prior` (never falling back to stale state when
    /// an explicit `prior_from` pre-row slice was supplied).
    fn cold_prior_for<'a>(&'a self, prior_pre: Option<&'a [f64]>, j: usize) -> Option<&'a [f64]> {
        if self.cfg.prior_weight.is_none() || !self.cold_start_identified() {
            return None;
        }
        let k = self.cfg.k_total();
        if let Some(flat) = prior_pre {
            return prior::valid_flat_prior_of(Some(flat), j, k);
        }
        if let Some(pre) = self.step_prior.pre() {
            return prior::valid_flat_prior_of(Some(pre), j, k);
        }
        prior::valid_prior_of(self.dynamic_prior.as_deref().map(|f| f.0.as_slice()), j, k)
    }

    /// The solves run since the model was built or loaded: a step that
    /// moves it solved. Not state, so only a difference means anything.
    pub(crate) fn solves(&self) -> u64 {
        self.solves.0
    }

    /// Whether the next step's prediction teaches the residual variance
    /// `sig2`: where `held`, that step ages `sig2`'s weight as a row with no
    /// prediction does, and the step clears the flag. For a model built on
    /// this fit that reports a prediction of its own only once its fit is
    /// identified ([`crate::VectorAr`]): before that the fit's prediction is
    /// the rounding of a singular system's solve, which no residual should
    /// be read from.
    pub(crate) fn hold_residual(&mut self, held: bool) {
        self.residual_held.0 = held;
    }

    /// The last solve's coefficients set to NaN, every slot: for a model
    /// built on this fit that has found the solve's system not identified
    /// ([`crate::VectorAr`]). At `ridge = 0` such a system is singular, and
    /// its solve is the rounding of the factor's triangular solves, which
    /// differ in their last bits from one CPU's vector kernels to another's
    /// and which the singular system magnifies past any tolerance (a part in
    /// 10^4 between arm64 and x86-64), so a saved state kept a number no
    /// platform agreed on and no read used. The fit's sums, its schedule and
    /// what it has read of its rows are left as they are.
    pub(crate) fn forget_coefficients(&mut self) {
        if let Some(beta) = self.beta.as_mut() {
            for slot in beta.0.iter_mut() {
                slot.fill(f64::NAN);
            }
        }
        self.all_fit = false;
    }

    pub fn cfg(&self) -> &EwRidgeCfg {
        &self.cfg
    }

    /// The configuration as this model holds it, shared with every model
    /// built on it ([`Self::new_shared`]).
    pub fn cfg_shared(&self) -> &Arc<EwRidgeCfg> {
        &self.cfg
    }

    /// Hold `cfg` in place of this model's own configuration, which the
    /// caller has found equal to it to the bit: the models of one spec's
    /// groups then hold one copy where each held its own, about 400 bytes
    /// a group (PLAN 665). A setter that changes the configuration later
    /// copies it first (`Arc::make_mut`), so no other model sees the change.
    pub fn adopt_cfg(&mut self, cfg: Arc<EwRidgeCfg>) {
        debug_assert!(*self.cfg == *cfg, "an equal configuration");
        self.cfg = cfg;
    }

    /// Borrow the underlying accumulators for an exact shard merge, refusing
    /// decayed, windowed, session-blended, or dynamically-priored states.
    pub(crate) fn merge_acc(&self) -> Result<std::borrow::Cow<'_, Acc>, String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "ewridge: cannot shard-merge states with decay. Set half_life to inf, or age \
                 Grams to a common clock first."
                    .into(),
            );
        }
        if self.cfg.window.is_some() || self.win.is_some() {
            return Err(
                "ewridge: cannot shard-merge windowed states. Leave out window_size.".into(),
            );
        }
        if self.slow.is_some() || self.cfg.long_half_life.is_some() {
            return Err(
                "ewridge: cannot shard-merge session-blended states. Leave out long_half_life \
                 and session_shrink."
                    .into(),
            );
        }
        if self.dynamic_prior.is_some() || self.step_prior.has_any() {
            return Err(
                "ewridge: cannot shard-merge states with dynamic priors. Leave out prior_weight."
                    .into(),
            );
        }
        Ok(self.acc.flushed())
    }

    /// Reconstruct a post-merge [`EwRidge`] from a template and merged [`Acc`],
    /// solving every grid slot cleanly from the merged moments.
    /// Each target's residual variance and its weight, `(wsig, sig2)`: the
    /// prequential squared residuals' weighted mean, as a shard merge pools
    /// them.
    pub(crate) fn residual_moments(&self) -> (&[f64], &[f64]) {
        (&self.wsig, &self.sig2)
    }

    /// Set the residual variance a merge pooled from its shards.
    pub(crate) fn set_residual_moments(&mut self, wsig: Vec<f64>, sig2: Vec<f64>) {
        debug_assert!(wsig.len() == self.cfg.n_targets && sig2.len() == self.cfg.n_targets);
        self.wsig = wsig;
        self.sig2 = sig2;
    }

    pub(crate) fn from_merged_acc(template: &Self, acc: Acc) -> Self {
        let mut out = Self::new_shared(Arc::clone(&template.cfg)).expect("template cfg is valid");
        out.acc = acc;
        out.keep_factor = template.keep_factor;
        out.target_min_weight = template.target_min_weight.clone();
        out.min_weight_output_only = template.min_weight_output_only;
        out.first_period_by_share = template.first_period_by_share;
        out.identify_limit = template.identify_limit;
        out.inflation_form = template.inflation_form;
        out.ridge_relative = template.ridge_relative;
        out.own_size = template.own_size.clone();
        out.solve();
        out
    }

    /// Each target's own `min_weight`, as a bank holds a list of them: one
    /// value `>= 0` per target, or none for `min_weight` everywhere. A
    /// target no solve has fit is solved on the row its own weight first
    /// reaches its own threshold, as a fresh model's first solve fires on
    /// the row its weight reaches `min_weight` (docs/PLAN.md task 195, S9b).
    pub fn set_target_min_weight(&mut self, own: Vec<f64>) -> Result<(), String> {
        crate::model::check_target_min_weight("ewridge", &own, self.cfg.n_targets)?;
        self.target_min_weight = own;
        Ok(())
    }

    /// Let `min_weight` withhold the output alone, as it does in every
    /// model (task 278, the user's decision of 2026-10-26): the residual
    /// variance `sig2` folds the prediction the model makes at its own
    /// floor ([`Self::own_floor`]) on a row `min_weight` withholds, and the
    /// first solve -- a fresh model's, or a target's own -- falls on the
    /// row the weight reaches that floor. With it, the state is the one the
    /// same model keeps with `min_weight` at the floor, to the bit, whatever
    /// `min_weight` above it withholds. Without it, as in a state written
    /// before schema 64, both wait for `min_weight`.
    pub fn set_min_weight_output_only(&mut self, on: bool) {
        self.min_weight_output_only = on;
    }

    /// Whether the model is still in its explicit cadence's first period,
    /// solving on the default weight-share schedule
    /// ([`OnlineModel::set_first_period_by_share`]).
    pub fn in_first_period(&self) -> bool {
        self.first_period_by_share && self.cfg.solve_share.is_none()
    }

    /// The floor the model learns at ([`Self::set_min_weight_output_only`]):
    /// a row per unknown -- below it the system has fewer rows than
    /// unknowns, and the model with no `min_weight` given withholds there --
    /// or `min_weight` where that is lower and so lowers the model's own
    /// floor. A weight, as `min_weight` is. `min_weight` itself where it
    /// holds learning back.
    fn own_floor(&self) -> f64 {
        self.capped(self.cfg.min_weight)
    }

    /// A `min_weight` threshold as the floor learning reads: no higher than
    /// a row per unknown under [`Self::set_min_weight_output_only`], the
    /// threshold itself otherwise.
    fn capped(&self, threshold: f64) -> f64 {
        if self.min_weight_output_only {
            // Under the identification rule the model's own floor is no
            // weight: each row is judged by its own leverage (PLAN 538 Q6).
            let own = if self.identify_limit.is_some()
                || (self.cfg.prior_weight.is_some() && self.cfg.constraint.is_none())
            {
                0.0
            } else {
                self.cfg.k_total() as f64
            };
            threshold.min(own)
        } else {
            threshold
        }
    }

    /// Whether a row carrying the targets `y` at `weight` takes a target's
    /// own weight across its own threshold while no solve has fit it: the
    /// row its own first solve falls on (S9b). Read before the row is
    /// learned; a target's weight grows only on a row that carries it, `lam
    /// · W_j + w` there as `Acc::learn` forms it. The accumulator's weight,
    /// not a window's: a target that has just joined has all its rows in
    /// the window.
    fn own_first_solve(&self, y: &[Option<f64>], lam: f64, weight: f64) -> bool {
        if !(weight > 0.0 && weight.is_finite()) {
            return false;
        }
        let nc = self.cfg.n_combos();
        y.iter().enumerate().any(|(j, yj)| {
            // Under the output-only floor, no higher than a row per unknown.
            let t = self.capped(crate::model::min_weight_of(
                &self.target_min_weight,
                self.cfg.min_weight,
                j,
            ));
            let reached = |w: f64| w >= t && w > 0.0;
            let before = self.acc.wj[j];
            yj.is_some()
                && !reached(before)
                && reached(lam * before + weight)
                && !self.beta.as_ref().is_some_and(|b| {
                    b[j * nc..(j + 1) * nc]
                        .iter()
                        .all(|slot| slot.iter().all(|v| !v.is_nan()))
                })
        })
    }

    /// Per-target EW residual variance of the first slot's prediction; under
    /// a `window`, the variance *inside* it. Under
    /// [`crate::InflationForm::Bound`] it is the deflated fold `S`, each
    /// squared residual over its row's `eps² = 1 + p / (n_kish − p − 1)`
    /// (`warmup.rs`): the noise's variance, which the row's scale `eps² S`
    /// reads above by the row's inflation. The bank's `sigma` and `zscore`
    /// are not this: they are the stream's spread per slot, cut at the same
    /// boundary by a ring of its own (`rheon-polars`' `resid_window`; review
    /// 2026-09-12, S1).
    pub fn sigma2(&self) -> std::borrow::Cow<'_, [f64]> {
        match self.view() {
            Some(v) => std::borrow::Cow::Owned(v.sig2),
            None => std::borrow::Cow::Borrowed(&self.sig2),
        }
    }

    /// The Grams the fit is read from, one entry per Gram with the targets
    /// that read it ([`GramPart`]), and the target moments: what `Bank::gram`
    /// and a closed row report. Under a `window` that has truncated the
    /// accumulators, every number is the window's, the target moments
    /// included (docs/PLAN.md task 136), so each Gram solves to the fit
    /// `coef` reports (review 2026-09-12, S19).
    pub fn gram_parts(&self) -> (Vec<GramPart>, Option<TargetMoments>) {
        let (of, gaps) = (&self.acc.grams.of, self.cfg.target_gaps);
        match self.view() {
            Some(v) => (
                gram_parts(&v.acc.grams, of, &v.acc.cross, &v.acc.wj, gaps),
                v.acc.tm,
            ),
            // A held block is merged into a copy, the targets' part of it
            // with it (docs/PLAN.md task 257), leaving the model's block
            // where it was.
            None => {
                let acc = self.acc.flushed();
                (
                    gram_parts(&acc.grams.grams, of, &acc.cross, &acc.wj, gaps),
                    Some(acc.tm.clone()),
                )
            }
        }
    }

    /// Target `j`'s system, read where it is kept: the live accumulators,
    /// or under a window its view, written over `kept` in place. `None`
    /// where a held Gram block would need merging first (a model built with `gram_block_rows`, which
    /// [`crate::Ar`]'s fits are not).
    pub(crate) fn system<'a>(
        &'a self,
        j: usize,
        kept: &'a mut SystemKept,
    ) -> Option<FitSystem<'a>> {
        let g = self.acc.grams.of[j];
        // A window with no cut yet holds every row: its system is the live
        // accumulators', as in [`Self::gram_parts`].
        if self.cfg.window.is_some() && self.view_into(&mut kept.0) {
            let v = &kept.0.acc;
            return Some(FitSystem {
                cov: &v.grams[g],
                cross_c: &v.cross.c[j],
                mj: &v.cross.mj[j],
                my: v.cross.my[j],
                wj: v.wj[j],
                tm: v.tm.as_ref(),
            });
        }
        let cov = &self.acc.grams.grams[g];
        if cov.has_pending() {
            return None;
        }
        Some(FitSystem {
            cov,
            cross_c: &self.acc.cross.c[j],
            mj: &self.acc.cross.mj[j],
            my: self.acc.cross.my[j],
            wj: self.acc.wj[j],
            tm: Some(&self.acc.tm),
        })
    }

    /// The accumulated weight over every row, whatever the targets (hard rule
    /// 8): under a `window`, the weight *inside* it, which stops growing once
    /// the window fills. That is what `min_weight` then gates on.
    pub fn n_eff(&self) -> f64 {
        self.win
            .as_ref()
            .and_then(|win| {
                let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
                self.acc.window_weight(&old.acc, f)
            })
            .unwrap_or(self.acc.cross.w)
    }

    /// Per target, Kish's size its errors are read at, as it stands before
    /// the row: the count the noise gate's `sqrt(1 + edf / n_kish)` divides
    /// by. `None` where the target's Gram has no weight. What a wrapper
    /// that solves a sub-system of the fit itself (`ar`'s chosen order)
    /// reads its own gate at.
    pub fn target_kish(&self) -> Vec<Option<f64>> {
        self.error_sizes().0
    }

    /// Per-target **uncentered** cross-moments `r[t]`, each `k_total` long:
    /// the EW mean of `z·y_t` over the rows target `t` was present on, where
    /// `z` is the feature row with the intercept slot as a constant 1. Formed
    /// from the centred moments the model keeps, `r = c + m_t·ȳ` (see
    /// `crate::gaps::Cross`), so at a level `L` it carries the `L²·ε` of
    /// rounding that the model's own solves with an intercept do not see
    /// (review 2026-09-12, N1). [`Self::gram_parts`] pairs each with the Gram
    /// it is solved against.
    pub fn cross_moments(&self) -> Vec<Vec<f64>> {
        let acc = self.acc.flushed();
        (0..self.cfg.n_targets).map(|j| acc.cross.raw(j)).collect()
    }

    /// Per-target accumulated weight, the denominator behind
    /// [`Self::cross_moments`]. This is `n_eff` *per target*, which differs
    /// from the shared [`Self::n_eff`] when targets have different null
    /// patterns.
    pub fn target_weights(&self) -> &[f64] {
        &self.acc.wj
    }

    /// Per-target mean, variance and `Sum w^2` -- the other half of what a
    /// saved Gram needs (docs/ENHANCEMENTS.md E45).
    pub fn target_moments(&self) -> Option<&TargetMoments> {
        Some(&self.acc.tm)
    }

    /// Current coefficients per output slot, if solved.
    pub fn coefficients(&self) -> Option<&[Vec<f64>]> {
        self.beta.as_deref().map(Vec::as_slice)
    }

    /// Posterior noise precision `alpha` per output slot under `evidence`,
    /// `NaN` for unsolved slots, or `None` when `evidence` is off.
    pub fn evidence_alpha(&self) -> Option<Vec<f64>> {
        let ev = self.evidence.as_ref()?;
        let slots = self.cfg.n_targets * self.cfg.n_combos();
        Some(
            (0..slots)
                .map(|s| {
                    ev.slots
                        .get(s)
                        .and_then(Option::as_ref)
                        .map_or(f64::NAN, |es| es.alpha)
                })
                .collect(),
        )
    }

    /// Posterior weight precision `lambda` per output slot under `evidence`,
    /// `NaN` for unsolved slots, or `None` when `evidence` is off.
    pub fn evidence_lambda(&self) -> Option<Vec<f64>> {
        let ev = self.evidence.as_ref()?;
        let slots = self.cfg.n_targets * self.cfg.n_combos();
        Some(
            (0..slots)
                .map(|s| {
                    ev.slots
                        .get(s)
                        .and_then(Option::as_ref)
                        .map_or(f64::NAN, |es| es.lambda)
                })
                .collect(),
        )
    }

    /// Gram `g` of the live accumulators. Test helper.
    #[cfg(test)]
    pub(crate) fn gram(&self, g: usize) -> &EwCov {
        &self.acc.grams.grams[g]
    }

    /// Re-solve and return the first target's first slope. Test helper. A
    /// blend now re-solves on its own (review 2026-09-12, C3), so the solve
    /// here repeats one on the same accumulators and changes nothing.
    #[cfg(test)]
    pub(crate) fn coefficients_after_blend(&mut self) -> f64 {
        self.solve();
        self.coefficients().unwrap()[0][1]
    }

    /// Mix the main accumulators toward the slow twin, as a session boundary
    /// asks for (see [`EwRidgeCfg::session_shrink`]). A no-op when the twin is
    /// not configured, or before it has seen anything.
    pub fn blend_toward_long_run(&mut self) {
        let Some(f) = self.cfg.session_shrink else {
            return;
        };
        if f <= 0.0 {
            return;
        }
        let Some(slow) = self.slow.as_mut() else {
            return;
        };
        // Every matrix is read in full; a held block goes in first.
        slow.flush();
        self.acc.flush();
        let Some(slow) = self.slow.as_deref() else {
            return;
        };
        // The blend moves the moments and nothing else: the fit stands until
        // the next scheduled solve, which reads them, and the schedule counts
        // on from the last solve as it would without the blend. It used to
        // re-solve here (review 2026-09-12, C3), which made the output jump
        // between `f = 0`, which returns above, and any `f > 0`: 0.48 in a
        // prediction at `f = 1e-12` on 3,000 rows, 1.43 under `solve_every =
        // 50` (task 278; the user chose the schedule over the forced solve,
        // 2026-10-25). Now the output is continuous in `f`. A blend with no
        // weight on either side changes nothing.
        self.acc.blend(slow, f);
        // A fit solved at the last read no longer holds the moments.
        self.learned_without_solve();
    }

    #[inline]
    fn fill_zbuf(zbuf: &mut Vec<f64>, x: &[f64], k_total: usize) {
        if zbuf.len() != k_total {
            zbuf.resize(k_total, 0.0);
        }
        zbuf[0] = 1.0;
        zbuf[1..].copy_from_slice(x);
    }

    #[cold]
    #[inline(never)]
    fn learn_slow(
        slow: &mut Acc,
        long_half_life: f64,
        z: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        gaps: TargetGaps,
    ) {
        let slow_lam = Decay::Halflife(long_half_life).factor(d_clock);
        slow.learn(z, y, slow_lam, weight, gaps);
    }

    /// Indices into z for a combo's feature set (intercept first if
    /// configured), written into `idx`.
    fn combo_z_indices_into(&self, fs_idx: usize, idx: &mut Vec<usize>) {
        let off = usize::from(self.cfg.fit_intercept);
        idx.clear();
        if self.cfg.fit_intercept {
            idx.push(0);
        }
        if self.cfg.feature_sets.is_empty() {
            idx.extend((0..self.cfg.n_features).map(|i| i + off));
        } else {
            idx.extend(self.cfg.feature_sets[fs_idx].1.iter().map(|&i| i + off));
        }
    }

    /// The accumulators a fit is read from: the live ones, or -- with a
    /// `window` -- the same ones with everything older than the window
    /// subtracted off (docs/PLAN.md §13).
    ///
    /// The Grams, the per-target cross-moments and the residual variance are
    /// all sums of per-row contributions, so each is truncated by the same
    /// identity, `A(t) - lam^(t-u)·A(u)` for the boundary snapshot at `u` --
    /// the first two in the centred form they are kept in, by the pooling
    /// identity (`crate::truncated`, `Acc::window`). The solve then runs on
    /// Grams that provably contain no row older than the window, which is the
    /// whole point -- a rolling regression with a guarantee rather than a
    /// decay. `None` when there is no window or nothing has aged out of it;
    /// nothing inside the window at all -- a clock gap longer than it -- is an
    /// *empty* view, never the live state (review 2026-09-12, C2).
    fn view(&self) -> Option<RidgeView> {
        let mut view = RidgeView::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// shape ([`crate::gaps::Acc::window_into`]): `false`, and `view` not to
    /// be read, where that is `None`.
    fn view_into(&self, view: &mut RidgeView) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return false;
        };
        let RidgeView { acc, sig2 } = view;
        if !self.acc.window_into(&old.acc, f, acc) {
            return false;
        }
        let m = self.cfg.n_targets;
        sig2.clear();
        if acc.cross.w > 0.0 {
            // The residual variance is one number per target, so the same
            // subtraction on a one-element mean. A target whose residual
            // history is entirely outside the window reports no spread rather
            // than a stale one: one with no row inside it, counted
            // (`gaps::Acc::holds_rows_of`; task 217), has no residual there.
            // `crate::truncated_mean` of the one element, to the bit.
            sig2.extend((0..m).map(|j| {
                if acc.wj[j] == 0.0 {
                    return 0.0;
                }
                crate::truncated_scalar(self.wsig[j], self.sig2[j], old.wsig[j], old.sig2[j], f)
                    .map_or(0.0, |(_w, s2)| s2.max(0.0))
            }));
        } else {
            sig2.resize(m, 0.0);
        }
        true
    }

    /// The window's weights alone, over every row and per target, as
    /// [`Self::view`] has them: what `predict` and `n_eff` read on every row,
    /// without the view's O(k²) truncation (review 2026-09-12, P1). `None`
    /// where the live accumulators are the answer.
    fn window_weights(&self) -> Option<(f64, Vec<f64>)> {
        let win = self.win.as_ref()?;
        let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
        self.acc.window_weights(&old.acc, f)
    }

    /// Each target's weight ([`OnlineModel::target_n_eff_into`]: the
    /// window's under one) pushed onto `out`, which keeps what it held: the
    /// step reads it every row into a kept buffer, and `ar` a fit's after
    /// another's.
    pub(crate) fn push_target_n_eff(&self, out: &mut Vec<f64>) {
        let windowed = self.win.as_ref().and_then(|win| {
            let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
            self.acc.window_weights_onto(&old.acc, f, out)
        });
        if windowed.is_none() {
            out.extend_from_slice(&self.acc.wj);
        }
    }

    fn solve(&mut self) {
        self.solve_fit();
        self.restart_schedule();
        if self.defers_solve() {
            self.fit_age = Some(crate::FitAge::Current);
        }
    }

    /// The solve's arithmetic: the fit from the sums, and under a window
    /// from its view at the boundary the ring holds. The schedule is the
    /// caller's ([`Self::solve`]; PLAN 688).
    fn solve_fit(&mut self) {
        self.solve_fit_at(1.0);
    }

    pub(super) fn solve_fit_at(&mut self, read_lam: f64) {
        self.solves.0 += 1;
        // The view is kept between solves and written over; taken out while
        // the solve borrows the model.
        let mut view = self
            .win
            .as_mut()
            .map_or_else(Default::default, |w| w.view.take());
        // The thread's lists, lent to this solve: none are left in the cell
        // while it runs, so a solve that starts on this thread meanwhile (a
        // pool thread waiting on a parallel factorization takes other work)
        // forms its own and leaves them for the next.
        let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
        #[cfg(test)]
        if POISON.get() {
            bufs.poison();
            if self.factors.work.is_some() {
                for b in self.spare_fit.get().iter_mut() {
                    b.fill(f64::NAN);
                }
            }
        }
        self.solve_in(&mut view, &mut bufs, read_lam);
        SOLVE_BUFS.set(Some(bufs));
        if let Some(w) = self.win.as_mut() {
            w.view.put(view);
        }
    }

    /// [`Self::solve`], reading the window's view into `kept` and forming
    /// its lists in `bufs`.
    fn solve_in(
        &mut self,
        kept: &mut crate::window::Kept<RidgeView>,
        bufs: &mut SolveBufs,
        read_lam: f64,
    ) {
        #[cfg(test)]
        unread::SOLVED.with(|c| c.set(c.get() + 1));
        // A held Gram block goes in before the matrix is read. Solves are
        // scheduled by the clock and the row count, never by a chunk end, so
        // the block boundary this moves is the same whichever way the stream
        // was chunked.
        self.acc.flush();
        let k_total = self.cfg.k_total();
        let m = self.cfg.n_targets;
        let SolveBufs {
            combos,
            readers,
            zidx,
            sup0,
            cert,
            r,
            parts,
            qp,
            spare_fit: tls_spare_fit,
            spare_pending: tls_spare_pending,
            work: tls_work,
        } = bufs;
        self.cfg.combos_into(combos);
        let nc = combos.len();
        let slots = m * nc;
        // Reuse the model's own scratch during a chunk, or borrow the thread's
        // settled scratch on the first solve after `settle_readiness()` so idle
        // groups hold zero solve scratch on the heap.
        let had_own_scratch = self.factors.work.is_some();
        let mut spare_fit_box = if had_own_scratch {
            self.spare_fit.take()
        } else {
            tls_spare_fit.take()
        };
        // Zeros outside each combo's feature set, which no solve writes; a
        // slot no system solves has no fit, NaN, which predicts nothing (a
        // combo skipped for no weight, a first solve that fails, a target
        // with no row: below). Written over the storage of the fit before
        // the last, which the last solve's replaces ([`SolveBufs::beta`]).
        let mut beta = std::mem::take(spare_fit_box.get());
        // Avoid inheriting oversized outer capacity from another spec's group
        // parked on this thread.
        if !had_own_scratch && beta.capacity() > slots && slots <= 4 {
            beta = Vec::new();
        }
        let has_feature_sets = !self.cfg.feature_sets.is_empty();
        if beta.len() != slots {
            if beta.is_empty() {
                beta.reserve_exact(slots);
            }
            beta.resize_with(slots, Vec::new);
        }
        for b in &mut beta {
            if b.len() != k_total {
                b.clear();
                if b.capacity() == 0 {
                    b.reserve_exact(k_total);
                }
                b.resize(k_total, 0.0);
            } else if has_feature_sets {
                b.fill(0.0);
            }
        }
        // The readiness statistics of the last solve, carried forward for a
        // combo whose solve fails at every jitter (it keeps its previous
        // coefficients, and so its previous shares), and resized on the
        // first. Taken out first: the loop below borrows the accumulators.
        let mut ready = std::mem::take(&mut self.ready);
        if !ready.spare.is_some() && tls_spare_pending.is_some() {
            ready.spare = tls_spare_pending.take();
        }
        if ready.edf.len() != slots {
            if ready.edf.is_empty() {
                ready.edf.reserve_exact(slots);
            }
            ready.edf.resize(slots, f64::NAN);
        }
        if ready.support.len() != m * nc {
            if ready.support.is_empty() {
                ready.support.reserve_exact(slots);
            }
            ready.support.resize_with(slots, || vec![f64::NAN; k_total]);
        }
        if ready.system_of.len() != slots {
            if ready.system_of.is_empty() {
                ready.system_of.reserve_exact(slots);
            }
            ready.system_of.resize(slots, usize::MAX);
        }
        if ready.pending.len() != slots {
            if ready.pending.is_empty() {
                ready.pending.reserve_exact(slots);
            }
            ready.pending.resize(slots, None);
        }
        let mut ev_state = self.evidence.take();
        if let Some(ev) = ev_state.as_mut() {
            ev.slots.resize(slots, None);
        }
        let Factors {
            kept: mut kept_factors,
            work,
        } = std::mem::take(&mut self.factors);
        // The box is kept for the lists' return: moving them out of it and
        // boxing them again was one allocation a solve.
        let (mut factors, mut factor_projs) = match kept_factors.as_deref_mut() {
            Some(kf) => (std::mem::take(&mut kf.kept), std::mem::take(&mut kf.projs)),
            None => (Vec::new(), Vec::new()),
        };
        let mut work = work.or_else(|| tls_work.take()).unwrap_or_default();
        let keep_factor = self.keep_factor;
        // With a `window`, the fit is solved from the truncated accumulators:
        // no row older than the window is in a Gram at all. Without one, and
        // before anything has aged out, these borrow the live state.
        let view = match self.win {
            Some(_) => {
                let view = kept.get();
                self.view_into(view).then_some(&*view)
            }
            None => None,
        };
        if view.is_some_and(|v| v.acc.cross.w <= 0.0) {
            // An empty window has nothing to solve and no fit to report
            // (C2), and no readiness shares beside it: the last solve's
            // stood there, so the row after a gap reported the row before's
            // `support_coef` beside a fit of NaN (review round 4, CA1).
            self.beta = Some(Fit(vec![vec![f64::NAN; k_total]; slots]));
            self.all_fit = false;
            if let Some(pc) = self.prior_clock.as_deref_mut() {
                pc.solved_w.clear();
                if pc.is_empty() {
                    self.prior_clock = None;
                }
            }
            *spare_fit_box.get() = beta;
            self.spare_fit.put(spare_fit_box);
            for slot in 0..slots {
                ready.clear(slot, &mut work);
            }
            if let Some(ev) = ev_state.as_mut() {
                ev.slots.fill(None);
            }
            self.evidence = ev_state;
            // Nothing pending: the next settle will not look at the spares.
            work.drop_spares();
            self.ready = ready;
            self.factors = Factors::from_parts(kept_factors, factors, factor_projs, Some(work));
            return;
        }
        let mut failures = 0u64;
        let (grams, cross, tm_opt, wj_view) = match view.as_ref() {
            Some(v) => (
                v.acc.grams.as_slice(),
                &v.acc.cross,
                v.acc.tm.as_ref(),
                v.acc.wj.as_slice(),
            ),
            None => (
                self.acc.grams.grams.as_slice(),
                &self.acc.cross,
                Some(&self.acc.tm),
                self.acc.wj.as_slice(),
            ),
        };
        let has_prior_cfg = self.cfg.prior_weight.is_some();
        let has_constraints = self.cfg.constraints.is_some();
        let mut next_sys = 0usize;
        if has_prior_cfg {
            for old in factors.drain(..).flatten() {
                work.give(old);
            }
            ready.systems.clear();
            if !factor_projs.is_empty() {
                factor_projs.clear();
            }
        } else if keep_factor {
            let n_systems = grams.len() * nc;
            let sys_vec = ready.systems.vec_mut();
            if sys_vec.len() != n_systems {
                if sys_vec.is_empty() {
                    sys_vec.reserve_exact(n_systems);
                }
                sys_vec.resize(n_systems, None);
            }
            if factors.len() != n_systems {
                if factors.is_empty() {
                    factors.reserve_exact(n_systems);
                }
                factors.resize(n_systems, None);
            }
            if has_constraints {
                if factor_projs.len() != n_systems {
                    if factor_projs.is_empty() {
                        factor_projs.reserve_exact(n_systems);
                    }
                    factor_projs.resize(n_systems, None);
                }
            } else if !factor_projs.is_empty() {
                factor_projs.clear();
            }
        }
        // With an intercept the slopes are solved on the centred system (see
        // the module docs). The rest read the raw normal equations and need
        // the uncentred cross-moments: `ridge_scale`, whose intercept is
        // penalized and so part of the system rather than eliminated from it,
        // and the two solves through the origin, which centre nothing.
        let centred = self.cfg.fit_intercept && !self.cfg.ridge_scale;

        // Under the bound, a Gram no reader has a fit from is first solved
        // at Kish's size of a row per coefficient (`warmup.rs`).
        // Read only while some slot has no fit: a window's sizes are a list.
        let kish = (self.inflation_form.is_bound() && !has_prior_cfg && self.some_slot_unfit())
            .then(|| self.gram_kish());
        // One system per Gram, for the targets that read it.
        for (g, cov) in grams.iter().enumerate() {
            self.acc.grams.readers_into(g, readers);
            if kish
                .as_ref()
                .is_some_and(|k| self.first_solve_shut(k, g, readers))
            {
                for &j in readers.iter() {
                    for ci in 0..nc {
                        beta[j * nc + ci].fill(f64::NAN);
                        ready.clear(j * nc + ci, &mut work);
                    }
                }
                continue;
            }
            let over_moments = view.is_none() && self.slow.is_none();
            let mr = readers.len();
            // The uncentred right-hand sides, formed only where they are read.
            if !centred && self.cfg.evidence.is_none() {
                r.resize_with(mr, Vec::new);
                for (rj, &j) in r.iter_mut().zip(readers.iter()) {
                    cross.raw_into(j, rj);
                }
            }
            for (ci, &(fs_idx, r_idx)) in combos.iter().enumerate() {
                if let Some(ev_cfg) = self.cfg.evidence {
                    self.solve_evidence_combo_into(
                        cov,
                        cross,
                        tm_opt,
                        wj_view,
                        readers,
                        zidx,
                        fs_idx,
                        ci,
                        nc,
                        k_total,
                        ev_cfg,
                        &mut beta,
                        &mut ready,
                        &mut work,
                        ev_state.as_mut().expect("evidence state"),
                        &mut failures,
                    );
                    continue;
                }
                let ridge = self.cfg.ridge[r_idx];
                if has_prior_cfg {
                    self.solve_prior_combo_into(
                        cov,
                        cross,
                        wj_view,
                        read_lam,
                        readers,
                        r,
                        zidx,
                        fs_idx,
                        ci,
                        nc,
                        k_total,
                        ridge,
                        centred,
                        over_moments,
                        keep_factor,
                        &mut next_sys,
                        &mut failures,
                        &mut work,
                        parts,
                        qp,
                        sup0,
                        cert,
                        &mut beta,
                        &mut ready,
                        &mut factors,
                        &mut factor_projs,
                    );
                    continue;
                }

                if ridge == 0.0 && cov.n_eff() <= 0.0 {
                    for &j in readers.iter() {
                        beta[j * nc + ci].fill(f64::NAN);
                        ready.clear(j * nc + ci, &mut work);
                    }
                    continue;
                }
                self.combo_z_indices_into(fs_idx, zidx);
                let solved = self.solve_standard_combo(
                    cov,
                    cross,
                    readers,
                    r,
                    zidx,
                    ridge,
                    centred,
                    over_moments,
                    keep_factor,
                    &mut failures,
                    &mut work,
                    parts,
                );
                let at = g * nc + ci;
                self.record_solved_into(
                    solved,
                    readers,
                    zidx,
                    ci,
                    nc,
                    k_total,
                    at,
                    keep_factor,
                    &mut work,
                    parts,
                    sup0,
                    cert,
                    &mut beta,
                    &mut ready,
                    &mut factors,
                    &mut factor_projs,
                );
                // A bounded fit is the unbounded one's projection onto its
                // constraint set, in the Gram's metric: it is no further from
                // the truth, so the unbounded fit's readiness on the same
                // moments -- its error inflation, the noise gate's statistic
                // -- bounds the bounded fit's, on the conservative side
                // (review 584, M10-7). Its fit then replaces the unbounded
                // coefficients, even where the unbounded system carried no
                // digit (collinear columns at `ridge = 0`), which bounds and a
                // sum can still determine: the gate then has no statistic.
                if let Some(con) = &self.cfg.constraint {
                    self.solve_bounded(
                        cov,
                        cross,
                        readers,
                        r,
                        ci,
                        nc,
                        ridge,
                        con,
                        centred,
                        &mut failures,
                        parts,
                        qp,
                        &mut beta,
                    );
                }
            }
        }
        let wj = view.as_ref().map_or(&self.acc.wj, |v| &v.acc.wj);
        for (j, &w) in wj.iter().enumerate() {
            if w > 0.0 {
                continue;
            }
            let dyn_prior = has_prior_cfg
                && self.cold_start_identified()
                && prior::valid_prior_of(
                    self.dynamic_prior.as_deref().map(|f| f.0.as_slice()),
                    j,
                    k_total,
                )
                .is_some();
            for (ci, &(_, r_idx)) in combos.iter().enumerate() {
                let slot = j * nc + ci;
                let prior = self.cfg.coef_prior.is_some() && self.cfg.ridge[r_idx] > 0.0;
                let fit_before = self
                    .beta
                    .as_ref()
                    .is_some_and(|b| !b[slot].iter().any(|v| v.is_nan()));
                if view.is_none() && (prior || fit_before || dyn_prior) {
                    continue;
                }
                beta[slot].fill(f64::NAN);
                ready.clear(slot, &mut work);
                if let Some(ev) = ev_state.as_mut() {
                    ev.slots[slot] = None;
                }
            }
        }
        self.evidence = ev_state;
        if !keep_factor {
            ready.systems.clear();
            factors.clear();
            if !factor_projs.is_empty() {
                factor_projs.clear();
            }
        }
        // Nothing pending: the next settle will not look at the spares.
        if !ready.has_pending() {
            work.drop_spares();
        }
        self.solve_failures += failures;
        // The fit this one replaces keeps its storage for the next solve's.
        self.all_fit = beta.iter().all(|slot| slot.iter().all(|v| !v.is_nan()));
        if has_prior_cfg && self.cfg.decay.decays() {
            settle::fill_prior_solved_w(
                self.prior_clock.get_or_insert_default(),
                self.dynamic_prior.as_deref().map(|f| f.0.as_slice()),
                wj,
                read_lam,
                k_total,
            );
        }
        let prev = self.beta.replace(Fit(beta)).map_or_else(Vec::new, |f| f.0);
        let spare = spare_fit_box.get();
        if prev.len() * k_total > KEEP_ENTRIES {
            *spare = Vec::new();
        } else {
            *spare = prev;
        }
        self.spare_fit.put(spare_fit_box);
        parts.release();
        if self.cfg.constraint.is_some() {
            qp.trim(KEEP_ENTRIES);
        }
        self.ready = ready;
        self.factors = Factors::from_parts(kept_factors, factors, factor_projs, Some(work));
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn solve_evidence_combo_into(
        &self,
        cov: &EwCov,
        cross: &Cross,
        tm_opt: Option<&crate::TargetMoments>,
        wj_view: &[f64],
        readers: &[usize],
        zidx: &mut Vec<usize>,
        fs_idx: usize,
        ci: usize,
        nc: usize,
        k_total: usize,
        ev_cfg: evidence::EvidenceCfg,
        beta: &mut [Vec<f64>],
        ready: &mut Readiness,
        work: &mut FactorWork,
        ev_state: &mut evidence::EvidenceState,
        failures: &mut u64,
    ) {
        self.combo_z_indices_into(fs_idx, zidx);
        let solved = evidence::solve_evidence_combo(
            cov,
            cross,
            tm_opt,
            wj_view,
            readers,
            zidx,
            self.cfg.fit_intercept,
            self.cfg.standardize,
            self.cfg.target_gaps == TargetGaps::Pairwise,
            ev_cfg,
            k_total,
        );
        let ev_slots = &mut ev_state.slots;
        for (&j, res) in readers.iter().zip(solved) {
            let slot = j * nc + ci;
            if let Some(res) = res {
                // A fixed point that ran to its pass cap stands, counted.
                *failures += u64::from(!res.converged);
                beta[slot] = res.beta;
                ready.edf[slot] = res.edf;
                ready.support[slot] = res.support;
                ready.set_pending(slot, None, work);
                ready.system_of[slot] = usize::MAX;
                ev_slots[slot] = Some(res.slot);
            } else {
                beta[slot].fill(f64::NAN);
                ready.clear(slot, work);
                ev_slots[slot] = None;
            }
        }
    }

    /// One solved system recorded for the targets that read it, the
    /// standard path's and the prior's alike (one copy, so a change to the
    /// readiness bookkeeping is made once): its coefficients into `beta`;
    /// a fit withheld as ill-conditioned clears its readers' shares and names
    /// its system, so a reader knows the fit is withheld rather than absent;
    /// otherwise the readiness shares are left pending on the factor (taken
    /// only where a reader asks), and under `keep_factor` the system, its
    /// factor and its constraint projection kept for the row readers. A
    /// combo that found no fit keeps its previous coefficients.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn record_solved_into(
        &self,
        solved: Option<Solved>,
        sub_readers: &[usize],
        zidx: &[usize],
        ci: usize,
        nc: usize,
        k_total: usize,
        at: usize,
        keep_factor: bool,
        work: &mut FactorWork,
        parts: &mut Parts,
        sup0: &mut Vec<f64>,
        cert: &mut Vec<f64>,
        beta: &mut [Vec<f64>],
        ready: &mut Readiness,
        factors: &mut [Option<SpdFactor>],
        factor_projs: &mut [Option<Arc<ConstraintProj>>],
    ) {
        let kc = zidx.len();
        if solved.as_ref().is_some_and(|s| s.ill) {
            for &j in sub_readers.iter() {
                let slot = j * nc + ci;
                beta[slot].fill(f64::NAN);
                ready.clear(slot, work);
                ready.system_of[slot] = at;
            }
            if keep_factor {
                ready.systems[at] = None;
                if !factor_projs.is_empty() {
                    factor_projs[at] = None;
                }
                if let Some(old) = factors[at].take() {
                    work.give(old);
                }
            }
            if let Some(mut solved) = solved {
                if let Some(f) = solved.factor.take() {
                    work.give(f);
                }
                parts.reclaim(solved);
            }
        } else if let Some(mut solved) = solved {
            for (jj, &j) in sub_readers.iter().enumerate() {
                for (ai, &zi) in zidx.iter().enumerate() {
                    beta[j * nc + ci][zi] = solved.sol[jj * kc + ai];
                }
            }
            let is_intercept = |pos: usize| self.cfg.fit_intercept && pos == 0;
            // Written whole on every solve. The list is the thread's
            // (`SOLVE_BUFS`), so one of the same length can be another
            // model's -- an intercept where this one has a feature -- or
            // this model's for another `zidx`: a test of its length once
            // kept those and gave the same rows another state on another
            // thread.
            sup0.clear();
            sup0.resize(k_total, f64::NAN);
            for (pos, &zi) in zidx.iter().enumerate() {
                if !is_intercept(pos) {
                    sup0[zi] = 0.0;
                }
            }
            let edf0 = solved
                .edf0
                .unwrap_or(if solved.centred { 1.0 } else { 0.0 });
            let factor = solved.factor.take();
            let proj = solved.proj.take().map(Arc::new);
            let kept = if keep_factor {
                factor.as_ref().map(|f| work.copy(f))
            } else {
                None
            };
            let pending = factor.map(|factor| {
                let jitter = factor.jitter();
                let lam = solved.shift + jitter;
                let lam_int = solved.lam_intercept.map(|l0| l0 + jitter);
                ready.spare.get().pending(
                    factor,
                    lam,
                    lam_int,
                    solved.shift_diag.iter().map(|&d| d + jitter),
                    solved
                        .keep
                        .iter()
                        .map(|&pos| (!is_intercept(pos)).then(|| zidx[pos])),
                    edf0,
                    sup0.as_slice(),
                    proj.clone(),
                    cert,
                )
            });
            for &j in sub_readers.iter() {
                let slot = j * nc + ci;
                match &pending {
                    Some(p) => ready.set_pending(slot, Some(Arc::clone(p)), work),
                    None => {
                        ready.edf[slot] = edf0;
                        ready.support[slot].clone_from(&*sup0);
                        ready.set_pending(slot, None, work);
                    }
                }
                ready.system_of[slot] = at;
            }
            if keep_factor {
                match &mut ready.systems[at] {
                    Some(sys) => {
                        sys.a.set_from_square(&solved.a);
                        sys.z.clear();
                        sys.z.extend(solved.keep.iter().map(|&p| zidx[p]));
                        sys.s.clone_from(&solved.s);
                        sys.mean.clone_from(&solved.mean);
                        sys.centred = solved.centred;
                        sys.scale = solved.scale;
                        sys.inv_diag = CachedInvDiag::default();
                        sys.trace = CachedTrace::default();
                        sys.intercept_weight = solved.intercept_weight;
                        sys.flat.clone_from(&solved.flat);
                    }
                    none => {
                        *none = Some(System {
                            a: solved.a.as_slice().to_vec().into(),
                            z: solved.keep.iter().map(|&p| zidx[p]).collect(),
                            s: solved.s.clone(),
                            mean: solved.mean.clone(),
                            centred: solved.centred,
                            scale: solved.scale,
                            inv_diag: CachedInvDiag::default(),
                            trace: CachedTrace::default(),
                            intercept_weight: solved.intercept_weight,
                            flat: solved.flat.clone(),
                        });
                    }
                }
                if !factor_projs.is_empty() {
                    factor_projs[at] = proj;
                }
                if let Some(old) = std::mem::replace(&mut factors[at], kept) {
                    work.give(old);
                }
            }
            parts.reclaim(solved);
        } else if let Some(prev) = &self.beta {
            for &j in sub_readers.iter() {
                beta[j * nc + ci].clone_from(&prev[j * nc + ci]);
            }
        } else {
            for &j in sub_readers.iter() {
                beta[j * nc + ci].fill(f64::NAN);
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn solve_prior_combo_into(
        &self,
        cov: &EwCov,
        cross: &Cross,
        wj_view: &[f64],
        read_lam: f64,
        readers: &[usize],
        r: &[Vec<f64>],
        zidx: &mut Vec<usize>,
        fs_idx: usize,
        ci: usize,
        nc: usize,
        k_total: usize,
        ridge: f64,
        centred: bool,
        over_moments: bool,
        keep_factor: bool,
        next_sys: &mut usize,
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        qp: &mut QpWork,
        sup0: &mut Vec<f64>,
        cert: &mut Vec<f64>,
        beta: &mut [Vec<f64>],
        ready: &mut Readiness,
        factors: &mut Vec<Option<SpdFactor>>,
        factor_projs: &mut Vec<Option<Arc<ConstraintProj>>>,
    ) {
        let dyn_priors = self.dynamic_prior.as_deref().map(|f| f.0.as_slice());
        let mut no_prior_idx: Vec<usize> = Vec::new();
        let mut with_prior_idx: Vec<usize> = Vec::new();
        // A target whose parent gives no prior for this solve is the plain
        // fit, and reads the plain fit's floor: a row per unknown, or the
        // spec's own `min_weight` where that is lower. The floor of 0 a
        // prior allows is the prior's, not the configuration's: with the
        // parent not ready, its fit withheld, or a null in a `coef_prior`
        // column, a child of two rows was fitted plainly against `k + 1`
        // unknowns and predicted from (review 584, M9-7).
        let plain_floor = if self.min_weight_output_only {
            self.cfg.min_weight.min(k_total as f64)
        } else {
            k_total as f64
        };
        for (jj, &j) in readers.iter().enumerate() {
            if prior::valid_prior_of(dyn_priors, j, k_total).is_some() {
                with_prior_idx.push(jj);
            } else if wj_view.get(j).is_some_and(|&w| {
                if self.inflation_form.is_bound() {
                    !self
                        .target_kish_acc(j)
                        .is_some_and(|n| w > 0.0 && n >= k_total as f64)
                } else {
                    w < plain_floor
                }
            }) {
                beta[j * nc + ci].fill(f64::NAN);
                ready.clear(j * nc + ci, work);
            } else {
                no_prior_idx.push(jj);
            }
        }
        self.combo_z_indices_into(fs_idx, zidx);

        if !no_prior_idx.is_empty() {
            let sub_readers: Vec<usize> = no_prior_idx.iter().map(|&jj| readers[jj]).collect();
            if ridge == 0.0 && cov.n_eff() <= 0.0 {
                for &j in &sub_readers {
                    beta[j * nc + ci].fill(f64::NAN);
                    ready.clear(j * nc + ci, work);
                }
            } else {
                let at = *next_sys;
                *next_sys += 1;
                if keep_factor {
                    ready.systems.vec_mut().push(None);
                    factors.push(None);
                    if self.cfg.constraints.is_some() {
                        factor_projs.push(None);
                    }
                }
                let sub_r: Vec<Vec<f64>> = if centred {
                    Vec::new()
                } else {
                    no_prior_idx.iter().map(|&jj| r[jj].clone()).collect()
                };
                let solved = self.solve_standard_combo(
                    cov,
                    cross,
                    &sub_readers,
                    &sub_r,
                    zidx,
                    ridge,
                    centred,
                    over_moments,
                    keep_factor,
                    failures,
                    work,
                    parts,
                );
                self.record_solved_into(
                    solved,
                    &sub_readers,
                    zidx,
                    ci,
                    nc,
                    k_total,
                    at,
                    keep_factor,
                    work,
                    parts,
                    sup0,
                    cert,
                    beta,
                    ready,
                    factors,
                    factor_projs,
                );
                // The bounded fit, gated by the unbounded fit's readiness
                // (review 584, M10-7; the standard path says why).
                if let Some(con) = &self.cfg.constraint {
                    self.solve_bounded(
                        cov,
                        cross,
                        &sub_readers,
                        &sub_r,
                        ci,
                        nc,
                        ridge,
                        con,
                        centred,
                        failures,
                        parts,
                        qp,
                        beta,
                    );
                }
            }
        }

        if !with_prior_idx.is_empty()
            && let Some(priors) = dyn_priors
        {
            if let Some(con) = &self.cfg.constraint {
                for &jj in &with_prior_idx {
                    let j = readers[jj];
                    let slot = j * nc + ci;
                    let r_j: &[f64] = if centred { &[] } else { &r[jj] };
                    let w_raw = wj_view[j];
                    self.solve_bounded_with_prior(
                        cov,
                        cross,
                        j,
                        prior::scale_w(w_raw, read_lam),
                        w_raw > 0.0,
                        read_lam,
                        r_j,
                        &priors[j],
                        slot,
                        ridge,
                        con,
                        centred,
                        failures,
                        parts,
                        qp,
                        &mut beta[slot],
                    );
                    ready.clear(slot, work);
                }
            } else {
                let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
                let mut used = vec![false; with_prior_idx.len()];
                for a_pos in 0..with_prior_idx.len() {
                    if used[a_pos] {
                        continue;
                    }
                    used[a_pos] = true;
                    let jj0 = with_prior_idx[a_pos];
                    let j0 = readers[jj0];
                    let w0 = wj_view[j0];
                    let mut sub_jj = vec![jj0];
                    for b_pos in (a_pos + 1)..with_prior_idx.len() {
                        if used[b_pos] {
                            continue;
                        }
                        let jjb = with_prior_idx[b_pos];
                        let jb = readers[jjb];
                        if wj_view[jb].to_bits() == w0.to_bits()
                            && (!pairwise || !centred || same_bits(&cross.mj[j0], &cross.mj[jb]))
                        {
                            used[b_pos] = true;
                            sub_jj.push(jjb);
                        }
                    }
                    let sub_readers: Vec<usize> = sub_jj.iter().map(|&jj| readers[jj]).collect();
                    let sub_r: Vec<Vec<f64>> = if centred {
                        Vec::new()
                    } else {
                        sub_jj.iter().map(|&jj| r[jj].clone()).collect()
                    };
                    let at = *next_sys;
                    *next_sys += 1;
                    if keep_factor {
                        ready.systems.vec_mut().push(None);
                        factors.push(None);
                        if self.cfg.constraints.is_some() {
                            factor_projs.push(None);
                        }
                    }
                    let solved = self.solve_with_prior(
                        cov,
                        cross,
                        &sub_readers,
                        prior::scale_w(w0, read_lam),
                        w0 > 0.0,
                        read_lam,
                        &sub_r,
                        priors,
                        failures,
                        work,
                        parts,
                        zidx,
                        ridge,
                        centred,
                    );
                    self.record_solved_into(
                        solved,
                        &sub_readers,
                        zidx,
                        ci,
                        nc,
                        k_total,
                        at,
                        keep_factor,
                        work,
                        parts,
                        sup0,
                        cert,
                        beta,
                        ready,
                        factors,
                        factor_projs,
                    );
                }
            }
        }
    }

    /// Standard (no dynamic prior) solve for one `(cov, zidx, ridge)` over
    /// `readers` (`r` holds uncentred cross-moments when `!centred`).
    #[allow(clippy::too_many_arguments)]
    fn solve_standard_combo(
        &self,
        cov: &EwCov,
        cross: &Cross,
        readers: &[usize],
        r: &[Vec<f64>],
        zidx: &[usize],
        ridge: f64,
        centred: bool,
        over_moments: bool,
        keep_factor: bool,
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
    ) -> Option<Solved> {
        let kc = zidx.len();
        let mr = readers.len();
        if centred {
            return self.solve_centred(
                cov,
                cross,
                readers,
                failures,
                work,
                parts,
                zidx,
                ridge,
                over_moments,
                keep_factor,
            );
        }
        parts.a.clear();
        parts.a.resize(kc * kc, 0.0);
        for (ai, &zi) in zidx.iter().enumerate() {
            for (aj, &zj) in zidx.iter().enumerate() {
                parts.a[ai * kc + aj] = cov.raw(zi, zj);
            }
        }
        parts.b.clear();
        parts.b.resize(kc * mr, 0.0);
        for (jj, rj) in r.iter().enumerate() {
            for (ai, &zi) in zidx.iter().enumerate() {
                parts.b[jj * kc + ai] = rj[zi];
            }
        }
        if self.cfg.ridge_scale {
            let w = cov.n_eff();
            let ps = cov.prior_scale() * self.sum_unit_of(readers);
            for i in 0..kc {
                for j in 0..kc {
                    parts.a[i * kc + j] *= w;
                }
                parts.a[i * kc + i] += ps * ridge;
            }
            for v in parts.b.iter_mut() {
                *v *= w;
            }
            if let Some(c0) = &self.cfg.coef_prior {
                for (jj, &j) in readers.iter().enumerate() {
                    for (ai, &zi) in zidx.iter().enumerate() {
                        parts.b[jj * kc + ai] += ps * ridge * c0[j][zi];
                    }
                }
            }
            Self::solve_raw(
                failures,
                work,
                parts,
                kc,
                mr,
                ps * ridge,
                w,
                self.cfg.constraints.as_ref(),
                self.cfg.fit_intercept,
            )
        } else if !self.cfg.standardize && !self.ridge_relative {
            for i in 0..kc {
                parts.a[i * kc + i] += ridge;
            }
            if let Some(c0) = &self.cfg.coef_prior {
                for (jj, &j) in readers.iter().enumerate() {
                    for (ai, &zi) in zidx.iter().enumerate() {
                        parts.b[jj * kc + ai] += ridge * c0[j][zi];
                    }
                }
            }
            Self::solve_raw(
                failures,
                work,
                parts,
                kc,
                mr,
                ridge,
                1.0,
                self.cfg.constraints.as_ref(),
                false,
            )
        } else {
            Self::solve_scaled_through_origin(
                cov,
                failures,
                work,
                parts,
                zidx,
                readers,
                self.cfg.coef_prior.as_deref(),
                self.cfg.constraints.as_ref(),
                ridge,
            )
        }
    }

    /// Restart the solve schedule as a solve does: its clock, its row count
    /// and the weight learned since, from this row. A solve run, an empty
    /// window's and a solve passed as unread (`unread.rs`) all end here.
    fn restart_schedule(&mut self) {
        self.since_solve.restart();
        self.rows_since_solve = 0;
        self.weight_since_solve = 0.0;
    }

    /// Factorize and solve, counting the jitter it took; the factor comes
    /// back with the solution so the readiness statistics can read it
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.1). The solution is
    /// `crate::solve_spd`'s to the bit: both are the same factor's `solve`.
    ///
    /// A factorization that succeeded on a system past the condition at
    /// which its solve keeps a digit ([`SpdFactor::carries_no_digit`]) is
    /// not solved: it is counted as a failure, the solution is NaN, and the
    /// flag that comes back says so, so the caller withholds the fit
    /// (docs/PLAN.md task 278, D4). Every other solve is untouched, to the
    /// bit: the estimate reads the factor and changes nothing. `over` is
    /// what the centred solve knows of a live Gram's system, which lets a
    /// ridge settle the condition in `k` reads with the same answer
    /// ([`SpdFactor::carries_no_digit_over`]); `None` elsewhere.
    #[allow(clippy::too_many_arguments)]
    fn run_solve(
        failures: &mut u64,
        work: &mut FactorWork,
        quads: &mut Quads,
        a: &[f64],
        b: &[f64],
        k: usize,
        m: usize,
        over: Option<OverMoments>,
        sol: &mut Vec<f64>,
    ) -> Option<(SpdFactor, bool)> {
        match work.factor(a, k) {
            Some(f) => {
                *failures += u64::from(f.attempts());
                sol.clear();
                if f.carries_no_digit_over(a, over) {
                    *failures += 1;
                    sol.resize(k * m, f64::NAN);
                    return Some((f, true));
                }
                if k > crate::solve::KEPT_ORDER {
                    // Past the order a kept space is held for.
                    *sol = f.solve(b, k, m);
                } else {
                    f.solve_into(b, k, m, quad_for(quads, k, m), sol);
                }
                Some((f, false))
            }
            None => {
                *failures += 1;
                None
            }
        }
    }

    /// The solve of the raw system in `parts.a` and `parts.b` (`kc` columns,
    /// `mr` right-hand sides): [`Self::run_solve`] on them, as the solve
    /// through the origin and the sum scale pose it.
    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        kc: usize,
        mr: usize,
        shift: f64,
        scale: f64,
        constraints: Option<&LinearConstraints>,
        fit_intercept: bool,
    ) -> Option<Solved> {
        let Parts {
            a, b, out, quads, ..
        } = &mut *parts;
        let (factor, mut ill) = Self::run_solve(failures, work, quads, a, b, kc, mr, None, out)?;
        let proj = if !ill && let Some(lc) = constraints {
            Self::project_raw_constraints(
                &factor,
                lc,
                fit_intercept,
                kc,
                mr,
                out,
                failures,
                &mut ill,
            )
        } else {
            None
        };
        Some(parts.raw(factor, kc, shift, scale, ill, proj))
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn project_raw_constraints(
        factor: &SpdFactor,
        lc: &LinearConstraints,
        fit_intercept: bool,
        kc: usize,
        mr: usize,
        out: &mut [f64],
        failures: &mut u64,
        ill: &mut bool,
    ) -> Option<ConstraintProj> {
        let off = usize::from(fit_intercept);
        let q = lc.n_constraints();
        let mut c_mat = vec![0.0; q * kc];
        for (row_i, row) in lc.matrix.iter().enumerate() {
            for (f, &w) in row.iter().enumerate() {
                c_mat[row_i * kc + off + f] = w;
            }
        }
        match ConstraintProj::from_spd_factor(factor, c_mat, lc.rhs.clone(), kc, q) {
            Some(p) => {
                for jj in 0..mr {
                    p.project_solution(&mut out[jj * kc..(jj + 1) * kc]);
                }
                Some(p)
            }
            None => {
                *failures += 1;
                *ill = true;
                out.fill(f64::NAN);
                None
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn project_scaled_constraints(
        factor: &SpdFactor,
        lc: &LinearConstraints,
        cols: &[usize],
        scale: &[f64],
        kk: usize,
        m: usize,
        sol: &mut [f64],
        failures: &mut u64,
        ill: &mut bool,
    ) -> Option<ConstraintProj> {
        let q = lc.n_constraints();
        let mut c_mat = vec![0.0; q * kk];
        for (row_i, row) in lc.matrix.iter().enumerate() {
            for (i2, &i) in cols.iter().enumerate() {
                c_mat[row_i * kk + i2] = row[i] / scale[i];
            }
        }
        match ConstraintProj::from_spd_factor(factor, c_mat, lc.rhs.clone(), kk, q) {
            Some(p) => {
                for jj in 0..m {
                    p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                }
                Some(p)
            }
            None => {
                *failures += 1;
                *ill = true;
                None
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn project_centred_constraints(
        factor: &SpdFactor,
        lc: &LinearConstraints,
        keep: &[usize],
        s: &[f64],
        standardize: bool,
        kk: usize,
        mr: usize,
        sol: &mut [f64],
        out: &mut [f64],
        failures: &mut u64,
        ill: &mut bool,
    ) -> Option<ConstraintProj> {
        let q = lc.n_constraints();
        let mut c_mat = vec![0.0; q * kk];
        for (row_i, row) in lc.matrix.iter().enumerate() {
            for (i2, &i) in keep.iter().enumerate() {
                c_mat[row_i * kk + i2] = if standardize { row[i] / s[i] } else { row[i] };
            }
        }
        match ConstraintProj::from_spd_factor(factor, c_mat, lc.rhs.clone(), kk, q) {
            Some(p) => {
                for jj in 0..mr {
                    p.project_solution(&mut sol[jj * kk..(jj + 1) * kk]);
                }
                Some(p)
            }
            None => {
                *failures += 1;
                *ill = true;
                out.fill(f64::NAN);
                None
            }
        }
    }

    /// The two solves with an intercept, plain and standardized, on the
    /// centred system (see the module docs) for the targets `readers` of one
    /// Gram: the slopes from `C`, the Gram's centred co-moments over the
    /// combo's features, and each target's centred cross-moment `c_j`; then
    /// `beta_0 = ȳ_j − m_j·beta`, `m_j` the target's own column means.
    /// Standardized, `C` is scaled to correlation form and ~zero-variance
    /// features are dropped (coefficient 0); plain, the scale is 1 and
    /// nothing is dropped, as the raw system had it. The result is
    /// reader-major, `k_c` slots each.
    ///
    /// Every statistic comes from `cov` and `cross`, the accumulators `solve`
    /// handed in: the truncated view under a `window`, the live state
    /// otherwise. The standardized solve once read the means and the centred
    /// Gram from the live accumulator while its right-hand side came from the
    /// view, so a windowed fit mixed two histories and the window's guarantee
    /// failed silently (review 2026-09-12, C1).
    #[allow(clippy::too_many_arguments)]
    fn solve_centred(
        &self,
        cov: &EwCov,
        cross: &Cross,
        readers: &[usize],
        failures: &mut u64,
        work: &mut FactorWork,
        parts: &mut Parts,
        zidx: &[usize],
        ridge: f64,
        over_moments: bool,
        keep_factor: bool,
    ) -> Option<Solved> {
        let Parts {
            scale: s,
            inv_scale: inv_s,
            cols: keep,
            a: asub,
            b: bsub,
            sol,
            out,
            pos,
            kept_s,
            mean,
            quads,
            ..
        } = &mut *parts;
        // Feature slots are 1..kc; slot 0 is the intercept.
        let kc = zidx.len();
        let kf = kc - 1;
        let mr = readers.len();
        // The system is read straight from the Gram, `C`'s entries as they
        // are needed: the scales and the kept columns need only its
        // diagonal. Unstandardized with explicit absolute ridge, every scale
        // is 1 and every column is kept, and a division or product by 1 gives
        // back the same bits, so none is made: at a solve a row the `k²` copy
        // and divisions were a sixth of the solve (docs/records/PERFORMANCE-LOG.md §29).
        let standardize = self.cfg.standardize;
        let scaled = standardize || self.ridge_relative;
        let full_features = self.cfg.feature_sets.is_empty();
        let var = |i: usize| cov.cov(zidx[i + 1], zidx[i + 1]);
        let rel_mode = self.ridge_relative && !standardize;
        keep.clear();
        if rel_mode && full_features {
            Self::prepare_relative_centred_full(cov, kf, s, keep, inv_s);
        } else if scaled {
            s.clear();
            s.extend((0..kf).map(|i| var(i).max(0.0).sqrt()));
            // A genuinely constant feature is dropped (coefficient 0) rather
            // than blowing up; with centered accumulators its variance is
            // exactly zero.
            keep.extend((0..kf).filter(|&i| {
                let v = var(i);
                v > 0.0 && v.is_finite()
            }));
        } else {
            if keep_factor {
                s.clear();
                s.resize(kf, 1.0);
            }
            keep.extend(0..kf);
        }
        let kk = keep.len();
        let rel_fast = rel_mode && full_features && kk == kf;
        if out.len() != kc * mr {
            out.clear();
            out.resize(kc * mr, 0.0);
        } else if scaled && kk < kf {
            out.fill(0.0);
        }
        let mut factor = None;
        let mut proj = None;
        let mut ill = false;
        if kk == 0 && self.cfg.constraints.is_some() {
            *failures += 1;
            ill = true;
            out.fill(f64::NAN);
        } else if kk > 0 {
            if asub.len() != kk * kk {
                asub.clear();
                asub.resize(kk * kk, 0.0);
            }
            if rel_mode && !full_features {
                inv_s.clear();
                inv_s.extend(keep.iter().map(|&i| 1.0 / s[i]));
            }
            if rel_fast {
                Self::fill_relative_centred_full(cov, inv_s, asub, kf, ridge);
            } else if rel_mode {
                Self::fill_relative_centred_subset(cov, zidx, keep, inv_s, asub, ridge);
            } else if scaled {
                for (i2, &i) in keep.iter().enumerate() {
                    let zi = zidx[i + 1];
                    let si = s[i];
                    for (j2, &j) in keep[..=i2].iter().enumerate() {
                        let c = cov.cov(zi, zidx[j + 1]);
                        asub[i2 * kk + j2] = c / (si * s[j]);
                    }
                }
            } else if full_features {
                let packed = cov.comoments().packed();
                for i in 0..kf {
                    let base = (i + 1) * (i + 2) / 2;
                    asub[i * kf..i * kf + i + 1].copy_from_slice(&packed[base + 1..base + i + 2]);
                }
            } else {
                for (i2, &i) in keep.iter().enumerate() {
                    let zi = zidx[i + 1];
                    for (j2, &j) in keep[..=i2].iter().enumerate() {
                        asub[i2 * kk + j2] = cov.cov(zi, zidx[j + 1]);
                    }
                }
            }
            if !rel_mode {
                for i2 in 0..kk {
                    asub[i2 * kk + i2] += ridge;
                }
            }
            if bsub.len() != kk * mr {
                bsub.resize(kk * mr, 0.0);
            }
            if rel_fast {
                for (jj, &j) in readers.iter().enumerate() {
                    let cj = &cross.c[j][1..1 + kf];
                    let dst = &mut bsub[jj * kf..(jj + 1) * kf];
                    for ((d, &c), &inv_si) in dst.iter_mut().zip(cj).zip(inv_s.iter()) {
                        *d = c * inv_si;
                    }
                }
            } else if rel_mode {
                for (jj, &j) in readers.iter().enumerate() {
                    let cj = &cross.c[j];
                    for (i2, &i) in keep.iter().enumerate() {
                        bsub[jj * kk + i2] = cj[zidx[i + 1]] * inv_s[i2];
                    }
                }
            } else if scaled {
                for (jj, &j) in readers.iter().enumerate() {
                    let cj = &cross.c[j];
                    for (i2, &i) in keep.iter().enumerate() {
                        let z = zidx[i + 1];
                        bsub[jj * kk + i2] = cj[z] / s[i];
                    }
                }
            } else if full_features {
                for (jj, &j) in readers.iter().enumerate() {
                    bsub[jj * kf..(jj + 1) * kf].copy_from_slice(&cross.c[j][1..1 + kf]);
                }
            } else {
                for (jj, &j) in readers.iter().enumerate() {
                    let cj = &cross.c[j];
                    for (i2, &i) in keep.iter().enumerate() {
                        bsub[jj * kk + i2] = cj[zidx[i + 1]];
                    }
                }
            }
            // Warm prior: shrink toward coef_prior rather than toward
            // zero. It lives in original units, and on the
            // standardized / relative scale a coefficient is beta * sd.
            if let Some(c0) = &self.cfg.coef_prior {
                for (jj, &j) in readers.iter().enumerate() {
                    for (i2, &i) in keep.iter().enumerate() {
                        let z = zidx[i + 1];
                        bsub[jj * kk + i2] += if scaled {
                            ridge * c0[j][z] * s[i]
                        } else {
                            ridge * c0[j][z]
                        };
                    }
                }
            }
            // A live Gram's system is a ridge over its co-moments, whose
            // rounding their rows bound, or a blocked Gram's merges' kept
            // bound (`OverMoments`); a window's is not known to be, and goes
            // the long way.
            let over = if !over_moments {
                None
            } else if cov.block_rows() == 0 {
                Some(OverMoments::live(ridge, cov.rows_learned()))
            } else {
                cov.merge_rounding().and_then(|e| {
                    // `Ê` over the system's features: `Σ e_i`, or `Σ e_i /
                    // c_ii` on the standardized / relative scale, where `S =
                    // diag(√c_ii)` (the condition module's docs, item 9).
                    let mut e_hat = 0.0;
                    for &i in keep.iter() {
                        let z = zidx[i + 1];
                        e_hat += if scaled {
                            let v = var(i);
                            if v.is_nan() || v <= 0.0 {
                                return None;
                            }
                            e[z] / v
                        } else {
                            e[z]
                        };
                    }
                    Some(OverMoments::merged(ridge, e_hat))
                })
            };
            let (f, past) = Self::run_solve(failures, work, quads, asub, bsub, kk, mr, over, sol)?;
            ill = past;
            if !ill && let Some(lc) = &self.cfg.constraints {
                proj = Self::project_centred_constraints(
                    &f, lc, keep, s, scaled, kk, mr, sol, out, failures, &mut ill,
                );
            }
            if !ill {
                if !scaled {
                    for jj in 0..mr {
                        out[jj * kc + 1..jj * kc + 1 + kf]
                            .copy_from_slice(&sol[jj * kf..(jj + 1) * kf]);
                    }
                } else if rel_fast {
                    for jj in 0..mr {
                        let src = &sol[jj * kf..(jj + 1) * kf];
                        let dst = &mut out[jj * kc + 1..jj * kc + 1 + kf];
                        for ((d, &v), &inv_si) in dst.iter_mut().zip(src).zip(inv_s.iter()) {
                            *d = v * inv_si;
                        }
                    }
                } else if rel_mode {
                    for jj in 0..mr {
                        for (i2, &i) in keep.iter().enumerate() {
                            out[jj * kc + i + 1] = sol[jj * kk + i2] * inv_s[i2];
                        }
                    }
                } else {
                    for jj in 0..mr {
                        for (i2, &i) in keep.iter().enumerate() {
                            out[jj * kc + i + 1] = sol[jj * kk + i2] / s[i];
                        }
                    }
                }
            }
            factor = Some(f);
        }
        // `m_j` is the Gram's mean, which under `own_rows` is over exactly the
        // target's rows (and the cross-moments' own copy of it to the bit),
        // and the target's own mean under `pairwise`, where the Gram is over
        // every row (`crate::gaps::Cross`).
        if !ill {
            let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
            if !pairwise && full_features {
                let means = &cov.means()[1..1 + kf];
                for (jj, &j) in readers.iter().enumerate() {
                    let mut b0 = cross.my[j];
                    for (&m_j, &b_i) in means.iter().zip(&out[jj * kc + 1..jj * kc + 1 + kf]) {
                        b0 -= m_j * b_i;
                    }
                    out[jj * kc] = b0;
                }
            } else {
                for (jj, &j) in readers.iter().enumerate() {
                    let mut b0 = cross.my[j];
                    for i in 0..kf {
                        let z = zidx[i + 1];
                        let m_j = if pairwise {
                            cross.mj[j][z]
                        } else {
                            cov.mean(z)
                        };
                        b0 -= m_j * out[jj * kc + i + 1];
                    }
                    out[jj * kc] = b0;
                }
            }
        }
        // The kept columns as positions in `zidx`, the centred system's
        // scale and the mean it subtracted, for the row form.
        let (a, kept_s_out, mean_out) = if keep_factor {
            let a = if kk > 0 {
                std::mem::take(asub)
            } else {
                Vec::new()
            };
            mean.clear();
            mean.extend(keep.iter().map(|&i| cov.mean(zidx[i + 1])));
            kept_s.clear();
            kept_s.extend(keep.iter().map(|&i| s[i]));
            (a, std::mem::take(kept_s), std::mem::take(mean))
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        pos.clear();
        pos.extend(keep.iter().map(|&i| i + 1));
        let flat = if keep_factor && kk < kf {
            let mut kept = keep.iter().peekable();
            (0..kf)
                .filter(|&i| kept.next_if_eq(&&i).is_none())
                .map(|i| (zidx[i + 1], cov.mean(zidx[i + 1])))
                .collect()
        } else {
            Vec::new()
        };
        Some(Solved {
            sol: std::mem::take(out),
            factor,
            proj,
            a,
            keep: std::mem::take(pos),
            s: kept_s_out,
            mean: mean_out,
            centred: true,
            shift: ridge,
            shift_diag: Vec::new(),
            scale: 1.0,
            ill,
            intercept_weight: None,
            edf0: None,
            lam_intercept: None,
            flat,
        })
    }

    /// Make the per-row leverage answerable: keep each solve's system and
    /// factor (docs/WARMUP-AND-CONVERGENCE.md §2.1). Configuration that
    /// travels with the state, set by the stream when `emit_error_inflation`
    /// asks for the field; a model without it keeps nothing and answers
    /// [`OnlineModel::row_error_inflation_into`] with infinity.
    pub fn set_keep_factor(&mut self, on: bool) {
        self.keep_factor = on;
        if !on {
            self.ready.systems.clear();
            self.factors.clear_kept();
        }
    }

    /// Whether the fit and what the last solve left for the readiness
    /// statistics are this cfg's shape (`restore`'s check; review
    /// 2026-10-05, CA1): a slot per target and combo, each `k_total` long,
    /// and per slot an `edf`, a `support` of `k_total` and a `system_of`
    /// naming a system or none -- all of it empty before the first solve,
    /// and only then. A Gram split off since the last solve adds systems
    /// that solve has not sized, so a system's index is held to the Grams
    /// there are now. Each system kept for the per-row leverage maps a row
    /// into its space by `z`, `s` and `mean`, so its columns are inside the
    /// features, with a scale and a mean per column: a column past the
    /// features read `x[6]`, a short scale or mean failed the factor's
    /// length assertion (review 2026-10-06, CA4).
    fn fit_has_shape(&self) -> bool {
        let (k, nc) = (self.cfg.k_total(), self.cfg.n_combos());
        let slots = self.cfg.n_targets * nc;
        let max_groups = if self.cfg.prior_weight.is_some() {
            self.acc.grams.grams.len().max(self.cfg.n_targets)
        } else {
            self.acc.grams.grams.len()
        };
        let n_systems = max_groups * nc;
        let r = &self.ready;
        let systems = r.systems.iter().flatten().all(|s| {
            s.z.iter().all(|&zi| zi < k)
                && s.s.len() == s.z.len()
                && s.mean.len() == s.z.len()
                && s.intercept_weight
                    .is_none_or(|w| w.is_finite() && (0.0..=1.0).contains(&w))
        });
        let evidence_ok = match (&self.cfg.evidence, &self.evidence) {
            (None, None) => true,
            (Some(_), Some(ev)) => match &self.beta {
                None => ev.slots.is_empty(),
                Some(_) => {
                    ev.slots.len() == slots && ev.slots.iter().flatten().all(|es| es.has_shape(k))
                }
            },
            _ => false,
        };
        if !evidence_ok {
            return false;
        }
        match &self.beta {
            None => {
                r.edf.is_empty()
                    && r.support.is_empty()
                    && r.system_of.is_empty()
                    && r.systems.is_empty()
            }
            Some(_) if !systems => false,
            Some(beta) => {
                beta.len() == slots
                    && beta.iter().all(|b| b.len() == k)
                    && r.edf.len() == slots
                    && r.support.len() == slots
                    && r.support.iter().all(|s| s.len() == k)
                    && r.system_of.len() == slots
                    && r.system_of
                        .iter()
                        .all(|&at| at == usize::MAX || at < n_systems)
                    && r.systems.len() <= n_systems
            }
        }
    }

    /// Rebuild the kept factors from the systems the state carries: the
    /// factorization is deterministic, so a loaded model reads the same
    /// leverage the saved one did.
    fn refactor(&mut self) {
        if self.ready.systems.is_empty() {
            self.factors.clear_kept();
            return;
        }
        let work = self.factors.work.get_or_insert_with(Box::default);
        if let Some(kf) = self.factors.kept.as_deref_mut() {
            for old in std::mem::take(&mut kf.kept).into_iter().flatten() {
                work.give(old);
            }
        }
        let off = usize::from(self.cfg.fit_intercept);
        let constraints = self.cfg.constraints.as_ref();
        let kept: Vec<Option<SpdFactor>> = self
            .ready
            .systems
            .iter()
            .map(|s| {
                s.as_ref().and_then(|s| {
                    let kk = s.z.len();
                    (s.a.len() == kk * kk)
                        .then(|| work.factor(&s.a.to_full(), kk))
                        .flatten()
                })
            })
            .collect();
        let projs: Vec<Option<Arc<ConstraintProj>>> = if constraints.is_some() {
            self.ready
                .systems
                .iter()
                .zip(kept.iter())
                .map(|(sys, factor)| {
                    let (Some(lc), Some(sys), Some(factor)) = (constraints, sys, factor) else {
                        return None;
                    };
                    let c_mat = system_constraint_matrix(lc, &sys.z, &sys.s, off)?;
                    ConstraintProj::from_spd_factor(
                        factor,
                        c_mat,
                        lc.rhs.clone(),
                        sys.z.len(),
                        lc.n_constraints(),
                    )
                    .map(Arc::new)
                })
                .collect()
        } else {
            Vec::new()
        };
        self.factors.kept = Some(Box::new(KeptFactors { kept, projs }));
    }

    /// Output slot `slot`'s kept system and, where it has a column, the
    /// factor its fit came from; `None` where no system was kept, or one
    /// with a column has no factor. A system with no column -- a centred
    /// one whose every feature the standardiser dropped, or one through the
    /// origin whose every feature is 0 -- is the intercept alone or the zero
    /// fit: its form is empty, 0, and it needs no factor. A live solve
    /// keeps none for it and a load factors its 0×0 matrix, so neither is
    /// read, and a resumed stream reads what the uninterrupted one does
    /// (docs/PLAN.md task 218).
    /// A row's coordinates in a slot's kept system, into `v`, and the
    /// intercept's own term of its leverage: one place for every reader of a
    /// row's influence (`row_error_inflation`, the Gram leverage Cook's
    /// distance and DFBETAS read, `coef_variance`), so they cannot part. A
    /// slope's coordinate is `(x − μ)/s`, `μ` the target's own mean under
    /// `pairwise` (`own`) except where a pooled intercept under a prior
    /// fixes the centre the system was solved about (`standardize=False`,
    /// whose system keeps `W/(W+τ)` of it); the intercept's term is the
    /// share of the mean the system estimates, 1 for a centred system,
    /// `W/(W+τ)` under a pooled prior, 0 through the origin.
    fn row_coords(&self, sys: &System, x: &[f64], own: Option<&Vec<f64>>, v: &mut Vec<f64>) -> f64 {
        let use_own = !(sys.intercept_weight.is_some() && !self.cfg.standardize);
        v.clear();
        v.extend(
            sys.z
                .iter()
                .zip(&sys.s)
                .zip(&sys.mean)
                .map(|((&zi, &s), &mu)| {
                    let mu = if use_own {
                        own.map_or(mu, |mj| mj[zi])
                    } else {
                        mu
                    };
                    (self.z_at(x, zi) - mu) / s
                }),
        );
        if sys.centred {
            sys.intercept_weight.unwrap_or(1.0)
        } else {
            0.0
        }
    }

    /// The centre each kept slope is read about, over its scale, `μ/s`:
    /// [`Self::row_coords`] at the features' origin, for an intercept's
    /// variance.
    fn centre_coords(&self, sys: &System, own: Option<&Vec<f64>>) -> Vec<f64> {
        let mut u = Vec::new();
        self.centre_coords_into(sys, own, &mut u);
        u
    }

    /// [`Self::centre_coords`] written into `u`.
    fn centre_coords_into(&self, sys: &System, own: Option<&Vec<f64>>, u: &mut Vec<f64>) {
        let use_own = !(sys.intercept_weight.is_some() && !self.cfg.standardize);
        u.clear();
        u.extend(
            sys.mean
                .iter()
                .zip(&sys.s)
                .zip(&sys.z)
                .map(|((&mu, s), &zi)| {
                    let mu = if use_own {
                        own.map_or(mu, |mj| mj[zi])
                    } else {
                        mu
                    };
                    mu / s
                }),
        );
    }

    fn kept_system(
        &self,
        slot: usize,
    ) -> Option<(&System, Option<&SpdFactor>, Option<&ConstraintProj>)> {
        let at = self.ready.system_of[slot];
        let sys = self.ready.systems.get(at)?.as_ref()?;
        if sys.z.is_empty() {
            return Some((sys, None, None));
        }
        let kf = self.factors.kept.as_deref()?;
        let factor = kf.kept.get(at)?.as_ref()?;
        let proj = kf.projs.get(at).and_then(|p| p.as_deref());
        Some((sys, Some(factor), proj))
    }

    /// Kish's effective sample size behind each Gram, as it stands before
    /// the row: the window's where there is one, the live accumulator's
    /// otherwise. `None` for a Gram with no weight, or with no Kish sum.
    /// The live accumulators are read where they stand, so a model with no
    /// window makes no list for it: the bank's gate reads this on every row.
    fn gram_kish(&self) -> GramKish<'_> {
        let windowed = self.win.as_ref().and_then(|win| {
            let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
            self.acc.window_kish(&old.acc, f)
        });
        match windowed {
            Some(sizes) => GramKish::Window(sizes),
            None => GramKish::Live(&self.acc.grams.grams),
        }
    }

    /// Per target, Kish's size its errors are read at and, under
    /// `target_gaps="pairwise"`, the column means its intercept is centred
    /// at (`None` otherwise: the kept system's, the Gram's). Under pairwise
    /// the slopes solve the Gram of every row against the target's
    /// cross-moments over the rows it is present on, so their variance is
    /// the noise over those rows' size, and the intercept is centred at
    /// their column means: the Gram's size and means read a target present
    /// on a quarter of the rows at errors half the size of least squares'
    /// on its rows (review 2026-11-23, REG-13). The window's where there is
    /// one, the live accumulator's otherwise.
    fn error_sizes(&self) -> (Vec<Option<f64>>, Option<Vec<Vec<f64>>>) {
        let mut sizes = Vec::new();
        let means = self.error_sizes_into(&mut sizes);
        (sizes, means)
    }

    /// [`Self::error_sizes`], the sizes written into `sizes`: a row's
    /// readers keep one list between rows, where the list was one
    /// allocation a call.
    fn error_sizes_into(&self, sizes: &mut Vec<Option<f64>>) -> Option<Vec<Vec<f64>>> {
        self.error_sizes_kept(sizes, &mut Vec::new())
    }

    /// [`Self::error_sizes_into`] with the window's per-Gram sizes written
    /// into `kish`, a list the row's reader keeps: the identification rule
    /// reads the sizes on every row under a window (PLAN 538 Q6), where
    /// [`Self::gram_kish`] formed the list afresh. The same sizes.
    fn error_sizes_kept(
        &self,
        sizes: &mut Vec<Option<f64>>,
        kish: &mut Vec<Option<f64>>,
    ) -> Option<Vec<Vec<f64>>> {
        let m = self.cfg.n_targets;
        if self.cfg.target_gaps != TargetGaps::Pairwise
            && let Some(win) = self.win.as_ref()
            && let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0)
            && self.acc.window_kish_into(&old.acc, f, kish)
        {
            sizes.clear();
            sizes.extend((0..m).map(|j| kish.get(self.acc.grams.of[j]).copied().flatten()));
            return None;
        }
        if self.cfg.target_gaps != TargetGaps::Pairwise {
            let kish = self.gram_kish();
            sizes.clear();
            sizes.extend((0..m).map(|j| kish.of(self.acc.grams.of[j])));
            return None;
        }
        let own = |tm: Option<&crate::ewcov::TargetMoments>, wj: &[f64], mj: &[Vec<f64>]| {
            let sizes = tm.map_or_else(|| vec![None; m], |tm| tm.n_kish(wj));
            (sizes, Some(mj.to_vec()))
        };
        let (own_sizes, means) = match self.view() {
            Some(v) => own(v.acc.tm.as_ref(), &v.acc.wj, &v.acc.cross.mj),
            None => own(Some(&self.acc.tm), &self.acc.wj, &self.acc.cross.mj),
        };
        *sizes = own_sizes;
        means
    }

    /// Each target's own Kish size under `pairwise`, as [`Self::error_sizes`]
    /// reads it, from the weights and the targets' Kish sums alone: the
    /// live accumulator's, or under a window `W_R = W − f·W_u` and `Q_R = Q
    /// − f²·Q_u` per target with the view's rules for a target with no row
    /// left and a sum with no digit. The gate reads it on every row, where
    /// the view truncated every Gram (`O(k²)` a target) and cloned every
    /// target's means to read `m` numbers.
    fn pairwise_sizes(&self) -> Vec<Option<f64>> {
        let mut sizes = Vec::new();
        self.pairwise_sizes_into(&mut sizes, &mut Vec::new());
        sizes
    }

    /// [`Self::pairwise_sizes`] written over `sizes`, the window's target
    /// weights in `wj`: two lists a reader on every row keeps.
    pub(super) fn pairwise_sizes_into(&self, sizes: &mut Vec<Option<f64>>, wj: &mut Vec<f64>) {
        let m = self.cfg.n_targets;
        sizes.clear();
        wj.clear();
        if let Some(win) = self.win.as_ref()
            && let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0)
            && self.acc.window_weights_onto(&old.acc, f, wj).is_some()
        {
            let Some(told) = old.acc.tm.as_ref() else {
                sizes.resize(m, None);
                return;
            };
            let tm = &self.acc.tm;
            sizes.extend((0..m).map(|t| {
                if wj[t] <= 0.0 {
                    return None;
                }
                let n = self.acc.window_rows_of(&old.acc, t);
                let (q, keeps) = crate::sqsum::window_q(
                    tm.q_value(t),
                    tm.q_lo_value(t),
                    told.q_value(t),
                    told.q_lo_value(t),
                    f,
                    Some(n),
                );
                // Without decay the pairs keep the squares to their last
                // bits (PLAN 778). No digit left of them even so, where the
                // weight keeps its digits: the window's count of the
                // target's rows (`crate::sqsum::window_rows`).
                if keeps {
                    Some(wj[t] * wj[t] / q)
                } else {
                    Some(n as f64).filter(|&n| n > 0.0)
                }
            }));
            return;
        }
        let tm = &self.acc.tm;
        sizes.extend((0..m).map(|t| tm.n_kish_of(t, self.acc.wj[t])));
    }

    /// `sqrt(1 + edf / n_kish)` per slot, as it stands before the row
    /// ([`OnlineModel::error_inflation_into`]): exact wherever the ratio
    /// could reach `limit`. Where a solve's shares have not been taken and
    /// are sure to be numbers, the ratio of the `edf` bound stands in if it
    /// is already below `limit`: the computed ratio is no larger, since
    /// each step to it rounds monotonically, so a gate at `limit` decides
    /// the same either way. `f64::NEG_INFINITY` asks for every value exact.
    fn inflation_into(&self, out: &mut Vec<f64>, limit: f64) -> bool {
        self.inflation_with_prior_into(None, out, limit)
    }

    /// Take the shares of every solve nothing has read yet, and drop the
    /// factors they were read from (docs/PLAN.md task 140): what the bank
    /// calls once a stream's rows of a chunk are learned (task 265), so a
    /// factor is held only while its stream runs. The values are the ones a
    /// read would have given.
    pub fn settle_readiness(&mut self) {
        // With nothing pending and no solve scratch held, the model has not
        // solved since the last settle, so its cold fields stay cold.
        let has_pending = self.ready.has_pending();
        if !has_pending && self.factors.work.is_none() && !self.ready.spare.is_some() {
            return;
        }
        if has_pending {
            self.ready.settle();
        }
        // Park per-model solve scratch (`FactorWork`, `spare_fit`, hollowed
        // `Arc<Pending>`s) into the thread-local `SOLVE_BUFS` pool so idle
        // groups between chunks keep zero scratch heap bytes while the next
        // group solved on this thread reuses the warm buffers with zero
        // allocations.
        let mut work = self.factors.work.take();
        if let Some(w) = work.as_mut() {
            w.drop_spares();
        }
        let spare_fit = self.spare_fit.take();
        let spare_pending = self.ready.spare.take();
        let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
        if work.is_some() {
            bufs.work = work;
        }
        bufs.spare_fit = spare_fit;
        bufs.return_pending(spare_pending);
        SOLVE_BUFS.set(Some(bufs));
    }

    /// Slots whose readiness shares still hold the factor of the solve they
    /// come from, read or not (docs/PLAN.md task 140): 0 once
    /// [`Self::settle_readiness`] has run, as it does at the end of each
    /// stream's chunk.
    pub fn pending_readiness(&self) -> usize {
        self.ready.pending.iter().flatten().count()
    }

    /// Whether slot `slot`'s fit is withheld because the system it was
    /// solved from was past the condition at which a solve keeps a digit
    /// (docs/PLAN.md task 278, D4): its coefficients are NaN while it names
    /// the system it was solved from. Every other slot without a fit -- no
    /// weight, no row, an empty window, a first solve that failed at every
    /// jitter -- names none (`Readiness::clear`, or never named one), so the
    /// two are told apart from what the state already holds.
    fn slot_ill(&self, slot: usize) -> bool {
        self.beta.as_ref().is_some_and(|b| {
            self.ready
                .system_of
                .get(slot)
                .is_some_and(|&at| at != usize::MAX)
                && b.get(slot)
                    .and_then(|c| c.first())
                    .is_some_and(|v| v.is_nan())
        })
    }

    /// Whether any slot's fit is withheld as too ill-conditioned to carry a
    /// digit, as the state stands: what the stream reads before a row to
    /// name its withheld predictions `ill_conditioned`. Never below
    /// `min_weight`, where the model predicts from no fit, so none is
    /// withheld for its condition -- and where the fit is the last one
    /// solved, not the schedule's latest due one (`unread`'s module docs;
    /// task 311): the row is `min_weight`'s.
    pub fn ill_conditioned(&self) -> bool {
        self.n_eff() >= self.cfg.min_weight
            && (0..self.ready.system_of.len()).any(|slot| self.slot_ill(slot))
    }

    /// The `z` slot `zi` of a feature row, without the augmentation buffer:
    /// the intercept's constant 1, else the feature.
    #[inline]
    fn z_at(&self, x: &[f64], zi: usize) -> f64 {
        if self.cfg.fit_intercept {
            if zi == 0 { 1.0 } else { x[zi - 1] }
        } else {
            x[zi]
        }
    }

    /// Take a late row ([`crate::Snapshots::next_is_late`]; PLAN 670) into
    /// the window's snapshots, with the residual per target the step folded
    /// into `σ²`: the one it reads off `pred` where the row has a target, a
    /// weight and a prediction and the caller does not hold it. Out of
    /// [`OnlineModel::step_into`] and cold, so the rows learned in order pay
    /// one test for it.
    #[cold]
    #[inline(never)]
    fn absorb_late_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        pred: &[f64],
        held: bool,
        lam: f64,
        weight: f64,
    ) {
        let nc = self.cfg.n_combos();
        let gaps = self.cfg.target_gaps;
        let resid: Vec<Option<f64>> = (0..self.cfg.n_targets)
            .map(|j| {
                y[j].filter(|_| !held && weight > 0.0 && pred[j * nc].is_finite())
                    .map(|yj| yj - pred[j * nc])
            })
            .collect();
        // The row's `z`, as `step_into` learns it: `[1, x]` beside an
        // intercept, `x` without one (`zbuf` is left empty for narrow models).
        let z: Vec<f64> = if self.cfg.fit_intercept {
            std::iter::once(1.0).chain(x.iter().copied()).collect()
        } else {
            x.to_vec()
        };
        if let Some(win) = self.win.as_mut() {
            win.snaps.absorb_late(&[lam], |snap, f| {
                snap.absorb(&z, y, &resid, weight / f[0], gaps);
            });
        }
    }
}

/// One combo's solve, and what the readiness statistics read from it
/// (docs/WARMUP-AND-CONVERGENCE.md §2.1, §2.2).
struct Solved {
    /// Reader-major coefficients, `kc` slots each, in original units.
    sol: Vec<f64>,
    /// The factor of `a`; `None` when nothing was factorized (every column
    /// dropped).
    factor: Option<SpdFactor>,
    /// Linear-constraint projection for this solve, when `constraints` is set.
    proj: Option<ConstraintProj>,
    /// The ridged, normalised system as factorized, row-major over the kept
    /// columns, the jitter excluded (the factor knows it). Its lower
    /// triangle is the system; the upper is whatever the solve left there
    /// (0 from the centred and standardized solves), which nothing reads:
    /// the factorization reads the lower triangle, and [`System::a`], a
    /// [`crate::LowerTriangle`], mirrors the lower over it when kept.
    a: Vec<f64>,
    /// Positions in the combo's `zidx` of the kept columns, in the system's
    /// order.
    keep: Vec<usize>,
    /// The scale each kept column was divided by, and the mean subtracted
    /// from it (1 and 0 where the system is raw).
    s: Vec<f64>,
    mean: Vec<f64>,
    /// Centred, with the intercept eliminated.
    centred: bool,
    /// The penalty on the system's diagonal, before jitter.
    shift: f64,
    /// Per-column diagonal penalty before jitter when non-uniform across
    /// columns (`ridge_relative` with an unstandardized dynamic prior); empty
    /// everywhere else so the common path allocates nothing.
    shift_diag: Vec<f64>,
    /// What a row form against `a` is scaled by to be in the mean-form
    /// Gram's units: the Gram's weight under `ridge_scale`, else 1.
    scale: f64,
    /// The system was past the condition at which its solve keeps a digit
    /// ([`SpdFactor::carries_no_digit`]): `sol` is NaN and the fit is
    /// withheld (docs/PLAN.md task 278, D4).
    ill: bool,
    /// When `centred` with a pooled intercept (`prior_weight`), the shrunk
    /// intercept leverage share `W_j / (W_j + tau)` (absent => `1.0`).
    intercept_weight: Option<f64>,
    /// Override for `edf0` when the intercept is partially pooled.
    edf0: Option<f64>,
    /// Distinct diagonal penalty for slot 0 when `ridge_scale` is true and
    /// `prior_include_intercept` is false (before adding jitter).
    lam_intercept: Option<f64>,
    /// The columns the standardiser dropped, each as its accumulator
    /// index and the value every row it was solved from held there (its
    /// mean, centred; 0 through the origin): the directions the fit leaves
    /// open whatever its ridge, which a row read for its identification
    /// checks ([`System::flat`]).
    flat: Vec<(usize, f64)>,
}

/// The most entries a list of a solve's is kept at between solves: past it
/// (an order of [`crate::solve::KEPT_ORDER`] squared) the list is made at
/// each solve, as it was before they were kept, since an allocation that
/// size is nothing beside the solve's `O(k³)` and a model at rest should
/// not hold a matrix's worth beside its Gram.
const KEEP_ENTRIES: usize = crate::solve::KEPT_ORDER * crate::solve::KEPT_ORDER;

/// The right-hand sides' matrices a solve works in, one for each shape
/// `(order, columns)` it has solved ([`SpdFactor::solve_into`]).
type Quads = Vec<(usize, usize, QuadWork)>;

/// The working matrix kept for the shape `(k, m)`, made where there is none.
fn quad_for(quads: &mut Quads, k: usize, m: usize) -> &mut QuadWork {
    let at = match quads.iter().position(|(qk, qm, _)| (*qk, *qm) == (k, m)) {
        Some(at) => at,
        None => {
            if quads.len() >= 16 {
                quads.clear();
            }
            quads.push((k, m, QuadWork::default()));
            quads.len() - 1
        }
    };
    &mut quads[at].2
}

/// The lists a combo's solve forms, which its result moves through
/// [`Solved`] and [`Parts::reclaim`] hands back.
#[derive(Default)]
struct Parts {
    /// The standardiser's scale of each feature, its reciprocal for the
    /// relative-ridge fast path, and the features kept.
    scale: Vec<f64>,
    inv_scale: Vec<f64>,
    cols: Vec<usize>,
    /// The raw system's gathered matrix and right-hand sides, and the
    /// scaled one's right-hand sides.
    a: Vec<f64>,
    b: Vec<f64>,
    bs: Vec<f64>,
    /// The solution of the system as posed, before it is unscaled into
    /// `out`.
    sol: Vec<f64>,
    /// [`Solved::sol`], and its kept columns, scales and means.
    out: Vec<f64>,
    pos: Vec<usize>,
    kept_s: Vec<f64>,
    mean: Vec<f64>,
    quads: Quads,
}

impl Parts {
    /// A raw, uncentred system over every column of the combo: the matrix
    /// in `a`, the solution in `out`.
    fn raw(
        &mut self,
        factor: SpdFactor,
        kc: usize,
        shift: f64,
        scale: f64,
        ill: bool,
        proj: Option<ConstraintProj>,
    ) -> Solved {
        self.pos.clear();
        self.pos.extend(0..kc);
        self.kept_s.clear();
        self.kept_s.resize(kc, 1.0);
        self.mean.clear();
        self.mean.resize(kc, 0.0);
        Solved {
            sol: std::mem::take(&mut self.out),
            factor: Some(factor),
            proj,
            a: std::mem::take(&mut self.a),
            keep: std::mem::take(&mut self.pos),
            s: std::mem::take(&mut self.kept_s),
            mean: std::mem::take(&mut self.mean),
            centred: false,
            shift,
            shift_diag: Vec::new(),
            scale,
            ill,
            intercept_weight: None,
            edf0: None,
            lam_intercept: None,
            flat: Vec::new(),
        }
    }

    /// Take back the lists of a [`Solved`] its reader has done with.
    fn reclaim(&mut self, solved: Solved) {
        let Solved {
            sol,
            a,
            keep,
            s,
            mean,
            ..
        } = solved;
        // A list the reader took the storage of (a system kept for the
        // leverage) comes back empty, and does not replace one held.
        fn put<T>(held: &mut Vec<T>, back: Vec<T>) {
            if back.capacity() >= held.capacity() {
                *held = back;
            }
        }
        put(&mut self.out, sol);
        put(&mut self.a, a);
        put(&mut self.pos, keep);
        put(&mut self.kept_s, s);
        put(&mut self.mean, mean);
    }

    /// Drop what is past [`KEEP_ENTRIES`].
    fn release(&mut self) {
        for v in [
            &mut self.a,
            &mut self.b,
            &mut self.bs,
            &mut self.sol,
            &mut self.out,
            &mut self.kept_s,
            &mut self.mean,
            &mut self.scale,
            &mut self.inv_scale,
        ] {
            if v.capacity() > KEEP_ENTRIES {
                *v = Vec::new();
            }
        }
        for v in [&mut self.cols, &mut self.pos] {
            if v.capacity() > KEEP_ENTRIES {
                *v = Vec::new();
            }
        }
    }
}

thread_local! {
    /// The lists a row's influence readers work in ([`InfluenceBufs`]), lent
    /// to each read ([`crate::scratch::lend`]) and left here for the next.
    static INFLUENCE_BUFS: std::cell::Cell<Option<Box<InfluenceBufs>>> =
        const { std::cell::Cell::new(None) };
}

/// What a row's error inflation and Gram leverage work in: the lists the
/// readers formed and dropped each row (the sizes, the row's coordinates,
/// the solve against them, a column of faer's matrix), 5 to 16
/// allocations a row. One set a thread, each written in full before it is
/// read, so a read gives the bits one that made them afresh gave.
#[derive(Default)]
struct InfluenceBufs {
    sizes: Vec<Option<f64>>,
    wj: Vec<f64>,
    /// The row's coordinates in the system, and the intercept's centre.
    v: Vec<f64>,
    u: Vec<f64>,
    /// `A⁻¹ v`.
    qv: Vec<f64>,
    work: QuadWork,
    /// The identification rule's forward substitution.
    fw: Vec<f64>,
    /// The window's per-Gram Kish sizes ([`EwRidge::error_sizes_kept`]).
    kish: Vec<Option<f64>>,
}

thread_local! {
    /// The lists a solve on this thread works in ([`SolveBufs`]), lent to
    /// each solve and left here for the next, whichever model runs it: a
    /// thread runs one solve at a time, so a stream of a thousand groups
    /// keeps one set, hot in cache, where a set a model was a few
    /// kilobytes a group.
    static SOLVE_BUFS: std::cell::Cell<Option<Box<SolveBufs>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Every list a solve on this thread is lent ([`SOLVE_BUFS`]) and the
    /// model's spare fit filled with NaN, or `usize::MAX`, to its length
    /// before each solve (review 584, M9-13): a list read before it is
    /// written then shows in the outputs or panics.
    static POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a solve works in: the lists it formed and dropped each time, a
/// dozen allocations a solve at five features. One set a thread
/// ([`SOLVE_BUFS`]), written in full before each is read, so a solve gives
/// the bits one that made them afresh gave.
#[derive(Default)]
struct SolveBufs {
    combos: Vec<(usize, usize)>,
    readers: Vec<usize>,
    zidx: Vec<usize>,
    /// The readiness shares' starting values, and the running sums of the
    /// check that they are numbers.
    sup0: Vec<f64>,
    cert: Vec<f64>,
    /// The targets' uncentred right-hand sides, where a solve reads them.
    r: Vec<Vec<f64>>,
    parts: Parts,
    qp: QpWork,
    /// Warm spare `beta` container returned by settled groups so idle groups
    /// keep zero heap bytes between chunks while active solves allocate nothing.
    spare_fit: crate::window::Kept<Vec<Vec<f64>>>,
    /// Warm pool of hollowed `Arc<Pending>` shells returned by settled groups.
    spare_pending: KeptSpare,
    /// Warm `FactorWork` (`CholWork` scratch) returned by settled groups.
    work: Option<Box<FactorWork>>,
}

impl SolveBufs {
    /// Merge hollowed `Arc<Pending>` shells from a settling group into the
    /// thread-local pool, bounded by [`Spare::KEPT`].
    fn return_pending(&mut self, mut taken: KeptSpare) {
        let Some(src) = taken.0.as_deref_mut() else {
            return;
        };
        if src.0.is_empty() {
            if !self.spare_pending.is_some() {
                self.spare_pending = taken;
            }
            return;
        }
        if !self.spare_pending.is_some() {
            src.0.truncate(Spare::KEPT);
            self.spare_pending = taken;
            return;
        }
        let dst = self.spare_pending.get();
        let room = Spare::KEPT.saturating_sub(dst.0.len());
        dst.0.extend(src.0.drain(..src.0.len().min(room)));
    }
}

#[cfg(test)]
impl SolveBufs {
    /// Every list to its length in NaN or `usize::MAX` ([`POISON`]).
    fn poison(&mut self) {
        let Self {
            combos,
            readers,
            zidx,
            sup0,
            cert,
            r,
            parts,
            qp,
            spare_fit,
            spare_pending: _,
            work: _,
        } = self;
        combos.fill((usize::MAX, usize::MAX));
        for v in [readers, zidx, &mut parts.cols, &mut parts.pos] {
            v.fill(usize::MAX);
        }
        for v in [
            sup0,
            cert,
            &mut parts.scale,
            &mut parts.inv_scale,
            &mut parts.a,
            &mut parts.b,
            &mut parts.bs,
            &mut parts.sol,
            &mut parts.out,
            &mut parts.kept_s,
            &mut parts.mean,
        ] {
            v.fill(f64::NAN);
        }
        r.iter_mut().for_each(|v| v.fill(f64::NAN));
        spare_fit.get().iter_mut().for_each(|v| v.fill(f64::NAN));
        parts.quads.iter_mut().for_each(|(_, _, q)| q.poison());
        qp.poison();
    }
}

/// Cached `factor.inverse_diagonal(kk)` on a solved [`System`]: populated
/// lazily on the first DFBETAS read after each solve, never saved and ignored
/// by equality.
#[derive(Debug, Default)]
struct CachedInvDiag(OnceLock<Vec<f64>>);

/// [`CachedInvDiag`]'s twin for `tr(A⁻¹)`: a cache, emptied by a clone and
/// equal to any other.
#[derive(Debug, Default)]
struct CachedTrace(OnceLock<f64>);

impl Clone for CachedTrace {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for CachedTrace {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Clone for CachedInvDiag {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for CachedInvDiag {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// One solved system, kept so a row's leverage can be read against the
/// factor its fit came from (docs/WARMUP-AND-CONVERGENCE.md §2.1): the
/// ridged, normalised sub-block the solve factorized, and how a feature row
/// is mapped into its space.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct System {
    /// Row-major `kk × kk`, the jitter excluded; the factor is rebuilt from
    /// it on load. Symmetric, and kept as its lower triangle, the one the
    /// factorization reads, formed alone by the solve ([`Solved::a`]) and
    /// mirrored here: a system a build before task 294 saved, its upper
    /// triangle read from the co-moments' own, loads as its lower triangle
    /// mirrored, as the co-moments do ([`crate::LowerTriangle`]).
    a: crate::LowerTriangle,
    /// The accumulator index (`z` slot) of each kept column.
    z: Vec<usize>,
    /// The scale each kept column is divided by, and the mean subtracted.
    s: Vec<f64>,
    mean: Vec<f64>,
    /// Centred, the intercept eliminated: its share of the leverage is then
    /// the 1 of the mean.
    centred: bool,
    /// See [`Solved::scale`]. The Gram the system was solved from was a
    /// field here, written at every solve and read nowhere; it left the
    /// state at schema 38 (review round 4, CA11).
    scale: f64,
    #[serde(skip)]
    inv_diag: CachedInvDiag,
    /// `tr(A⁻¹)`, the identification rule's screen, read once a solve.
    #[serde(skip)]
    trace: CachedTrace,
    /// Shrunk intercept leverage share `W_j / (W_j + tau)` when a centred
    /// solve pools the intercept under `prior_weight`; omitted when `None`
    /// (`1.0`, preserving pre-existing state bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intercept_weight: Option<f64>,
    /// The columns the standardiser dropped as constant, each its
    /// accumulator index and the value it held ([`Solved::flat`]): a row
    /// off that value is off the rows' span, which no form against `a`
    /// sees. Omitted when empty, as it is in every state saved before it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    flat: Vec<(usize, f64)>,
}

crate::clone_fields!(System {
    a,
    z,
    s,
    mean,
    centred,
    scale,
    inv_diag,
    trace,
    intercept_weight,
    flat
});

/// Boxed vector of kept systems (`Option<Box<Vec<Option<System>>>>`) so fits
/// with `keep_factor = false` pay 8 B inline instead of 24 B while keeping the
/// exact wire encoding (`[]` when empty) and slice API.
#[derive(Default)]
#[allow(clippy::box_collection)]
struct Systems(Option<Box<Vec<Option<System>>>>);

impl Systems {
    #[inline]
    fn as_slice(&self) -> &[Option<System>] {
        self.0.as_deref().map_or(&[], Vec::as_slice)
    }

    #[inline]
    fn vec_mut(&mut self) -> &mut Vec<Option<System>> {
        self.0.get_or_insert_with(Box::default)
    }

    #[inline]
    fn clear(&mut self) {
        self.0 = None;
    }
}

impl std::ops::Deref for Systems {
    type Target = [Option<System>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for Systems {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_deref_mut().map_or(&mut [], Vec::as_mut_slice)
    }
}

impl std::fmt::Debug for Systems {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl Clone for Systems {
    fn clone(&self) -> Self {
        match self.0.as_deref() {
            Some(v) if !v.is_empty() => Self(Some(Box::new(v.clone()))),
            _ => Self(None),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        match (&mut self.0, source.0.as_deref()) {
            (Some(dst), Some(src)) if !src.is_empty() => (**dst).clone_from(src),
            (dst, Some(src)) if !src.is_empty() => *dst = Some(Box::new(src.clone())),
            (dst, _) => *dst = None,
        }
    }
}

impl PartialEq for Systems {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Serialize for Systems {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Systems {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Vec::<Option<System>>::deserialize(deserializer)?;
        Ok(if v.is_empty() {
            Self(None)
        } else {
            Self(Some(Box::new(v)))
        })
    }
}

/// Model-local hollowed `Arc<Pending>` pool: same `Kept` semantics (not state,
/// ignored by `Clone`/`PartialEq`/`Debug`), plus `is_some()` so
/// `settle_readiness` and `solve_in` can transfer the box to/from `SOLVE_BUFS`
/// without allocating on an empty slot.
#[derive(Default)]
struct KeptSpare(Option<Box<Spare>>);

impl KeptSpare {
    #[inline]
    fn is_some(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    fn get(&mut self) -> &mut Spare {
        self.0.get_or_insert_with(Box::default)
    }

    #[inline]
    fn take(&mut self) -> Self {
        Self(self.0.take())
    }
}

impl Clone for KeptSpare {
    fn clone(&self) -> Self {
        Self(None)
    }

    fn clone_from(&mut self, _: &Self) {}
}

impl PartialEq for KeptSpare {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for KeptSpare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Kept")
    }
}

/// What the last solve left for the readiness statistics
/// (docs/WARMUP-AND-CONVERGENCE.md §2): per output slot (target-major, then
/// combo), the effective degrees of freedom the fit used and each
/// coefficient's data share; and, under `keep_factor`, the systems the
/// per-row leverage is read against.
#[derive(Debug, Serialize, Deserialize, Default)]
struct Readiness {
    /// Per slot: an eliminated intercept counts 1, each kept slope its share.
    #[serde(default, with = "crate::humanfloat::vec_f64_or_tag")]
    edf: Vec<f64>,
    /// Per slot, `k_total` long: NaN in the intercept slot and outside the
    /// slot's feature set, 0 for a column the standardiser dropped. Tagged
    /// in the human-readable export, since the intercept's NaN is the rule.
    #[serde(default, with = "crate::humanfloat::vec_vec_f64_or_tag")]
    support: Vec<Vec<f64>>,
    /// Per `(gram, combo)`, `gram * n_combos + combo`; empty unless kept.
    systems: Systems,
    /// Per slot, its index into `systems`.
    system_of: Vec<usize>,
    /// Per slot, the last solve, until something reads its shares or the
    /// stream's chunk is done: while one is here, it is the slot's `edf`
    /// and `support`, computed on the first read, and the two stored above
    /// are an earlier solve's. Not state: a save writes the shares it would
    /// give (`serialize_settled`), and once a stream's rows of a chunk are
    /// learned the bank stores them and drops the factor
    /// ([`Readiness::settle`], through [`EwRidge::settle_readiness`]), so
    /// the memory lasts only while a stream's chunk runs (docs/PLAN.md
    /// tasks 140 and 265).
    #[serde(skip)]
    pending: Vec<Option<Arc<Pending>>>,
    /// Pending solves nothing holds any more, emptied of their factors and
    /// kept to be written over by the next solve's ([`Spare`]). Not state.
    #[serde(skip)]
    spare: KeptSpare,
}

crate::clone_fields!(Readiness {
    edf,
    support,
    systems,
    system_of,
    pending,
    spare
});

/// The pending solves a model has done with, each an `Arc` nothing else
/// holds, its factor moved to the working space and its lists empty but for
/// their capacity: a solve made one afresh at every solve, an allocation
/// for the `Arc` and one for each of its lists. Not state: kept in a
/// [`crate::window::Kept`], so a copy holds none.
#[derive(Default)]
struct Spare(Vec<Arc<Pending>>);

impl Spare {
    /// The most a model keeps: a pending solve's lists are a column's long.
    const KEPT: usize = 64;

    /// `old`, a pending solve its slot is done with: its factor, where
    /// nothing else holds it, and the `Arc` kept to be written over. A solve
    /// another slot still holds is left to that slot.
    fn take_factor(&mut self, mut old: Arc<Pending>) -> Option<SpdFactor> {
        let p = Arc::get_mut(&mut old)?;
        let factor = std::mem::replace(&mut p.factor, SpdFactor::hollow());
        p.proj = None;
        p.shares = OnceLock::new();
        if self.0.len() < Self::KEPT {
            self.0.push(old);
        }
        Some(factor)
    }

    /// A pending solve of these parts, written over a kept one where there
    /// is one: [`Pending`] as the solve built it, to the bit.
    #[allow(clippy::too_many_arguments)]
    fn pending(
        &mut self,
        factor: SpdFactor,
        lam: f64,
        lam_intercept: Option<f64>,
        lam_diag: impl Iterator<Item = f64>,
        to: impl Iterator<Item = Option<usize>>,
        edf0: f64,
        sup0: &[f64],
        proj: Option<Arc<ConstraintProj>>,
        cert: &mut Vec<f64>,
    ) -> Arc<Pending> {
        let mut arc = self.0.pop().unwrap_or_else(|| Arc::new(Pending::hollow()));
        let mut numbers = lam.is_finite()
            && lam_intercept.is_none_or(f64::is_finite)
            && factor.inverse_is_finite_in(cert);
        match Arc::get_mut(&mut arc) {
            Some(p) => {
                p.factor = factor;
                p.lam = lam;
                p.lam_intercept = lam_intercept;
                p.lam_diag.clear();
                p.lam_diag.extend(lam_diag);
                numbers &= p.lam_diag.iter().all(|v| v.is_finite());
                p.to.clear();
                p.to.extend(to);
                p.edf0 = edf0;
                p.sup0.clear();
                p.sup0.extend_from_slice(sup0);
                p.proj = proj;
                p.numbers = numbers;
                p.shares = OnceLock::new();
                arc
            }
            // Kept unique, so not reached: made afresh all the same.
            None => {
                let diag: Vec<f64> = lam_diag.collect();
                numbers &= diag.iter().all(|v| v.is_finite());
                Arc::new(Pending {
                    factor,
                    lam,
                    lam_intercept,
                    lam_diag: diag,
                    to: to.collect(),
                    edf0,
                    sup0: sup0.to_vec(),
                    proj,
                    numbers,
                    shares: OnceLock::new(),
                })
            }
        }
    }
}

/// One solve's shares, taken when something reads them (docs/PLAN.md task
/// 140). `A⁻¹`'s diagonal is `O(k³)` and a solve runs every few rows:
/// taken at every solve, it cost `ewridge` up to 21% of its throughput at
/// `k = 20` and 46% at `k = 50` (docs/records/PERFORMANCE-LOG.md §29). Something reads
/// it far less often: a `coef` row, by default one per group per chunk,
/// and the noise gate only while its bound cannot decide. The arithmetic is
/// the solve's, in its order, so the shares are the same bits whenever they
/// are taken.
#[derive(Debug)]
struct Pending {
    factor: SpdFactor,
    /// The penalty on the diagonal plus the jitter the factor needed.
    lam: f64,
    /// Distinct diagonal penalty for slot 0 when `ridge_scale` is true and
    /// `prior_include_intercept` is false.
    lam_intercept: Option<f64>,
    /// Per-column diagonal penalties plus jitter when non-uniform across
    /// columns (`ridge_relative` with an unstandardized dynamic prior); empty
    /// otherwise.
    lam_diag: Vec<f64>,
    /// Per kept column, in the factor's order: the accumulator slot its
    /// share goes to, or `None` for an intercept, which is not a share.
    to: Vec<Option<usize>>,
    /// The degrees of freedom before any share: 1 for an eliminated
    /// intercept.
    edf0: f64,
    /// `support` before any share: NaN outside the combo and in the
    /// intercept, 0 for a column the standardiser dropped.
    sup0: Vec<f64>,
    /// Linear-constraint projection for constrained `edf` and `support_coef`.
    proj: Option<Arc<ConstraintProj>>,
    /// Every share is sure to be a number: `lam` is finite and so is `A⁻¹`'s
    /// diagonal ([`SpdFactor::inverse_is_finite`]). A share can be NaN --
    /// no ridge and an inverse that overflowed make `1 − 0·∞` -- and then
    /// the exact ratio is infinite, which the bound would not say.
    numbers: bool,
    shares: OnceLock<(f64, Vec<f64>)>,
}

impl Pending {
    /// A pending solve with no factor and no lists, for [`Spare`] to write
    /// over.
    fn hollow() -> Self {
        Self {
            factor: SpdFactor::hollow(),
            lam: 0.0,
            lam_intercept: None,
            lam_diag: Vec::new(),
            to: Vec::new(),
            edf0: 0.0,
            sup0: Vec::new(),
            proj: None,
            numbers: false,
            shares: OnceLock::new(),
        }
    }

    /// The effective degrees of freedom and every coefficient's data share,
    /// computed on the first read.
    fn shares(&self) -> &(f64, Vec<f64>) {
        self.shares.get_or_init(|| {
            if let Some(proj) = &self.proj {
                let d = self.to.len();
                let q = proj.n_constraints();
                let inv_c = proj.projected_inverse_diagonal_spd(&self.factor);
                let p_diag = proj.oblique_proj_diag();
                let mut sup = self.sup0.clone();
                for (i2, to) in self.to.iter().enumerate() {
                    let lam_i = self.lam_diag.get(i2).copied().unwrap_or_else(|| {
                        if i2 == 0 {
                            self.lam_intercept.unwrap_or(self.lam)
                        } else {
                            self.lam
                        }
                    });
                    let share = (1.0 - p_diag[i2] - lam_i * inv_c[i2]).clamp(0.0, 1.0);
                    if let Some(zi) = *to {
                        sup[zi] = share;
                    }
                }
                let free = d.saturating_sub(q) as f64;
                let pen_trace = if !self.lam_diag.is_empty() {
                    self.lam_diag
                        .iter()
                        .zip(&inv_c)
                        .map(|(l, v)| l * v)
                        .sum::<f64>()
                } else {
                    match self.lam_intercept {
                        Some(l0) if !inv_c.is_empty() => {
                            l0 * inv_c[0] + self.lam * inv_c[1..].iter().sum::<f64>()
                        }
                        _ => self.lam * inv_c.iter().sum::<f64>(),
                    }
                };
                let edf = self.edf0 + (free - pen_trace).clamp(0.0, free);
                return (edf, sup);
            }
            self.shares_of(&self.inverse_diagonal())
        })
    }

    /// `A⁻¹`'s diagonal, which the shares are read from. A system of
    /// [`WIDE_SHARES`] columns or more whose inverse is sure to be numbers
    /// reads it as the squared norms of `L⁻¹`'s columns
    /// ([`SpdFactor::inverse_diagonal_columns`]), a sixth of the work and no
    /// farther from the exact diagonal; every other system as it always has,
    /// to the bit, an inverse that may overflow among them, so that where a
    /// share is not a number is the same.
    fn inverse_diagonal(&self) -> Vec<f64> {
        let k = self.to.len();
        if self.numbers && k >= WIDE_SHARES {
            self.factor.inverse_diagonal_columns()
        } else {
            self.factor.inverse_diagonal(k)
        }
    }

    /// The effective degrees of freedom and the shares from `inv`, `A⁻¹`'s
    /// diagonal: `1 − λ_i (A⁻¹)_ii` a column, held to `[0, 1]`, and their
    /// sum over `edf0`.
    fn shares_of(&self, inv: &[f64]) -> (f64, Vec<f64>) {
        let mut edf = self.edf0;
        let mut sup = self.sup0.clone();
        for (i2, to) in self.to.iter().enumerate() {
            let lam_i = self.lam_at(i2);
            let share = (1.0 - lam_i * inv[i2]).clamp(0.0, 1.0);
            edf += share;
            if let Some(zi) = *to {
                sup[zi] = share;
            }
        }
        (edf, sup)
    }

    /// Column `i2`'s penalty, the factor's jitter included.
    fn lam_at(&self, i2: usize) -> f64 {
        self.lam_diag.get(i2).copied().unwrap_or_else(|| {
            if i2 == 0 {
                self.lam_intercept.unwrap_or(self.lam)
            } else {
                self.lam
            }
        })
    }

    /// Above or at the `edf` the shares would give, without taking them,
    /// where they are sure to be numbers: each is then in `[0, 1]`, and
    /// adding numbers no larger rounds to nothing larger, so `edf0 + k`
    /// bounds the computed sum too. `None` where a share might be NaN.
    fn edf_bound(&self) -> Option<f64> {
        let q = self.proj.as_ref().map_or(0, |p| p.n_constraints());
        self.numbers
            .then_some(self.edf0 + self.to.len().saturating_sub(q) as f64)
    }
}

impl Readiness {
    /// Slot `s`'s effective degrees of freedom.
    fn edf_at(&self, s: usize) -> f64 {
        match self.pending.get(s) {
            Some(Some(p)) => p.shares().0,
            _ => self.edf[s],
        }
    }

    /// Slot `s`'s data shares, `k_total` long.
    fn support_at(&self, s: usize) -> &[f64] {
        match self.pending.get(s) {
            Some(Some(p)) => &p.shares().1,
            _ => &self.support[s],
        }
    }

    /// A bound on slot `s`'s `edf` when its shares have not been taken yet
    /// and are sure to be numbers; `None` when the exact value costs
    /// nothing more to read, or a bound could not stand in for it.
    fn edf_bound_at(&self, s: usize) -> Option<f64> {
        match self.pending.get(s) {
            Some(Some(p)) if p.shares.get().is_none() => p.edf_bound(),
            _ => None,
        }
    }

    fn has_pending(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }

    /// Slot `s` has no fit, so no shares and no system: what a combo
    /// skipped for no weight (review 2026-10-05, CA6), an empty window
    /// (review round 4, CA1) and a target with no row (CC1) leave.
    fn clear(&mut self, s: usize, work: &mut FactorWork) {
        self.edf[s] = f64::NAN;
        self.support[s].fill(f64::NAN);
        self.set_pending(s, None, work);
        self.system_of[s] = usize::MAX;
    }

    /// Slot `s`'s pending solve becomes `p`. The factor the one it replaces
    /// waited on, once no other slot holds it, is kept in `work` for a
    /// later solve to write over.
    fn set_pending(&mut self, s: usize, p: Option<Arc<Pending>>, work: &mut FactorWork) {
        if let Some(old) = std::mem::replace(&mut self.pending[s], p)
            && let Some(factor) = self.spare.get().take_factor(old)
        {
            work.give(factor);
        }
    }

    /// Take every pending solve's shares into the stored ones and drop the
    /// factors they were read from.
    fn settle(&mut self) {
        for (s, slot) in self.pending.iter_mut().enumerate() {
            if let Some(p) = slot.take() {
                let (edf, sup) = p.shares();
                self.edf[s] = *edf;
                self.support[s].clone_from(sup);
                // The factor is dropped: a stream at rest holds none. The
                // `Arc` and its lists are kept for the next solve's.
                drop(self.spare.get().take_factor(p));
            }
        }
    }

    /// A copy with every pending solve's shares taken: what the state holds.
    fn settled(&self) -> Self {
        let mut r = self.clone();
        r.settle();
        r
    }
}

/// `Readiness` as the state carries it: every pending solve's shares taken,
/// so a save writes the values a read would give, whenever it comes.
fn serialize_settled<S: serde::Serializer>(r: &Readiness, s: S) -> Result<S::Ok, S::Error> {
    if r.has_pending() {
        r.settled().serialize(s)
    } else {
        r.serialize(s)
    }
}

/// Two floats are the same value when their bits are: the intercept's share
/// is NaN by definition, and `NaN != NaN` would make a model unequal to its
/// own clone.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl PartialEq for Readiness {
    /// On the values a read gives: a pending solve's shares, not the stale
    /// ones stored beneath them.
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (settled_view(self), settled_view(other));
        same_bits(&a.edf, &b.edf)
            && a.support.len() == b.support.len()
            && a.support
                .iter()
                .zip(&b.support)
                .all(|(x, y)| same_bits(x, y))
            && a.systems == b.systems
            && a.system_of == b.system_of
    }
}

/// A `Readiness` as its values stand, borrowed where nothing is pending.
fn settled_view(r: &Readiness) -> Cow<'_, Readiness> {
    if r.has_pending() {
        Cow::Owned(r.settled())
    } else {
        Cow::Borrowed(r)
    }
}

/// The kept factors, one per entry of `Readiness::systems`. Not state: a
/// deterministic function of the systems, rebuilt on load, and no part of
/// what two models are compared on.
///
/// Beside them, the solves' working space ([`FactorWork`]): faer's scratch,
/// and the factors the solves have done with -- a pending solve's that the
/// next solve of its slots replaced, a kept one the next replaced -- each
/// written over by a later factorization of its order. A solve made a
/// factor's matrix and faer's scratch afresh and dropped them a solve
/// later, at every solve (task 301). A factor is [`SpdFactor::of`]'s, to
/// the bit. The working space is shown by no `Debug` (a state's digest
/// reads the model's), a copy holds none, and
/// [`EwRidge::settle_readiness`] drops its factors with the pending ones,
/// keeping the scratch. Boxed,
/// and made at the first solve: held inline it made every model the
/// working space's size larger, solving or not.
#[derive(Default)]
struct KeptFactors {
    kept: Vec<Option<SpdFactor>>,
    projs: Vec<Option<Arc<ConstraintProj>>>,
}

impl Clone for KeptFactors {
    fn clone(&self) -> Self {
        Self {
            kept: self.kept.clone(),
            projs: self.projs.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.kept.clone_from(&source.kept);
        self.projs.clone_from(&source.projs);
    }
}

#[derive(Default)]
struct Factors {
    kept: Option<Box<KeptFactors>>,
    work: Option<Box<FactorWork>>,
}

impl Factors {
    /// The factors kept in `shell`'s box where there is one, so a solve
    /// that keeps them allocates no box of its own.
    fn from_parts(
        shell: Option<Box<KeptFactors>>,
        kept: Vec<Option<SpdFactor>>,
        projs: Vec<Option<Arc<ConstraintProj>>>,
        work: Option<Box<FactorWork>>,
    ) -> Self {
        let kept = if kept.is_empty() && projs.is_empty() {
            None
        } else if let Some(mut kf) = shell {
            kf.kept = kept;
            kf.projs = projs;
            Some(kf)
        } else {
            Some(Box::new(KeptFactors { kept, projs }))
        };
        Self { kept, work }
    }

    #[inline]
    fn clear_kept(&mut self) {
        self.kept = None;
    }

    #[inline]
    fn kept_slice(&self) -> &[Option<SpdFactor>] {
        self.kept.as_deref().map_or(&[], |k| k.kept.as_slice())
    }
}

/// The factors; the working space is not copied.
impl Clone for Factors {
    fn clone(&self) -> Self {
        Self {
            kept: self.kept.clone(),
            work: None,
        }
    }

    /// The factors cloned into the destination's; its working space kept.
    fn clone_from(&mut self, source: &Self) {
        match (&mut self.kept, source.kept.as_deref()) {
            (Some(dst), Some(src)) => (**dst).clone_from(src),
            (dst, Some(src)) => *dst = Some(Box::new(src.clone())),
            (dst, None) => *dst = None,
        }
    }
}

/// The factors, as `derive(Debug)` wrote them when they were held alone:
/// the working space is not shown.
impl std::fmt::Debug for Factors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Factors").field(&self.kept_slice()).finish()
    }
}

impl PartialEq for Factors {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Kish's size behind each Gram ([`EwRidge::gram_kish`]): the window's, a
/// list the window's subtraction makes, or the live accumulators', read
/// where they stand.
enum GramKish<'a> {
    Window(Vec<Option<f64>>),
    Live(&'a [EwCov]),
}

impl GramKish<'_> {
    /// Gram `g`'s size; `None` for a Gram with no weight, or no Kish sum.
    #[inline]
    fn of(&self, g: usize) -> Option<f64> {
        match self {
            Self::Window(sizes) => sizes.get(g).copied().flatten(),
            Self::Live(grams) => grams.get(g).and_then(EwCov::n_kish),
        }
    }
}

/// `s.fill(NaN)`, a slot at a time for the one to four slots a row's
/// predictions usually take: on macOS, `fill` of a pattern wider than a
/// byte is a call to the C library's `memset_pattern16`, whatever the
/// length, and that call was 3% of `ewridge`'s row at five features (task
/// 583). The same writes, so the same bits.
#[inline(always)]
fn fill_nan(s: &mut [f64]) {
    const N: f64 = f64::NAN;
    match s {
        [] => {}
        [a] => *a = N,
        [a, b] => (*a, *b) = (N, N),
        [a, b, c] => (*a, *b, *c) = (N, N, N),
        [a, b, c, d] => (*a, *b, *c, *d) = (N, N, N, N),
        _ => s.fill(N),
    }
}

impl EwRidge {
    /// [`OnlineModel::predict`], into the caller's buffer: what `step`
    /// reports, read before the row (task 270, M-4).
    #[inline]
    fn predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        self.predict_with_prior_into(x, d_clock, None, out);
    }

    /// [`Self::predict_into`] with an optional explicit cold-start prior
    /// slice (`n_targets * k_total`, for `&self` scoring with `prior_from`).
    #[inline]
    pub fn predict_with_prior_into(
        &self,
        x: &[f64],
        d_clock: f64,
        prior_pre: Option<&[f64]>,
        out: &mut Step,
    ) {
        self.predict_at_floor_into(x, d_clock, self.cfg.min_weight, prior_pre, out);
    }

    /// [`Self::predict_with_prior_into`] at an explicit `min_weight` floor,
    /// avoiding temporary mutation of the shared [`EwRidgeCfg`].
    fn predict_at_floor_into(
        &self,
        x: &[f64],
        d_clock: f64,
        min_weight: f64,
        prior_pre: Option<&[f64]>,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            *out = refused;
            return;
        }
        self.predict_checked_at_floor_into(x, min_weight, prior_pre, out);
    }

    #[inline]
    fn predict_checked_at_floor_into(
        &self,
        x: &[f64],
        min_weight: f64,
        prior_pre: Option<&[f64]>,
        out: &mut Step,
    ) {
        let cfg = &*self.cfg;
        debug_assert_eq!(x.len(), cfg.n_features);
        let (m, nc, k_total) = (cfg.n_targets, cfg.n_combos(), cfg.k_total());
        let weights = self.window_weights();
        let (n_eff, wj) = match weights.as_ref() {
            Some((w, wj)) => (*w, wj.as_slice()),
            None => (self.acc.cross.w, self.acc.wj.as_slice()),
        };
        let pred = &mut out.pred;
        if n_eff >= min_weight
            && cfg.prior_weight.is_none()
            && let Some(beta) = &self.beta
        {
            if pred.len() != m * nc {
                pred.resize(m * nc, f64::NAN);
            }
            let fit_intercept = cfg.fit_intercept;
            for j in 0..m {
                if wj[j] > 0.0 {
                    for c in 0..nc {
                        pred[j * nc + c] = dot_aug(&beta[j * nc + c], x, fit_intercept);
                    }
                } else {
                    pred[j * nc..(j + 1) * nc].fill(f64::NAN);
                }
            }
        } else {
            if pred.len() != m * nc {
                pred.clear();
                pred.resize(m * nc, f64::NAN);
            } else {
                fill_nan(pred);
            }
            if n_eff >= min_weight && cfg.prior_weight.is_some() {
                self.predict_with_cold_prior(x, prior_pre, wj, m, nc, k_total, pred);
            }
        }
        out.n_eff = n_eff;
        // The identification rule (on under a `window_size` alone) and the
        // evidence's extra, behind one test, their work out of line: a fit
        // with neither pays the test alone.
        if self.identify_limit.is_some() || self.evidence.is_some() {
            self.predict_rules_into(x, wj, n_eff, min_weight, out);
        } else {
            out.extra = None;
        }
    }

    /// [`Self::predict_at_floor_into`]'s tail under the identification
    /// rule or the evidence: the rule withholds the slots it does not
    /// serve, and the evidence writes its extra.
    #[inline(never)]
    fn predict_rules_into(
        &self,
        x: &[f64],
        wj: &[f64],
        n_eff: f64,
        min_weight: f64,
        out: &mut Step,
    ) {
        if let Some(limit) = self.identify_limit
            && self.beta.is_some()
            && limit.is_finite()
        {
            self.withhold_unidentified(x, limit, out);
        }
        out.extra = if self.evidence.is_some() {
            let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
            Some(self.predict_evidence_extra(x, wj, n_eff, min_weight, m, nc, &out.pred))
        } else {
            None
        };
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn predict_with_cold_prior(
        &self,
        x: &[f64],
        prior_pre: Option<&[f64]>,
        wj: &[f64],
        m: usize,
        nc: usize,
        k_total: usize,
        pred: &mut [f64],
    ) {
        let mut cold_buf = Vec::new();
        for j in 0..m {
            if wj[j] > 0.0 {
                if let Some(beta) = &self.beta {
                    for c in 0..nc {
                        pred[j * nc + c] = dot_aug(&beta[j * nc + c], x, self.cfg.fit_intercept);
                    }
                }
            } else if let Some(bp) = self.cold_prior_for(prior_pre, j) {
                cold_buf.resize(k_total, 0.0);
                if self.cold_start_beta(bp, &mut cold_buf) {
                    let p = dot_aug(&cold_buf, x, self.cfg.fit_intercept);
                    for c in 0..nc {
                        pred[j * nc + c] = p;
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn predict_evidence_extra(
        &self,
        x: &[f64],
        wj: &[f64],
        n_eff: f64,
        min_weight: f64,
        m: usize,
        nc: usize,
        pred: &[f64],
    ) -> crate::Extra {
        let ev = self.evidence.as_ref().expect("checked above");
        let mut pred_std = vec![f64::NAN; m * nc];
        if n_eff >= min_weight && self.beta.is_some() {
            for (j, &w_j) in wj.iter().enumerate().take(m) {
                if w_j > 0.0 {
                    for c in 0..nc {
                        let slot = j * nc + c;
                        if pred[slot].is_finite()
                            && let Some(es) = ev.slots.get(slot).and_then(Option::as_ref)
                        {
                            pred_std[slot] = es.pred_std(|zi| self.z_at(x, zi));
                        }
                    }
                }
            }
        }
        crate::Extra::EwRidge { pred_std }
    }

    /// [`OnlineModel::row_error_inflation_into`] with an optional explicit
    /// cold-start prior slice (`n_targets * k_total`).
    pub fn row_error_inflation_with_prior_into(
        &self,
        x: &[f64],
        _d_clock: f64,
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
    ) -> bool {
        if self.cfg.constraint.is_some() {
            out.clear();
            return false;
        }
        let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
        out.clear();
        out.resize(m * nc, f64::INFINITY);
        let weights = self.window_weights();
        let (n_eff, wj) = match weights.as_ref() {
            Some((w, wj)) => (*w, wj.as_slice()),
            None => (self.acc.cross.w, self.acc.wj.as_slice()),
        };
        if n_eff < self.cfg.min_weight {
            return true;
        }
        if let Some(tau) = self.cfg.prior_weight
            && self.cold_start_identified()
        {
            for j in 0..m {
                if wj[j] <= 0.0 && self.cold_prior_for(prior_pre, j).is_some() {
                    // A child with no weight predicts from the prior alone,
                    // `β ~ N(β_parent, σ²/τ)` in the fit's coordinates, so
                    // its predictive variance over the noise is `1 +
                    // z̃'z̃/τ`: the row `[1, x]` unstandardized, the level
                    // alone standardized, where the child has no scale yet.
                    // It is the limit of the row's inflation as the child's
                    // weight falls to 0; 1 reported a weak prior as exact.
                    let p = if x.iter().all(|v| v.is_finite()) {
                        let level = if self.cfg.fit_intercept { 1.0 } else { 0.0 };
                        let row = if self.cfg.standardize {
                            level
                        } else {
                            level + x.iter().map(|v| v * v).sum::<f64>()
                        };
                        (1.0 + row / tau).sqrt()
                    } else {
                        f64::NAN
                    };
                    for c in 0..nc {
                        out[j * nc + c] = p;
                    }
                }
            }
        }
        if self.beta.is_none() || self.ready.system_of.len() != m * nc {
            return true;
        }
        crate::scratch::lend(&INFLUENCE_BUFS, |b| {
            self.row_inflation_slots(x, m, nc, out, b, f64::NEG_INFINITY);
        });
        true
    }

    /// The slots' `sqrt(1 + h)` of [`Self::row_error_inflation_with_prior_into`],
    /// in the lists `b` holds between rows: exact wherever it could reach
    /// `limit`, and below it some value below it, where the identification
    /// rule's screen clears the row ([`Self::identify_form`]). A row off a
    /// column the standardiser dropped as constant reads infinite.
    fn row_inflation_slots(
        &self,
        x: &[f64],
        m: usize,
        nc: usize,
        out: &mut [f64],
        b: &mut InfluenceBufs,
        limit: f64,
    ) {
        let InfluenceBufs {
            sizes,
            v,
            work,
            fw,
            kish,
            ..
        } = b;
        let means = self.error_sizes_kept(sizes, kish);
        if let Some(ev) = &self.evidence {
            for (j, size) in sizes.iter().enumerate().take(m) {
                let Some(n) = *size else {
                    continue;
                };
                if n <= 0.0 {
                    continue;
                }
                for c in 0..nc {
                    let slot = j * nc + c;
                    let Some(es) = ev.slots.get(slot).and_then(Option::as_ref) else {
                        continue;
                    };
                    let q = es.quad_form(|zi| self.z_at(x, zi));
                    let h = es.alpha * q + if es.centred { 1.0 / n } else { 0.0 };
                    out[slot] = (1.0 + h).sqrt();
                }
            }
            return;
        }
        for j in 0..m {
            let Some(n) = sizes[j] else {
                continue;
            };
            let own = means.as_ref().map(|mj| &mj[j]);
            if n <= 0.0 {
                continue;
            }
            for c in 0..nc {
                let slot = j * nc + c;
                if self.slot_ill(slot) {
                    out[slot] = f64::NAN;
                    continue;
                }
                let Some((sys, factor, proj)) = self.kept_system(slot) else {
                    continue;
                };
                if self.off_flat(sys, x) {
                    continue;
                }
                let int_term = self.row_coords(sys, x, own, v);
                let q = factor.map_or(0.0, |factor| {
                    Self::identify_form(sys, factor, proj, v, work, fw, n, int_term, limit)
                });
                let h = (q + int_term) / n;
                out[slot] = (1.0 + h).sqrt();
            }
        }
    }
}

impl EwRidge {
    #[cold]
    #[inline(never)]
    fn commit_step_priors(&mut self) {
        let post = self.step_prior.0.as_deref_mut().and_then(|p| {
            p.has_pre = false;
            p.pre.clear();
            if p.has_post {
                p.has_post = false;
                Some(std::mem::take(&mut p.post))
            } else {
                p.post.clear();
                None
            }
        });
        if let Some(mut post) = post {
            self.set_dynamic_prior_flat(Some(&post));
            post.clear();
            if let Some(p) = self.step_prior.0.as_deref_mut() {
                p.post = post;
            }
        }
    }
}

impl OnlineModel for EwRidge {
    fn unsolved_fit_bytes(&self) -> u64 {
        EwRidge::unsolved_fit_bytes(self)
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): a fit solved past the condition at which a solve keeps a digit, which the next read reads.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.ill_conditioned() {
            crate::Reason::IllConditioned
        } else {
            crate::Reason::None
        }
    }

    fn set_solve_share(&mut self, share: Option<f64>) {
        if self.cfg.solve_share != share {
            Arc::make_mut(&mut self.cfg).solve_share = share;
        }
    }

    fn set_first_period_by_share(&mut self, on: bool) {
        self.first_period_by_share =
            on && crate::since::explicit_cadence(self.cfg.solve_share, self.cfg.solve_every);
    }

    fn solve_share(&self) -> Option<f64> {
        self.cfg.solve_share
    }

    fn set_inflation_form(&mut self, form: crate::InflationForm) {
        EwRidge::set_inflation_form(self, form);
    }

    fn spread_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        self.spread_eps_into(out)
    }

    fn support_kish(&self) -> Option<Vec<Option<f64>>> {
        Some(self.target_kish())
    }

    /// The window keys the row's snapshot by its stamp (task 175), and the
    /// solve cadence measures its clock by it (task 180).
    fn stamp_next(&mut self, stamp: crate::Stamp) {
        self.stamp_only(stamp);
        if !self.settle_held.0 {
            self.settle_at(stamp);
        }
    }

    /// On the row clock the solve cadence counts from a row before the
    /// first, as `max_rows_between_solves` does (task 278, D13).
    fn stamp_next_on_rows(&mut self, stamp: crate::Stamp) {
        self.stamp_only_on_rows(stamp);
        if !self.settle_held.0 {
            self.settle_at(stamp);
        }
    }

    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_budget(budget);
        }
    }

    /// Every Gram's, the slow twin's too: a block's merge under
    /// `gram_block_rows`, the per-row update otherwise.
    fn set_gram_threads(&mut self, threads: usize) {
        self.acc.set_threads(threads);
        if let Some(slow) = self.slow.as_mut() {
            slow.set_threads(threads);
        }
    }

    fn set_window_closed(&mut self, closed: crate::WindowClosed) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_closed(closed);
        }
    }

    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        self.win.as_ref().and_then(|win| win.snaps.over_budget())
    }

    /// The ring's shadow, its snapshots formed as the step forms them
    /// (docs/PLAN.md task 115 (d)).
    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        let win = self.win.as_ref()?;
        Some(crate::WindowShadow::new(win.clock, &win.snaps, || {
            self.next_snapshot()
        }))
    }

    fn window_bytes(&self) -> u64 {
        self.win.as_ref().map_or(0, |w| w.snaps.bytes() as u64)
    }

    fn window_could_refuse(&self, rows: usize) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| win.snaps.could_refuse(rows, || self.next_snapshot()))
    }
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        self.push_target_n_eff(out);
        true
    }

    /// `sqrt(1 + edf / (n_kish - edf - 1))` per slot (`sqrt(1 + edf /
    /// n_kish)` under [`crate::InflationForm::InSample`]): the last solve's
    /// effective degrees of freedom against Kish's sample size behind the
    /// Gram the target reads now, as it stands before the row
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.1). Infinite before the first solve and where the Gram has no
    /// weight; NaN where the fit is withheld as too ill-conditioned to carry
    /// a digit ([`EwRidge::ill_conditioned`]), which has no estimation
    /// variance to read.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        // A bounded fit reads the unbounded fit's on the same moments,
        // which its solve records and which bounds its own (review 584,
        // M10-7).
        self.inflation_into(out, f64::NEG_INFINITY)
    }

    /// The gate needs only which side of `limit` a slot is on, so where a
    /// solve's shares have not been taken and the `edf` bound already puts
    /// the ratio below it, the bound stands in and the `O(k³)` read waits
    /// (docs/PLAN.md task 140).
    /// Under the identification rule the row's own `sqrt(1 + h(x))` is read
    /// beside the average, each slot the larger, so a row off the span its
    /// rows leave open is withheld by the gate as well as by the model
    /// (PLAN 538 Q6; [`EwRidge::set_identify_limit`]).
    fn error_inflation_gate_into(
        &self,
        x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        let read = self.inflation_into(out, limit);
        // The rule's test inline, its read out of line: a fit without it
        // (every one without a `window_size`) makes no call.
        if read && self.identify_limit.is_some() {
            self.fold_row_gate(x, out, limit);
        }
        read
    }

    /// `sqrt(1 + h(x))` per slot, `h(x)` the row's leverage against the
    /// factor its fit came from over Kish's sample size: for a centred
    /// system the mean's own `1` plus the centred, scaled row's quadratic
    /// form; for a raw one the row's form alone, scaled back to the
    /// mean-form Gram's units under `ridge_scale`. A system that kept no
    /// column has an empty form: the intercept alone reads `sqrt(1 + 1 /
    /// n_kish)`, the summary's value at `edf = 1`, and the zero fit through
    /// the origin reads 1 (task 218). Infinite before the first solve, and
    /// where no system was kept ([`EwRidge::set_keep_factor`]); NaN where a
    /// feature the system kept is not a number, whose form is NaN, not the
    /// 0 the form's clamp once made of it (task 181). Read for output only:
    /// nothing here reaches the state.
    fn row_error_inflation_into(&self, x: &[f64], d_clock: f64, out: &mut Vec<f64>) -> bool {
        self.row_error_inflation_with_prior_into(x, d_clock, None, out)
    }

    fn row_gram_leverage_into(
        &self,
        x: &[f64],
        d_clock: f64,
        need_vec: bool,
        h_unit: &mut Vec<f64>,
        g_inv_x: &mut Vec<f64>,
        diag_g_inv: &mut Vec<f64>,
    ) -> bool {
        crate::scratch::lend(&INFLUENCE_BUFS, |bufs| {
            let InfluenceBufs {
                sizes,
                wj,
                v,
                u,
                qv,
                work,
                ..
            } = bufs;
            let (m, nc, k) = (self.cfg.n_targets, self.cfg.n_combos(), self.cfg.k_total());
            let n_slots = m * nc;
            h_unit.clear();
            h_unit.resize(n_slots, f64::NAN);
            if need_vec {
                g_inv_x.clear();
                g_inv_x.resize(n_slots * k, f64::NAN);
                diag_g_inv.clear();
                diag_g_inv.resize(n_slots * k, f64::NAN);
            }
            let lam = self.cfg.decay.factor(d_clock);
            if self.n_eff() < self.cfg.min_weight || !(lam > 0.0 && lam.is_finite()) {
                return true;
            }
            self.target_n_eff_into(wj);
            let write = |read: prior::PriorRead,
                         slot: usize,
                         h_unit: &mut Vec<f64>,
                         g_inv_x: &mut Vec<f64>,
                         diag_g_inv: &mut Vec<f64>| {
                h_unit[slot] = read.h;
                if let Some((gx, dg)) = read.vecs {
                    g_inv_x[slot * k..(slot + 1) * k].copy_from_slice(&gx);
                    diag_g_inv[slot * k..(slot + 1) * k].copy_from_slice(&dg);
                }
            };
            // A target with no weight predicts from the prior alone, which is
            // then the whole of the fit the row enters.
            if let Some(tau) = self.cfg.prior_weight
                && self.cold_start_identified()
            {
                for j in 0..m {
                    if wj.get(j).is_some_and(|&w| w <= 0.0)
                        && self.cold_prior_for(None, j).is_some()
                    {
                        for c in 0..nc {
                            if let Some(read) = self.prior_cold_read(x, tau, need_vec) {
                                write(read, j * nc + c, h_unit, g_inv_x, diag_g_inv);
                            }
                        }
                    }
                }
            }
            if self.beta.is_none() || self.ready.system_of.len() != n_slots {
                return true;
            }
            let means = self.error_sizes_into(sizes);
            for j in 0..m {
                let w_j = wj.get(j).copied().unwrap_or(0.0);
                let w_dec = lam * w_j;
                if !(w_dec > 0.0 && w_dec.is_finite()) {
                    continue;
                }
                let own = means.as_ref().map(|mj| &mj[j]);
                let tau = self.solved_prior_weight(j);
                for c in 0..nc {
                    let slot = j * nc + c;
                    if self.slot_ill(slot) {
                        continue;
                    }
                    let Some((sys, factor, proj)) = self.kept_system(slot) else {
                        continue;
                    };
                    // Under a prior the row's step decays the data and not the
                    // prior: the kept system, both together, is read anew.
                    if let Some(tau) = tau {
                        if let Some(read) = self.prior_gram_read(sys, x, own, w_dec, tau, need_vec)
                        {
                            write(read, slot, h_unit, g_inv_x, diag_g_inv);
                        }
                        continue;
                    }
                    let kk = sys.z.len();
                    // The row's coordinates and the intercept's term, as every
                    // reader of a row's influence forms them; under an equality
                    // constraint each form, solve and diagonal is the projected
                    // system's, `H_c⁻¹`, whose fit the row moves.
                    let int_term = self.row_coords(sys, x, own, v);
                    if !need_vec {
                        let q = factor.map_or(0.0, |f| {
                            let form = match proj {
                                Some(p) => p.projected_quad_spd(f, v),
                                None => f.quad_form(v, work),
                            };
                            form * sys.scale
                        });
                        h_unit[slot] = (q + int_term) / w_dec;
                        continue;
                    }
                    let slot_off = slot * k;
                    let q_vec: Option<&[f64]> = match factor {
                        Some(f) => {
                            match proj {
                                Some(p) => *qv = p.projected_solve_spd(f, v),
                                None => f.solve_into(v, kk, 1, work, qv),
                            }
                            Some(&qv[..])
                        }
                        None => None,
                    };
                    let q = q_vec.map_or(0.0, |qv| {
                        v.iter().zip(qv).map(|(a, b)| a * b).sum::<f64>() * sys.scale
                    });
                    h_unit[slot] = (q + int_term) / w_dec;
                    if let Some(qv) = q_vec {
                        for (i2, &zi) in sys.z.iter().enumerate() {
                            g_inv_x[slot_off + zi] = sys.scale * qv[i2] / (w_dec * sys.s[i2]);
                        }
                    }
                    if let Some(factor) = factor {
                        // Read once a solve: the system, its factor and its
                        // projection change together, at the solve, which
                        // empties the cache.
                        let inv: &[f64] = sys.inv_diag.0.get_or_init(|| match proj {
                            Some(p) => p.projected_inverse_diagonal_spd_fixed(factor),
                            None => factor.inverse_diagonal(kk),
                        });
                        for (i2, &zi) in sys.z.iter().enumerate() {
                            diag_g_inv[slot_off + zi] =
                                sys.scale * inv[i2] / (w_dec * sys.s[i2] * sys.s[i2]);
                        }
                    }
                    if sys.centred {
                        self.centre_coords_into(sys, own, u);
                        let mut sum_mu = 0.0;
                        if let Some(qv) = q_vec {
                            for (i2, &ui) in u.iter().enumerate() {
                                sum_mu += ui * sys.scale * qv[i2];
                            }
                        }
                        g_inv_x[slot_off] = (int_term - sum_mu) / w_dec;
                        let qu = factor.map_or(0.0, |f| {
                            let form = match proj {
                                Some(p) => p.projected_quad_spd(f, u),
                                None => f.quad_form(u, work),
                            };
                            form * sys.scale
                        });
                        diag_g_inv[slot_off] = (int_term + qu) / w_dec;
                    }
                }
            }
            true
        })
    }

    /// Per slot, each coefficient's variance over the noise in `coef`'s
    /// units: `T M Tᵀ`'s diagonal with `M = scale · A⁻¹ / n_kish` in the
    /// kept system's coordinates (docs/WARMUP-AND-CONVERGENCE.md §7.1;
    /// docs/PLAN.md task 116, F), read against the factor the fit came from
    /// and Kish's size as it stands. `M` is `h(x)`'s matrix, `h(x) = x' M x`:
    /// a slope `zᵢ`'s is `M_ii / sᵢ²`; a centred system's intercept,
    /// `β₀ = ȳ − Σ (mᵢ / sᵢ) solᵢ`, adds the mean's own `1 / n_kish` to the
    /// slopes' share through `u = m / s`, `(1 + scale · u' A⁻¹ u) / n_kish`,
    /// which is `h` at the features' origin: `1 / n_kish` where the system
    /// kept no column, the intercept alone (task 218). It ignores the
    /// ridge's sandwich, `A⁻¹ G A⁻¹ ≤ A⁻¹`, so it errs large under a ridge.
    /// NaN outside the slot's feature set and for a column the standardiser
    /// dropped, whose coefficient no data estimates. `None` unless the
    /// systems are kept ([`EwRidge::set_keep_factor`]), and before the first
    /// solve.
    fn bread_penalty_into(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        self.bread_penalty(slot, w, out)
    }

    fn coef_variance(&self) -> Option<crate::CoefVariance> {
        if self.cfg.constraint.is_some() {
            return None;
        }
        if let Some(ev) = &self.evidence {
            self.beta.as_ref()?;
            let (m, nc, k) = (self.cfg.n_targets, self.cfg.n_combos(), self.cfg.k_total());
            let (sizes, _) = self.error_sizes();
            let mut out = vec![vec![f64::NAN; k]; m * nc];
            for (j, size) in sizes.iter().enumerate().take(m) {
                let Some(n) = *size else {
                    continue;
                };
                if n.is_nan() || n <= 0.0 {
                    continue;
                }
                for c in 0..nc {
                    let slot = j * nc + c;
                    let Some(es) = ev.slots.get(slot).and_then(Option::as_ref) else {
                        continue;
                    };
                    // No noise estimate, no variance (`EvidenceSlot::alpha`).
                    if es.alpha.is_nan() {
                        continue;
                    }
                    let kk = es.z.len();
                    let v = &mut out[slot];
                    for (a, (&zi, &s)) in es.z.iter().zip(&es.s).enumerate() {
                        v[zi] = es.sigma.get(kk, a, a) / (s * s);
                    }
                    if es.centred {
                        let u0: Vec<f64> =
                            es.mean.iter().zip(&es.s).map(|(&mu, &s)| mu / s).collect();
                        let q = es.quad_vec(&u0);
                        v[0] = 1.0 / (es.alpha * n) + q;
                    }
                }
            }
            return Some(crate::CoefVariance::Absolute(out));
        }
        if !self.keep_factor {
            return None;
        }
        self.beta.as_ref()?;
        let (m, nc, k) = (self.cfg.n_targets, self.cfg.n_combos(), self.cfg.k_total());
        if self.ready.system_of.len() != m * nc {
            return None;
        }
        let (sizes, means) = self.error_sizes();
        let mut out = vec![vec![f64::NAN; k]; m * nc];
        for j in 0..m {
            let Some(n) = sizes[j] else {
                continue;
            };
            let own = means.as_ref().map(|mj| &mj[j]);
            if n.is_nan() || n <= 0.0 {
                continue;
            }
            for c in 0..nc {
                let slot = j * nc + c;
                let Some((sys, factor, proj)) = self.kept_system(slot) else {
                    continue;
                };
                let kk = sys.z.len();
                let v = &mut out[slot];
                if let Some(factor) = factor {
                    let inv = match proj {
                        Some(p) => p.projected_inverse_diagonal_spd(factor),
                        None => factor.inverse_diagonal(kk),
                    };
                    for (i2, &zi) in sys.z.iter().enumerate() {
                        v[zi] = sys.scale * inv[i2] / (n * sys.s[i2] * sys.s[i2]);
                    }
                }
                if sys.centred {
                    let u = self.centre_coords(sys, own);
                    let q = factor.map_or(0.0, |factor| {
                        let form = match proj {
                            Some(p) => p.projected_quad_spd(factor, &u),
                            None => factor.quad_forms(&u, kk, 1)[0],
                        };
                        form * sys.scale
                    });
                    let int_term = sys.intercept_weight.unwrap_or(1.0);
                    v[0] = (int_term + q) / n;
                }
            }
        }
        Some(crate::CoefVariance::PerNoise(out))
    }

    fn support_coef(&self) -> Option<Vec<Vec<f64>>> {
        if self.cfg.constraint.is_some() {
            return None;
        }
        self.beta.as_ref()?;
        let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
        (self.ready.support.len() == m * nc).then(|| {
            (0..m * nc)
                .map(|s| self.ready.support_at(s).to_vec())
                .collect()
        })
    }

    fn support_coef_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if self.cfg.constraint.is_some() || self.beta.is_none() {
            return false;
        }
        let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
        if self.ready.support.len() != m * nc {
            return false;
        }
        out.reserve_exact((0..m * nc).map(|s| self.ready.support_at(s).len()).sum());
        for s in 0..m * nc {
            out.extend_from_slice(self.ready.support_at(s));
        }
        true
    }

    /// The step, into the caller's buffer (task 270, M-4).
    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        debug_assert_eq!(x.len(), self.cfg.n_features);
        debug_assert_eq!(y.len(), self.cfg.n_targets);
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): a feature that is not a number reached the Gram
        // through the zero-weight update's `0 · d`, and an infinite target
        // the cross-moment through its `0 · dy` (docs/PLAN.md task 183).
        // Under a blocked Gram the refused row is held as a row of zeros at
        // weight 0, where the row itself at weight 0 would be held as it is:
        // the block closes on the same row, and merges to the same moments.
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.settle_held.0 = false;
            self.clear_step_priors();
            *out = refused;
            return;
        }
        // The window cut at this row's stamp, and a due solve run, before
        // the row is read (PLAN 688), unless the caller holds it: a row
        // learned under a delay is not the row predicted.
        if !std::mem::take(&mut self.settle_held.0) {
            self.settle_for_step(d_clock);
        }
        let cfg = &*self.cfg;
        let m = cfg.n_targets;
        let nc = cfg.n_combos();
        let k_total = cfg.k_total();
        let fit_intercept = cfg.fit_intercept;
        let min_weight = cfg.min_weight;
        let lam = cfg.decay.factor(d_clock);
        let gaps = cfg.target_gaps;
        let long_half_life = cfg.long_half_life;
        let solve_share = cfg.solve_share;
        let solve_every = cfg.solve_every;
        let max_rows_between_solves = cfg.max_rows_between_solves;

        // Build `z = [1, x]` ahead of `predict_checked_at_floor_into` so stack
        // stores drain before `acc.learn` reads `z` while keeping `zbuf`
        // unallocated for `k_total <= STACK_Z` and for `!fit_intercept`.
        let mut stack_z = [0.0; STACK_Z];
        if fit_intercept {
            if k_total <= STACK_Z {
                stack_z[0] = 1.0;
                for (d, &v) in stack_z[1..k_total].iter_mut().zip(x) {
                    *d = v;
                }
            } else {
                Self::fill_zbuf(&mut self.zbuf, x, k_total);
            }
        }

        // ---- predict (state before this row's update) ----
        self.predict_checked_at_floor_into(x, min_weight, None, out);
        // Where `min_weight` withholds the row's prediction and the model's
        // own floor is lower ([`Self::set_min_weight_output_only`]), the
        // variance folds the prediction at that floor: the one the model
        // keeps with no `min_weight` above it makes, read from the same
        // state (task 278). A second read only on those rows -- the
        // warm-up, and the rows after a long gap.
        // Read here, before the update: a window's snapshot ring moves to
        // the row's clock below, and a read after it took the window's
        // weight at the new clock, which the model at the floor never
        // reads, so `sig2` parted from that model's under a window
        // (task 281, the ewridge `step_into` survivors).
        // Under the bound the model's own floor is its first solve: a fit
        // it has is read whatever `min_weight` says, and the variance folds
        // each residual over its row's deflator, read here too.
        let bound = self.inflation_form.is_bound();
        let floor = if bound { 0.0 } else { self.own_floor() };
        let eps = self.sig2_deflators(bound);
        let below = if floor < self.cfg.min_weight && out.n_eff < self.cfg.min_weight {
            let mut at = Step::default();
            self.predict_at_floor_into(x, d_clock, floor, None, &mut at);
            Some(at.pred)
        } else {
            None
        };

        // ---- update ----
        // The snapshot is every accumulator as it stands *before* this row,
        // decayed to this row's clock, so subtracting it later retains this
        // row and everything after. Keyed by the row's stamp (task 175)
        // beside a clock the model accumulates itself, so the boundary cannot
        // depend on the chunking.
        // A row older than the newest snapshot, learned when its label came
        // (PLAN 670): taken into the snapshots below, once its residual is
        // known.
        // A window without decay subtracts its snapshots' Kish sums as pairs
        // (PLAN 778): kept from the first row, or from the first after a
        // state saved before them is loaded.
        if self.win.is_some() && !self.cfg.decay.decays() {
            self.acc.keep_square_lo();
        }
        let late = self.win.as_ref().is_some_and(|w| w.snaps.next_is_late());
        if let Some(win) = self.win.as_mut().filter(|_| !late) {
            // Built inside the closure, so the O(k²) snapshot is only formed
            // on the rows `offer` actually keeps -- the cadence's --
            // rather than on every row and then dropped (review 2026-09-18,
            // P1). The closure reads `acc`/`wsig`/`sig2`, disjoint fields from
            // `win`, so the borrows do not collide.
            win.snaps
                .learn_decayed(&mut win.clock, d_clock, &[lam], || RidgeOf {
                    acc: crate::gaps::AccSnapOf {
                        acc: &self.acc,
                        lam,
                    },
                    wsig: &self.wsig,
                    sig2: &self.sig2,
                });
        }
        let pred = below.as_deref().unwrap_or(&out.pred);
        // EW residual variance from the primary (first-combo) pred. Its
        // weight ages on every row, and a row with a target, a weight and a
        // prediction adds its squared residual. A row with a target and no
        // prediction -- `min_weight` unmet after a clock gap, say -- ages it
        // as a null row does; it aged nothing, so `σ²` forgot less across
        // such rows than the clock says (N6). So does a row whose caller
        // holds the residual ([`Self::hold_residual`]).
        let held = std::mem::take(&mut self.residual_held.0);
        for j in 0..m {
            let aged = lam * self.wsig[j];
            let eps_j = eps.at(j);
            match y[j] {
                Some(yj)
                    if !held && weight > 0.0 && pred[j * nc].is_finite() && eps_j.is_finite() =>
                {
                    let resid = (yj - pred[j * nc]) / eps_j;
                    let ws_new = aged + weight;
                    let next = (aged * self.sig2[j] + weight * resid * resid) / ws_new;
                    // `w·r²` or `W·σ²` past the largest double, where the
                    // mean is in range: the mean of shares, each in [0, 1].
                    // A square past it too ages `σ²`'s weight as a row with
                    // no prediction does: an infinite `σ²` was NaN for good
                    // at the next decay of 0 (review 2026-11-23, REG-10). A
                    // finite mean takes neither branch, its bits as before.
                    let next = if next.is_finite() {
                        next
                    } else {
                        (aged / ws_new) * self.sig2[j] + (weight / ws_new) * (resid * resid)
                    };
                    if next.is_finite() {
                        self.sig2[j] = next;
                        self.wsig[j] = ws_new;
                    } else {
                        self.wsig[j] = aged;
                    }
                }
                _ => self.wsig[j] = aged,
            }
        }
        if late {
            self.absorb_late_row(x, y, pred, held, lam, weight);
        }
        // Read before the row moves the target weights.
        let own_first = !bound && self.own_first_solve(y, lam, weight);
        let first_candidates = if bound && !self.all_fit {
            self.first_solve_candidates(y, weight)
        } else {
            Vec::new()
        };
        let z: &[f64] = if !fit_intercept {
            x
        } else if k_total <= STACK_Z {
            &stack_z[..k_total]
        } else {
            self.zbuf.as_slice()
        };
        if let (Some(slow), Some(h)) = (self.slow.as_mut(), long_half_life) {
            Self::learn_slow(slow, h, z, y, d_clock, weight, gaps);
        }
        if self.cfg.ridge_scale {
            Self::learn_sum_units(&mut self.own_size, &self.acc, y, lam, weight, gaps);
        }
        self.acc.learn(z, y, lam, weight, gaps);
        if late {
            self.acc.forget_runs();
        }
        let own_first = own_first
            || (!first_candidates.is_empty() && self.any_candidate_reached(&first_candidates));

        // ---- solve schedule ----
        // The clock since the last solve, on the row's stamp (task 180).
        self.since_solve.step(d_clock);
        // A zero-weight row counts in no clock and learns nothing (hard
        // rule 9): it is no row of the row cap, and it never solves. A solve the clock or the weight's
        // share brings due on it is due on the next row with weight too --
        // the clock since the last solve only grows, and that row's weight
        // and `n_eff` are the stream's without the zero-weight row -- so it
        // waits for that row, and the solves fall on the rows they fall on
        // without it. A clock-due solve fired on the zero-weight row, before
        // the next row's data, where the stream without it solved after
        // them, and the fit read until the next solve moved (docs/PLAN.md
        // task 214).
        if weight <= 0.0 {
            self.clear_step_priors();
            return;
        }
        if self.prior_decays_at_read() {
            self.note_prior_learned_stamp();
        }
        // Commit the causal post-row dynamic prior only on positive-weight
        // rows (preserving zero-weight immutability) before checking solves.
        if self.step_prior.has_any() {
            self.commit_step_priors();
        }
        // A weight here is usable, finite and `>= 0` (`OnlineModel::step`;
        // `refused_step` steps a row whose weight is not as a row of 0).
        self.rows_since_solve += 1;
        self.weight_since_solve += weight;
        // The explicit cadence: the clock or the row cap since the last
        // solve, or, in its first period, since the model's start. Not read
        // under a weight share, whose rows it leaves as they were.
        let explicit = solve_share.is_none()
            && (crate::since::clock_due(&self.since_solve, solve_every)
                || self.rows_since_solve >= max_rows_between_solves);
        let first = self.in_first_period();
        let by_share = |share: f64| self.weight_since_solve >= share * self.n_eff();
        let by_cadence = match solve_share {
            Some(share) => by_share(share),
            // Until the explicit cadence's first period has passed, the
            // default schedule's solves too (task 278, "Default cadence
            // first"; `crate::since::FirstPeriod`).
            None => explicit || (first && by_share(crate::DEFAULT_SOLVE_SHARE)),
        };
        // A fresh model's first solve fires on the row its weight reaches
        // `min_weight`; so does a target's own, on the row its own weight
        // first reaches its own, where no solve has fit it -- a target that
        // joins after the first solve. It waited for the cadence's next
        // solve, null until then: under `solve_every = 1000` all 56 of its
        // rows of 80 (review round 4, CC1; docs/PLAN.md task 195, S9b).
        let due = by_cadence
            || self.rows_since_solve >= max_rows_between_solves
            || (self.beta.is_none()
                && !self.first_solve_waits()
                && if bound {
                    self.bound_first_solve_ready()
                } else {
                    self.n_eff() >= self.own_floor()
                })
            || own_first;
        if due {
            let period = crate::since::FirstPeriod::keep(
                first && !explicit,
                &self.since_solve,
                self.rows_since_solve,
            );
            // A solve no row can read before the next one comes due is not
            // run, and the schedule moves on as after it (`unread`'s module
            // docs; task 311): under a share, one the row cap brings due too
            // (task 364). An explicit cadence's solves run, but under the
            // bound not one that would fit nothing, every Gram short of a
            // row per coefficient: no solve is taken on fewer rows than
            // unknowns (review 1211, EWR-04).
            if (!explicit || bound) && self.solve_is_unread(first) {
                self.pass_unread_solve();
                self.first_period_by_share &= !(first && explicit);
            } else {
                self.solve_or_mark();
                self.first_period_by_share &= !(first && explicit);
            }
            period.put_back(&mut self.since_solve, &mut self.rows_since_solve);
        } else {
            self.learned_without_solve();
        }
    }

    /// The prediction at another `min_weight` floor, read without mutating
    /// the shared configuration ([`OnlineModel::predict_with_floor`]).
    fn predict_with_floor(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let mut out = Step::default();
        self.predict_floor_into(x, d_clock, floor, &mut out);
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        let mut out = Step::default();
        self.read_into(x, d_clock, &mut out);
        out
    }

    fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let mut out = Step::default();
        self.predict_at_floor_into(x, d_clock, floor, None, &mut out);
        out
    }

    fn predict_with_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        self.read_into(x, d_clock, out);
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        if self.defers_solve() {
            self.settle_held.0 = true;
        }
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn read_copy_reusing(&self, stamp: crate::Stamp, old: Self) -> Option<Self> {
        self.copy_read_reusing(stamp, Some(old))
    }

    fn solved_copy(&self) -> Option<Self> {
        self.copy_solved()
    }

    fn window_emptied(&self) -> bool {
        self.emptied()
    }

    fn stamp_next_taking(&mut self, stamp: crate::Stamp, on_rows: bool, read: Self) {
        self.stamp_taking(stamp, on_rows, read);
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        self.key_at(stamp)
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.key_holds(stamp, key)
    }

    fn predict_settled_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        self.predict_into(x, d_clock, out);
    }

    fn state(&self) -> State {
        State::new(ModelState::EwRidge(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        Self::restore_owned(s.clone())
    }

    /// [`Self::restore`] taking the state, so its model is moved, not cloned.
    fn restore_owned(s: State) -> Result<Self, StateError> {
        check_schema(&s)?;
        match s.model {
            ModelState::EwRidge(m) => {
                let mut m = *m;
                crate::model::check_cfg("ewridge", m.cfg.validate())?;
                if m.ridge_relative {
                    crate::model::check_cfg("ewridge", m.validate_ridge_relative())?;
                }
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                // The slow twin exactly when `session_shrink` asks for one:
                // without it the blend was a silent no-op (review 2026-10-05,
                // CA1).
                let twin = m.slow.is_some() == m.cfg.session_shrink.is_some()
                    && m.slow.as_ref().is_none_or(|s| s.has_shape(n, k));
                // The fit and the readiness statistics at the cfg's shape, as
                // `lasso` and `rls` check theirs: an empty `beta` loaded and
                // `predict` panicked, a short slot predicted a constant, and
                // an empty `edf` withheld every row (review 2026-10-05, CA1).
                let fit = m.fit_has_shape();
                // A ring exactly when the cfg has a window (review 2026-09-26,
                // C5: `ew_cov`, `lasso` and `ew_class` checked this, this one
                // did not, and ran unwindowed without a word).
                let dyn_prior_ok = match &m.dynamic_prior {
                    None => true,
                    Some(_) if m.cfg.prior_weight.is_none() => false,
                    Some(dp) => dp.len() == n && dp.iter().all(|v| v.len() == k),
                };
                if !m.acc.has_shape(n, k)
                    || !twin
                    || !fit
                    || !dyn_prior_ok
                    || m.wsig.len() != n
                    || m.sig2.len() != n
                    || !m
                        .own_size
                        .as_deref()
                        .is_none_or(|v| !v.is_empty() && crate::own_size::fits(v, n))
                    || m.win.is_some() != m.cfg.window.is_some()
                    || (m.fit_age.is_some() && !m.defers_solve())
                    || !m.check_and_norm_prior_clock()
                {
                    return Err(crate::model::damaged(
                        "ewridge",
                        "its running sums have the wrong shape",
                    ));
                }
                // Every snapshot of the window too: `view()` reads the
                // boundary's per-target vectors and Grams (review
                // 2026-10-06, CA2).
                if let Some(win) = &m.win
                    && !win
                        .snaps
                        .iter()
                        .all(|s| s.has_shape(n, k) && s.acc.lows_follow(&m.acc))
                {
                    return Err(crate::model::damaged(
                        "ewridge",
                        "the snapshots it keeps for its hard window have the wrong shape",
                    ));
                }
                if crate::model::check_target_min_weight("ewridge", &m.target_min_weight, n)
                    .is_err()
                {
                    return Err(crate::model::damaged(
                        "ewridge",
                        "its saved per-target min_weight values do not match its targets",
                    ));
                }
                // The runs follow the window, not the file (review 2026-09-26,
                // C4; `EwCovModel::restore` says why).
                match m.cfg.window {
                    None => {
                        m.acc.set_runs_off();
                        if let Some(slow) = m.slow.as_mut() {
                            slow.set_runs_off();
                        }
                    }
                    Some(_) if !m.acc.keeps_runs() => {
                        return Err(crate::model::damaged(
                            "ewridge",
                            "it has a hard window, but it saved nothing its window reads",
                        ));
                    }
                    Some(_) => {}
                }
                m.zbuf = if !m.cfg.fit_intercept || k <= STACK_Z {
                    Vec::new()
                } else {
                    vec![0.0; k]
                };
                m.all_fit = m
                    .beta
                    .as_ref()
                    .is_some_and(|b| b.0.iter().all(|slot| slot.iter().all(|v| !v.is_nan())));
                m.refactor();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "ewridge",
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

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * self.cfg.n_combos()
    }
}

mod bounded;
mod bread_penalty;
mod evidence;
mod inflation;
mod relative;
mod settle;
mod sum_unit;
mod warmup;
#[cfg(test)]
mod warmup_tests;
pub use evidence::EvidenceCfg;
mod identify;
mod prior;
mod unread;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod prior_tests;

#[cfg(test)]
mod condition_tests;

#[cfg(test)]
mod unread_tests;

#[cfg(test)]
mod output_only_tests;

#[cfg(test)]
mod factor_work_tests;

#[cfg(test)]
mod bounded_tests;

#[cfg(test)]
mod tests_584;

#[cfg(test)]
mod settle_tests;

#[cfg(test)]
mod prior_leverage_tests;

#[cfg(test)]
mod solve_scratch_tests;

#[cfg(test)]
mod identify_tests;
#[cfg(test)]
mod leverage_oracle_tests;

#[cfg(test)]
mod footprint_tests;
#[cfg(test)]
mod wide_shares_tests;
