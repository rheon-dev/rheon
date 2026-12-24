//! Lasso path on top of the EW-ridge accumulators (docs/PLAN.md §4.3).
//!
//! Coordinate descent on the standardized centered statistics -- each
//! target's Gram and centred cross-moments, the accumulators `ewridge` keeps
//! (`crate::gaps`) -- over a decreasing `lasso_path`, each point started
//! from its own last solution, with an exact step over the nonzero coefficients
//! where that costs less than sweeping on (`face`); where the Gram cannot tell
//! every feature apart, from the point before it and by sweeps alone.
//! `target_gaps` says which rows a target's Gram is over, as for `ewridge`
//! (docs/PLAN.md task 81).
//!
//! For standardized features (unit variance, zero mean) and a centered target,
//! the coordinate update for feature `i` at penalty `l` is
//!
//! ```text
//! rho_i = c_i - sum_{j != i} C_ij b_j          (C = correlation matrix, c = cov(x, y) / s_x)
//! b_i   = soft(rho_i, l * l1_ratio) / (C_ii + l * (1 - l1_ratio))
//! ```
//!
//! with `soft(v, t) = sign(v) * max(|v| - t, 0)`; `l1_ratio = 1` is pure lasso,
//! `< 1` is elastic net. Under `positive` the slopes are held at or above 0
//! (scikit-learn's `positive=True`):
//!
//! ```text
//! b_i   = max(rho_i - l * l1_ratio, 0) / (C_ii + l * (1 - l1_ratio))
//! ```
//!
//! the constraint in standardized units being the constraint in the
//! features' own, since each scale is positive. `C` is the correlation matrix of the target's Gram
//! and `c` each feature's covariance with the target over the feature's
//! standard deviation -- the target is centred but not scaled, so the
//! threshold `l * l1_ratio` is in the target's units while the ridge part
//! `l * (1 - l1_ratio)`, added to a correlation, has none -- centred at the
//! means over the target's own rows, from the centred cross-moments `ewridge` keeps since the code
//! review's N1. This kept them raw and centred them by subtraction, which lost
//! the fit at a level (N2). Coefficients are unscaled afterwards and the
//! intercept recovered as `ȳ − m_j · beta`, `m_j` the column means over the
//! target's rows.
//!
//! **Readiness (docs/PLAN.md task 116; docs/WARMUP-AND-CONVERGENCE.md
//! §2.1).** The noise gate reads, per target and path point,
//!
//! ```text
//! error_inflation = sqrt(1 + df / n_kish),    df = #{j : beta_j != 0} + intercept
//! ```
//!
//! `n_kish = W² / Σw²` from the target's own Gram, inside the window under
//! one. The active count is the lasso's degrees of freedom (Zou, Hastie and
//! Tibshirani 2007, "On the degrees of freedom of the lasso"); under
//! `l1_ratio < 1` the ridge part shrinks the active coefficients, and the
//! elastic net's degrees of freedom are the trace of a shrinkage matrix
//! over the active set, at most its count, so the active count bounds them
//! from above and the gate errs toward withholding. The fit is
//! post-selection, so `df / n_kish` is the theory's average, not an exact
//! variance; no factor is kept to read a row's own leverage from, so the
//! per-row field is not offered.
//!
//! Lambda selection is free: predictions for every path point are computed
//! anyway, so `penalty_selected_j` is the argmin over the path of an EW mean of
//! squared out-of-sample error with half-life `select_half_life` (a row
//! learned late, behind newer ones, enters at its own weight discounted over
//! its age at that half-life, so the mean does not turn on the order the
//! labels come in), over the rows after the fit holds a row of target `j` per coefficient: the
//! model's own floor, `k + 1` rows with an intercept and `k` without, counted
//! on the rows of positive weight inside the window under one.
//!
//! **`min_weight` withholds the output alone (docs/PLAN.md task 278,
//! D10).** The selection scores the prediction the fit makes on every row,
//! whether or not `min_weight` lets it out, and a target's first solve
//! falls on the row it reaches the floor, so the fit and the choice are the
//! same at any `min_weight`. The gate held learning back too: the errors
//! counted from the row where a target's own weight reached its own
//! `min_weight` (`LassoCfg::target_min_weight`; review 2026-10-05, CA3),
//! and the first solve waited for the weight to reach it, so the chosen
//! penalty moved with the gate (6 of 50 seeds at the default and 13 at
//! `min_weight` 50, six penalties, t(4) noise, 3,000 rows). A state written
//! before schema 64 goes on that way
//! ([`LassoCfg::min_weight_holds_learning`]).

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::gaps::{Acc, AccSnap, AccView, Cross, gram_parts};
use crate::model::{Extra, Fit, ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::since::Since;
use crate::solve::dot_aug;
use crate::{Decay, EwCov, GramPart, TargetGaps, TargetMoments};

// The sweep with no dependent chain, from `split::SPLIT_MIN_K` features
// (task 479).
mod face;
mod kish;
mod settle;
mod split;
mod walk;
use settle::{Served, SettleHeld};

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LassoCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// Decreasing penalties. Applied to standardized (correlation-form) stats.
    pub lasso_path: Vec<f64>,
    /// 1.0 = lasso, < 1.0 = elastic net (docs/PLAN.md §4.3, [`Self::validate`]).
    pub l1_ratio: f64,
    /// Half-life of the EW squared-error used to pick lambda; defaults to the
    /// model half-life when None.
    #[serde(default, with = "crate::humanfloat::opt_f64_or_tag")]
    pub select_half_life: Option<f64>,
    /// The weight, over every row, the model reports a prediction from: the
    /// smallest of the targets' thresholds in a bank, which then withholds
    /// each target's output until its own weight reaches its own. A gate on
    /// the output alone, unless [`Self::min_weight_holds_learning`].
    pub min_weight: f64,
    /// Per target, the threshold its own weight before a row is checked
    /// against, as a bank checks it on the output (hard rule 8). Read only
    /// where the gate holds learning back
    /// ([`Self::min_weight_holds_learning`]): a row below it adds no error
    /// to the target's selection, so one target's choice does not depend
    /// on another's threshold (review 2026-10-05, CA3). Empty: `min_weight`
    /// for every target.
    #[serde(default)]
    pub target_min_weight: Vec<f64>,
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
    /// The coordinate descent's sweeps per solve, at least 1.
    pub max_iter: u32,
    /// The descent's stopping rule: a sweep in which no standardized
    /// coefficient moves by `tol` times the target's spread or more ends it
    /// (`gramfit::sweep_tol`), so the rule is dimensionless.
    pub tol: f64,
    /// Which rows a target's Gram is taken over where the target is null on
    /// some (docs/PLAN.md task 81; [`TargetGaps`]): its own, the default, or
    /// every row.
    #[serde(default)]
    pub target_gaps: TargetGaps,
    /// Whether `min_weight` holds learning back as well as the output, as
    /// it did before schema 64: a target's selection counted errors from
    /// the row its own weight reached its own `min_weight`
    /// ([`Self::target_min_weight`]), on the predictions the gate let out,
    /// and a fresh model's first solve waited for the row its weight
    /// reached `min_weight`, a late target's for its own threshold. A spec
    /// builds `false`: the selection scores the fit's prediction on every
    /// row once the fit holds a row of the target per coefficient
    /// ([`Self::floor`]), the first solve falls on the row a target reaches
    /// that floor, and the fit and the choice are the same at any
    /// `min_weight`. A state written before schema 64 has no such field and
    /// was fitted the old way, so it loads as `true` and goes on to the bit.
    /// Always written ([`Self::window`] says what the encoding does with a
    /// field that skips).
    #[serde(default = "gate_held_learning_before_64")]
    pub min_weight_holds_learning: bool,
    /// Clock units of history the path is fitted from, with a **hard** cutoff:
    /// a row older than this is not in the Gram at all (docs/PLAN.md §13).
    /// Inside the window the weights are still exponential. The selection
    /// error follows the same window, so the chosen `lambda` is chosen on the
    /// rows the fit uses.
    ///
    /// **The encoding.** Custom `Serialize` below skips `positive` (and
    /// `max_rows_between_snapshots` when `None`) whenever `positive` is false,
    /// keeping existing bytes identical; when `positive` is true,
    /// `max_rows_between_snapshots` is written explicitly, the layout every
    /// state saved since holds.
    #[serde(default)]
    pub window: Option<f64>,
    /// Clock units between the window's snapshots, `0` every row; with
    /// `max_rows_between_snapshots` too, whichever comes first, and with
    /// neither, every row (`EwRidgeCfg::window_every`; docs/PLAN.md task
    /// 162).
    #[serde(default)]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots, counted on
    /// every row the model is stepped with, rows of weight zero included;
    /// `1` is every row, and `0` is refused (docs/PLAN.md task 196).
    #[serde(default)]
    pub max_rows_between_snapshots: Option<usize>,
    /// Restrict fitted slopes to be non-negative (`beta_i >= 0`), matching
    /// `sklearn.linear_model.Lasso(positive=True)` / `ElasticNet(positive=True)`.
    /// The intercept remains unconstrained.
    #[serde(default)]
    pub positive: bool,
}

impl Serialize for LassoCfg {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        struct HumanF64(f64);
        impl Serialize for HumanF64 {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                crate::humanfloat::f64_or_tag::serialize(&self.0, s)
            }
        }
        // Every field named, with no `..`: a field added to the struct and
        // not written here would leave the state with no error, so it does
        // not compile (review 584, M7-8).
        let LassoCfg {
            n_features,
            n_targets,
            fit_intercept,
            decay,
            lasso_path,
            l1_ratio,
            select_half_life,
            min_weight,
            target_min_weight,
            solve_every,
            max_rows_between_solves,
            solve_share,
            max_iter,
            tol,
            target_gaps,
            min_weight_holds_learning,
            window,
            window_every,
            max_rows_between_snapshots,
            positive,
        } = self;
        let len = if *positive {
            20
        } else if max_rows_between_snapshots.is_some() {
            19
        } else {
            18
        };
        let mut st = serializer.serialize_struct("LassoCfg", len)?;
        st.serialize_field("n_features", n_features)?;
        st.serialize_field("n_targets", n_targets)?;
        st.serialize_field("fit_intercept", fit_intercept)?;
        st.serialize_field("decay", decay)?;
        st.serialize_field("lasso_path", lasso_path)?;
        st.serialize_field("l1_ratio", l1_ratio)?;
        st.serialize_field(
            "select_half_life",
            &crate::humanfloat::OptF64(*select_half_life),
        )?;
        st.serialize_field("min_weight", min_weight)?;
        st.serialize_field("target_min_weight", target_min_weight)?;
        st.serialize_field("solve_every", &HumanF64(*solve_every))?;
        st.serialize_field("max_rows_between_solves", max_rows_between_solves)?;
        st.serialize_field("solve_share", solve_share)?;
        st.serialize_field("max_iter", max_iter)?;
        st.serialize_field("tol", tol)?;
        st.serialize_field("target_gaps", target_gaps)?;
        st.serialize_field("min_weight_holds_learning", min_weight_holds_learning)?;
        st.serialize_field("window", window)?;
        st.serialize_field("window_every", window_every)?;
        if *positive || max_rows_between_snapshots.is_some() {
            st.serialize_field("max_rows_between_snapshots", max_rows_between_snapshots)?;
        }
        if *positive {
            st.serialize_field("positive", positive)?;
        }
        st.end()
    }
}

/// What a configuration written before schema 64, which had no
/// [`LassoCfg::min_weight_holds_learning`], was fitted with: a gate that held
/// learning back too. It must go on as one, to the bit (CLAUDE.md hard rule
/// 5).
fn gate_held_learning_before_64() -> bool {
    true
}

impl LassoCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// The model's own floor: the Kish size `W^2 / sum w^2` of a target's
    /// Gram, inside the window under one, the fit must hold before its
    /// selection scores the target's predictions, and the size whose row
    /// solves it first -- one per coefficient, so no error is read off a fit
    /// of fewer effective rows than unknowns, which only the penalty
    /// determines. Kish's size, not a count of rows ever learned: it decays,
    /// follows the window and sees the weights (20 features at a half-life
    /// of 5 rows settle at 14.5, below the 21 unknowns, where a count met
    /// the floor at row 21 and every row after; review 584, M7-6), and is
    /// as scale-free as a count. Not `min_weight`, a gate on the output
    /// alone (task 278, D10). Under the gate that held learning back
    /// ([`Self::min_weight_holds_learning`]) there is none: the gate stood
    /// in its place.
    pub fn floor(&self) -> u64 {
        if self.min_weight_holds_learning {
            0
        } else {
            self.k_total() as u64
        }
    }

    pub fn n_lambdas(&self) -> usize {
        self.lasso_path.len()
    }

    /// Target `j`'s own threshold ([`Self::target_min_weight`]).
    pub fn min_weight_of(&self, j: usize) -> f64 {
        crate::model::min_weight_of(&self.target_min_weight, self.min_weight, j)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("lasso: {e}")));
        no.take(crate::model::check_solve_share("lasso", self.solve_share));
        no.take(crate::model::check_dims(
            "lasso",
            self.n_features,
            self.n_targets,
        ));
        no.take(crate::model::check_target_min_weight(
            "lasso",
            &self.target_min_weight,
            self.n_targets,
        ));
        if self.lasso_path.is_empty() {
            no.refuse(
                "lasso: penalties must list at least one value, but it lists none. Set \
                 penalties to one or more values, largest first.",
            );
        }
        // What the spec layer refuses, refused here too, so the Rust API and
        // a state file are held to it (review 2026-10-06, CA6): a path point
        // that is not a number passed `l < 0` (and a one-point path the
        // order check), a `tol` of NaN or 0 never converges or stops at the
        // first sweep, and a `select_half_life` of 0 makes the selection
        // weight `2^(-0/0)`, NaN for good.
        let bad: Vec<String> = self
            .lasso_path
            .iter()
            .filter(|l| !(l.is_finite() && **l >= 0.0))
            .map(f64::to_string)
            .collect();
        if let [l] = bad.as_slice() {
            no.refuse(format!(
                "lasso: penalties must each be finite and at least 0, but one of them is {l}. \
                 Set that penalty to 0 for none, or to a finite positive value."
            ));
        } else if !bad.is_empty() {
            no.refuse(format!(
                "lasso: penalties must each be finite and at least 0, but {} are not. Set each \
                 of those penalties to 0 for none, or to a finite positive value.",
                crate::model::listed(&bad)
            ));
        } else if !self.lasso_path.windows(2).all(|w| w[0] >= w[1]) {
            no.refuse(format!(
                "lasso: penalties must run from the largest to the smallest, but they are \
                 {:?}. List the penalties largest first.",
                self.lasso_path
            ));
        }
        if !(0.0..=1.0).contains(&self.l1_ratio) {
            no.refuse(format!(
                "lasso: l1_ratio must be from 0 to 1, but it is {}. Set l1_ratio to 1 for the \
                 lasso, to 0 for ridge, or to a value between 0 and 1 for an elastic net.",
                self.l1_ratio
            ));
        }
        if !(self.tol.is_finite() && self.tol > 0.0) {
            no.refuse(format!(
                "lasso: tol must be finite and above 0, but it is {}. Set tol to how far a \
                 coefficient may still move, as a share of the target's spread, when a solve \
                 stops.",
                self.tol
            ));
        }
        if let Some(h) = self.select_half_life.filter(|h| h.is_nan() || *h <= 0.0) {
            no.refuse(format!(
                "lasso: select_half_life must be above 0, but it is {h}. Set \
                 select_half_life to a positive number of clock units, or leave it out to \
                 rank the penalties by their errors over the model's half-life."
            ));
        }
        no.take(crate::model::check_min_weight("lasso", self.min_weight));
        // A NaN cadence never comes due on the clock, and left the row cap
        // alone to schedule the solves, with no word (review round 5, C6).
        no.take(crate::model::check_solve_every("lasso", self.solve_every));
        // No sweep is no descent: every solve a failure, and the output the
        // start of one -- the intercept at the mean, every slope 0 -- that
        // looked like a fit (review 2026-10-05, PB7).
        if self.max_iter < 1 {
            no.refuse(
                "lasso: max_iter must be at least 1, but it is 0, and a solve with no sweep \
                 fits nothing. Set max_iter to the most sweeps a solve may take, such as the \
                 default 100.",
            );
        }
        no.take(crate::window::check_cadence(
            "lasso",
            self.window,
            self.window_every,
            self.max_rows_between_snapshots,
        ));
        no.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lasso {
    cfg: LassoCfg,
    /// The Grams, and per target its weight, centred cross-moments and
    /// moments (see `crate::gaps::Acc`), as `ewridge` keeps them.
    acc: Acc,
    /// Per target, per path point: coefficients in original units
    /// (`k_total`); NaN for a target no solve gave a fit (review round 4,
    /// CC1).
    beta: Option<Fit<Vec<Vec<Vec<f64>>>>>,
    /// Per target, per path point: EW mean squared out-of-sample error.
    sel_err: Vec<Vec<f64>>,
    sel_w: Vec<f64>,
    /// Per target: index into the path chosen by `sel_err`. It starts at
    /// `np − 1`, the path's last point (its lightest penalty), and stays
    /// there until the target's first scored row; from then it is the
    /// argmin of `sel_err`, the first point on a tie, so the heavier
    /// penalty of two that predict alike (review 2026-10-05, CA4).
    sel_idx: Vec<usize>,
    /// Where `solve_every`'s clock stands: the stamp of the last solve, the
    /// decayed clock held exactly (docs/PLAN.md task 180).
    since_solve: Since,
    rows_since_solve: u32,
    /// Weight learned since the last solve, for `solve_share`.
    #[serde(default)]
    weight_since_solve: f64,
    /// Coordinate descents that ran out of sweeps (`max_iter`) before
    /// meeting `tol`, one per target and path point; such a fit is where
    /// the descent stopped (review 2026-09-12, S11: nothing wrote this).
    /// A descent on a Gram whose effective rows are too few for its
    /// features to settle in `max_iter` sweeps even on the best data of
    /// that many rows, while the stream is still growing toward that many,
    /// is not counted: it is the warm-up (`gramfit::young`), and the fit is
    /// still where it stopped. A decay that holds the Kish size under that
    /// number for good is no warm-up, and nor is a window that holds fewer
    /// once rows have aged out of it.
    pub solve_failures: u64,
    /// Coordinate descents run, one per target and path point of each
    /// solve: the trials `solve_failures` is drawn from, so its rate is
    /// failures over descents whatever the solve schedule (review 584,
    /// P7-4). 0 in a state written before it, which counts from its load.
    #[serde(default)]
    pub solve_attempts: u64,
    /// Whether the explicit cadence's first period runs on the default
    /// weight-share schedule (`since::FirstPeriod`; task 278): set by a
    /// spec with a `solve_every` of its own, and cleared on the row that
    /// period ends. Schema 64; `false` in a state written before it, and in
    /// one of 64 saved before the rule, which go on with the explicit
    /// cadence alone, to the bit.
    #[serde(default)]
    first_period_by_share: bool,
    /// The hard-cutoff window, when the spec asks for one; skipped when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    win: Option<Windowed>,
    /// Where the path stands against the window's rows ([`crate::FitAge`];
    /// PLAN 688): `None`, behind, without a window and in a state saved
    /// before schema 73. Written only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fit_age: Option<crate::FitAge>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    #[serde(skip)]
    zbuf: Vec<f64>,
    /// The window's view a solve reads, kept between solves and written
    /// over ([`Lasso::view_into`]). Not state.
    #[serde(skip)]
    view: crate::window::Kept<LassoView>,
    /// The descent's buffers, kept between solves so a solve allocates none
    /// of them. Not state.
    #[serde(skip)]
    sweep: crate::window::Kept<Support>,
    /// The Grams' Kish sizes a row reads before and after it learns, kept
    /// between rows so a row allocates none of them. Not state.
    #[serde(skip)]
    kish: crate::window::Kept<KishSizes>,
    /// The next step neither settles nor reads a settled fit
    /// ([`OnlineModel::hold_settle`]). Not state.
    #[serde(skip)]
    settle_held: SettleHeld,
    /// The predictions the next step's row was served, which its selection
    /// scores ([`OnlineModel::score_served_next`]). Not state.
    #[serde(skip)]
    served: Served,
    /// Whether the default `min_weight` floor reads each target's Kish
    /// size, its Gram's, inside the window under one
    /// ([`OnlineModel::min_weight_kish`]): set from the spec, and not part
    /// of the state, whose Grams keep the sums it reads.
    #[serde(skip)]
    min_weight_kish: bool,
}

/// [`Lasso::kish`]: each Gram's Kish size before the row, before it learns
/// and after it learns ([`Lasso::gram_kish_into`]).
#[derive(Default)]
struct KishSizes {
    before: Vec<Option<f64>>,
    pre: Vec<Option<f64>>,
    now: Vec<Option<f64>>,
}

/// One Gram's statistics in correlation form (`Lasso::standardized`): the
/// correlation matrix, then per target the standardized cross-correlations,
/// the feature scales, and per target the column means.
type Standardized = (Vec<f64>, Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>);

thread_local! {
    /// The correlation matrix a solve on this thread writes
    /// ([`Lasso::standardized_in`]), lent to each solve and left here for
    /// the next, whichever model runs it: one `k × k` matrix a thread, of
    /// the widest solve it ran up to [`CORR_KEEP`], not one a model. A
    /// solve opens no parallel section while it holds it; one that found it
    /// lent out would make its own.
    static CORR_BUF: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The largest correlation matrix [`CORR_BUF`] keeps, in entries: 4 MiB,
/// 724 features. A wider one is made for its solve and dropped after, as
/// every one was, so a thread holds no more than this between solves.
const CORR_KEEP: usize = 1 << 19;

/// The accumulators a windowed path is fitted from, truncated to the window.
/// The selection reads its errors per target ([`Lasso::window_sel_err`]).
#[derive(Default)]
struct LassoView {
    acc: AccView,
}

/// The window's clock and the snapshots it subtracts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Windowed {
    clock: f64,
    snaps: crate::Snapshots<LassoMoments>,
}

/// Every accumulator the path is read from, before a row and decayed to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LassoMoments {
    acc: AccSnap,
    sel_w: Vec<f64>,
    sel_err: Vec<Vec<f64>>,
}

impl LassoMoments {
    /// Take a row learned late (PLAN 670): its accumulators at weight `w`
    /// ([`AccSnap::absorb`]), and, per target the selection scored it on,
    /// its squared errors at the selection's weight `w_sel`, as the step
    /// folds them: `e' = (W e + w e²)/(W + w)` for each path point whose
    /// error is a number.
    fn absorb(
        &mut self,
        z: &[f64],
        y: &[Option<f64>],
        err: &[Option<Vec<f64>>],
        w: f64,
        w_sel: f64,
        gaps: crate::gaps::TargetGaps,
    ) {
        if w <= 0.0 || w.is_nan() {
            return;
        }
        self.acc.absorb(z, y, w, gaps);
        for ((sw, se), e) in self.sel_w.iter_mut().zip(self.sel_err.iter_mut()).zip(err) {
            let Some(e) = e else { continue };
            let w_new = *sw + w_sel;
            let (a, b) = (*sw / w_new, w_sel / w_new);
            for (s, &e2) in se.iter_mut().zip(e) {
                if e2.is_finite() {
                    *s = a * *s + b * e2;
                }
            }
            *sw = w_new;
        }
    }
}

crate::pack_fields!(LassoMoments {
    acc,
    sel_w,
    sel_err
});

/// The window's snapshot as a view: [`LassoMoments`]' words, written
/// straight from the model's accumulators and selection ([`crate::Offer`]).
#[derive(Clone, Copy)]
struct LassoOf<'a> {
    acc: crate::gaps::AccSnapOf<'a>,
    sel_w: &'a [f64],
    sel_lam: f64,
    sel_err: &'a [Vec<f64>],
}

impl crate::Offer<LassoMoments> for LassoOf<'_> {
    fn bytes(&self) -> usize {
        self.acc.bytes()
            + crate::window::floats(self.sel_w)
            + self
                .sel_err
                .iter()
                .map(|v| crate::window::floats(v))
                .sum::<usize>()
    }

    fn write(&self, out: &mut crate::Packer) {
        self.acc.write(out);
        out.dim(self.sel_w.len());
        for w in self.sel_w {
            out.f64(w * self.sel_lam);
        }
        out.dim(self.sel_err.len());
        for e in self.sel_err {
            out.dim(e.len());
            out.f64s(e);
        }
    }

    fn into_snapshot(self) -> LassoMoments {
        LassoMoments {
            acc: self.acc.owned(),
            sel_w: self.sel_w.iter().map(|w| w * self.sel_lam).collect(),
            sel_err: self.sel_err.to_vec(),
        }
    }
}

impl crate::Footprint for LassoMoments {
    fn footprint(&self) -> usize {
        crate::Footprint::footprint(&self.acc)
            + crate::window::floats(&self.sel_w)
            + self
                .sel_err
                .iter()
                .map(|v| crate::window::floats(v))
                .sum::<usize>()
    }
}

impl LassoMoments {
    /// Whether a snapshot is the shape of `n` targets over `k` slots and a
    /// path of `np` points, as the live accumulators and selection are:
    /// what the window's truncation and [`Lasso::window_sel_err`] read.
    fn has_shape(&self, n: usize, k: usize, np: usize) -> bool {
        self.acc.has_shape(n, k)
            && self.sel_w.len() == n
            && self.sel_err.len() == n
            && self.sel_err.iter().all(|e| e.len() == np)
    }

    /// Whether the snapshot's weights and selection errors are ones a stream
    /// writes: finite and not negative (review 2026-11-23, STATE-3).
    fn has_valid_weights(&self) -> bool {
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        self.acc.has_valid_weights()
            && self.sel_w.iter().copied().all(non_neg)
            && self.sel_err.iter().flatten().copied().all(non_neg)
    }
}

impl Lasso {
    /// The most bytes the first solve adds to a state that has not solved
    /// yet, as the compact encoding counts them at most (9 a number, 5 a
    /// header): the coefficients, `k_total` a target and point of the path.
    /// 0 once a solve has run and they are in the state.
    pub(crate) fn unsolved_fit_bytes(&self) -> u64 {
        if self.beta.is_some() {
            return 0;
        }
        let m = self.cfg.n_targets as u64;
        let np = self.cfg.lasso_path.len() as u64;
        let k = self.cfg.k_total() as u64;
        let fits = m.saturating_mul(np);
        fits.saturating_mul(k.saturating_mul(9))
            .saturating_add(fits.saturating_add(m).saturating_add(2).saturating_mul(5))
    }
}

impl Lasso {
    /// Take a late row ([`crate::Snapshots::next_is_late`]; PLAN 670) into
    /// the window's snapshots, with each target's squared selection errors
    /// as the step scored them (`late_err`, none past the last scored
    /// target). Out of [`OnlineModel::step_into`] and cold, so the rows
    /// learned in order pay one test for it.
    #[cold]
    #[inline(never)]
    fn absorb_late_row(
        &mut self,
        y: &[Option<f64>],
        mut late_err: Vec<Option<Vec<f64>>>,
        lams: [f64; 2],
        (weight, w_sel): (f64, f64),
    ) {
        late_err.resize(self.cfg.n_targets, None);
        if let Some(win) = self.win.as_mut() {
            let (z, gaps) = (&self.zbuf, self.cfg.target_gaps);
            win.snaps.absorb_late(&lams, |snap, f| {
                snap.absorb(z, y, &late_err, weight / f[0], w_sel / f[1], gaps);
            });
        }
    }

    /// The snapshot the window's ring would take of the model as it
    /// stands, undecayed: what its shadow sizes the next snapshot by.
    fn next_snapshot(&self) -> LassoMoments {
        LassoMoments {
            acc: self.acc.snapshot(1.0),
            sel_w: self.sel_w.clone(),
            sel_err: self.sel_err.clone(),
        }
    }

    pub fn new(cfg: LassoCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k_total = cfg.k_total();
        let (m, np) = (cfg.n_targets, cfg.n_lambdas());
        let cadence = crate::Cadence::of(cfg.window_every, cfg.max_rows_between_snapshots);
        let win = match cfg.window {
            Some(w) => Some(Windowed {
                clock: 0.0,
                snaps: crate::Snapshots::with_cadence(w, cadence)?,
            }),
            None => None,
        };
        Ok(Self {
            acc: Acc::new(m, k_total, 0, cfg.window.is_some()),
            beta: None,
            sel_err: vec![vec![0.0; np]; m],
            sel_w: vec![0.0; m],
            sel_idx: vec![np - 1; m],
            since_solve: Since::default(),
            rows_since_solve: 0,
            weight_since_solve: 0.0,
            solve_failures: 0,
            solve_attempts: 0,
            first_period_by_share: false,
            win,
            row_age: Default::default(),
            zbuf: vec![0.0; k_total],
            view: crate::window::Kept::default(),
            sweep: crate::window::Kept::default(),
            kish: crate::window::Kept::default(),
            min_weight_kish: false,
            fit_age: None,
            settle_held: SettleHeld::default(),
            served: Served::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &LassoCfg {
        &self.cfg
    }

    /// Borrow the underlying accumulators for an exact shard merge, refusing
    /// decayed or windowed states.
    pub(crate) fn merge_acc(&self) -> Result<std::borrow::Cow<'_, Acc>, String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "lasso: cannot shard-merge states with decay. Set half_life to inf, or age Grams \
                 to a common clock first."
                    .into(),
            );
        }
        if self.cfg.window.is_some() || self.win.is_some() {
            return Err("lasso: cannot shard-merge windowed states. Leave out window_size.".into());
        }
        Ok(self.acc.flushed())
    }

    /// Reconstruct a post-merge [`Lasso`] from a template and merged [`Acc`],
    /// solving the full penalty path cleanly from the merged Grams.
    pub(crate) fn from_merged_acc(template: &Self, acc: Acc) -> Self {
        let mut out = Self::new(template.cfg.clone()).expect("template cfg is valid");
        out.acc = acc;
        out.first_period_by_share = template.first_period_by_share;
        out.min_weight_kish = template.min_weight_kish;
        out.solve();
        out
    }

    /// Coefficients per (target, path point), in original units.
    pub fn coefficients(&self) -> Option<&Vec<Vec<Vec<f64>>>> {
        self.beta.as_deref()
    }

    /// Whether a row carrying the targets `y` at `weight` takes a target's
    /// own weight across its own threshold while no solve has fit it: the
    /// row its own first solve falls on (docs/PLAN.md task 195, S9b), as a
    /// fresh model's first solve falls on the row its weight reaches
    /// `min_weight`. Read before the row is learned; a target's weight grows
    /// only on a row that carries it, `lam · W_j + w` there as `Acc::learn`
    /// forms it. The accumulator's weight, not a window's: a target that has
    /// just joined has all its rows in the window. Only where the gate holds
    /// learning back ([`LassoCfg::min_weight_holds_learning`]); otherwise
    /// [`Self::reaches_floor`].
    fn own_first_solve(&self, y: &[Option<f64>], lam: f64, weight: f64) -> bool {
        if !(weight > 0.0 && weight.is_finite()) {
            return false;
        }
        let fitted = |j: usize| {
            self.beta
                .as_ref()
                .is_some_and(|b| b[j].iter().flatten().all(|v| !v.is_nan()))
        };
        y.iter().enumerate().any(|(j, yj)| {
            let t = self.cfg.min_weight_of(j);
            let reached = |w: f64| w >= t && w > 0.0;
            let before = self.acc.wj[j];
            yj.is_some() && !reached(before) && reached(lam * before + weight) && !fitted(j)
        })
    }

    /// The window's boundary snapshot's rows of positive weight, per target
    /// and over every row ([`crate::gaps::AccSnap::rows_of_targets`]): the
    /// rows that have aged out of the window. `None` without a window, or
    /// while it holds every row.
    fn window_boundary_rows(&self) -> Option<(Vec<u64>, u64)> {
        let win = self.win.as_ref()?;
        let (_, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
        Some((old.acc.rows_of_targets().to_vec(), old.acc.rows()))
    }

    /// Target `j`'s Kish size in `kish` ([`Self::gram_kish`]): its Gram's,
    /// 0 where the Gram holds no weight.
    fn kish_of(&self, kish: &[Option<f64>], j: usize) -> f64 {
        kish.get(self.acc.grams.of[j])
            .copied()
            .flatten()
            .unwrap_or(0.0)
    }

    /// Where `min_weight` withholds the output alone
    /// ([`LassoCfg::min_weight_holds_learning`] false): whether the row just
    /// learned brings a target's Gram's Kish size, inside the window under
    /// one, from below the model's floor ([`LassoCfg::floor`]) to it, the
    /// row its first solve falls on, a fresh model's among them: `kish` is
    /// each Gram's as it stood just before the row was learned. Its
    /// selection counts errors once the floor stands before a row, so the
    /// prediction it scores is read off a solve at the floor: this one, or
    /// one after it. Under a decay or a window the size can fall below the
    /// floor again and reach it again. It reads no `min_weight` and no
    /// earlier fit: a fit the cadence solved below the floor is solved
    /// again here (task 278, D10; review 584, M7-6).
    fn reaches_floor(
        &self,
        y: &[Option<f64>],
        weight: f64,
        kish: &[Option<f64>],
        now: &mut Vec<Option<f64>>,
    ) -> bool {
        if !(weight > 0.0 && weight.is_finite()) {
            return false;
        }
        let floor = self.cfg.floor() as f64;
        self.gram_kish_into(now);
        let now = &*now;
        // A target no solve has fit yet -- one that joins after the first
        // solve, on a Gram already past the floor -- is solved on its row
        // too, or it would wait for the cadence's next solve, null.
        let fitted = |j: usize| {
            self.beta
                .as_ref()
                .is_some_and(|b| b[j].iter().flatten().all(|v| !v.is_nan()))
        };
        y.iter().enumerate().any(|(j, yj)| {
            yj.is_some()
                && self.kish_of(now, j) >= floor
                && (self.kish_of(kish, j) < floor || !fitted(j))
        })
    }

    /// Selected lambda per target.
    pub fn lam_selected(&self) -> Vec<f64> {
        self.sel_idx
            .iter()
            .map(|&i| self.cfg.lasso_path[i])
            .collect()
    }

    /// The Grams the path is read from, one entry per Gram with the targets
    /// that read it, and the target moments: see `EwRidge::gram_parts`.
    pub fn gram_parts(&self) -> (Vec<GramPart>, Option<TargetMoments>) {
        let (of, gaps) = (&self.acc.grams.of, self.cfg.target_gaps);
        match self.view() {
            Some(v) => (
                gram_parts(&v.acc.grams, of, &v.acc.cross, &v.acc.wj, gaps),
                v.acc.tm,
            ),
            None => (
                gram_parts(
                    &self.acc.grams.grams,
                    of,
                    &self.acc.cross,
                    &self.acc.wj,
                    gaps,
                ),
                Some(self.acc.tm.clone()),
            ),
        }
    }

    /// Per-target **uncentered** cross-moments `E[z·y_t]` over each target's
    /// rows, `k_total` long; see `EwRidge::cross_moments`.
    pub fn cross_moments(&self) -> Vec<Vec<f64>> {
        (0..self.cfg.n_targets)
            .map(|j| self.acc.cross.raw(j))
            .collect()
    }

    /// Per-target accumulated weight behind [`Self::cross_moments`].
    pub fn target_weights(&self) -> &[f64] {
        &self.acc.wj
    }

    /// Per-target mean, variance and `Sum w^2` (docs/ENHANCEMENTS.md E45).
    pub fn target_moments(&self) -> Option<&TargetMoments> {
        Some(&self.acc.tm)
    }

    /// The decay the selection error ages by: `select_half_life`'s, or the
    /// model's where it is not set.
    fn select_decay(&self) -> Decay {
        self.cfg
            .select_half_life
            .map_or(self.cfg.decay, Decay::Halflife)
    }

    /// The selection weight of a row learned late: its own weight,
    /// discounted over its age at the selection's decay, where `weight` is
    /// it with the decay `age` the model's took over the same `clock` units.
    /// Cold, so the rows learned in order pay one test for it.
    #[cold]
    #[inline(never)]
    fn late_selection_weight(&self, weight: f64, (age, clock): (f64, f64)) -> f64 {
        crate::own_size::own(weight, Some(age)) * self.select_decay().factor(clock)
    }

    /// The accumulated weight over every row: under a `window`, the weight
    /// inside it.
    pub fn n_eff(&self) -> f64 {
        self.window_weights().map_or(self.acc.cross.w, |(w, _)| w)
    }

    /// The accumulators the path is fitted from: the live ones, or -- with a
    /// `window` -- the same ones with everything older than the window
    /// subtracted off (docs/PLAN.md §13), as `EwRidge::view` takes them. The
    /// selection error is truncated with them, so the `lambda` chosen is the
    /// one that fits the window rather than one that fitted a history the
    /// window has dropped. An empty window is an empty view, never the live
    /// state, and a target with no row inside it keeps weight 0 while the
    /// others stay windowed (review 2026-09-12, C2).
    fn view(&self) -> Option<LassoView> {
        let mut view = LassoView::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// shape ([`crate::gaps::Acc::window_into`]): `false`, and `view` not to
    /// be read, where that is `None`.
    fn view_into(&self, view: &mut LassoView) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return false;
        };
        self.acc.window_into(&old.acc, f, &mut view.acc)
    }

    /// The selection errors [`Self::view`] carried, every target's, until the
    /// selection read them one target at a time (review 2026-09-12, P1):
    /// kept, as it was, to hold [`Self::window_sel_err`] to it. `None` where
    /// the view is.
    #[cfg(test)]
    fn view_sel_err(&self) -> Option<Vec<Vec<f64>>> {
        let win = self.win.as_ref()?;
        let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
        let acc = self.acc.window(&old.acc, f)?;
        let (f_sel, _) = win.snaps.cut(win.clock, self.select_decay(), 1)?;
        let mut sel_err = self.sel_err.clone();
        if acc.cross.w > 0.0 {
            for (j, err) in sel_err.iter_mut().enumerate() {
                if old.sel_w[j] == 0.0 {
                    continue;
                }
                if let Some((_w, e)) = crate::truncated_mean(
                    self.sel_w[j],
                    &self.sel_err[j],
                    old.sel_w[j],
                    &old.sel_err[j],
                    f_sel,
                ) {
                    *err = e.into_iter().map(|v| v.max(0.0)).collect();
                }
            }
        }
        Some(sel_err)
    }

    /// Kish's effective sample size behind each Gram, as it stands before
    /// the row: the window's where there is one, the live accumulator's
    /// otherwise -- `EwRidge`'s reading of the same accumulators. `None` for
    /// a Gram with no weight.
    fn gram_kish(&self) -> Vec<Option<f64>> {
        let mut out = Vec::new();
        self.gram_kish_into(&mut out);
        out
    }

    /// [`Self::gram_kish`] written over `out`.
    fn gram_kish_into(&self, out: &mut Vec<Option<f64>>) {
        let windowed = self.win.as_ref().is_some_and(|win| {
            win.snaps
                .cut(win.clock, self.cfg.decay, 0)
                .is_some_and(|(f, old)| self.acc.window_kish_into(&old.acc, f, out))
        });
        if !windowed {
            out.clear();
            out.extend(self.acc.grams.grams.iter().map(EwCov::n_kish));
        }
    }

    /// The window's weights alone, as [`Self::view`] has them: what `predict`
    /// and `n_eff` read on every row, without the view's O(k²) truncation
    /// (review 2026-09-12, P1). `None` where the live accumulators are the
    /// answer.
    fn window_weights(&self) -> Option<(f64, Vec<f64>)> {
        let win = self.win.as_ref()?;
        let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
        self.acc.window_weights(&old.acc, f)
    }

    /// `predict` from the window's weights, [`Self::window_weights`], which
    /// `step` reads once for this and for its selection. `gated` withholds
    /// every slot while the weight is short of `min_weight`; ungated, it is
    /// the fit's own prediction, which the selection scores where the gate
    /// withholds the output alone ([`LassoCfg::min_weight_holds_learning`]).
    fn predict_with(&self, x: &[f64], weights: Option<&(f64, Vec<f64>)>, gated: bool) -> Step {
        let mut out = Step::default();
        self.predict_with_into(x, weights, gated, &mut out);
        out
    }

    /// [`Self::predict_with`], written over `out`: its `pred` and its
    /// `lam_selected`, where it holds one, are reused.
    fn predict_with_into(
        &self,
        x: &[f64],
        weights: Option<&(f64, Vec<f64>)>,
        gated: bool,
        out: &mut Step,
    ) {
        let (m, np) = (self.cfg.n_targets, self.cfg.n_lambdas());
        // Under a `window`, the `n_eff` reported and gated on is the weight
        // inside it, as `EwRidge::predict` reports it (review 2026-09-12, C9).
        // The weights alone for that and for the per-target test (C2), not
        // the O(k²) view, which is the solve's (review 2026-09-12, P1).
        let (n_eff, wj) = match weights {
            Some((w, wj)) => (*w, wj.as_slice()),
            None => (self.acc.cross.w, self.acc.wj.as_slice()),
        };
        // Each target's Kish size under the default floor, as the stream
        // reads it (review 2.2 A, B1).
        let mut kish = if gated { self.kish_sizes() } else { None };
        let open = !gated || kish.is_some() || n_eff >= self.cfg.min_weight;
        let pred = &mut out.pred;
        pred.clear();
        pred.resize(m * np, f64::NAN);
        if let (true, Some(beta)) = (open, &self.beta) {
            for j in 0..m {
                let size = kish.as_mut().and_then(Iterator::next);
                if wj[j] > 0.0 && self.kish_serves(size) {
                    for li in 0..np {
                        // A `β·x` that overflows is no prediction: withheld,
                        // as `kalman` withholds one. Finite coefficients
                        // after rows at the input bound overflowed it at 13
                        // features and more, on rows inside the bound, and
                        // the prediction read `±inf` (review fable2, C8).
                        let v = dot_aug(&beta[j][li], x, self.cfg.fit_intercept);
                        pred[j * np + li] = if v.is_finite() { v } else { f64::NAN };
                    }
                }
            }
        }
        out.n_eff = n_eff;
        let selected = self.sel_idx.iter().map(|&i| self.cfg.lasso_path[i]);
        match &mut out.extra {
            Some(Extra::Lasso { lam_selected }) => {
                lam_selected.clear();
                lam_selected.extend(selected);
            }
            extra => {
                *extra = Some(Extra::Lasso {
                    lam_selected: selected.collect(),
                });
            }
        }
    }

    /// Target `j`'s selection errors inside the window, as it stands at the
    /// row just learned: the errors less the boundary snapshot's, aged by
    /// the selection's own decay; the live ones where there is no window or
    /// no error inside it. One target's, without the Gram truncation: the
    /// selection loop built the whole view once per target per row (review
    /// 2026-09-12, P1).
    ///
    /// The truncation ages the snapshot by `select_half_life`, the decay the
    /// errors age by, where it used the model's (PLAN task 95). Whether the
    /// window is empty is the errors' own question: it used to be the
    /// Gram's, which the choice now reads before this row is learned. An
    /// empty window -- no scored row of this target inside it -- is `None`,
    /// and the choice stands: the whole-history errors it used to fall back
    /// on are the rows the window has dropped (review 2026-09-25).
    /// `this_row` says whether the row the step is on, whose error the
    /// selection has folded in and the accumulators have yet to learn, is
    /// one of the target's rows of positive weight.
    ///
    /// The live errors are lent, not copied: the choice reads them once for
    /// an argmin, and a copy was an allocation per target per row (task
    /// 270, C-2).
    fn window_sel_err(&self, j: usize, this_row: bool) -> Option<Cow<'_, [f64]>> {
        let live = || Some(Cow::Borrowed(self.sel_err[j].as_slice()));
        let Some(win) = self.win.as_ref() else {
            return live();
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.select_decay(), 1) else {
            return live();
        };
        if old.sel_w[j] == 0.0 {
            // Nothing has aged out of the errors: the live ones, to the bit,
            // rather than the same numbers through a subtraction of zero.
            return live();
        }
        // A window that holds no row of the target holds no scored row of
        // it, counted (`gaps::Acc::holds_rows_of`; task 217), where the
        // errors' weights could leave a subnormal remainder.
        if !(this_row || self.acc.holds_rows_of(&old.acc, j)) {
            return None;
        }
        crate::truncated_mean(
            self.sel_w[j],
            &self.sel_err[j],
            old.sel_w[j],
            &old.sel_err[j],
            f,
        )
        .map(|(_w, e)| Cow::Owned(e.into_iter().map(|v| v.max(0.0)).collect()))
    }

    /// One Gram's statistics in correlation form, for the targets `readers`
    /// that read it: the correlation matrix `c`, each target's standardized
    /// cross-correlation `d` -- centred at its own means -- the feature scales
    /// `s`, and each target's column means over its rows, which the intercept
    /// is recovered from.
    #[cfg(test)]
    fn standardized(&self, acc: &EwCov, cross: &Cross, readers: &[usize]) -> Standardized {
        self.standardized_in(acc, cross, readers, Vec::new())
    }

    /// [`Self::standardized`], the correlation matrix written over `c`, a
    /// buffer a solve before left ([`CORR_BUF`]): every entry is written,
    /// so what it held is never read, and a solve at 500 features does not
    /// make and zero a new 2 MB matrix (7% of its time, task 479).
    fn standardized_in(
        &self,
        acc: &EwCov,
        cross: &Cross,
        readers: &[usize],
        mut c: Vec<f64>,
    ) -> Standardized {
        let k = self.cfg.n_features;
        c.resize(k * k, 0.0);
        let off = usize::from(self.cfg.fit_intercept);
        if off == 0 {
            // No intercept: nothing to centre on. Scale by the raw second
            // moment and keep the raw cross-moments -- `E[x x']` and `E[x y]`,
            // whose zero-penalty solution is least squares through the origin
            // -- as `EwRidge`'s no-intercept branch does. This centred the Gram
            // whatever `fit_intercept` said, so without one it solved a hybrid
            // of the centred and the raw problem, least squares only when
            // every feature has mean zero (review 2026-09-12, C8).
            let s: Vec<f64> = (0..k).map(|i| acc.raw(i, i).max(0.0).sqrt()).collect();
            for i in 0..k {
                for j in 0..=i {
                    c[i * k + j] = if s[i] > 0.0 && s[j] > 0.0 {
                        acc.raw(i, j) / (s[i] * s[j])
                    } else {
                        f64::from(i == j)
                    };
                    c[j * k + i] = c[i * k + j];
                }
            }
            let d = readers
                .iter()
                .map(|&j| {
                    let rj = cross.raw(j);
                    (0..k)
                        .map(|i| if s[i] > 0.0 { rj[i] / s[i] } else { 0.0 })
                        .collect::<Vec<f64>>()
                })
                .collect();
            return (c, d, s, vec![vec![0.0; k]; readers.len()]);
        }
        // Centered co-moments come straight from the accumulator; deriving them
        // as raw - mean*mean would reintroduce the cancellation the Welford
        // representation exists to avoid. Scaled in place into the
        // correlations below: each entry reads only itself and the scales,
        // so a second `k × k` matrix a solve was not needed (task 270, C-2).
        for i in 0..k {
            for j in 0..k {
                c[i * k + j] = acc.cov(i + off, j + off);
            }
        }
        let s: Vec<f64> = (0..k)
            .map(|i| {
                let v = c[i * k + i];
                if crate::variance_is_usable(v, acc.raw(i + off, i + off)) {
                    v.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        // The lower triangle, copied across: the descent reads a column as
        // a row, so `c` is its own transpose to the bit (the two halves were
        // the same numbers already, a lower triangle read either way round).
        for i in 0..k {
            for j in 0..=i {
                let cov = c[i * k + j];
                c[i * k + j] = if s[i] > 0.0 && s[j] > 0.0 {
                    cov / (s[i] * s[j])
                } else {
                    f64::from(i == j)
                };
                c[j * k + i] = c[i * k + j];
            }
        }
        // Each target's cross-covariance is the centred one it keeps, so
        // nothing level-sized is subtracted here (N2).
        let d = readers
            .iter()
            .map(|&j| {
                (0..k)
                    .map(|i| {
                        if s[i] > 0.0 {
                            cross.c[j][i + off] / s[i]
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<f64>>()
            })
            .collect();
        // `m_j` as `EwRidge::solve_centred` takes it: the Gram's mean, or
        // the target's own mean under `pairwise`, where the Gram is over
        // every row.
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let means = readers
            .iter()
            .map(|&j| {
                (0..k)
                    .map(|i| {
                        if pairwise {
                            cross.mj[j][i + off]
                        } else {
                            acc.mean(i + off)
                        }
                    })
                    .collect()
            })
            .collect();
        (c, d, s, means)
    }

    fn solve(&mut self) {
        self.solve_fit();
        self.restart_schedule();
        if self.win.is_some() {
            self.fit_age = Some(crate::FitAge::Current);
        }
    }

    /// The solve's arithmetic, the schedule the caller's (PLAN 688).
    fn solve_fit(&mut self) {
        // The view is kept between solves and written over; taken out while
        // the solve borrows the model.
        let mut view = self.view.take();
        let mut sweep = self.sweep.take();
        self.solve_in(&mut view, sweep.get());
        self.sweep.put(sweep);
        self.view.put(view);
    }

    /// [`Self::solve`], reading the window's view into `kept`.
    fn solve_in(&mut self, kept: &mut crate::window::Kept<LassoView>, support: &mut Support) {
        let k = self.cfg.n_features;
        let k_total = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        // With a `window`, the path is fitted from the truncated
        // accumulators: no row older than the window is in a Gram, the
        // right-hand side, or the selection error. The selection error is
        // read where the path point is chosen, in `step`.
        let view = match self.win {
            Some(_) => {
                let view = kept.get();
                self.view_into(view).then_some(&*view)
            }
            None => None,
        };
        let (grams, cross, wj, tm) = match view {
            Some(v) => (
                v.acc.grams.as_slice(),
                &v.acc.cross,
                &v.acc.wj,
                v.acc.tm.as_ref(),
            ),
            None => (
                self.acc.grams.grams.as_slice(),
                &self.acc.cross,
                &self.acc.wj,
                Some(&self.acc.tm),
            ),
        };
        let np = self.cfg.n_lambdas();
        let mut out = vec![vec![vec![0.0; k_total]; np]; self.cfg.n_targets];
        let mut unconverged = 0u64;
        let mut attempts = 0u64;

        // Which Grams a window holds at its limit: those a row of has aged
        // out of it, the boundary snapshot holding one (review 584, M7-8).
        let boundary = view.and_then(|_| self.window_boundary_rows());
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        // One set of statistics per Gram, for the targets that read it.
        for (g, gram) in grams.iter().enumerate() {
            let readers = self.acc.grams.readers(g);
            let at_limit = boundary.as_ref().is_some_and(|(per, all)| {
                if pairwise {
                    *all > 0
                } else {
                    readers.iter().any(|&j| per[j] > 0)
                }
            });
            let (c, d, s, means) = self.standardized_in(gram, cross, &readers, CORR_BUF.take());
            // A new correlation matrix, its finiteness not yet read.
            support.reset();
            // How many of the path's first penalties have a problem with one
            // solution. The path decreases, and `l2` with it, so those that
            // do come first: the least `l2` is tried, then the next that is
            // more.
            let l2_of = |lam: f64| lam * (1.0 - self.cfg.l1_ratio);
            let mut tried = f64::NAN;
            let one_solution = (0..np)
                .rev()
                .find(|&li| {
                    let l2 = l2_of(self.cfg.lasso_path[li]);
                    let more = l2 != tried;
                    tried = l2;
                    more && face::definite(&c, k, l2)
                })
                .map_or(0, |li| li + 1);
            for (jj, &j) in readers.iter().enumerate() {
                // No row of this target inside the window: no fit to report
                // (C2). Without a window, no weight and no fit from an
                // earlier solve -- a target not seen yet -- is no fit either:
                // it kept the zeros `out` starts at, predicted as exactly 0.0
                // at every path point until the next solve once its rows
                // arrived (review round 4, CC1). One a solve has fit is
                // solved with no weight too, from the moments that hold its
                // history, which a gap ages and does not move (hard rule 8;
                // a weight past the underflow forgets as one just short of
                // it, docs/PLAN.md task 115 (c)).
                let fit_before = self
                    .beta
                    .as_ref()
                    .is_some_and(|b| !b[j].iter().flatten().any(|v| v.is_nan()));
                if wj[j] <= 0.0 && (view.is_some() || !fit_before) {
                    out[j] = vec![vec![f64::NAN; k_total]; np];
                    continue;
                }
                // The stopping rule's scale: the target's spread over the
                // rows its Gram is read from, its standard deviation with an
                // intercept and its root mean square through the origin
                // (`gramfit::sweep_tol`; task 278, D3). None where a window's
                // snapshot predates the target moments, which leaves the
                // floor `max_i |d_i|`.
                let spread = tm.map_or(0.0, |t| {
                    crate::gramfit::target_spread(t.vars()[j], t.means()[j], self.cfg.fit_intercept)
                });
                let limit = crate::gramfit::sweep_tol(self.cfg.tol, spread, &d[jj]);
                let mut b = vec![0.0; k];
                for (li, &lam) in self.cfg.lasso_path.iter().enumerate() {
                    let l1 = lam * self.cfg.l1_ratio;
                    let l2 = l2_of(lam);
                    // Where the problem has one solution, the descent starts
                    // from this penalty's own last one, which the rows since
                    // moved by their share of the weight, and steps to it
                    // ([`face::step`]): both only save sweeps (PLAN 908,
                    // SLV-02). Where it may have many, a start from its own
                    // would hold rows a window has dropped for as long as
                    // that lasts, so each penalty is swept from the one
                    // before it in the path. The first has none before it:
                    // with no window, where every row is still in the fit, it
                    // starts from its own, and under one from 0, by way of
                    // the penalties 0 is near the solution at ([`walk`]).
                    let definite = li < one_solution;
                    let own = definite || (li == 0 && self.cfg.window.is_none());
                    if let Some(prev) = self.beta.as_ref().filter(|_| own) {
                        for i in 0..k {
                            // In the new scale, where that is a number: a
                            // coefficient fitted at a spread of `1e-130` and
                            // read at one of `1e99` started the descent at
                            // `±inf` (review 2026-11-23, LASSO-3).
                            let start = prev[j][li][i + off] * s[i];
                            if s[i] > 0.0 && start.is_finite() {
                                b[i] = if self.cfg.positive {
                                    start.max(0.0)
                                } else {
                                    start
                                };
                            }
                        }
                    }
                    // A penalty with no l1 part has none where every slope
                    // vanishes.
                    if li == 0 && !own && self.cfg.l1_ratio > 0.0 {
                        let mut way = std::mem::take(&mut support.walk);
                        let vanishes = d[jj].iter().fold(0.0f64, |m, &v| {
                            m.max(if self.cfg.positive { v } else { v.abs() })
                        });
                        walk::points(l1, vanishes, limit, &mut way);
                        for &l1 in way.iter().rev() {
                            let l2 = l2_of(l1 / self.cfg.l1_ratio);
                            descend(
                                &c,
                                k,
                                &d[jj],
                                &s,
                                (l1, l2),
                                self.cfg.positive,
                                &mut b,
                                self.cfg.max_iter,
                                limit,
                                false,
                                support,
                            );
                        }
                        support.walk = way;
                    }
                    let converged = descend(
                        &c,
                        k,
                        &d[jj],
                        &s,
                        (l1, l2),
                        self.cfg.positive,
                        &mut b,
                        self.cfg.max_iter,
                        limit,
                        definite,
                        support,
                    );
                    // Out of sweeps before `tol`: the fit is where the
                    // descent stopped, and it is counted (review 2026-09-12,
                    // S11: nothing wrote `solve_failures`) -- unless the
                    // Gram's rows are too few for its features, where no
                    // data could have settled in the sweeps allowed, and
                    // the stream is still growing toward enough of them
                    // (`gramfit::young`, which gives the argument; a decay
                    // that holds the Kish size under the bound for good
                    // is no warm-up). Asked only of a descent that failed:
                    // a solve past its warm-up pays nothing for it.
                    attempts += 1;
                    if !converged
                        && !crate::gramfit::young(
                            gram.n_kish(),
                            // A window's Kish size is of the rows inside
                            // it, which the live Gram's scale does not
                            // describe. Once a row of this Gram has aged out
                            // of the window, the window holds its span's
                            // rows however long the stream: it is at its
                            // limit, as a Gram whose scale has run to 0
                            // (task 526). Until then the window holds every
                            // row of it and the live Gram, its scale
                            // included, is the fit's: a target that joins
                            // after other rows aged out is still warming up
                            // (review 584, M7-8).
                            if at_limit {
                                0.0
                            } else {
                                self.acc.grams.grams[g].prior_scale()
                            },
                            s.iter().filter(|&&v| v > 0.0).count(),
                            self.cfg.fit_intercept,
                            l2,
                            (self.cfg.max_iter, self.cfg.tol),
                        )
                    {
                        unconverged += 1;
                    }
                    // Unscale and recover the intercept, from the target's
                    // own means.
                    let coefs = &mut out[j][li];
                    for i in 0..k {
                        coefs[i + off] = if s[i] > 0.0 { b[i] / s[i] } else { 0.0 };
                    }
                    if self.cfg.fit_intercept {
                        let mut b0 = cross.my[j];
                        for i in 0..k {
                            b0 -= means[jj][i] * coefs[i + off];
                        }
                        coefs[0] = b0;
                    }
                }
            }
            if c.capacity() <= CORR_KEEP {
                CORR_BUF.set(c);
            }
        }
        self.solve_failures += unconverged;
        self.solve_attempts += attempts;
        self.beta = Some(Fit(out));
    }

    /// The schedule restarted, as after a solve.
    fn restart_schedule(&mut self) {
        self.since_solve.restart();
        self.rows_since_solve = 0;
        self.weight_since_solve = 0.0;
    }
}

/// Coordinate descent at one point of the path: sweeps of [`cd_sweep`]
/// below [`split::SPLIT_MIN_K`] features, of [`split::cd_sweep_split`] from
/// it, until the largest move settles below `limit` (`gramfit::settled`)
/// or `max_iter` sweeps have run; whether it settled. Out of line, so the
/// sweep compiles on its own rather than inside the solve: there its run
/// over a row lost its fusion and kept its bounds checks when the solve's
/// body moved (2.5% more instructions in `lasso_k20` on x86, task 374).
/// Below the floor nothing but the one comparison is added to the chained
/// descent: no pass over `c` (task 479: the prototype's check of `c` at
/// every width cost 2.5% to 4% a row at 20 features on x86). A call per sweep
/// rather than per path point cost `lasso` 16% more instructions a row at
/// four features on arm64. `c` is its own transpose to the bit, as
/// `standardized` makes it.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn descend(
    c: &[f64],
    k: usize,
    d: &[f64],
    s: &[f64],
    (l1, l2): (f64, f64),
    positive: bool,
    b: &mut [f64],
    max_iter: u32,
    limit: f64,
    definite: bool,
    support: &mut Support,
) -> bool {
    debug_assert!(is_symmetric(c, k), "the sweeps read a column as a row");
    let split = k >= split::SPLIT_MIN_K;
    // The sweep before's largest move, the sweeps since the last exact step,
    // and how many systems the next may solve.
    let mut before = f64::NAN;
    let mut since = None;
    let mut systems = 1u32;
    for sweep in 0..max_iter {
        let delta = if positive {
            if split {
                split::cd_sweep_split::<true>(
                    c,
                    k,
                    d,
                    s,
                    l1,
                    l2,
                    b,
                    &mut support.acc,
                    &mut support.finite,
                )
            } else {
                cd_sweep::<true>(c, k, d, s, l1, l2, b, &mut support.acc)
            }
        } else if split {
            split::cd_sweep_split::<false>(
                c,
                k,
                d,
                s,
                l1,
                l2,
                b,
                &mut support.acc,
                &mut support.finite,
            )
        } else {
            cd_sweep::<false>(c, k, d, s, l1, l2, b, &mut support.acc)
        };
        if crate::gramfit::settled(delta, limit) {
            // A descent that ran to infinities settles on NaN moves, which
            // `max` dropped: not converged.
            return crate::gramfit::finite(b);
        }
        since = since.map(|s| s + 1);
        if definite && face::due(since, k, b, (before, delta), limit) {
            if sweep >= max_iter / 4 {
                systems = (2 * systems).min(k as u32);
            }
            face::step(c, k, d, (l1, l2), positive, b, systems);
            since = Some(0);
        }
        before = delta;
    }
    false
}

/// What the sweeps read beside the problem: whether the split sweep may
/// leave a zero coefficient's column out, and the partial sums' buffer.
#[derive(Default)]
struct Support {
    /// Whether every entry of the correlation matrix is finite, so a term
    /// `c_ij * 0` is exactly 0 and leaving it out changes no bit of the
    /// sum. With a NaN or an infinity in `c` that term is NaN, and the
    /// split sweep takes it off. `None` until a split sweep first meets a
    /// zero coefficient, which reads it ([`split::all_finite`]) for the
    /// matrix's every later sweep: a solve whose coefficients are all
    /// nonzero, and the chained sweep below [`split::SPLIT_MIN_K`]
    /// features, never read it.
    finite: Option<bool>,
    /// The partial sums a sweep keeps for the coordinates not yet reached.
    acc: Vec<f64>,
    /// The penalties walked through to the path's first ([`walk`]).
    walk: Vec<f64>,
}

impl Support {
    /// For a new correlation matrix: its finiteness not yet read. The
    /// buffer keeps what it holds.
    fn reset(&mut self) {
        self.finite = None;
    }
}

/// Whether the `k × k` row-major `c` equals its transpose to the bit, in
/// every entry: the same bits at `(i, j)` and `(j, i)`, a NaN's payload too.
fn is_symmetric(c: &[f64], k: usize) -> bool {
    c.len() == k * k
        && (0..k).all(|i| (0..i).all(|j| c[i * k + j].to_bits() == c[j * k + i].to_bits()))
}

/// The soft-thresholded coordinate: `sign(rho) * max(|rho| - l1, 0)` over
/// `denom`, with the exact 0 inside `[-l1, l1]`, or when `POSITIVE` is true
/// `max(rho - l1, 0) / denom` (zero for any `rho <= l1`).
#[inline(always)]
fn soft_over<const POSITIVE: bool>(rho: f64, l1: f64, denom: f64) -> f64 {
    if rho > l1 {
        (rho - l1) / denom
    } else if !POSITIVE && rho < -l1 {
        (rho + l1) / denom
    } else {
        0.0
    }
}

/// One sweep of coordinate descent over the `k` standardized coefficients
/// `b`, in order, against the correlation matrix `c` (row-major `k × k`),
/// the cross-correlations `d` and the penalties `l1`, `l2`; a feature of
/// scale `s_i = 0` is held at 0. Returns the largest move. Each coefficient
/// is the soft-thresholded `rho = d_i − Σ_{j≠i} c_ij b_j` over
/// `c_ii + l2`, the terms taken off `d_i` one at a time in the order `j`
/// runs: the coefficients this sweep has set (`j < i`), then the sweep's
/// starting ones (`j > i`).
///
/// **Two chains.** Taken off in that order, `rho_i` is one chain of
/// subtractions, each waiting for the one before (about two cycles a term,
/// the latency of the subtraction, measured at 2.4 cycles a term at 2.6
/// instructions a cycle: the loop is bound by that chain, not by its
/// branches or its loads), `k` terms a coordinate and `b_i` waiting for
/// the last. The terms of the first run, `j < i`, are known one coordinate
/// at a time and all before `b_{i-1}`'s: the chain has to wait for `b_{i-1}`
/// only to take off `c_{i,i-1} b_{i-1}`, the last of them, and then
/// the second run. So the first run is taken off ahead of time, as a second
/// chain beside the second run of the coordinate before: `acc[m]` holds
/// `d_m` with the terms `c_mj b_j` taken off for the `j` set so far, in
/// order, so when coordinate `j` has its `b_j` every `acc[m]`, `m > j`,
/// takes off `c_mj b_j` (the column `j` of `c`, which is its row `j`: `c`
/// is symmetric to the bit). That update runs in the loop of coordinate
/// `j + 1`'s second run, beside its chain; its own term goes in first,
/// before the chain starts. Each `acc[m]` is the same chain of subtractions
/// of the same products in the same order as the one-chain sweep's, so the
/// same bits; what is left on the path to `b_i` is the second run alone,
/// `k - i - 1` terms: half the terms in all, the other half beside them.
/// A coordinate held at 0 still has its column taken off, as the term
/// `c * 0` is in the one-chain sweep (`NaN` where `c` is not finite).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cd_sweep<const POSITIVE: bool>(
    c: &[f64],
    k: usize,
    d: &[f64],
    s: &[f64],
    l1: f64,
    l2: f64,
    b: &mut [f64],
    acc: &mut Vec<f64>,
) -> f64 {
    let mut max_delta: f64 = 0.0;
    if k == 0 {
        return max_delta;
    }
    acc.clear();
    acc.extend_from_slice(d);
    // Coordinate `i - 1`'s new coefficient, its column not yet taken off
    // `acc[i..]`.
    let mut pending: Option<(usize, f64)> = None;
    let rows = c.chunks_exact(k).zip(s);
    for (i, (row, &si)) in rows.take(k).enumerate() {
        let Some((acc_i, acc_after)) = acc[i..].split_first_mut() else {
            break;
        };
        let (bl, br) = b.split_at_mut(i + 1);
        let Some((&cii, row_after)) = row[i..].split_first() else {
            break;
        };
        // The column of the coordinate before, from this coordinate down:
        // `c[p][i..]`, its first entry this coordinate's own.
        let column = |p: usize| &c[p * k + i..(p + 1) * k];
        if si <= 0.0 {
            bl[i] = 0.0;
            if let Some((p, bp)) = pending {
                for (a, cpj) in acc_after.iter_mut().zip(&column(p)[1..]) {
                    *a -= cpj * bp;
                }
            }
            pending = Some((i, 0.0));
            continue;
        }
        let mut rho = *acc_i;
        match pending {
            None => {
                for (cij, bj) in row_after.iter().zip(br.iter()) {
                    rho -= cij * bj;
                }
            }
            Some((p, bp)) => {
                let Some((&cpi, column_after)) = column(p).split_first() else {
                    break;
                };
                rho -= cpi * bp;
                // Four terms of the chain and four of the column at a
                // time, so the column's go as vectors.
                const W: usize = 4;
                let ((ci, c_rest), (bi, b_rest)) =
                    (row_after.as_chunks::<W>(), br.as_chunks::<W>());
                let ((pi, p_rest), (ai, a_rest)) = (
                    column_after.as_chunks::<W>(),
                    acc_after.as_chunks_mut::<W>(),
                );
                for (((cc, bb), pp), aa) in ci.iter().zip(bi).zip(pi).zip(ai) {
                    for l in 0..W {
                        rho -= cc[l] * bb[l];
                    }
                    for l in 0..W {
                        aa[l] -= pp[l] * bp;
                    }
                }
                for (((cij, bj), cpj), a) in c_rest.iter().zip(b_rest).zip(p_rest).zip(a_rest) {
                    rho -= cij * bj;
                    *a -= cpj * bp;
                }
            }
        }
        let newb = soft_over::<POSITIVE>(rho, l1, cii + l2);
        max_delta = max_delta.max((newb - bl[i]).abs());
        bl[i] = newb;
        pending = Some((i, newb));
    }
    max_delta
}

/// A late row's squared selection errors for target `j` (PLAN 670): one per
/// path point of `row`, NaN where it is not a number, as the selection
/// scores them. Out of [`Lasso`]'s step and cold, so the rows learned in
/// order pay one test for it.
#[cold]
#[inline(never)]
fn late_errors(late_err: &mut Vec<Option<Vec<f64>>>, j: usize, yj: f64, row: &[f64]) {
    late_err.resize(j, None);
    late_err.push(Some(
        row.iter()
            .map(|&p| {
                let e = yj - p;
                if (e * e).is_finite() { e * e } else { f64::NAN }
            })
            .collect(),
    ));
}

impl OnlineModel for Lasso {
    fn unsolved_fit_bytes(&self) -> u64 {
        Lasso::unsolved_fit_bytes(self).saturating_add(self.acc.tm.unwritten_bytes())
    }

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

    /// The window keys the row's snapshot by its stamp (task 175), and the
    /// solve cadence measures its clock by it (task 180).
    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        self.since_solve.stamp_next(stamp);
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
    }

    /// On the row clock the solve cadence counts from a row before the
    /// first, as `max_rows_between_solves` does (task 278, D13).
    fn stamp_next_on_rows(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        self.since_solve.stamp_next_on_rows(stamp);
        self.settle_at(stamp);
    }

    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_budget(budget);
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
    /// `sqrt(1 + df / n_kish)` per (target, path point), as it stands
    /// before the row: `df` the coefficients the last solve left active
    /// plus the intercept where one is fitted, `n_kish` Kish's size behind
    /// the target's Gram (the module doc). Infinite before the first solve,
    /// for a slot no solve has fit, and where the Gram has no weight.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        let (m, np) = (self.cfg.n_targets, self.cfg.n_lambdas());
        out.clear();
        out.resize(m * np, f64::INFINITY);
        let Some(beta) = self.beta.as_deref() else {
            return true;
        };
        let kish = self.gram_kish();
        let off = usize::from(self.cfg.fit_intercept);
        for (j, path) in beta.iter().enumerate() {
            let Some(n) = kish.get(self.acc.grams.of[j]).copied().flatten() else {
                continue;
            };
            if n.is_nan() || n <= 0.0 {
                continue;
            }
            for (li, b) in path.iter().enumerate() {
                if b.iter().any(|v| v.is_nan()) {
                    continue;
                }
                let active = b[off..].iter().filter(|v| **v != 0.0).count();
                let df = (active + off) as f64;
                out[j * np + li] = (1.0 + df / n).sqrt();
            }
        }
        true
    }

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.window_weights() {
            Some((_, wj)) => out.extend_from_slice(&wj),
            None => out.extend_from_slice(&self.acc.wj),
        }
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// The Grams keep their sums of squares whatever the floor, so the
    /// floor reads them from the first row, a loaded state's too.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    /// Each target's Gram's Kish size, inside the window under one, as the
    /// target's weight is read ([`Self::gram_kish_into`]).
    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.targets_kish(out)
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
        // (`OnlineModel`), `lam_selected` NaN with the slots: a feature that
        // is not a number reached the Gram through the zero-weight update's
        // `0 · d` (docs/PLAN.md task 183).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        // The row's weight in the selection's memory: its weight, unless it
        // comes behind newer rows and the memory is not the model's.
        let w_sel = match self.row_age.take_both() {
            Some(late) if self.cfg.select_half_life.is_some() => {
                self.late_selection_weight(weight, late)
            }
            _ => weight,
        };
        // The window cut at this row's stamp, and a due solve run, before
        // the row is read (PLAN 688), unless the caller holds it.
        if !std::mem::take(&mut self.settle_held.0) {
            self.settle_for_step(d_clock);
        }
        let m = self.cfg.n_targets;
        let np = self.cfg.n_lambdas();
        // A history the decay leaves in the subnormal range of the row it
        // meets is forgotten, as one the decay takes to exactly 0 is, from
        // 1075 half-lives on: its share of the weight after the row,
        // `lam·W / (lam·W + w)`, below the smallest normal double. One
        // half-life short of the underflow, `2^-1074` of the history's
        // weight gave each feature a spread of its own, which the
        // standardized descent divided by, and the solve on the row read the
        // old fit back, 4.66 from the stream whose decay underflowed
        // (docs/PLAN.md task 215). Every Gram's weight and every target's is
        // at most the all-row weight, so below it each of them is too. A
        // history of no weight, at the head of a stream, has nothing to
        // forget, and the row's decay stands (the Grams' prior scale reads
        // it). One target's own history, the others going on, is its rule
        // in `gaps::Acc::learn` (task 217).
        let lam_decay =
            crate::gaps::decay_into(self.cfg.decay.factor(d_clock), self.acc.cross.w, weight);
        // A window without decay subtracts its snapshots' Kish sums as pairs
        // (PLAN 778): kept from the first row, or from the first after a
        // state saved before them is loaded.
        if self.win.is_some() && !self.cfg.decay.decays() {
            self.acc.keep_square_lo();
        }
        if self.zbuf.len() != self.cfg.k_total() {
            self.zbuf = vec![0.0; self.cfg.k_total()];
        }
        if self.cfg.fit_intercept {
            self.zbuf[0] = 1.0;
            self.zbuf[1..].copy_from_slice(x);
        } else {
            self.zbuf.copy_from_slice(x);
        }

        // ---- predict every path point (state before the update) ----
        // `lam_selected` is read here too: the selection as it stood coming
        // into this row, like everything else a `Step` reports, so pairing it
        // with this row's `pred_<lambda>` slots is an out-of-sample choice.
        // The fit's own prediction where `min_weight` withholds the output
        // alone, which the selection scores whatever the gate says; the
        // output's, which the gate held back, in a state written before
        // schema 64 (`LassoCfg::min_weight_holds_learning`; task 278, D10).
        let holds = self.cfg.min_weight_holds_learning;
        let weights = self.window_weights();
        self.predict_with_into(x, weights.as_ref(), holds, out);
        // Each target by its Kish size before the row (review 2.2 A, B1).
        let withheld = self.floor_withholds(out.n_eff, &mut out.target_kish);
        // The predictions the selection scores: the ones the row was served,
        // where the caller held it for its label and hands them
        // ([`OnlineModel::score_served_next`]; Fable 2026-12-10, Q2), else
        // the step's own, which with no delay is the read the row was
        // served. Taken out for the row, put back after it: a row learned in
        // place reads the flag alone.
        let served = self.served.set.then(|| std::mem::take(&mut self.served));
        let pred: &[f64] = match &served {
            Some(s) if s.pred.len() == out.pred.len() => &s.pred,
            _ => &out.pred,
        };
        // Each target's own weight before the row, inside the window under
        // one: what its own `min_weight` is checked against, here as on the
        // output (hard rule 8), where the gate holds learning back.
        let own: &[f64] = weights.as_ref().map_or(&self.acc.wj, |(_, wj)| wj);
        // Otherwise each Gram's Kish size before the row, inside the window
        // under one, checked against the floor (review 584, M7-6).
        let mut kish = self.kish.take();
        let sizes = kish.get();
        if holds {
            sizes.before.clear();
        } else {
            self.gram_kish_into(&mut sizes.before);
        }
        let before = &sizes.before;
        let floor = self.cfg.floor() as f64;

        // ---- the window moves to this row ----
        // The snapshot is every accumulator before this row, decayed to this
        // row's clock, so subtracting it later retains this row and after.
        // The selection's part too: its errors and weights before this row's
        // error is folded in, aged over the row by the selection's own decay.
        // It was taken after, with the weight aged twice, and the choice
        // below read the window as it stood a row earlier (PLAN task 95).
        let sel_lam = self.select_decay().factor(d_clock);
        // A row older than the newest snapshot, learned when its label came
        // (PLAN 670): taken into the snapshots below, once its selection
        // errors are known.
        let late = self.win.as_ref().is_some_and(|w| w.snaps.next_is_late());
        let mut late_err: Vec<Option<Vec<f64>>> = Vec::new();
        if let Some(win) = self.win.as_mut().filter(|_| !late) {
            // Built inside the closure so the snapshot is only formed on the
            // rows `offer` keeps, not on every row (review 2026-09-18, P1).
            // Two products: the moments' decay and the selection's
            // (`Snapshots::cut`'s `which`, 0 and 1; docs/PLAN.md task 275).
            win.snaps
                .learn_decayed(&mut win.clock, d_clock, &[lam_decay, sel_lam], || LassoOf {
                    acc: crate::gaps::AccSnapOf {
                        acc: &self.acc,
                        lam: lam_decay,
                    },
                    sel_w: &self.sel_w,
                    sel_lam,
                    sel_err: &self.sel_err,
                });
        }

        // ---- lambda selection: EW mean squared OOS error, free from preds ----
        // A target's errors count once its Gram's Kish size reaches a row
        // per coefficient, the model's floor, whatever `min_weight` says. Where
        // the gate holds learning back they count from the row where its
        // own weight reaches its own `min_weight`: a row its threshold
        // withholds from the output adds none, so its choice is the same
        // whatever the other targets' thresholds, which the model's own gate
        // takes the least of (review 2026-10-05, CA3).
        for j in 0..m {
            let aged = sel_lam * self.sel_w[j];
            let shown = if holds {
                own[j] >= self.cfg.min_weight_of(j)
            } else {
                self.kish_of(before, j) >= floor
            };
            // Each path point is scored where its squared error is a
            // number: a prediction withheld as not finite, or an error whose
            // square overflows, would leave that point's mean error NaN or
            // infinite for good, and NaN loses every comparison below, the
            // choice stuck where it stood (review fable2, C8). A point that
            // is not keeps its mean as it was, and is out of the choice on
            // this row; the others are scored. The row was once scored only
            // where every point was, so one point that failed -- the least
            // penalised, the likeliest -- stopped the selection for all
            // (review 584, M7-8).
            // Read again where it is needed rather than kept in a buffer: a
            // row's selection allocates nothing.
            let row = &pred[j * np..(j + 1) * np];
            let fine = |yj: f64, p: f64| ((yj - p) * (yj - p)).is_finite();
            let scored =
                y[j].filter(|&yj| shown && w_sel > 0.0 && row.iter().any(|&p| fine(yj, p)));
            match scored {
                Some(yj) => {
                    if late {
                        late_errors(&mut late_err, j, yj, row);
                    }
                    let w_new = aged + w_sel;
                    let (a, b) = (aged / w_new, w_sel / w_new);
                    for li in 0..np {
                        if fine(yj, pred[j * np + li]) {
                            let e = yj - pred[j * np + li];
                            self.sel_err[j][li] = a * self.sel_err[j][li] + b * e * e;
                        }
                    }
                    self.sel_w[j] = w_new;
                }
                _ => {
                    // No error to fold -- the target is null, not predicted
                    // or below its own threshold, or the row has no weight --
                    // so the errors only age. A zero-weight row folded in the
                    // mean form is `0/0` before the first error, and the NaN
                    // it left in every `sel_err` never washed out: every
                    // comparison below false, the choice stuck at the
                    // heaviest penalty (hard rule 9; review 2026-09-12, C7).
                    self.sel_w[j] = aged;
                    if aged <= 0.0 {
                        continue;
                    }
                }
            }
            // Under a `window`, the path point is chosen on the error
            // *inside* it: selecting on the whole history while fitting on
            // the window would pick a lambda for rows the coefficients no
            // longer see. And it is chosen again on every row, scored or
            // not, since the rows inside the window change on every row; a
            // choice left standing from the last scored row read errors the
            // window had since dropped (PLAN task 95). Without a window only
            // the common age moved, and the choice is the one it was.
            if let Some(err) = self.window_sel_err(j, y[j].is_some() && weight > 0.0) {
                let out = |li: usize| scored.is_some_and(|yj| !fine(yj, row[li]));
                let mut best: Option<usize> = None;
                for li in (0..np).filter(|&li| !out(li)) {
                    if best.is_none_or(|b| err[li] < err[b]) {
                        best = Some(li);
                    }
                }
                if let Some(best) = best {
                    self.sel_idx[j] = best;
                }
            }
        }

        // The buffer back, for the next row held, which sets it again.
        if let Some(s) = served {
            self.served = Served {
                set: false,
                pred: s.pred,
            };
        }

        // ---- update accumulators ----
        // Read before the row moves the target weights, where the gate holds
        // learning back; after it, from the counts it moved, otherwise.
        let mut own_first = holds && self.own_first_solve(y, lam_decay, weight);
        if holds || weight <= 0.0 {
            sizes.pre.clear();
        } else {
            self.gram_kish_into(&mut sizes.pre);
        }
        if late {
            self.absorb_late_row(y, late_err, [lam_decay, sel_lam], (weight, w_sel));
        }
        self.acc
            .learn(&self.zbuf, y, lam_decay, weight, self.cfg.target_gaps);
        if late {
            self.acc.forget_runs();
        }
        own_first =
            own_first || (!holds && self.reaches_floor(y, weight, &sizes.pre, &mut sizes.now));
        self.kish.put(kish);

        // The clock since the last solve, on the row's stamp (task 180).
        self.since_solve.step(d_clock);
        // A zero-weight row is clock alone (hard rule 9): no row of the row
        // cap, and never a solve. One the clock or the weight's share brings
        // due on it is due on the next row with weight too, so it waits for
        // that row, and the solves fall where they fall without it
        // (`ewridge`'s rule, docs/PLAN.md task 214: a clock-due solve fired
        // on the zero-weight row, before the next row's data, and the fit
        // read until the next solve moved 4.2e-2).
        // `min_weight` withholds the output; the selection scored it.
        if withheld {
            self.withhold_short(&out.target_kish, &mut out.pred, np);
        }
        if weight <= 0.0 {
            return;
        }
        // A weight here is usable, finite and `>= 0` (`OnlineModel::step`;
        // `refused_step` steps a row whose weight is not as a row of 0).
        self.rows_since_solve += 1;
        self.weight_since_solve += weight;
        // The explicit cadence: the clock or the row cap since the last
        // solve, or, in its first period, since the model's start. Not read
        // under a weight share, whose rows it leaves as they were.
        let explicit = self.cfg.solve_share.is_none()
            && (crate::since::clock_due(&self.since_solve, self.cfg.solve_every)
                || self.rows_since_solve >= self.cfg.max_rows_between_solves);
        let first = self.first_period_by_share && self.cfg.solve_share.is_none();
        let by_share = |share: f64| self.weight_since_solve >= share * self.n_eff();
        let by_cadence = match self.cfg.solve_share {
            Some(share) => by_share(share),
            // Until the explicit cadence's first period has passed, the
            // default schedule's solves too (`since::FirstPeriod`).
            None => explicit || (first && by_share(crate::DEFAULT_SOLVE_SHARE)),
        };
        // A target's first solve fires on the row its Gram's Kish size in
        // the fit reaches the floor (`Self::reaches_floor`) -- a
        // fresh model's first solve, and a target that joins after it, which
        // waited for the cadence's next solve, null until then (review
        // round 4, CC1; docs/PLAN.md task 195, S9b). Where the gate holds
        // learning back (a state written before schema 64) a fresh model's
        // fires on the row its weight reaches `min_weight`, and a target's
        // own on the row its own weight first reaches its own (task 278,
        // D10; `Self::own_first_solve`).
        let due = by_cadence
            || self.rows_since_solve >= self.cfg.max_rows_between_solves
            || (holds
                && self.beta.is_none()
                && self.fit_age != Some(crate::FitAge::Due)
                && self.n_eff() >= self.cfg.min_weight)
            || own_first;
        if due {
            let period = crate::since::FirstPeriod::keep(
                first && !explicit,
                &self.since_solve,
                self.rows_since_solve,
            );
            self.solve_or_mark();
            self.first_period_by_share &= !(first && explicit);
            period.put_back(&mut self.since_solve, &mut self.rows_since_solve);
        } else if self.fit_age == Some(crate::FitAge::Current) {
            self.fit_age = None;
        }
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
        let own = std::mem::take(&mut self.cfg.target_min_weight);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        self.cfg.target_min_weight = own;
        out
    }

    fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let own = std::mem::take(&mut self.cfg.target_min_weight);
        let mut out = Step::default();
        OnlineModel::predict_settled_into(self, x, y, d_clock, &mut out);
        self.cfg.min_weight = floor;
        self.cfg.target_min_weight = own;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        if let Some(copy) = self
            .next_stamp(d_clock)
            .and_then(|now| self.copy_read_at(now))
        {
            return copy.predict_with(x, copy.window_weights().as_ref(), true);
        }
        self.predict_with(x, self.window_weights().as_ref(), true)
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        if self.win.is_some() {
            self.settle_held.0 = true;
        }
    }

    fn score_served_next(&mut self, served: &[f64]) {
        self.served.set = true;
        self.served.pred.clear();
        self.served.pred.extend_from_slice(served);
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn solved_copy(&self) -> Option<Self> {
        self.copy_solved()
    }

    fn window_emptied(&self) -> bool {
        self.win.as_ref().is_some_and(|w| w.snaps.is_emptied())
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        let win = self.win.as_ref()?;
        (self.fit_age == Some(crate::FitAge::Due) || win.snaps.moves_at(stamp))
            .then(|| win.snaps.cut_key_at(stamp))
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.win.as_ref().is_some_and(|win| {
            (self.fit_age == Some(crate::FitAge::Due) || win.snaps.moves_at(stamp))
                && win.snaps.cut_holds(stamp, key)
        })
    }

    fn predict_settled_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        *out = match crate::model::refused_predict(self, x, d_clock) {
            Some(refused) => refused,
            None => self.predict_with(x, self.window_weights().as_ref(), true),
        };
    }

    fn state(&self) -> State {
        State::new(ModelState::Lasso(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Lasso(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("lasso", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                // The selection fields too: `sel_idx` indexes `lasso_path`
                // in `lam_selected`, and a window is carried exactly when
                // the cfg asks for one (review 2026-09-18, B3).
                let np = m.cfg.n_lambdas();
                let selection = m.sel_err.len() == n
                    && m.sel_err.iter().all(|e| e.len() == np)
                    && m.sel_w.len() == n
                    && m.sel_idx.len() == n
                    && m.sel_idx.iter().all(|&i| i < np)
                    && (m.cfg.target_min_weight.is_empty() || m.cfg.target_min_weight.len() == n)
                    && m.beta.as_ref().is_none_or(|b| {
                        b.len() == n
                            && b.iter()
                                .all(|t| t.len() == np && t.iter().all(|c| c.len() == k))
                    })
                    && m.win.is_some() == m.cfg.window.is_some()
                    && (m.fit_age.is_none() || m.win.is_some());
                if !m.acc.has_shape(n, k) || !selection {
                    return Err(crate::model::damaged(
                        "lasso",
                        "its running sums have the wrong shape",
                    ));
                }
                // Every snapshot of the window too (review 2026-10-06, CA2).
                if let Some(win) = &m.win
                    && !win
                        .snaps
                        .iter()
                        .all(|s| s.has_shape(n, k, np) && s.acc.lows_follow(&m.acc))
                {
                    return Err(crate::model::damaged(
                        "lasso",
                        "the snapshots it keeps for its hard window have the wrong shape",
                    ));
                }
                // Weights across the live accumulators, selection state, and
                // window snapshots (review 2026-11-23, STATE-3).
                let non_neg = |v: f64| v.is_finite() && v >= 0.0;
                let weights_ok = m.acc.has_valid_weights()
                    && non_neg(m.weight_since_solve)
                    && m.sel_w.iter().copied().all(non_neg)
                    && m.sel_err.iter().flatten().copied().all(non_neg)
                    && m.win.as_ref().is_none_or(|win| {
                        non_neg(win.clock) && win.snaps.iter().all(|s| s.has_valid_weights())
                    });
                if !weights_ok {
                    return Err(crate::model::damaged(
                        "lasso",
                        "its saved weights hold a value no stream writes",
                    ));
                }
                // The runs follow the window, not the file (review 2026-09-26,
                // C4; `EwCovModel::restore` says why).
                match m.cfg.window {
                    None => m.acc.set_runs_off(),
                    Some(_) if !m.acc.keeps_runs() => {
                        return Err(crate::model::damaged(
                            "lasso",
                            "it has a hard window, but it saved nothing its window reads",
                        ));
                    }
                    Some(_) => {}
                }
                m.zbuf = vec![0.0; k];
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "lasso",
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
        self.cfg.n_targets * self.cfg.n_lambdas()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod descent;

    /// The selection scores the predictions the row was served where a
    /// caller hands them ([`OnlineModel::score_served_next`]; Fable
    /// 2026-12-10, Q2). Handed the step's own read of the row -- what a row
    /// learned in place was served -- nothing moves, to the bit: the state
    /// after every row is the plain stream's. Handed other predictions, the
    /// selection scores those: its errors move and the step's read does not.
    #[test]
    fn the_selection_scores_the_predictions_handed_and_the_read_alone_moves_nothing() {
        let mut c = cfg(2, 2, vec![0.5, 0.05, 0.0]);
        c.min_weight = 0.0;
        c.decay = Decay::Halflife(20.0);
        let (mut plain, mut handed, mut other) = (
            Lasso::new(c.clone()).unwrap(),
            Lasso::new(c.clone()).unwrap(),
            Lasso::new(c).unwrap(),
        );
        let mut s = 11u64;
        let mut lcg = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let bytes = |m: &Lasso| rmp_serde::to_vec(&m.state()).unwrap();
        let mut moved = false;
        for i in 0..200 {
            let x = [lcg(), lcg()];
            let y = [
                Some(0.3 + 1.5 * x[0] + 0.2 * lcg()),
                (i % 7 != 3).then(|| -x[1] + 0.4 * lcg()),
            ];
            let d = if i % 11 == 0 { 3.0 } else { 1.0 };
            let read = handed.predict(&x, d).pred;
            handed.score_served_next(&read);
            let want = plain.step(&x, &y, d, 1.0);
            let got = handed.step(&x, &y, d, 1.0);
            assert_eq!(bytes(&plain), bytes(&handed), "row {i}");
            assert_eq!(
                want.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "row {i}"
            );
            // A served read half the step's: its errors are not the step's.
            let read: Vec<f64> = other.predict(&x, d).pred.iter().map(|p| 0.5 * p).collect();
            other.score_served_next(&read);
            other.step(&x, &y, d, 1.0);
            moved |= other.sel_err != plain.sel_err;
        }
        assert!(moved, "the predictions handed are the ones scored");
    }

    /// The warm start reads the last solve's coefficient in the new
    /// scale only where that is a number (review 2026-11-23, LASSO-3): a
    /// feature whose spread was `1e-130` beside a target near `1e99` has a
    /// coefficient near `1e229`, finite, and once rows at `1e99` widen its
    /// spread the standardized start `β · s` was infinite. The descent ran
    /// from infinities, and the fit was NaN, its prediction withheld for
    /// good. Started at 0 there, the solve converges and predicts.
    #[test]
    fn a_warm_start_past_the_largest_double_starts_at_zero() {
        for k in [2, split::SPLIT_MIN_K + 5] {
            let mut c = cfg(k, 1, vec![0.0]);
            c.min_weight = 0.0;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            let mut lcg = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            let row = |u: f64, scale: f64, v: &mut dyn FnMut() -> f64| -> Vec<f64> {
                // The last coordinate, so every other one reads its start.
                (0..k)
                    .map(|i| if i == k - 1 { scale * u } else { v() })
                    .collect()
            };
            for _ in 0..3 * k {
                let u = lcg();
                let x = row(u, 1e-130, &mut lcg);
                m.step(&x, &[Some(1e99 * u)], 1.0, 1.0);
            }
            let fit = m.coefficients().expect("a fit")[0][0][k];
            assert!(fit.abs() > 1e220 && fit.is_finite(), "{fit:e}");
            let before = m.solve_failures;
            let mut last = f64::NAN;
            for _ in 0..3 * k {
                let u = lcg();
                let x = row(u, 1e99, &mut lcg);
                last = m.step(&x, &[Some(0.5 * u)], 1.0, 1.0).pred[0];
            }
            assert!(last.is_finite(), "k {k}: {last}");
            assert_eq!(m.solve_failures, before, "k {k}");
        }
    }

    /// A descent that runs to infinities has not converged (review
    /// 2026-11-23, LASSO-1): on a symmetric `c` that is not positive
    /// semidefinite, `[[1, 2], [2, 1]]` (a window's subtraction can leave a
    /// correlation past 1), each sweep multiplies the moves until they are
    /// `±inf`, where `|inf − inf|` is NaN and `f64::max` dropped it, so a
    /// sweep of NaN moves read as one of none and settled. Under both sweeps:
    /// the one-chain one at two features and the split one at its threshold
    /// (the bad pair beside an identity).
    #[test]
    fn a_descent_that_diverges_is_not_converged() {
        for k in [2, split::SPLIT_MIN_K] {
            let mut c = vec![0.0; k * k];
            for i in 0..k {
                c[i * k + i] = 1.0;
            }
            c[1] = 2.0;
            c[k] = 2.0;
            let d: Vec<f64> = (0..k)
                .map(|i| if i < 2 { 1.0 - 0.5 * i as f64 } else { 0.1 })
                .collect();
            let s = vec![1.0; k];
            let mut b = vec![0.0; k];
            let mut support = Support::default();
            let converged = descend(
                &c,
                k,
                &d,
                &s,
                (0.0, 0.0),
                false,
                &mut b,
                5000,
                1e-9,
                false,
                &mut support,
            );
            assert!(
                !converged || b.iter().all(|v| v.is_finite()),
                "k {k}: settled at {:?}",
                &b[..2]
            );
            assert!(!converged, "k {k}: {:?}", &b[..2]);
        }
    }

    /// A selection index past the path is refused, where it loaded and
    /// panicked in `lam_selected` (review 2026-09-18, B3); so is a threshold
    /// for a target there is not (CA3), which the cfg's own check refuses
    /// by name since every `restore` runs it (review 2026-10-06, CF4).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Lasso::new(cfg(2, 1, vec![0.1, 0.01])).unwrap();
        type Corrupt<'a> = (&'a str, fn(&mut Lasso));
        let corrupt: [Corrupt; 2] = [
            ("wrong shape", |l| l.sel_idx[0] = 2),
            ("but it lists 2 for 1 target.", |l| {
                l.cfg.target_min_weight = vec![1.0; 2]
            }),
        ];
        for (says, f) in corrupt {
            let mut s = m.state();
            let ModelState::Lasso(inner) = &mut s.model else {
                unreachable!()
            };
            f(inner);
            match Lasso::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains(says), "{e}"),
                other => panic!("{other:?}"),
            }
        }
    }

    /// A window's snapshots are held to the cfg's shape: a snapshot whose
    /// selection weights or errors are a target short, or whose errors are
    /// a path point short, loaded, and `window_sel_err` read `old.sel_w[1]`
    /// of a one-entry vector on the next row (review 2026-10-06, CA2). The
    /// accumulators a snapshot holds are `ewridge`'s, and its tests hold
    /// them.
    #[test]
    fn a_window_snapshot_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let mut c = cfg(2, 2, vec![0.1, 0.0]);
        c.window = Some(12.0);
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 30, 23);
        let m = run(c, &rows);
        assert!(m.view().is_some(), "rows have aged out of the window");
        assert!(Lasso::restore(&m.state()).is_ok(), "the state as saved");
        type Damage<'a> = (&'a str, &'a dyn Fn(&mut LassoMoments));
        let damage: [Damage; 3] = [
            ("selection weights a target short", &|s| {
                s.sel_w.pop();
            }),
            ("selection errors a target short", &|s| {
                s.sel_err.pop();
            }),
            ("selection errors a path point short", &|s| {
                s.sel_err[0].pop();
            }),
        ];
        for (what, f) in damage {
            let mut st = m.state();
            let ModelState::Lasso(inner) = &mut st.model else {
                unreachable!()
            };
            inner
                .win
                .as_mut()
                .unwrap()
                .snaps
                .edit()
                .iter_mut()
                .for_each(f);
            match Lasso::restore(&st) {
                Err(StateError::Invalid(e)) => assert!(e.contains("snapshots"), "{what}: {e}"),
                Ok(mut back) => {
                    let (x, y, w) = &rows[0];
                    back.step(x, y, 1.0, *w);
                    panic!("{what}: loaded and was read");
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// A target absent on a row whose features stand at the input bound
    /// (review 2026-09-26, G3, from the contract's proptest): the cross
    /// accumulator kept each target's own feature mean as an offset from the
    /// all-row mean, and their sum, two numbers of `1e99`, resolved nothing
    /// below `1e83`, so the next present row's deviation of `0.4` read as
    /// `1e83`, the cross-moment as `1e132`, and the prediction at `1e100`
    /// as `-inf`, windowed or not. Own means are kept as their own pairs
    /// now, and every prediction is a number.
    #[test]
    fn a_target_absent_on_a_row_at_the_bound_leaves_the_fit_finite() {
        use crate::OnlineModel;
        for window in [Some(7.0), None] {
            let mut c = cfg(2, 1, vec![0.1, 0.0]);
            c.decay = Decay::Halflife(20.0);
            c.min_weight = 3.0;
            c.max_iter = 100;
            c.tol = 1e-10;
            c.window = window;
            let mut m = Lasso::new(c).unwrap();
            let rows: Vec<([f64; 2], Option<f64>, f64)> = vec![
                ([0.0, -2.570413849510098e99], None, 1.0),
                ([0.0, 0.0], None, 1.0),
                ([0.0, 0.0], Some(0.0), 1.0),
                (
                    [0.0, -0.39761046383362925],
                    Some(-5.567947375697575e49),
                    1.0,
                ),
                ([1.4616143340058023, 1e100], Some(0.0), 0.01),
                ([1e100, 0.0], None, 1.0),
            ];
            for (i, (x, y0, w)) in rows.iter().enumerate() {
                let out = m.step(x, &[*y0], if i == 0 { 0.0 } else { 1.0 }, *w);
                assert!(
                    out.pred.iter().all(|p| p.is_nan() || p.is_finite()),
                    "window {window:?}, row {i}: {:?}",
                    out.pred
                );
            }
            // The own mean of `z` over the target's rows is those rows' mean
            // -- `x0` a hundredth of `1.46` over two rows' weight, `x1` a
            // hundredth of `1e100` over the same -- untouched by the `1e99`
            // on the row the target was absent on.
            let mj = &m.acc.cross.mj[0];
            assert!(mj[1] > 0.0 && mj[1] < 0.02, "{mj:?}");
            assert!(mj[2] > 1e97 && mj[2] < 1e98, "{mj:?}");
        }
    }

    /// A target whose weight a gap takes to exactly 0 keeps the fit its
    /// moments hold, as at one half-life short of the underflow: a fit does
    /// not move on a gap (hard rule 8), and past the underflow the decay
    /// forgets as just short of it (docs/PLAN.md task 115 (c)). The solve
    /// on the row after the gap gave every path point zeros, predicted as
    /// 0.0 once rows came (review round 4, CC1).
    #[test]
    fn a_target_whose_weight_underflows_keeps_its_fit() {
        use crate::OnlineModel;
        let fit = |gap: f64| {
            let mut c = cfg(1, 1, vec![0.1, 0.0]);
            c.decay = Decay::Halflife(10.0);
            c.min_weight = 0.0;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 31u64;
            for i in 0..60 {
                let x = [lcg(&mut s)];
                let y = 1.0 - 2.0 * x[0] + 0.01 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let x = [lcg(&mut s)];
            m.step(&x, &[Some(1.0 - 2.0 * x[0])], gap, 0.0);
            (m.acc.wj[0], m.coefficients().unwrap()[0].clone())
        };
        let (w_forgot, forgot) = fit(10_750.0);
        let (w_aged, aged) = fit(10_740.0);
        assert!(w_forgot == 0.0 && w_aged > 0.0, "the case");
        for (a, b) in forgot.iter().flatten().zip(aged.iter().flatten()) {
            assert!(
                (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                "{forgot:?} against {aged:?}"
            );
        }
        assert!((aged[1][1] + 2.0).abs() < 0.05, "{aged:?}");
    }

    /// Under a window, `error_inflation` reads Kish's size of the rows
    /// inside it (the module doc; docs/PLAN.md task 218), as `ewridge`'s
    /// does: the rows less than one window old (at most one window old
    /// under `closed = "both"`), weighted `2^(-age / half_life)`, `(Σ w)² /
    /// Σ w²`, beside the active count of each path point's fit. The steps
    /// are sums of quarters, so every age is exact.
    #[test]
    fn the_windowed_error_inflation_reads_the_rows_inside_the_window() {
        use crate::OnlineModel;
        for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
            let (half_life, window) = (30.0, 80.0);
            let mut c = cfg(1, 1, vec![0.05, 0.0]);
            c.decay = Decay::Halflife(half_life);
            c.window = Some(window);
            c.max_rows_between_snapshots = Some(1);
            c.min_weight = 0.0;
            let mut m = Lasso::new(c).unwrap();
            m.set_window_closed(closed);
            let inside = |age: f64| match closed {
                crate::WindowClosed::Right => age < window,
                crate::WindowClosed::Both => age <= window,
            };
            let mut s = 31u64;
            let (mut t, mut clock, mut out, mut checked) = (Vec::new(), 0.0, Vec::new(), 0);
            for i in 0..150 {
                let d = if i == 0 {
                    0.0
                } else {
                    0.25 * (2.0 + (lcg(&mut s).abs() * 8.0).floor())
                };
                clock += d;
                let x = [4.0 * lcg(&mut s)];
                m.step(&x, &[Some(1.0 + 3.0 * x[0] + 0.5 * lcg(&mut s))], d, 1.0);
                t.push(clock);
                if i < 20 {
                    continue;
                }
                let (ws, wq) = t
                    .iter()
                    .filter(|&&tr| inside(clock - tr))
                    .map(|tr| (-((clock - tr) / half_life)).exp2())
                    .fold((0.0, 0.0), |(a, b), w| (a + w, b + w * w));
                let n_kish = ws * ws / wq;
                assert!(m.error_inflation_into(&mut out));
                for (li, b) in m.coefficients().unwrap()[0].iter().enumerate() {
                    let df = 1 + b[1..].iter().filter(|v| **v != 0.0).count();
                    let want = (1.0 + df as f64 / n_kish).sqrt();
                    assert!(
                        (out[li] - want).abs() <= 1e-9 * want,
                        "{closed:?}, row {i}, point {li}: {} against {want}, n_kish {n_kish}",
                        out[li]
                    );
                    checked += 1;
                }
            }
            assert_eq!(checked, 2 * 130, "{closed:?}");
        }
    }

    /// A history the decay leaves in the subnormal range of the row it
    /// meets is forgotten, as one the decay takes to exactly 0 is
    /// (docs/PLAN.md task 215). One half-life short of the underflow,
    /// `2^-1074` of the history's weight gave each feature a spread of its
    /// own, which the standardized descent divided by, and the solve on the
    /// first row after the gap read the old fit back from it: 4.66 apart
    /// from the stream whose decay underflowed (task 214). The gap on a
    /// zero-weight row and carried by a row of weight 1, solving on the
    /// clock and on every row; with no `min_weight`, so the rows just after
    /// the gap are reported, where the every-row solve parts too. Measured
    /// before the fix, the largest gap over the 40 rows: 1.39 and 2.29 on
    /// the clock, 0.43 and 0.48 on every row.
    #[test]
    fn a_history_aged_below_the_normal_range_is_forgotten() {
        use crate::OnlineModel;
        let row = |s: &mut u64| {
            let x = [3.0 * lcg(s), 3.0 * lcg(s)];
            let y = 0.5 + x[0] - 0.5 * x[1] + 0.1 * lcg(s);
            (x, y)
        };
        for (solve_every, max_rows) in [(5.0, 10_000), (0.0, 1)] {
            for gap_weight in [0.0, 1.0] {
                let run = |half_lives: f64| -> Vec<Vec<f64>> {
                    let mut c = cfg(2, 1, vec![0.1, 0.0]);
                    c.decay = Decay::Halflife(20.0);
                    c.min_weight = 0.0;
                    c.solve_every = solve_every;
                    c.max_rows_between_solves = max_rows;
                    let mut m = Lasso::new(c).unwrap();
                    let mut s = 215u64;
                    for i in 0..40 {
                        let (x, y) = row(&mut s);
                        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                    }
                    let (x, y) = row(&mut s);
                    m.step(&x, &[Some(y)], 20.0 * half_lives, gap_weight);
                    (0..40)
                        .map(|_| {
                            let (x, y) = row(&mut s);
                            m.step(&x, &[Some(y)], 1.0, 1.0).pred
                        })
                        .collect()
                };
                assert_eq!(Decay::Halflife(20.0).factor(20.0 * 1075.0), 0.0);
                assert!(Decay::Halflife(20.0).factor(20.0 * 1074.0) > 0.0);
                let (forgot, aged) = (run(1075.0), run(1074.0));
                // After a zero-weight gap the first row is scored before any
                // row with weight has met the history: the aged stream holds
                // `2^-1074` of its weight and reports the fit, the other
                // holds none and reports nothing, which is the gate reading
                // a weight, not a solve.
                let from = usize::from(gap_weight == 0.0);
                let mut compared = 0;
                for (i, (u, v)) in aged.iter().zip(&forgot).enumerate().skip(from) {
                    for (a, b) in u.iter().zip(v) {
                        assert!(
                            (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                            "solve_every {solve_every}, the gap at weight {gap_weight}: row {i} \
                             after it, {a} where the history aged to 2^-1074, {b} where it \
                             was forgotten"
                        );
                        compared += usize::from(b.is_finite());
                    }
                }
                assert!(compared > 70, "{compared} numbers compared");
            }
        }
    }

    /// A target with no row at a solve has no fit, windowed or not: every
    /// path point of it is NaN, so once its rows arrive it predicts nothing
    /// until a solve has seen them. Unwindowed it kept the zeros `beta`
    /// starts at, and was predicted as exactly 0.0 at every path point
    /// until the next scheduled solve (review round 4, CC1). And it has a
    /// first solve of its own, as a fresh model has: on the row its Gram's
    /// Kish size reaches the floor, the second of its rows, row 11, under
    /// its own rows, and its first, row 10, on a shared Gram already past
    /// it, where it waited for the cadence's next solve, the row cap 25
    /// rows after the first solve at row 1 (docs/PLAN.md task 195, S9b;
    /// M7-6). Both target layouts.
    #[test]
    fn a_target_that_joins_after_the_first_solve_is_not_predicted_from_zeros() {
        use crate::OnlineModel;
        for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
            let mut c = cfg(1, 2, vec![0.1, 0.0]);
            c.min_weight = 2.0;
            c.solve_every = f64::INFINITY;
            c.max_rows_between_solves = 25;
            c.target_gaps = gaps;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 13u64;
            // Its own Gram's Kish size reaches the floor of 2 on its second
            // row; a shared Gram (`Pairwise`) is past it when the target
            // joins, so the target is solved on its first (M7-6).
            let first = if gaps == TargetGaps::OwnRows { 11 } else { 10 };
            for i in 0..40 {
                let x = [lcg(&mut s)];
                let b = (i >= 10).then(|| 1.0 - 2.0 * x[0]);
                let p = m.step(
                    &x,
                    &[Some(0.5 + x[0]), b],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
                let late = &p.pred[2..];
                if i <= first {
                    assert!(
                        late.iter().all(|v| v.is_nan()),
                        "{gaps:?}, row {i}: predicted {late:?} from a fit nobody solved"
                    );
                } else if gaps == TargetGaps::OwnRows {
                    // The unpenalized point is the target's least squares.
                    assert!(
                        (late[1] - (1.0 - 2.0 * x[0])).abs() < 1e-6,
                        "{gaps:?}, row {i}: {late:?}"
                    );
                } else {
                    // Pairwise scales a slope by the feature's variance
                    // over the target's rows against every row's.
                    assert!(late.iter().all(|v| v.is_finite()), "{gaps:?}, row {i}");
                }
                // After the row: the target's own first solve at the end
                // of row `first` has seen it, and none before.
                if (2..=11).contains(&i) {
                    let beta = m.coefficients().expect("solved at row 1");
                    assert_eq!(
                        beta[1].iter().flatten().all(|v| v.is_nan()),
                        i < first,
                        "{gaps:?}, row {i}: {:?}",
                        beta[1]
                    );
                    assert!(beta[0].iter().flatten().all(|v| v.is_finite()));
                }
            }
        }
    }

    /// The floor reads Kish's size of the target's Gram, not a count of
    /// rows ever learned (review 584, M7-6): with 20 features at a half-life
    /// of 5 rows the size settles at `(1 + λ)/(1 − λ) = 14.5`, below the 21
    /// unknowns, so no row is ever scored, where the count met the floor at
    /// row 21 and scored every row after; at a half-life of 50 it settles
    /// at 144 and scores. Twenty rows of weight `1e-6` and one of 1 are
    /// Kish's 1.0 row, not 21.
    #[test]
    fn the_floor_is_the_fits_kish_size() {
        let path = vec![0.1, 0.0];
        let run = |h: f64, n: usize, w: &dyn Fn(usize) -> f64| {
            let mut c = cfg(20, 1, path.clone());
            c.decay = Decay::Halflife(h);
            c.min_weight = 0.0;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            for i in 0..n {
                let x: Vec<f64> = (0..20).map(|_| lcg(&mut s)).collect();
                let y = x[0] - 0.5 * x[1] + 0.1 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w(i));
            }
            m
        };
        let short = run(5.0, 300, &|_| 1.0);
        let kish = short.gram_kish()[0].unwrap();
        assert!((kish - 14.5).abs() < 0.1, "{kish}");
        assert_eq!(short.sel_w[0], 0.0, "scored below the floor");
        let long = run(50.0, 300, &|_| 1.0);
        assert!(long.sel_w[0] > 0.0, "never scored above it");
        let light = run(f64::INFINITY, 22, &|i| if i < 20 { 1e-6 } else { 1.0 });
        assert!(light.gram_kish()[0].unwrap() < 2.1);
        assert_eq!(light.sel_w[0], 0.0, "21 rows of Kish's size 1 scored");
    }

    fn cfg(k: usize, m: usize, path: Vec<f64>) -> LassoCfg {
        LassoCfg {
            min_weight_holds_learning: false,
            n_features: k,
            n_targets: m,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            lasso_path: path,
            l1_ratio: 1.0,
            select_half_life: None,
            min_weight: (k + 1) as f64,
            target_min_weight: Vec::new(),
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            target_gaps: TargetGaps::OwnRows,
            max_iter: 200,
            tol: 1e-12,
            positive: false,
        }
    }

    /// Feed a deterministic stream with `k` informative features.
    fn fit(cfg: LassoCfg, n: usize, seed: u64) -> (Lasso, Vec<(Vec<f64>, f64)>) {
        let k = cfg.n_features;
        let mut m = Lasso::new(cfg).unwrap();
        let mut s = seed;
        let mut rows = Vec::new();
        for i in 0..n {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
            let y = 1.5 * x[0] - 0.75 * x[1] + 0.25 + 0.05 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            rows.push((x, y));
        }
        (m, rows)
    }

    #[test]
    fn every_path_point_satisfies_the_kkt_conditions() {
        // The coordinate descent is checked against the optimality conditions
        // of the problem it claims to solve, rather than against a golden
        // number: for the objective 1/2 b'Cb - d'b + l1|b|_1 + l2/2 |b|^2, at
        // the optimum the gradient g = Cb - d + l2 b satisfies g_i = -l1 sign(b_i)
        // on the active set and |g_i| <= l1 off it. This is the same check the
        // Python suite makes; having it here makes the solver's arithmetic
        // visible to `cargo test`, and so to mutation testing.
        for l1_ratio in [1.0, 0.5] {
            let mut c = cfg(4, 1, vec![0.5, 0.1, 0.01]);
            c.l1_ratio = l1_ratio;
            c.tol = 1e-14;
            c.max_iter = 2000;
            let (m, _) = fit(c.clone(), 500, 11);

            // Rebuild the standardized normal equations the solver works in.
            let k = c.n_features;
            let off = usize::from(c.fit_intercept);
            let s: Vec<f64> = (0..k)
                .map(|i| m.acc.grams.grams[0].cov(i + off, i + off).sqrt())
                .collect();
            let beta = m.coefficients().unwrap();
            for (li, &lam) in c.lasso_path.iter().enumerate() {
                let (l1, l2) = (lam * c.l1_ratio, lam * (1.0 - c.l1_ratio));
                // Back to the scaled parameterization the objective is in.
                let b: Vec<f64> = (0..k).map(|i| beta[0][li][i + off] * s[i]).collect();
                for i in 0..k {
                    let mut g = 0.0;
                    for jj in 0..k {
                        g += m.acc.grams.grams[0].cov(i + off, jj + off) / (s[i] * s[jj]) * b[jj];
                    }
                    let d_i = m.acc.cross.c[0][i + off] / s[i];
                    g -= d_i;
                    g += l2 * b[i];
                    if b[i].abs() > 1e-9 {
                        assert!(
                            (g + l1 * b[i].signum()).abs() < 1e-6,
                            "lam {lam} ratio {l1_ratio} coef {i}: active KKT {g}"
                        );
                    } else {
                        assert!(
                            g.abs() <= l1 + 1e-6,
                            "lam {lam} ratio {l1_ratio} coef {i}: inactive KKT {g} > {l1}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_path_is_monotone_in_sparsity_and_shrinkage() {
        // A larger penalty can only zero more coefficients and shrink the rest;
        // the path must be ordered, which pins the direction of every
        // soft-threshold comparison.
        let c = cfg(6, 1, vec![1.0, 0.3, 0.1, 0.03, 0.0]);
        let (m, _) = fit(c.clone(), 600, 13);
        let beta = &m.coefficients().unwrap()[0];
        let nnz: Vec<usize> = beta
            .iter()
            .map(|b| b[1..].iter().filter(|v| v.abs() > 1e-9).count())
            .collect();
        for w in nnz.windows(2) {
            assert!(
                w[0] <= w[1],
                "sparsity should relax along the path: {nnz:?}"
            );
        }
        assert!(
            nnz[0] < nnz[nnz.len() - 1],
            "the path must do something: {nnz:?}"
        );

        // The strongest signal's magnitude grows as the penalty falls.
        let mags: Vec<f64> = beta.iter().map(|b| b[1].abs()).collect();
        for w in mags.windows(2) {
            assert!(w[0] <= w[1] + 1e-9, "shrinkage should relax: {mags:?}");
        }
        assert!((mags[mags.len() - 1] - 1.5).abs() < 0.05, "{mags:?}");
    }

    #[test]
    fn the_intercept_is_recovered_from_the_centered_fit() {
        // The features are centered before the solve, so the intercept is
        // reconstructed as mean(y) - sum(b_i mean(x_i)) rather than fitted.
        let mut c = cfg(2, 1, vec![0.0]);
        c.min_weight = 3.0;
        let (m, rows) = fit(c, 500, 17);
        let b = &m.coefficients().unwrap()[0][0];
        let n = rows.len() as f64;
        let ybar: f64 = rows.iter().map(|(_, y)| y).sum::<f64>() / n;
        let xbar: Vec<f64> = (0..2)
            .map(|i| rows.iter().map(|(x, _)| x[i]).sum::<f64>() / n)
            .collect();
        let want = ybar - b[1] * xbar[0] - b[2] * xbar[1];
        assert!((b[0] - want).abs() < 1e-6, "{} vs {want}", b[0]);
    }

    #[test]
    fn lambda_selection_tracks_the_out_of_sample_error() {
        // `sel_err` is an EW mean of each path point's squared OOS error and
        // `lam_selected` reports the argmin. Both are checked against the
        // predictions the model itself emitted, so a selection reading the
        // wrong slot, or the wrong direction of the comparison, is caught.
        let mut c = cfg(3, 1, vec![1.0, 0.05, 0.0]);
        c.min_weight = 4.0;
        c.select_half_life = Some(f64::INFINITY);
        let np = c.n_lambdas();
        let mut m = Lasso::new(c).unwrap();

        let mut sums = vec![0.0; np];
        let mut count = 0.0;
        let mut s = 19u64;
        for i in 0..400 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = 2.0 * x[0] + 0.02 * lcg(&mut s);
            let step = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if step.pred[0].is_finite() {
                count += 1.0;
                for (li, sum) in sums.iter_mut().enumerate() {
                    *sum += (y - step.pred[li]).powi(2);
                }
            }
        }
        assert!(count > 100.0);
        // An infinite select_half_life makes the EW mean a plain mean.
        for (li, sum) in sums.iter().enumerate() {
            assert!(
                (m.sel_err[0][li] - sum / count).abs() < 1e-9,
                "path point {li}: {} vs {}",
                m.sel_err[0][li],
                sum / count
            );
        }
        let best = (0..np)
            .min_by(|&a, &b| sums[a].partial_cmp(&sums[b]).unwrap())
            .unwrap();
        assert_eq!(m.sel_idx[0], best, "selection must be the argmin: {sums:?}");
        assert_eq!(m.lam_selected(), vec![m.cfg.lasso_path[best]]);
        // Only one feature matters, so the heaviest penalty must not win.
        assert!(
            best > 0,
            "a penalty of 1.0 should not be selected: {sums:?}"
        );
    }

    #[test]
    fn a_null_target_and_a_zero_weight_row_only_decay() {
        let mut c = cfg(2, 1, vec![0.0]);
        c.decay = Decay::Halflife(10.0);
        c.min_weight = 3.0;
        let (mut m, _) = fit(c, 60, 23);
        let (wj, c, my, sel_w) = (
            m.acc.wj[0],
            m.acc.cross.c[0].clone(),
            m.acc.cross.my[0],
            m.sel_w[0],
        );

        let lam = 0.5f64.powf(2.0 / 10.0);
        m.step(&[0.5, -0.5], &[None], 2.0, 1.0);
        assert!((m.acc.wj[0] - wj * lam).abs() < 1e-12, "null decays wj");
        assert_eq!(m.acc.cross.c[0], c, "and leaves the cross-moments alone");
        assert_eq!(m.acc.cross.my[0], my);
        assert!((m.sel_w[0] - sel_w * lam).abs() < 1e-12);
    }

    /// Hard rule 9 in the selection: a zero-weight row on the first row
    /// with a prediction met a selection weight of 0 and formed `0/0`, and
    /// the NaN it left in every `sel_err` never washed out -- each
    /// comparison false, the choice held at the heaviest penalty for the
    /// life of the state (review 2026-09-12, C7). The errors are those of
    /// `lambda_selection_tracks_the_out_of_sample_error`, which leave the
    /// zero-weight row out as its weight does. The first row with an error
    /// to fold is the first after the fit holds four rows of positive
    /// weight, the model's floor of a row per coefficient (task 278, D10).
    #[test]
    fn a_zero_weight_row_on_the_first_prediction_leaves_the_selection_alone() {
        let mut c = cfg(3, 1, vec![1.0, 0.05, 0.0]);
        c.min_weight = 1.0;
        c.select_half_life = Some(f64::INFINITY);
        let np = c.n_lambdas();
        let floor = c.floor() as usize;
        assert_eq!(floor, 4);
        let mut m = Lasso::new(c).unwrap();
        let (mut sums, mut count, mut met) = (vec![0.0; np], 0.0, false);
        let mut s = 19u64;
        let mut rows = 0;
        for i in 0..402 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = 2.0 * x[0] + 0.02 * lcg(&mut s);
            let w = if i == floor { 0.0 } else { 1.0 };
            let step = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
            let counts = rows >= floor;
            rows += usize::from(w > 0.0);
            if step.pred[0].is_finite() && counts {
                if w == 0.0 {
                    met = true;
                } else {
                    count += 1.0;
                    for (li, sum) in sums.iter_mut().enumerate() {
                        *sum += (y - step.pred[li]).powi(2);
                    }
                }
            }
            assert!(
                m.sel_err[0].iter().all(|e| e.is_finite()),
                "row {i}: {:?}",
                m.sel_err[0]
            );
        }
        assert!(
            met,
            "the zero-weight row must be the first whose error counts"
        );
        for (li, sum) in sums.iter().enumerate() {
            assert!(
                (m.sel_err[0][li] - sum / count).abs() < 1e-9,
                "path point {li}: {} vs {}",
                m.sel_err[0][li],
                sum / count
            );
        }
        let best = (0..np)
            .min_by(|&a, &b| sums[a].partial_cmp(&sums[b]).unwrap())
            .unwrap();
        assert!(
            best > 0,
            "one feature matters, so the heaviest penalty loses: {sums:?}"
        );
        assert_eq!(m.lam_selected(), vec![m.cfg.lasso_path[best]]);
    }

    /// Each target's selection counts its errors from the row where its own
    /// weight before the row reaches its own `min_weight` (review 2026-10-05,
    /// CA3; hard rule 8). `y1`, present on every other row, waits for six
    /// rows of its own, where it counted from the model's first prediction;
    /// and one target's selection is the same whatever the other's threshold.
    /// Where the gate holds learning back, as in a state written before
    /// schema 64; otherwise the floor counts
    /// (`each_targets_selection_counts_from_its_own_floor`, task 278, D10).
    #[test]
    fn each_targets_selection_counts_from_its_own_min_weight() {
        let t = 6.0;
        let run = |own: [f64; 2]| {
            let mut c = cfg(2, 2, vec![1.0, 0.1, 0.0]);
            c.min_weight_holds_learning = true;
            c.min_weight = own[0].min(own[1]);
            c.target_min_weight = own.to_vec();
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            (0..40)
                .map(|i| {
                    let x = [lcg(&mut s), lcg(&mut s)];
                    let y = [1.0 + 2.0 * x[0], -1.0 + x[1]].map(|v| v + 0.3 * lcg(&mut s));
                    let own_before = m.acc.wj[1];
                    let y1 = (i % 2 == 0).then_some(y[1]);
                    m.step(&x, &[Some(y[0]), y1], f64::from(u8::from(i > 0)), 1.0);
                    (own_before, m.sel_w.clone(), m.sel_err.clone())
                })
                .collect::<Vec<_>>()
        };
        let (hi, lo, none) = (run([t, t]), run([0.0, t]), run([0.0, 0.0]));
        for (i, (own, sel_w, _)) in hi.iter().enumerate() {
            // Row 12 is `y1`'s first with six of its rows before it.
            assert_eq!(
                sel_w[1] > 0.0,
                i >= 12,
                "row {i}: own weight {own}, {sel_w:?}"
            );
            // `y1` alike under `[0, t]` and `[t, t]`, `y0` under `[0, t]`
            // and `[0, 0]`, to the bit.
            let pick = |r: &(f64, Vec<f64>, Vec<Vec<f64>>), j: usize| (r.1[j], r.2[j].clone());
            assert_eq!(pick(&lo[i], 1), pick(&hi[i], 1), "row {i}");
            assert_eq!(pick(&lo[i], 0), pick(&none[i], 0), "row {i}");
        }
        assert!(
            none[11].1[1] > 0.0,
            "with no threshold `y1` counts from the start"
        );
        // None, or one threshold of at least 0 per target.
        let with = |own: Vec<f64>| {
            let mut c = cfg(2, 2, vec![1.0]);
            c.target_min_weight = own;
            c.validate()
        };
        for bad in [vec![t], vec![t, -1.0], vec![f64::NAN, t]] {
            let err = with(bad).unwrap_err();
            assert!(err.contains("min_weight"), "{err}");
        }
        with(vec![0.0, f64::INFINITY]).unwrap();
    }

    /// Where `min_weight` withholds the output alone (task 278, D10), each
    /// target's selection counts its errors from the row its rows of
    /// positive weight before it reach the model's floor, a row per
    /// coefficient (three here: two features and the intercept), and the
    /// fit, the choice and every prediction the gate lets out are the same
    /// whatever the thresholds, the model's or the targets' own. `y1` is
    /// present on every other row, so it waits for row 6; a row of weight 0
    /// is not one of its rows.
    #[test]
    fn each_targets_selection_counts_from_its_own_floor() {
        let run = |mw: f64, own: Vec<f64>| {
            let mut c = cfg(2, 2, vec![1.0, 0.1, 0.0]);
            c.solve_every = 3.0;
            c.min_weight = mw;
            c.target_min_weight = own;
            assert_eq!(c.floor(), 3);
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            (0..60)
                .map(|i| {
                    let x = [lcg(&mut s), lcg(&mut s)];
                    let y = [1.0 + 2.0 * x[0], -1.0 + x[1]].map(|v| v + 0.3 * lcg(&mut s));
                    let y1 = (i % 2 == 0).then_some(y[1]);
                    let w = if i == 2 { 0.0 } else { 1.0 };
                    let step = m.step(&x, &[Some(y[0]), y1], f64::from(u8::from(i > 0)), w);
                    (
                        step.pred,
                        m.sel_w.clone(),
                        m.sel_err.clone(),
                        m.lam_selected(),
                        m.beta.as_deref().map(|b| {
                            b.iter()
                                .flatten()
                                .flatten()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>()
                        }),
                    )
                })
                .collect::<Vec<_>>()
        };
        let base = run(0.0, Vec::new());
        for (i, r) in base.iter().enumerate() {
            // `y0`'s rows: 0, 1, 3, ... (row 2 has no weight), so row 4 is
            // its first with three before it; `y1`'s: 0, 4, 6, so row 8.
            assert_eq!(r.1[0] > 0.0, i >= 4, "row {i}: y0's selection weight");
            assert_eq!(r.1[1] > 0.0, i >= 8, "row {i}: y1's selection weight");
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut withheld = 0;
        for (mw, own) in [
            (50.0, Vec::new()),
            (5.0, vec![5.0, 30.0]),
            (0.0, vec![0.0, 1e9]),
        ] {
            let gated = run(mw, own.clone());
            for (i, (g, b)) in gated.iter().zip(&base).enumerate() {
                let what = format!("min_weight {mw}, own {own:?}, row {i}");
                assert_eq!(g.1, b.1, "{what}: selection weights");
                assert_eq!(g.2, b.2, "{what}: selection errors");
                assert_eq!(g.3, b.3, "{what}: the choice");
                assert_eq!(g.4, b.4, "{what}: the fit");
                // A prediction the gate lets out is the ungated one's bits.
                for (p, q) in g.0.iter().zip(&b.0) {
                    if p.is_nan() {
                        withheld += usize::from(q.is_finite());
                    } else {
                        assert_eq!(bits(&[*p]), bits(&[*q]), "{what}");
                    }
                }
            }
        }
        assert!(withheld > 0, "a gate withheld predictions it learned from");
    }

    /// Coordinate descent that runs out of sweeps before it meets `tol`
    /// is the failure this model has, and `solve_failures` counts it: one
    /// per target and path point left unconverged (review 2026-09-12, S11:
    /// the field was reported and never written).
    #[test]
    fn a_descent_that_runs_out_of_sweeps_is_a_solve_failure() {
        let mut c = cfg(4, 1, vec![0.5, 0.1, 0.01]);
        c.tol = 1e-14;
        c.max_iter = 1;
        let (short, _) = fit(c.clone(), 200, 11);
        assert!(
            short.solve_failures > 0,
            "one sweep cannot converge every point"
        );
        c.max_iter = 2000;
        let (long, _) = fit(c, 200, 11);
        assert_eq!(
            long.solve_failures, 0,
            "and enough sweeps converge them all"
        );
    }

    /// A cap hit while the Gram's rows are too few for its features is the
    /// warm-up, not a failure (task 405): 30 features at 40 sweeps and the
    /// default tolerance, whose rule ends at about 4.7 rows a feature (141
    /// rows), over 120 rows. While the rows are fewer than the features the
    /// Gram is singular, so there is no exact step to take
    /// ([`face::definite`]), and the descent stops at its cap on many of them --
    /// the converged fit, of 100,000 sweeps, differs from where it stopped
    /// -- and none is counted.
    #[test]
    fn a_cap_hit_in_the_warm_up_is_not_a_solve_failure() {
        let path = vec![0.1, 0.01, 0.001, 0.0];
        let mut c = cfg(30, 1, path);
        c.max_iter = 40;
        c.tol = 1e-10;
        let mut long = c.clone();
        long.max_iter = 100_000;
        let (mut capped, mut converged) = (Lasso::new(c).unwrap(), Lasso::new(long).unwrap());
        let mut s = 5u64;
        let mut stopped_short = 0;
        for i in 0..120 {
            let x: Vec<f64> = (0..30).map(|_| lcg(&mut s)).collect();
            // A dense truth and noise as large as half its spread.
            let y = x
                .iter()
                .enumerate()
                .map(|(j, v)| if j % 2 == 0 { *v } else { -*v })
                .sum::<f64>()
                / 30f64.sqrt()
                + 0.25
                + 0.5 * lcg(&mut s);
            for m in [&mut capped, &mut converged] {
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            if let (Some(a), Some(b)) = (capped.coefficients(), converged.coefficients()) {
                let apart = a[0].iter().flatten().zip(b[0].iter().flatten());
                if apart.map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) > 1e-6 {
                    stopped_short += 1;
                }
            }
        }
        assert!(
            stopped_short >= 10,
            "the descent hit its cap on {stopped_short} rows only"
        );
        assert_eq!(capped.solve_failures, 0, "a warm-up is not a failure");
        assert_eq!(converged.solve_failures, 0);
    }

    /// A cap hit past the warm-up is counted: eight features on a stream
    /// that decays (a half-life of 30 rows, a Kish size near 86, ten rows a
    /// feature), each of which becomes the first plus a hundredth of noise
    /// from row 200, and the second the first plus a trace the Gram's
    /// rounding hides once the rows before have decayed: no exact step is
    /// taken ([`face::definite`]), and the sweeps close too slowly to end in
    /// 100. That is the data's, the rows being many, and a user is to be told. The same stream
    /// without the traces counts nothing, and with the second feature alone
    /// the first plus `1e-3` of noise, which ran out of sweeps before there
    /// was a step, nothing either.
    #[test]
    fn a_cap_hit_past_the_warm_up_is_a_solve_failure() {
        let run = |traces: usize| {
            let mut c = cfg(8, 1, vec![0.01, 0.001, 0.0]);
            c.decay = Decay::Halflife(30.0);
            c.max_iter = 100;
            c.tol = 1e-10;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 9u64;
            let mut before = 0;
            for i in 0..2000 {
                let mut x: Vec<f64> = (0..8).map(|_| lcg(&mut s)).collect();
                if i >= 200 {
                    for j in 1..=traces {
                        let trace = match (traces, j) {
                            (1, _) => 1e-3,
                            (_, 1) => 1e-9,
                            _ => 1e-2,
                        };
                        x[j] = x[0] + trace * lcg(&mut s);
                    }
                }
                let y = x[0] + x[1] - 0.5 * x[2] + 0.01 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                if i == 199 {
                    before = m.solve_failures;
                }
            }
            // Far past the rule's edge: 2.3 rows a feature is 18 rows.
            let kish = m.acc.grams.grams[0].n_kish().unwrap();
            assert!(kish > 70.0, "{kish}");
            assert!(!crate::gramfit::warming_up(
                Some(kish),
                8,
                true,
                0.0,
                (100, 1e-10)
            ));
            (before, m.solve_failures)
        };
        let (before, after) = run(7);
        assert_eq!(before, 0, "no failure before the traces");
        assert!(after > 0, "the near-collinear features were not counted");
        assert_eq!(run(0), (0, 0), "and without the traces nothing is");
        assert_eq!(run(1), (0, 0), "nor with a pair a step tells apart");
    }

    /// The warm-up ends with the stream's youth, not at a row count a decay
    /// keeps from being reached (task 475). 50 features correlated through a
    /// common factor, a half-life of one row (a Kish size that settles near
    /// 3, under the 115 the defaults' 100 sweeps need, and a fiftieth row
    /// back whose weight the Gram's rounding hides, so no exact step is
    /// taken, [`face::definite`]), 1,500 rows: the Kish size is
    /// below the bound on every row and no more rows raise it, so the sweeps
    /// run out for good, and every cap hit counts. Before the fix none did,
    /// on any row: the whole stream was excused.
    #[test]
    fn a_decay_too_short_for_the_features_is_not_a_warm_up() {
        let k = 50;
        let mut c = cfg(k, 1, vec![0.01, 0.001, 0.0]);
        c.decay = Decay::Halflife(1.0);
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 13u64;
        let mut at_row_400 = 0;
        for i in 0..1500 {
            let common = lcg(&mut s);
            let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
            let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i == 399 {
                at_row_400 = m.solve_failures;
            }
        }
        let kish = m.acc.grams.grams[0].n_kish().unwrap();
        assert!(kish < 3.1 && kish > 2.9, "the Kish size is {kish}");
        // Counted from the first rows on, and on most rows after the
        // 400th (one cap hit at least on a row, over three path points).
        assert!(at_row_400 > 0, "none counted in the first 400 rows");
        let later = m.solve_failures - at_row_400;
        assert!(later >= 825, "{later} counted on the 1,100 rows after");
    }

    /// The same stream at a half-life of 2,000, a Kish size that grows past
    /// the bound at about row 115 and on to 2,885: the first rows' cap hits
    /// are the warm-up and none is counted, as without a decay.
    #[test]
    fn a_long_half_life_is_still_a_warm_up() {
        let k = 50;
        let mut c = cfg(k, 1, vec![0.01, 0.001, 0.0]);
        c.decay = Decay::Halflife(2000.0);
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 13u64;
        let mut kish_at_100 = 0.0;
        for i in 0..100 {
            let common = lcg(&mut s);
            let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
            let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            kish_at_100 = m.acc.grams.grams[0].n_kish().unwrap();
        }
        assert!(kish_at_100 > 90.0 && kish_at_100 < 115.0, "{kish_at_100}");
        assert_eq!(m.solve_failures, 0, "the young fit is not a failure");
    }

    /// The window's reading of the same rule (task 526): a window of 30
    /// rows, no decay, holds a Kish size of 30 once rows age out of it, under
    /// the 115 the defaults' 100 sweeps need at 50 features, and no more
    /// rows raise it. The sweeps run out for good and every cap hit counts.
    /// Before the fix a window was excused by its rows alone, so none did,
    /// on any row.
    #[test]
    fn a_window_too_short_for_the_features_is_not_a_warm_up() {
        let k = 50;
        let mut c = cfg(k, 1, vec![0.01, 0.001, 0.0]);
        c.window = Some(30.0);
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 13u64;
        let mut at_row_400 = 0;
        for i in 0..1500 {
            let common = lcg(&mut s);
            let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
            let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i == 399 {
                at_row_400 = m.solve_failures;
            }
        }
        let kish = m.gram_kish()[0].unwrap();
        assert!(
            kish < 31.0 && kish > 29.0,
            "the window's Kish size is {kish}"
        );
        assert!(at_row_400 > 0, "none counted in the first 400 rows");
        let later = m.solve_failures - at_row_400;
        assert!(later >= 825, "{later} counted on the 1,100 rows after");
    }

    /// The same stream under a window of 2,000 rows: the window holds every
    /// row through the first 100, a Kish size growing past the bound at
    /// about row 115, so their cap hits are the warm-up and none is counted,
    /// as without a window. The window has dropped no row yet, so it is
    /// still growing.
    #[test]
    fn a_long_window_is_still_a_warm_up() {
        let k = 50;
        let mut c = cfg(k, 1, vec![0.01, 0.001, 0.0]);
        c.window = Some(2000.0);
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 13u64;
        let mut kish_at_100 = 0.0;
        for i in 0..100 {
            let common = lcg(&mut s);
            let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
            let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            kish_at_100 = m.gram_kish()[0].unwrap();
        }
        assert!(kish_at_100 > 90.0 && kish_at_100 < 115.0, "{kish_at_100}");
        assert_eq!(m.solve_failures, 0, "the young window is not a failure");
    }

    /// A target that joins a window after rows have aged out of it is still
    /// in its warm-up: its own Gram holds every row of it, so its scale is
    /// the live Gram's, and its descent's cap hits while its Kish size grows
    /// are not counted (review 584, M7-8). Counted against a twin in which
    /// the target never joins, so the difference is the joining target's.
    #[test]
    fn a_target_that_joins_a_full_window_is_in_its_warm_up() {
        let k = 30;
        let run = |joins: bool| {
            let mut c = cfg(k, 2, vec![0.01, 0.001, 0.0]);
            c.window = Some(300.0);
            c.max_iter = 30;
            c.tol = 1e-10;
            c.min_weight = 0.0;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 13u64;
            let mut at_join = 0;
            for i in 0..460 {
                let common = lcg(&mut s);
                let x: Vec<f64> = (0..k).map(|_| 0.7 * common + lcg(&mut s)).collect();
                let y = x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.5 * lcg(&mut s);
                let y1 = (joins && i >= 400).then(|| 0.5 * x[3] - x[4] + 0.5 * lcg(&mut s));
                if i == 400 {
                    at_join = m.solve_failures;
                }
                m.step(&x, &[Some(y), y1], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            m.solve_failures - at_join
        };
        let (with, without) = (run(true), run(false));
        assert_eq!(with, without, "the joining target's warm-up counted");
    }

    /// The stopping rule is dimensionless (task 278, D3): the target scaled
    /// by `2^p`, the penalties with it, is the same fit scaled, to the bit,
    /// and `solve_failures` counts the same cap hits, at two sweeps a solve
    /// and at enough for the exact steps to settle it -- with an intercept,
    /// through the origin (the spread a root mean square) and under a
    /// window. `tol` was compared with the move itself, in the target's
    /// units: at `2^-30` the default stopped every descent a sweep or two
    /// in, uncounted.
    #[test]
    fn the_fit_is_the_same_at_any_scale_of_the_target() {
        let run = |c: f64, intercept: bool, window: Option<f64>, max_iter: u32| {
            let mut cf = cfg(3, 1, vec![0.1 * c, 0.01 * c, 0.0]);
            cf.fit_intercept = intercept;
            cf.decay = Decay::Halflife(100.0);
            cf.window = window;
            cf.max_iter = max_iter;
            cf.tol = 1e-10;
            let mut m = Lasso::new(cf).unwrap();
            let mut s = 7u64;
            let mut preds = Vec::new();
            for i in 0..300 {
                let a = lcg(&mut s);
                let x = vec![a + 0.5, a + 0.5 + 0.05 * lcg(&mut s), lcg(&mut s) - 1.0];
                let y = 0.4 + 1.5 * x[0] - 0.75 * x[1] + 0.5 * x[2] + 0.3 * lcg(&mut s);
                let step = m.step(&x, &[Some(y * c)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                preds.extend(step.pred);
            }
            let coef: Vec<f64> = m
                .coefficients()
                .unwrap()
                .iter()
                .flatten()
                .flatten()
                .copied()
                .collect();
            (preds, coef, m.solve_failures)
        };
        for (intercept, window, max_iter) in [
            (true, None, 2),
            (false, None, 2),
            (true, Some(80.0), 2),
            (true, None, 25),
            (false, None, 25),
        ] {
            let (p0, b0, f0) = run(1.0, intercept, window, max_iter);
            assert_eq!(f0 > 0, max_iter == 2, "{intercept} {window:?}: cap hits");
            assert!(b0.iter().any(|&v| v != 0.0));
            for p in [-30, -20, 20, 30] {
                let c = 2f64.powi(p);
                let (p1, b1, f1) = run(c, intercept, window, max_iter);
                let what =
                    format!("intercept {intercept}, window {window:?}, {max_iter} sweeps, 2^{p}");
                let scaled = |v: &[f64]| v.iter().map(|x| x * c).collect::<Vec<f64>>();
                assert_eq!(f1, f0, "{what}: cap hits");
                assert_eq!(b1, scaled(&b0), "{what}: coefficients");
                assert_eq!(p1.len(), p0.len());
                for (a, b) in p1.iter().zip(scaled(&p0)) {
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "{what}"
                    );
                }
            }
        }
    }

    /// `predict`, `n_eff` and the selection read the window without the
    /// O(k²) view (review 2026-09-12, P1), and must read what it had, to the
    /// bit: the weights, and each target's selection errors as the view
    /// carried them.
    /// PLAN task 95. Under a `window`, `lam_selected` is the path point with
    /// the least EW squared out-of-sample error over the rows inside the
    /// window (the builder's docstring): each scored row at `w *
    /// 0.5^(age / select_half_life)`, its age counted from the last row
    /// learned, and the rows inside the window those at most `window`
    /// older; a row scores a target once the target's rows of positive
    /// weight inside the window, before the row, reach the model's floor
    /// (task 278, D10), or, where the gate holds learning back, once its own
    /// weight inside the window reaches `min_weight` (review 2026-10-05,
    /// CA3). Recomputed here from each row's own predictions, which `step`
    /// reports, it is held on every row where it is decided: not a tie,
    /// and not an empty window. Three departures moved it on 14 to 90 rows
    /// of 277 in `tests/test_oracles_lasso_paths.py`: the snapshot took the
    /// selection after the row's own error, with its weight aged twice; the
    /// choice read the window as it stood a row earlier; and the truncation
    /// aged by the model's half-life where `select_half_life` differs.
    #[test]
    fn penalty_selected_under_a_window_is_the_argmin_inside_it() {
        for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
            for holds in [false, true] {
                penalty_selected_under_a_window_is_the_argmin_inside(closed, holds);
            }
        }
    }

    /// The test above under one edge (docs/PLAN.md task 196, N17): a row
    /// less than `window` old is inside under `Right`, and one exactly that
    /// old too under `Both`. The clocks are sums of quarters, exact.
    fn penalty_selected_under_a_window_is_the_argmin_inside(
        closed: crate::WindowClosed,
        holds: bool,
    ) {
        let inside = |age: f64, window: f64| match closed {
            crate::WindowClosed::Right => age < window,
            crate::WindowClosed::Both => age <= window,
        };
        let path = vec![0.4, 0.1, 0.02, 0.0];
        let np = path.len();
        for (select, window) in [(Some(6.0), 12.0), (None, 12.0), (Some(40.0), 7.5)] {
            // Two targets, the second first seen at row 25 and missing on
            // its own rows after, so each target's errors are its own.
            let mut c = cfg(2, 2, path.clone());
            c.decay = Decay::Halflife(20.0);
            c.select_half_life = select;
            c.window = Some(window);
            c.max_rows_between_snapshots = Some(1);
            // Under the gate that holds learning back the rows it withholds
            // score nothing; otherwise the gate withholds nothing the
            // selection reads, and the outputs are the fit's own.
            c.min_weight_holds_learning = holds;
            c.min_weight = if holds { 2.0 } else { 0.0 };
            let floor = c.floor() as usize;
            let sel_h = select.unwrap_or(20.0);
            let mut m = Lasso::new(c).unwrap();
            m.set_window_closed(closed);
            let mut s = 11u64;
            let (mut t, mut t_prev) = (0.0, 0.0);
            // Per target, (clock, weight, squared error per path point) of
            // each row that scored it, and (clock, weight) of each it was on:
            // a row scores it once that weight inside the window, before
            // the row, reaches `min_weight` (CA3).
            let mut scored: Vec<Vec<(f64, f64, Vec<f64>)>> = vec![Vec::new(), Vec::new()];
            let mut on: Vec<Vec<(f64, f64)>> = vec![Vec::new(), Vec::new()];
            let mut held = [0usize; 2];
            for i in 0..300usize {
                let x = [lcg(&mut s), lcg(&mut s)];
                // A fit that moves, so the penalty chosen moves with it.
                let slope = if (i / 60) % 2 == 0 { 1.0 } else { 0.1 };
                let y0 = (i % 9 != 4).then_some(slope * x[0] - 0.3 * x[1] + 0.3 * lcg(&mut s));
                let y1 = (i >= 25 && i % 7 != 3)
                    .then_some(0.5 * x[1] - slope * x[0] + 0.2 * lcg(&mut s));
                let y = [y0, y1];
                let d = match i {
                    0 => 0.0,
                    150 => 30.0,
                    _ => [0.25, 0.5, 1.0, 1.5][i % 4],
                };
                let w = if i % 13 == 6 {
                    0.0
                } else {
                    0.5 + ((i * 37) % 10) as f64 / 10.0
                };
                t += d;
                // The choice in force for this row: from the rows before it,
                // inside the window at this row's clock (PLAN 688: the window
                // is cut at the row predicted), weighed at the last of them.
                let mut want = [None; 2];
                for (j, rows) in scored.iter().enumerate() {
                    let mut sums = vec![0.0; np];
                    let mut any = false;
                    for (tj, wj, e2) in rows {
                        if inside(t - tj, window) {
                            let om = wj * (-((t_prev - tj) / sel_h)).exp2();
                            for (acc, e) in sums.iter_mut().zip(e2) {
                                *acc += om * e;
                            }
                            any = true;
                        }
                    }
                    let mut order: Vec<usize> = (0..np).collect();
                    order.sort_by(|&a, &b| sums[a].total_cmp(&sums[b]));
                    if any && sums[order[1]] - sums[order[0]] > 1e-9 * sums[order[0]] {
                        want[j] = Some(path[order[0]]);
                    }
                }
                let own = on.iter().map(|rows| {
                    rows.iter()
                        .filter(|(tr, _)| inside(t - tr, window))
                        .map(|(tr, wr)| wr * (-((t_prev - tr) / 20.0)).exp2())
                        .sum::<f64>()
                });
                let own: Vec<f64> = own.collect();
                // Kish's size of each target's rows inside the window, at
                // their decayed weights: the floor's reading (M7-6).
                let kish_in: Vec<f64> = on
                    .iter()
                    .map(|rows| {
                        let (w1, w2) = rows
                            .iter()
                            .filter(|(tr, wr)| *wr > 0.0 && inside(t - tr, window))
                            .map(|(tr, wr)| wr * (-((t_prev - tr) / 20.0)).exp2())
                            .fold((0.0, 0.0), |(a, b), om| (a + om, b + om * om));
                        if w2 > 0.0 { w1 * w1 / w2 } else { 0.0 }
                    })
                    .collect();
                let out = m.step(&x, &y, d, w);
                let Some(Extra::Lasso { lam_selected }) = &out.extra else {
                    panic!("a lasso reports its selection");
                };
                for j in 0..2 {
                    if let Some(lam) = want[j] {
                        assert_eq!(
                            lam_selected[j], lam,
                            "{closed:?}, select {select:?}, window {window}: row {i}, target {j}"
                        );
                        held[j] += 1;
                    }
                    if y[j].is_some() {
                        on[j].push((t, w));
                    }
                    if let (Some(yv), true) = (y[j], out.pred[j * np].is_finite())
                        && w > 0.0
                        && if holds {
                            own[j] >= 2.0
                        } else {
                            kish_in[j] >= floor as f64
                        }
                    {
                        let e2 = out.pred[j * np..(j + 1) * np]
                            .iter()
                            .map(|p| (yv - p).powi(2))
                            .collect();
                        scored[j].push((t, w, e2));
                    }
                }
                t_prev = t;
            }
            assert!(
                held.iter().all(|&h| h > 150),
                "select {select:?}: held {held:?}"
            );
        }
    }

    #[test]
    fn the_window_weights_and_errors_are_the_views_to_the_bit() {
        let mut c = cfg(2, 2, vec![0.1, 0.0]);
        c.decay = Decay::Halflife(15.0);
        c.window = Some(12.0);
        c.max_rows_between_snapshots = Some(3);
        c.min_weight = 3.0;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 73u64;
        for i in 0..120 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y0 = (i % 5 != 2).then_some(x[0] - x[1]);
            let y1 = (i % 3 != 1).then_some(x[0] + 0.5);
            let d = match i {
                0 => 0.0,
                60 => 40.0,
                _ => 1.0,
            };
            m.step(&x, &[y0, y1], d, if i % 11 == 4 { 0.0 } else { 1.0 });
            let view = m.view();
            let live = (m.acc.cross.w, m.acc.wj.clone());
            let cheap = m.window_weights().unwrap_or_else(|| live.clone());
            let full = view
                .as_ref()
                .map_or_else(|| live.clone(), |v| (v.acc.cross.w, v.acc.wj.clone()));
            assert_eq!(cheap.0.to_bits(), full.0.to_bits(), "row {i}");
            assert_eq!(cheap.1, full.1, "row {i}");
            let errs = m.view_sel_err();
            for j in 0..2 {
                let want = errs
                    .as_ref()
                    .map_or_else(|| m.sel_err[j].clone(), |e| e[j].clone());
                if let Some(got) = m.window_sel_err(j, false) {
                    assert_eq!(got, want, "row {i} target {j}");
                }
            }
        }
    }

    /// **The selection's window counts the row it folds and no other**
    /// (docs/PLAN.md task 217; the mutants of 2026-10-08 widened the row
    /// `window_sel_err` is told of, to a target's row at weight 0 and to a
    /// row of weight without the target, and no test told). The second
    /// target is scored on sixty rows at a weight of `1e-150`, then absent
    /// for 1,400: its selection weight sticks a few subnormal steps above 0,
    /// and the window holds none of its rows. A row with the target at
    /// weight 0, and one without it at weight 1, fold no error of it, so the
    /// choice stands, 0.0 (the lighter penalty, which the errors favour).
    /// Told of either row, the window read its errors from the stuck
    /// weights, `[0, 0]`, a tie, and chose the first penalty, 0.05.
    #[test]
    fn a_row_that_folds_no_error_leaves_an_empty_selection_window_empty() {
        let mut c = cfg(2, 2, vec![0.05, 0.0]);
        c.decay = Decay::Lam(0.75);
        c.window = Some(5.0);
        c.min_weight = 0.0;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 21u64;
        let row = |s: &mut u64| {
            let x = [lcg(s), lcg(s)];
            let y0 = 0.5 + x[0] - x[1] + 0.1 * lcg(s);
            let y1 = -0.2 + 0.8 * x[0] + 0.6 * x[1] + 0.05 * lcg(s);
            (x, y0, y1)
        };
        for i in 0..60 {
            let (x, y0, y1) = row(&mut s);
            m.step(
                &x,
                &[Some(y0), Some(y1)],
                if i == 0 { 0.0 } else { 1.0 },
                1e-150,
            );
        }
        for _ in 0..1400 {
            let (x, y0, _) = row(&mut s);
            m.step(&x, &[Some(y0), None], 1.0, 1.0);
        }
        assert_eq!(m.lam_selected()[1], 0.0, "the fixture: the choice before");
        assert!(
            m.sel_w[1] > 0.0 && m.sel_w[1] < 1e-320,
            "the fixture: {:e}",
            m.sel_w[1]
        );
        let (x, y0, y1) = row(&mut s);
        m.step(&x, &[Some(y0), Some(y1)], 1.0, 0.0);
        assert_eq!(m.lam_selected()[1], 0.0, "the target at weight 0");
        let (x, y0, _) = row(&mut s);
        m.step(&x, &[Some(y0), None], 1.0, 1.0);
        assert_eq!(
            m.lam_selected()[1],
            0.0,
            "a row of weight without the target"
        );
    }

    /// A window with no scored row of a target keeps the lambda that target
    /// last chose: the whole-history errors the choice used to fall back on
    /// are the rows the window has dropped (review 2026-09-25, tasks 94-97,
    /// finding 2). Scored to clock 50, then absent for 60 units of a
    /// 24-unit window at half-life 40.
    #[test]
    fn an_empty_selection_window_keeps_the_choice() {
        let mut c = cfg(2, 1, vec![0.3, 0.03, 0.003]);
        c.decay = Decay::Halflife(40.0);
        c.window = Some(24.0);
        c.max_rows_between_snapshots = Some(1);
        c.min_weight = 3.0;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 11u64;
        let mut chosen = None;
        let mut empty_rows = 0;
        for i in 0..120 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = (i <= 50).then_some(0.7 * x[0] + 0.1 * lcg(&mut s));
            m.step(&x, &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i == 50 {
                chosen = Some(m.sel_idx[0]);
            }
            if i > 50 + 24 + 2 {
                assert!(
                    m.window_sel_err(0, false).is_none(),
                    "row {i}: the window has no scored row"
                );
                assert_eq!(Some(m.sel_idx[0]), chosen, "row {i}: the choice stands");
                empty_rows += 1;
            }
        }
        assert!(empty_rows > 30, "{empty_rows}");
    }

    #[test]
    fn zero_penalty_matches_ols() {
        // lambda = 0 => the lasso solution is the OLS solution.
        let mut m = Lasso::new(cfg(3, 1, vec![0.0])).unwrap();
        let mut s = 5u64;
        for i in 0..400 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = 1.5 * x[0] - 0.75 * x[1] + 2.0 * x[2] + 0.25;
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let b = &m.coefficients().unwrap()[0][0];
        assert!((b[0] - 0.25).abs() < 1e-6, "intercept {}", b[0]);
        assert!((b[1] - 1.5).abs() < 1e-6);
        assert!((b[2] + 0.75).abs() < 1e-6);
        assert!((b[3] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn large_penalty_zeroes_coefficients() {
        let mut m = Lasso::new(cfg(2, 1, vec![100.0, 0.0])).unwrap();
        let mut s = 6u64;
        for i in 0..200 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = x[0] + x[1];
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let b = m.coefficients().unwrap();
        assert_eq!(
            &b[0][0][1..],
            &[0.0, 0.0],
            "heavy penalty must zero features"
        );
        assert!((b[0][1][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn selects_sparse_lambda_when_features_are_noise() {
        // y depends on x0 only; x1..x3 are noise. A middling penalty should beat
        // lambda = 0 on out-of-sample error, so selection must not pick 0.
        let mut c = cfg(4, 1, vec![0.5, 0.2, 0.05, 0.0]);
        c.decay = Decay::Halflife(500.0);
        c.min_weight = 20.0;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..1500 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let y = 1.0 * x[0] + 0.9 * lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let b = m.coefficients().unwrap();
        // at the largest penalty the noise features are zero
        assert_eq!(&b[0][0][2..], &[0.0, 0.0, 0.0]);
        // and the selected lambda is a real choice from the path
        assert!(m.cfg.lasso_path.contains(&m.lam_selected()[0]));
    }

    #[test]
    fn elastic_net_shrinks_less_sparsely() {
        let mut c = cfg(2, 1, vec![0.3]);
        c.l1_ratio = 0.5;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 8u64;
        for i in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = x[0] + x[1];
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let b = &m.coefficients().unwrap()[0][0];
        // elastic net with this penalty shrinks but does not zero out
        assert!(b[1] > 0.1 && b[1] < 1.0, "{}", b[1]);
    }

    #[test]
    fn state_roundtrip() {
        let mut m1 = Lasso::new(cfg(2, 1, vec![0.5, 0.0])).unwrap();
        let mut s = 9u64;
        let rows: Vec<([f64; 2], f64)> = (0..80)
            .map(|_| {
                let x = [lcg(&mut s), lcg(&mut s)];
                (x, x[0] - 0.5 * x[1])
            })
            .collect();
        for (i, (x, y)) in rows[..40].iter().enumerate() {
            m1.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let bytes = rmp_serde::to_vec(&m1.state()).unwrap();
        let mut m2 = Lasso::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, y) in &rows[40..] {
            let a = m1.step(x, &[Some(*y)], 1.0, 1.0);
            let b = m2.step(x, &[Some(*y)], 1.0, 1.0);
            assert_eq!(a.pred, b.pred);
            assert_eq!(a.extra, b.extra);
        }
    }

    /// N2, found while fixing N1: the lasso kept its cross-moments raw and
    /// centred them by subtraction, `E[z·y] − m·ȳ`, which loses `L²·ε` at a
    /// level `L`. It reads `ewridge`'s centred ones now (docs/PLAN.md task
    /// 81), so a level costs the path nothing: the same stream at the origin
    /// and shifted by `1e8`, features and target alike, gives the same slopes
    /// at every path point and predictions that differ by the shift. The
    /// tolerances are the data's resolution at `1e8`, `ulp ≈ 1.5e-8`.
    #[test]
    fn a_level_costs_the_path_nothing() {
        let run = |level: f64| {
            let mut c = cfg(2, 1, vec![0.05, 0.0]);
            c.decay = Decay::Halflife(200.0);
            c.min_weight = 10.0;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 29u64;
            let mut preds = Vec::new();
            for i in 0..600 {
                let u = [lcg(&mut s), lcg(&mut s)];
                let x = [level + u[0], level + u[1]];
                let y = level + 2.0 * u[0] - u[1] + 0.1 * lcg(&mut s);
                let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                preds.extend(st.pred.iter().map(|p| p - level));
            }
            (preds, m.coefficients().unwrap()[0].clone())
        };
        let ((p0, b0), (p8, b8)) = (run(0.0), run(1e8));
        for (li, (a, b)) in b0.iter().zip(&b8).enumerate() {
            for i in 1..3 {
                assert!(
                    (a[i] - b[i]).abs() < 1e-6,
                    "path point {li}, slope {i}: {} vs {}",
                    a[i],
                    b[i]
                );
            }
        }
        let mut worst = 0.0f64;
        for (a, b) in p0.iter().zip(&p8) {
            assert_eq!(a.is_finite(), b.is_finite());
            if a.is_finite() {
                worst = worst.max((a - b).abs());
            }
        }
        assert!(worst < 1e-5, "the predictions part by {worst}");
    }

    /// `own_rows` (docs/PLAN.md task 81): a target of a lasso bank is fitted
    /// on exactly its rows, as a lasso of that target alone is -- the Gram
    /// to the bit, and the path.
    #[test]
    fn under_own_rows_each_target_is_the_path_of_that_target_alone() {
        let c = cfg(2, 2, vec![0.1, 0.0]);
        let mut bank = Lasso::new(c.clone()).unwrap();
        let one = LassoCfg {
            n_targets: 1,
            ..c.clone()
        };
        let mut alone = [Lasso::new(one.clone()).unwrap(), Lasso::new(one).unwrap()];
        let mut s = 37u64;
        for i in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 1.0 + 2.0 * x[0] - x[1] + 0.05 * lcg(&mut s);
            let ys = [Some(y), (x[0] < 0.4).then_some(3.0 - y)];
            let d = if i == 0 { 0.0 } else { 1.0 };
            bank.step(&x, &ys, d, 1.0);
            for (j, a) in alone.iter_mut().enumerate() {
                a.step(&x, &[ys[j]], d, 1.0);
            }
        }
        assert_eq!(bank.acc.grams.grams.len(), 2);
        for (j, a) in alone.iter().enumerate() {
            let g = &bank.acc.grams.grams[bank.acc.grams.of[j]];
            assert_eq!(g, &a.acc.grams.grams[0], "target {j}'s Gram");
            let (b, want) = (
                &bank.coefficients().unwrap()[j],
                &a.coefficients().unwrap()[0],
            );
            for (p, q) in b.iter().flatten().zip(want.iter().flatten()) {
                assert!(
                    (p - q).abs() <= 1e-12 * (1.0 + q.abs()),
                    "target {j}: {b:?} vs {want:?}"
                );
            }
        }
    }

    /// Runs are a window's (docs/PLAN.md task 128).
    #[test]
    fn only_a_windowed_lasso_keeps_runs() {
        for window in [None, Some(40.0)] {
            let mut c = cfg(2, 1, vec![0.1]);
            c.window = window;
            let m = Lasso::new(c).unwrap();
            assert_eq!(
                m.acc.grams.grams[0].keeps_runs(),
                window.is_some(),
                "window {window:?}"
            );
        }
    }

    /// The window's snapshot counts every vector it holds in its footprint,
    /// the cross-moments' low parts included (docs/PLAN.md task 130).
    /// Every target present on every row, so each snapshot holds one Gram.
    /// The path is a dimension too (of the selection errors), so the larger
    /// snapshot has a longer one: the check wants every vector to grow.
    #[test]
    fn the_window_footprint_counts_every_vector() {
        let snap = |k: usize, t: usize| {
            let path = if k > 2 {
                vec![0.3, 0.1, 0.0]
            } else {
                vec![0.1, 0.0]
            };
            let mut c = cfg(k, t, path);
            c.window = Some(12.0);
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            for i in 0..40 {
                let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
                let y: Vec<Option<f64>> = (0..t).map(|j| Some(x[j % k] + lcg(&mut s))).collect();
                m.step(&x, &y, if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            m.win.as_ref().unwrap().snaps.boundary().unwrap().1.clone()
        };
        crate::window::assert_footprint_counts_every_vector(&snap(2, 1), &snap(5, 3), "lasso");
    }

    /// Two points of the path that zero every coefficient predict the same
    /// number, so their selection errors tie to the bit, and the choice
    /// stays with the first, the heaviest penalty (review 2026-09-26, C2: a
    /// mutant taking the later one was excused as unreachable).
    #[test]
    fn a_tie_in_the_selection_error_keeps_the_first_of_the_path() {
        let mut c = cfg(2, 1, vec![100.0, 50.0, 0.0]);
        c.select_half_life = Some(f64::INFINITY);
        let mut m = Lasso::new(c).unwrap();
        let mut s = 9u64;
        for i in 0..100 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 0.3 * x[0] + lcg(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(
            m.sel_err[0][0].to_bits(),
            m.sel_err[0][1].to_bits(),
            "the tie is real: {} vs {}",
            m.sel_err[0][0],
            m.sel_err[0][1]
        );
        assert_eq!(m.lam_selected(), vec![100.0]);
    }

    /// As `ewridge`'s: the runs follow the window on restore (review
    /// 2026-09-26, C4).
    #[test]
    fn restore_sets_the_runs_from_the_window() {
        let build = |window: Option<f64>| {
            let mut c = cfg(2, 1, vec![0.1, 0.0]);
            c.window = window;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 3u64;
            for i in 0..30 {
                let x = [lcg(&mut s), lcg(&mut s)];
                m.step(
                    &x,
                    &[Some(x[0] - x[1])],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
            }
            serde_json::to_value(m.state()).unwrap()
        };
        let restore = |v: serde_json::Value| Lasso::restore(&serde_json::from_value(v).unwrap());
        let mut v = build(None);
        crate::window::json_edit(&mut v, "runs", &mut |x| {
            *x = serde_json::json!({"x": [], "start": []});
        });
        assert!(
            restore(v)
                .unwrap()
                .acc
                .grams
                .grams
                .iter()
                .all(|g| !g.keeps_runs())
        );
        let mut v = build(Some(12.0));
        crate::window::json_edit(&mut v, "runs", &mut |x| {
            x["off"] = serde_json::json!(true);
        });
        assert!(matches!(restore(v), Err(StateError::Invalid(_))));
    }

    // --- the mutation baseline's survivors (docs/PLAN.md task 113) --------

    /// A weighted row: features, two targets, the weight.
    type Row = (Vec<f64>, [Option<f64>; 2], f64);

    /// Weighted rows: `k` features at levels, two targets, the second absent
    /// on every third row.
    fn weighted_rows(k: usize, n: usize, seed: u64) -> Vec<Row> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                let x: Vec<f64> = (0..k)
                    .map(|j| 1.5 * lcg(&mut s) + 0.7 * j as f64 + 0.5)
                    .collect();
                let y0 = 1.0
                    + x.iter()
                        .enumerate()
                        .map(|(j, v)| (j as f64 - 0.8) * v)
                        .sum::<f64>()
                    + 0.2 * lcg(&mut s);
                let y1 = -0.5 + 0.9 * x[0] + 0.2 * lcg(&mut s);
                (
                    x,
                    [Some(y0), (i % 3 != 1).then_some(y1)],
                    0.5 + (lcg(&mut s) + 1.0),
                )
            })
            .collect()
    }

    fn run(c: LassoCfg, rows: &[Row]) -> Lasso {
        use crate::OnlineModel;
        let m = c.n_targets;
        let mut model = Lasso::new(c).unwrap();
        for (i, (x, y, w)) in rows.iter().enumerate() {
            model.step(x, &y[..m], if i == 0 { 0.0 } else { 1.0 }, *w);
        }
        model
    }

    /// How far the model's fit through the origin with no penalty may be
    /// off the oracle's solve of `E[xx'] β = E[xy]` over the features
    /// `keep` (docs/PLAN.md task 274), to first order, `A = E[xx']` and `r
    /// = E[xy]` the oracle's:
    ///
    /// - the model's moments, its Gram's and its cross-moments' weighted
    ///   Welford steps carried along the run
    ///   ([`crate::ewcov::rounding::Rounding`] over `(x, y)`), read as raw
    ///   `C + m mᵀ` (`|m|Δm` twice, and two roundings), then scaled to unit
    ///   diagonal (two more of each entry, one of each `r`): any scale is
    ///   undone exactly by the unscaling, so only these roundings count;
    /// - the descent's stop: each coordinate's last update solved its row
    ///   from the others, so at the end its residual is the update's own
    ///   rounding, `γ_{k+1}(|dᵢ| + Σⱼ|cᵢⱼbⱼ|)`, its quotient's `u|cᵢᵢbᵢ|`, and
    ///   the later coordinates' last moves, under `tol` each, `tol·Σⱼ>ᵢ|cᵢⱼ|`
    ///   -- in the scaled system, so `S` times that in `A`'s units;
    /// - the oracle's sums, each term two products and each addition `u` of
    ///   the partial sum, over the weight's own sum, and its LU's own;
    ///
    /// all through `|A⁻¹|`, and the unscaling's `u|β|`.
    fn through_origin_error(
        rows: &[Row],
        keep: &[usize],
        tol: f64,
        want: &[f64],
        b: &[f64],
    ) -> Vec<f64> {
        use crate::oracle::{self, U, gamma};
        let k = rows[0].0.len();
        let mut tr = crate::ewcov::rounding::Rounding::new(k + 1, 0.0);
        for (x, y, w) in rows {
            let v: Vec<f64> = x
                .iter()
                .copied()
                .chain(std::iter::once(y[0].unwrap()))
                .collect();
            tr.update(&v, 1.0, *w);
        }
        let p = keep.len();
        let raw = |i: usize, j: usize| tr.c[i * (k + 1) + j] + tr.m[i] * tr.m[j];
        let draw = |i: usize, j: usize| {
            tr.ec[i * (k + 1) + j]
                + tr.m[i].abs() * tr.em[j]
                + tr.em[i] * tr.m[j].abs()
                + U * ((tr.m[i] * tr.m[j]).abs() + raw(i, j).abs())
        };
        let ky = k;
        let s: Vec<f64> = keep.iter().map(|&i| raw(i, i).sqrt()).collect();
        let mut da = vec![0.0; p * p];
        let mut dr = vec![0.0; p];
        for (a, &i) in keep.iter().enumerate() {
            for (c, &j) in keep.iter().enumerate() {
                da[a * p + c] = draw(i, j) + 2.0 * U * raw(i, j).abs();
            }
            dr[a] = draw(i, ky) + U * raw(i, ky).abs();
        }
        // The descent's residual, scaled, then in `A`'s units.
        let cs = |a: usize, c: usize| raw(keep[a], keep[c]) / (s[a] * s[c]);
        let bs: Vec<f64> = (0..p).map(|a| b[a] * s[a]).collect();
        for a in 0..p {
            let d = raw(keep[a], ky) / s[a];
            let terms: f64 = (0..p).map(|c| (cs(a, c) * bs[c]).abs()).sum();
            let later: f64 = (a + 1..p).map(|c| cs(a, c).abs()).sum();
            let res = gamma(p + 1) * (d.abs() + terms) + U * (cs(a, a) * bs[a]).abs() + tol * later;
            dr[a] += s[a] * res;
        }
        // The oracle's sums.
        let ws: f64 = rows.iter().map(|r| r.2).sum();
        let mut ews = 0.0;
        let mut acc = 0.0;
        for r in rows {
            acc += r.2;
            ews += U * acc;
        }
        let e_sum = |f: &dyn Fn(&Row) -> f64| -> (f64, f64) {
            let (mut sum, mut e) = (0.0f64, 0.0f64);
            for r in rows {
                let t = r.2 * f(r);
                sum += t;
                e += 2.0 * U * t.abs() + U * sum.abs();
            }
            (sum / ws, e / ws + sum.abs() / ws * (ews / ws + U))
        };
        for (a, &i) in keep.iter().enumerate() {
            for (c, &j) in keep.iter().enumerate() {
                da[a * p + c] += e_sum(&|r| r.0[i] * r.0[j]).1;
            }
            dr[a] += e_sum(&|r| r.0[i] * r.1[0].unwrap()).1;
        }
        let a_mat: Vec<f64> = (0..p * p)
            .map(|ac| e_sum(&|r| r.0[keep[ac / p]] * r.0[keep[ac % p]]).0)
            .collect();
        let rhs: Vec<f64> = (0..p)
            .map(|a| e_sum(&|r| r.0[keep[a]] * r.1[0].unwrap()).0)
            .collect();
        let fe = oracle::forward_error(&a_mat, want, &da, &dr);
        let own = oracle::solve_error(&a_mat, &rhs, want);

        (0..p).map(|a| fe[a] + own[a] + U * want[a].abs()).collect()
    }

    /// With no intercept and no penalty the descent lands on least squares
    /// through the origin, `E[xx'] β = E[xy]`, whatever the features' means
    /// (review 2026-09-12, C8's form, now held to its closed form).
    #[test]
    fn without_an_intercept_and_no_penalty_it_is_least_squares_through_the_origin() {
        let mut c = cfg(3, 1, vec![0.0]);
        c.fit_intercept = false;
        c.min_weight = 0.0;
        c.max_iter = 100_000;
        c.tol = 1e-15;
        let rows = weighted_rows(3, 80, 3);
        let m = run(c, &rows);
        let ws: f64 = rows.iter().map(|r| r.2).sum();
        let e = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>() / ws;
        let a: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| e(&|r| r.0[i] * r.0[j])).collect())
            .collect();
        let b: Vec<f64> = (0..3).map(|i| e(&|r| r.0[i] * r.1[0].unwrap())).collect();
        let want = crate::oracle::solve(&a.concat(), &b);
        let got = &m.coefficients().unwrap()[0][0];
        // Task 274: [`through_origin_error`], where it was `1e-8` relative
        // to `1 + |β|`.
        // Measured on aarch64 (macOS): at most 0.0053 of the bound: eighty rows with no decay,
        // the moments' worst-case running bound linear in their count.
        let bound = through_origin_error(&rows, &[0, 1, 2], 1e-15, &want, got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            crate::oracle::assert_within(*g, *w, bound[i], format_args!("slope {i}"));
        }
    }

    /// A feature that never moves gets no slope and leaves the others at
    /// the fit without it: with no penalty, the moving feature's slope is
    /// `Cov(x, y) / Var(x)` and the intercept `ȳ − m·β`.
    #[test]
    fn a_held_feature_gets_no_slope_and_moves_nothing_else() {
        let mut c = cfg(2, 1, vec![0.0]);
        c.min_weight = 0.0;
        let mut rows = weighted_rows(2, 60, 7);
        for r in &mut rows {
            r.0[1] = 7.25;
        }
        let m = run(c, &rows);
        let ws: f64 = rows.iter().map(|r| r.2).sum();
        let e = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>() / ws;
        let (mx, my) = (e(&|r| r.0[0]), e(&|r| r.1[0].unwrap()));
        let slope = e(&|r| (r.0[0] - mx) * (r.1[0].unwrap() - my)) / e(&|r| (r.0[0] - mx).powi(2));
        let got = &m.coefficients().unwrap()[0][0];
        assert_eq!(got[2], 0.0, "{got:?}");
        assert!(
            (got[1] - slope).abs() <= 1e-9 * slope.abs(),
            "{got:?} against {slope}"
        );
        assert!(
            (got[0] - (my - mx * slope)).abs() <= 1e-9 * (1.0 + my.abs()),
            "{got:?}"
        );
    }

    /// Under `pairwise` a target's intercept is centred on its own rows'
    /// feature means, not the Gram's (`EwRidge` holds the same).
    #[test]
    fn a_pairwise_intercept_is_centred_on_the_targets_own_rows() {
        let mut c = cfg(2, 2, vec![0.05]);
        c.target_gaps = TargetGaps::Pairwise;
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 60, 11);
        let m = run(c, &rows);
        let beta = &m.coefficients().unwrap()[1][0];
        let own: Vec<_> = rows.iter().filter(|r| r.1[1].is_some()).collect();
        let w: f64 = own.iter().map(|r| r.2).sum();
        let my = own.iter().map(|r| r.2 * r.1[1].unwrap()).sum::<f64>() / w;
        let mx: Vec<f64> = (0..2)
            .map(|i| own.iter().map(|r| r.2 * r.0[i]).sum::<f64>() / w)
            .collect();
        let want = my - mx[0] * beta[1] - mx[1] * beta[2];
        assert!(
            (beta[0] - want).abs() <= 1e-10 * (1.0 + want.abs()),
            "{} against {want}",
            beta[0]
        );
    }

    /// The descent starts from the last solve's answer: on the same data it
    /// is already there, and one sweep finds nothing to move.
    #[test]
    fn a_re_solve_starts_where_the_last_one_ended() {
        let mut c = cfg(4, 1, vec![0.01]);
        c.min_weight = 0.0;
        let rows = weighted_rows(4, 80, 13);
        let mut m = run(c, &rows);
        let before = m.solve_failures;
        m.cfg.max_iter = 1;
        m.cfg.tol = 1e-9;
        m.solve();
        assert_eq!(m.solve_failures, before, "the warm start was not used");
    }

    /// Every penalty starts where its own last solve ended, not from the
    /// penalty before it in the path, where the Gram tells the features
    /// apart: over the same Gram one sweep of each finds nothing to move.
    #[test]
    fn every_path_point_starts_where_its_own_last_solve_ended() {
        let mut c = cfg(4, 1, vec![2.0, 0.5, 0.01]);
        c.min_weight = 0.0;
        let mut m = run(c, &weighted_rows(4, 80, 13));
        let before = m.solve_failures;
        let fit = m.coefficients().unwrap()[0].clone();
        assert!(fit[0] != fit[1] && fit[1] != fit[2]);
        m.cfg.max_iter = 1;
        m.cfg.tol = 1e-9;
        m.solve();
        assert_eq!(m.solve_failures, before, "a point left its own start");
    }

    /// What a solve reads of the one before, by planting another solution in
    /// its place and cutting the descent to one sweep. Where the Gram tells
    /// the features apart every penalty starts from its own last one. Where a
    /// feature repeats another a later penalty never does; nor does the
    /// first under a window, which could hold rows since dropped, but with
    /// none, where every row is still in the fit, it does. An elastic net
    /// tells a repeated feature apart by its ridge part, at each penalty
    /// where that is over the floor.
    #[test]
    fn a_solve_starts_from_the_last_one_only_where_it_may() {
        for (repeats, window, l1_ratio, last, want) in [
            (false, None, 1.0, 0.01, [true, true]),
            (false, Some(1000.0), 1.0, 0.01, [true, true]),
            (true, None, 1.0, 0.01, [true, false]),
            (true, Some(1000.0), 1.0, 0.01, [false, false]),
            (true, Some(1000.0), 0.5, 0.01, [true, true]),
            (true, Some(1000.0), 0.5, 1e-10, [true, false]),
        ] {
            let mut c = cfg(4, 1, vec![0.1, last]);
            c.l1_ratio = l1_ratio;
            c.min_weight = 0.0;
            c.window = window;
            let mut rows = weighted_rows(4, 80, 13);
            for (x, _, _) in rows.iter_mut().filter(|_| repeats) {
                x[3] = x[2];
            }
            let mut m = run(c, &rows);
            m.cfg.max_iter = 1;
            for (li, want) in want.into_iter().enumerate() {
                let mut from = |planted: f64| {
                    let last = m.beta.clone();
                    m.beta.as_mut().unwrap()[0][li][2..].fill(planted);
                    m.solve();
                    std::mem::replace(&mut m.beta, last).unwrap()[0][li].clone()
                };
                let reads = from(5.0) != from(-5.0);
                assert_eq!(
                    reads, want,
                    "repeats {repeats}, {window:?}, {l1_ratio}, {last}, penalty {li}"
                );
            }
        }
    }

    /// While the rows are fewer than the features the Gram is singular but
    /// for its rounding, and which point of a flat minimum a penalty of 0
    /// stops at is the sweeps', a continuous function of the rows: the same
    /// rows a hundred times heavier fit the same. A step that read a pivot
    /// of rounding as a pivot landed on a point the rounding chose
    /// ([`face::definite`]).
    #[test]
    fn a_weights_scale_moves_no_fit_over_too_few_rows() {
        let mut s = 5u64;
        let mut fitted = 0;
        for _ in 0..200 {
            let mut c = cfg(3, 1, vec![0.2, 0.05, 0.0]);
            c.decay = Decay::Halflife(25.0);
            c.min_weight = 0.0;
            let (mut one, mut hundred) = (Lasso::new(c.clone()).unwrap(), Lasso::new(c).unwrap());
            for i in 0..4 {
                let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
                let y = x[0] - 0.5 * x[1] + 0.3 * lcg(&mut s);
                let w = 1.5 + lcg(&mut s);
                let clock = if i == 0 { 0.0 } else { 1.0 };
                one.step(&x, &[Some(y)], clock, w);
                hundred.step(&x, &[Some(y)], clock, 100.0 * w);
                let (Some(a), Some(b)) = (one.coefficients(), hundred.coefficients()) else {
                    continue;
                };
                for (a, b) in a[0].iter().flatten().zip(b[0].iter().flatten()) {
                    fitted += 1;
                    assert!(
                        (a - b).abs() < 1e-8 * (1.0 + a.abs()),
                        "row {i}: {a} and {b}"
                    );
                }
            }
        }
        assert!(fitted > 0);
    }

    /// A fit is of the rows in the window and of nothing before them: a
    /// long run's is the one of a model fed those rows alone, at the default
    /// `max_iter`, for windows of fewer rows than the 20 features, of as
    /// many, one more and well past them, over a path and at one penalty.
    /// Where the rows are too few most descents end short of `tol`, and one
    /// that started from its own last solution ended somewhere that solution
    /// chose: 0.1 to 13 noise standard deviations away on 50 features.
    #[test]
    fn a_windows_fit_is_the_one_of_its_rows_alone() {
        let k = 20;
        let mut short = 0;
        for window in [12.0, 20.0, 21.0, 22.0, 30.0, 60.0] {
            for path in [
                vec![0.3, 0.1, 1e-2, 1e-4, 0.0],
                vec![1e-2],
                vec![1e-4],
                vec![0.0],
            ] {
                let mut c = cfg(k, 1, path.clone());
                c.window = Some(window);
                c.min_weight = 0.0;
                c.max_iter = 100;
                c.tol = 1e-10;
                let mut s = 11u64;
                let rows: Vec<(Vec<f64>, f64)> = (0..160)
                    .map(|_| {
                        let f = lcg(&mut s);
                        let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                        let y = x
                            .iter()
                            .enumerate()
                            .map(|(j, v)| (1.0 - j as f64 / 9.5) * v);
                        (x.clone(), y.sum::<f64>() + 0.5 * lcg(&mut s))
                    })
                    .collect();
                let mut long = Lasso::new(c.clone()).unwrap();
                for (i, (x, y)) in rows.iter().enumerate() {
                    if i >= 130 {
                        let mut fresh = Lasso::new(c.clone()).unwrap();
                        for (q, (x, y)) in rows[i - window as usize..i].iter().enumerate() {
                            fresh.step(x, &[Some(*y)], if q == 0 { 0.0 } else { 1.0 }, 1.0);
                        }
                        let (a, b) = (long.coefficients().unwrap(), fresh.coefficients().unwrap());
                        for (lam, (a, b)) in path.iter().zip(a[0].iter().zip(&b[0])) {
                            let gap = a[0] - b[0]
                                + (0..k).map(|j| x[j] * (a[j + 1] - b[j + 1])).sum::<f64>();
                            assert!(
                                gap.abs() < 1e-6,
                                "window {window}, {path:?} at {lam}, row {i}: {gap:e}"
                            );
                        }
                    }
                    long.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                }
                assert!(window < 22.0 || long.solve_failures == 0, "window {window}");
                short += long.solve_failures;
            }
        }
        assert!(short > 1000, "{short} descents ended short of `tol`");
    }

    /// Under a window a first penalty is walked to from where every slope
    /// vanishes, so a lone one is to the bit the last of a path through the
    /// same points and any number above them, where the slopes are all 0.
    /// Windows of fewer rows than the features, of as many and of more, and
    /// slopes held positive.
    #[test]
    fn a_lone_penalty_is_the_end_of_the_path_down_to_it() {
        let k = 12;
        let mut way = vec![0.01];
        while *way.last().unwrap() < 100.0 {
            way.push(3.0 * way.last().unwrap());
        }
        way.reverse();
        for (window, positive) in [(8.0, false), (12.0, false), (20.0, false), (8.0, true)] {
            let of = |path: Vec<f64>| {
                let mut c = cfg(k, 1, path);
                c.window = Some(window);
                c.min_weight = 0.0;
                c.positive = positive;
                c.max_iter = 100;
                c.tol = 1e-10;
                let mut m = Lasso::new(c).unwrap();
                let mut s = 21u64;
                (0..60)
                    .map(|i| {
                        let f = lcg(&mut s);
                        let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                        let y = x[0] - x[1] + 0.5 * x[2] + 0.5 * lcg(&mut s);
                        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                        m.coefficients().map(|c| c[0].last().unwrap().clone())
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(of(vec![0.01]), of(way.clone()), "{window}, {positive}");
        }
    }

    /// At the default `max_iter` a lone small penalty is near its optimum,
    /// the fit of 30,000 sweeps, on either side of the row the window's Gram
    /// comes to tell the 20 features apart. Swept from 0 the four windows
    /// under it stood 0.50, 0.27, 0.20 and 0.18 from theirs, on noise of a
    /// standard deviation of 0.14.
    #[test]
    fn a_lone_penalty_does_not_jump_as_the_window_passes_the_feature_count() {
        let k = 20;
        for (window, most) in [
            (12.0, 0.25),
            (18.0, 0.12),
            (20.0, 0.1),
            (21.0, 0.08),
            (22.0, 1e-9),
            (30.0, 1e-9),
        ] {
            let of = |max_iter: u32| {
                let mut c = cfg(k, 1, vec![0.01]);
                c.window = Some(window);
                c.min_weight = 0.0;
                c.max_iter = max_iter;
                c.tol = 1e-10;
                let mut m = Lasso::new(c).unwrap();
                let mut s = 11u64;
                let mut preds = Vec::new();
                for i in 0..200 {
                    let f = lcg(&mut s);
                    let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                    let y: f64 = (0..k).map(|j| (1.0 - j as f64 / 9.5) * x[j]).sum();
                    if let Some(c) = m.coefficients().filter(|_| i >= 60) {
                        let b = &c[0][0];
                        preds.push(b[0] + (0..k).map(|j| x[j] * b[j + 1]).sum::<f64>());
                    }
                    let y = y + 0.5 * lcg(&mut s);
                    m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                }
                preds
            };
            let (near, optimum) = (of(100), of(30_000));
            let gap = near.iter().zip(&optimum).map(|(a, b)| (a - b).powi(2));
            let gap = (gap.sum::<f64>() / near.len() as f64).sqrt();
            assert!(gap < most, "window {window}: {gap}");
        }
    }

    /// A long-short target on features that share a factor -- slopes from
    /// 1 to -1 across the block -- is the case cyclic descent is slowest on.
    /// At the defaults' 100 sweeps every penalty's fit is the lasso's, by
    /// its optimality conditions on the Gram each solve reads: the
    /// correlation of each feature with the residual is the penalty with
    /// the slope's sign, or within it at a slope of 0. On every solve past
    /// the features' count, at 20 and 50 features and correlations of 0.7
    /// and 0.9, with an elastic net and with slopes held positive, and none
    /// is counted a failure. The last penalties were missed by the size of
    /// the penalty at every solve, and each solve was counted.
    #[test]
    fn a_long_short_target_on_correlated_features_is_solved_at_every_penalty() {
        let path = vec![0.3, 0.1, 0.03, 0.01, 0.0];
        for (k, rho, l1_ratio, positive) in [
            (20, 0.9, 1.0, false),
            (50, 0.7, 1.0, false),
            (50, 0.9, 1.0, false),
            (20, 0.9, 0.9, false),
            (20, 0.9, 1.0, true),
        ] {
            let mut c = cfg(k, 1, path.clone());
            c.decay = Decay::Halflife(500.0);
            c.max_rows_between_solves = 10;
            c.max_iter = 100;
            c.tol = 1e-10;
            c.l1_ratio = l1_ratio;
            c.positive = positive;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 7u64;
            let (load, own) = (f64::sqrt(rho), f64::sqrt(1.0 - rho));
            let mut worst = 0.0f64;
            for t in 0..1000 {
                let f = lcg(&mut s);
                let x: Vec<f64> = (0..k).map(|_| load * f + own * lcg(&mut s)).collect();
                let y = x
                    .iter()
                    .enumerate()
                    .map(|(j, v)| (1.0 - 2.0 * j as f64 / (k - 1) as f64) * v)
                    .sum::<f64>()
                    + 0.5 * lcg(&mut s);
                m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                if t < 3 * k || m.rows_since_solve != 0 {
                    continue;
                }
                let readers = m.acc.grams.readers(0);
                let (corr, d, sd, _) =
                    m.standardized(&m.acc.grams.grams[0], &m.acc.cross, &readers);
                for (lam, beta) in path.iter().zip(&m.coefficients().unwrap()[0]) {
                    let (l1, l2) = (lam * l1_ratio, lam * (1.0 - l1_ratio));
                    let b: Vec<f64> = (0..k).map(|i| beta[i + 1] * sd[i]).collect();
                    for i in 0..k {
                        let cb: f64 = (0..k).map(|j| corr[i * k + j] * b[j]).sum();
                        let g = d[0][i] - cb - l2 * b[i];
                        let off = if b[i] != 0.0 {
                            (g - l1.copysign(b[i])).abs()
                        } else if positive {
                            (g - l1).max(0.0)
                        } else {
                            (g.abs() - l1).max(0.0)
                        };
                        worst = worst.max(off / lam.max(0.01));
                    }
                }
            }
            let what = format!("k {k}, correlation {rho}, l1 {l1_ratio}, positive {positive}");
            assert!(worst < 1e-7, "{what}: off by {worst:e} of the penalty");
            assert_eq!(m.solve_failures, 0, "{what}");
        }
    }

    /// An empty window leaves the fit NaN, and the next solve does not start
    /// from it: every coefficient is a number again once rows return.
    #[test]
    fn a_fit_after_an_empty_window_does_not_start_from_its_nan() {
        use crate::OnlineModel;
        let mut c = cfg(2, 1, vec![0.01]);
        c.window = Some(10.0);
        c.decay = Decay::Halflife(20.0);
        c.min_weight = 0.0;
        let mut m = Lasso::new(c).unwrap();
        let rows = weighted_rows(2, 60, 17);
        for (i, (x, y, w)) in rows.iter().take(30).enumerate() {
            m.step(x, &y[..1], if i == 0 { 0.0 } else { 1.0 }, *w);
        }
        // A zero-weight row after a gap longer than the window: nothing is in
        // the window, and the fit says so at the next solve. The row is clock
        // alone and does not solve (task 214), so the solve is called here.
        m.step(&rows[30].0, &[None], 50.0, 0.0);
        m.solve();
        let emptied = m.coefficients().unwrap()[0][0].clone();
        assert!(
            emptied.iter().any(|v| v.is_nan()),
            "the window was not emptied: {emptied:?}"
        );
        for (x, y, w) in rows.iter().skip(31) {
            m.step(x, &y[..1], 1.0, *w);
        }
        let back = &m.coefficients().unwrap()[0][0];
        assert!(back.iter().all(|v| v.is_finite()), "{back:?}");
    }

    #[test]
    fn a_window_budget_reports_its_overrun_and_clears() {
        use crate::OnlineModel;
        let mut c = cfg(2, 1, vec![0.01]);
        c.window = Some(40.0);
        c.max_rows_between_snapshots = Some(2);
        c.decay = Decay::Halflife(30.0);
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 100, 19);
        let mut m = run(c, &rows);
        assert_eq!(m.window_over_budget(), None);
        m.set_window_budget(Some(crate::WindowBudget::Refuse(1e-6)));
        match m.window_over_budget() {
            Some((bytes, every)) => {
                assert!(bytes > 1, "{bytes}");
                assert_eq!(every, crate::Cadence::of(None, Some(2)));
            }
            None => panic!("a ring of snapshots is past a budget of one byte"),
        }
        m.set_window_budget(None);
        assert_eq!(m.window_over_budget(), None);
    }

    /// A coefficient vector of the wrong length inside a path of the right
    /// length is refused, not loaded.
    #[test]
    fn a_fit_of_the_wrong_inner_shape_is_refused() {
        use crate::{ModelState, OnlineModel};
        let mut c = cfg(2, 1, vec![0.1, 0.01]);
        c.min_weight = 0.0;
        let m = run(c, &weighted_rows(2, 20, 23));
        let mut s = m.state();
        let ModelState::Lasso(inner) = &mut s.model else {
            unreachable!()
        };
        inner.beta.as_mut().unwrap()[0][1].pop();
        assert!(Lasso::restore(&s).is_err());
    }

    /// Without an intercept a feature that is all zeros has no scale: it
    /// gets no slope, and the rest is least squares through the origin on
    /// the others.
    #[test]
    fn without_an_intercept_an_all_zero_feature_moves_nothing() {
        let mut c = cfg(3, 1, vec![0.0]);
        c.fit_intercept = false;
        c.min_weight = 0.0;
        c.max_iter = 100_000;
        c.tol = 1e-15;
        let mut rows = weighted_rows(3, 80, 29);
        for r in &mut rows {
            r.0[1] = 0.0;
        }
        let m = run(c, &rows);
        let ws: f64 = rows.iter().map(|r| r.2).sum();
        let e = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>() / ws;
        let keep = [0usize, 2];
        let a: Vec<Vec<f64>> = keep
            .iter()
            .map(|&i| keep.iter().map(|&j| e(&|r| r.0[i] * r.0[j])).collect())
            .collect();
        let b: Vec<f64> = keep
            .iter()
            .map(|&i| e(&|r| r.0[i] * r.1[0].unwrap()))
            .collect();
        let want = crate::oracle::solve(&a.concat(), &b);
        let got = &m.coefficients().unwrap()[0][0];
        assert_eq!(got[1], 0.0, "{got:?}");
        // Task 274: [`through_origin_error`] on the features kept, where it
        // was `1e-8` relative to `1 + |β|`.
        // Measured on aarch64 (macOS): at most 0.0013 of the bound, for the same reason.
        let kept = [got[0], got[2]];
        let bound = through_origin_error(&rows, &keep, 1e-15, &want, &kept);
        for (i, (g, w)) in kept.iter().zip(&want).enumerate() {
            crate::oracle::assert_within(*g, *w, bound[i], format_args!("slope {}", keep[i]));
        }
    }

    /// What the bank exports from a fit: the Grams with their readers, each
    /// target's raw cross-moments `E[z·y_j]` and weight over its own rows,
    /// the target moments, and the count of targets.
    #[test]
    fn the_exported_moments_are_each_targets_own() {
        use crate::OnlineModel;
        let mut c = cfg(2, 2, vec![0.01]);
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 40, 31);
        let m = run(c, &rows);
        assert_eq!(m.n_targets(), 2);
        let (parts, moments) = m.gram_parts();
        assert_eq!(parts.len(), 2);
        assert!(moments.is_some() && m.target_moments().is_some());
        let mut out = Vec::new();
        assert!(m.target_n_eff_into(&mut out));
        let cross = m.cross_moments();
        for t in 0..2 {
            let own: Vec<_> = rows.iter().filter(|r| r.1[t].is_some()).collect();
            let w: f64 = own.iter().map(|r| r.2).sum();
            assert!((m.target_weights()[t] - w).abs() <= 1e-12 * w);
            assert!((out[t] - w).abs() <= 1e-12 * w);
            assert_eq!(cross[t].len(), 3);
            for (i, &got) in cross[t].iter().enumerate() {
                let z = |r: &&Row| if i == 0 { 1.0 } else { r.0[i - 1] };
                let want = own
                    .iter()
                    .map(|r| r.2 * z(r) * r.1[t].unwrap())
                    .sum::<f64>()
                    / w;
                assert!(
                    (got - want).abs() <= 1e-10 * (1.0 + want.abs()),
                    "target {t}, slot {i}"
                );
            }
        }
    }

    /// The schedule: every `max_rows_between_solves` rows, every
    /// `solve_every` of clock, and the first fit as soon as `min_weight` is
    /// met -- counted as the rows on which the fit changed.
    #[test]
    fn the_solve_schedule_counts_rows_and_clock() {
        use crate::OnlineModel;
        let changes = |solve_every: f64, max_rows: u32| {
            let mut c = cfg(2, 1, vec![0.01]);
            c.min_weight = 3.0;
            c.solve_every = solve_every;
            c.max_rows_between_solves = max_rows;
            let mut m = Lasso::new(c).unwrap();
            let (mut last, mut n) = (None::<Vec<f64>>, 0);
            for (i, (x, y, _)) in weighted_rows(2, 30, 37).iter().enumerate() {
                m.step(x, &y[..1], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                let now = m.coefficients().map(|b| b[0][0].clone());
                if now != last {
                    n += 1;
                    last = now;
                }
            }
            n
        };
        // The first fit at row 3 (3 rows of weight 1), then every 4 rows:
        // rows 3, 7, ..., 27.
        assert_eq!(changes(1e9, 4), 7);
        // Every 5 units of clock, one a row: rows 3, 8, 13, ..., 28.
        assert_eq!(changes(5.0, 1_000_000), 6);
    }

    #[test]
    fn a_config_without_features_or_targets_is_refused() {
        assert!(Lasso::new(cfg(0, 1, vec![0.1])).is_err());
        assert!(Lasso::new(cfg(2, 0, vec![0.1])).is_err());
        assert!(Lasso::new(cfg(2, 1, vec![0.1])).is_ok());
    }

    /// Through the bytes a file holds: a loaded model goes on exactly as the
    /// one saved. The same state naming schema 17 is refused by its version
    /// (docs/PLAN.md task 198).
    #[test]
    fn a_saved_fit_goes_on_as_it_would_have() {
        use crate::OnlineModel;
        let mut c = cfg(2, 2, vec![0.05, 0.01]);
        c.target_gaps = TargetGaps::Pairwise;
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 60, 41);
        let m = run(c, &rows[..40]);
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut s17: crate::State = rmp_serde::from_slice(&bytes).unwrap();
        let mut loaded = Lasso::restore(&s17).unwrap();
        s17.schema_version = 17;
        assert!(matches!(
            Lasso::restore(&s17),
            Err(crate::StateError::SchemaVersion { found: 17, .. })
        ));
        let mut whole = m;
        for (x, y, w) in &rows[40..] {
            let a = whole.step(x, &y[..], 1.0, *w).pred;
            let b = loaded.step(x, &y[..], 1.0, *w).pred;
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b));
        }
    }

    /// The empty window's NaN fit is no start at all: a descent from it is
    /// a descent from zero, sweep for sweep, as a model with no fit takes.
    #[test]
    fn a_nan_fit_is_started_from_zero_like_no_fit() {
        use crate::OnlineModel;
        let mut c = cfg(3, 1, vec![0.01]);
        c.window = Some(10.0);
        c.decay = Decay::Halflife(20.0);
        c.min_weight = 0.0;
        let mut m = Lasso::new(c).unwrap();
        let rows = weighted_rows(3, 60, 43);
        for (i, (x, y, w)) in rows.iter().take(30).enumerate() {
            m.step(x, &y[..1], if i == 0 { 0.0 } else { 1.0 }, *w);
        }
        m.step(&rows[30].0, &[None], 50.0, 0.0);
        for (x, y, w) in rows.iter().skip(31).take(5) {
            m.step(x, &y[..1], 1.0, *w);
        }
        m.cfg.max_iter = 1;
        m.beta.as_mut().unwrap()[0][0].fill(f64::NAN);
        let mut cold = m.clone();
        cold.beta = None;
        m.solve();
        cold.solve();
        assert_eq!(
            m.coefficients().unwrap()[0][0],
            cold.coefficients().unwrap()[0][0]
        );
    }

    /// A target no row has taught predicts nothing, from `predict` as from
    /// `step`: its fit is the empty system's, not an estimate.
    #[test]
    fn a_target_with_no_rows_predicts_nothing() {
        use crate::OnlineModel;
        let mut c = cfg(2, 2, vec![0.1, 0.01]);
        c.min_weight = 0.0;
        let mut m = Lasso::new(c).unwrap();
        for (i, (x, y, w)) in weighted_rows(2, 20, 47).iter().enumerate() {
            m.step(x, &[y[0], None], if i == 0 { 0.0 } else { 1.0 }, *w);
        }
        let pred = m.predict(&[0.3, 1.2], 1.0).pred;
        assert!(pred[..2].iter().all(|v| v.is_finite()), "{pred:?}");
        assert!(pred[2..].iter().all(|v| v.is_nan()), "{pred:?}");
    }

    // --- the weekly pass's survivors (docs/PLAN.md task 158) --------------

    /// `solve_share` is a positive, finite fraction: 0, a negative, `inf`
    /// and NaN are refused, and a fraction accepted.
    #[test]
    fn solve_share_must_be_finite_and_positive() {
        let with = |f: f64| {
            let mut c = cfg(2, 1, vec![0.1]);
            c.solve_share = Some(f);
            c.validate()
        };
        for bad in [0.0, -0.5, f64::INFINITY, f64::NAN] {
            let err = with(bad).unwrap_err();
            assert!(err.contains("solve_share"), "{bad}: {err}");
        }
        with(0.25).unwrap();
    }

    /// `max_iter = 0` is refused: the descent never ran, every solve was a
    /// failure, and the output looked like a fit -- the intercept at the
    /// mean and every slope 0 (review 2026-10-05, PB7). One sweep is
    /// accepted.
    /// A row counts in the selection's error where every path point's
    /// squared error is a number, and the selection's weight then grows by
    /// the recursion `W <- lam W + w`; where one is not, the weight only
    /// ages. The three ways a point can fail or pass it:
    /// - a point predicting exactly 0 (the heaviest penalty, with no
    ///   intercept) passes, whatever the target;
    /// - a prediction so large that the error's square overflows fails it,
    ///   though the prediction is a finite number;
    /// - one target's withheld (NaN) predictions do not decide another's.
    #[test]
    fn the_selection_scores_a_row_where_every_squared_error_is_a_number() {
        let lam = Decay::Halflife(20.0).factor(1.0);
        let draw = |s: &mut u64| lcg(s);

        // A prediction of exactly 0 is scored: the row's weight is counted.
        let mut c = cfg(1, 1, vec![10.0, 0.0]);
        c.fit_intercept = false;
        c.decay = Decay::Halflife(20.0);
        let mut m = Lasso::new(c).unwrap();
        let mut s = 5u64;
        let mut want = 0.0;
        let mut zero_scored = 0;
        for i in 0..12 {
            let x = [draw(&mut s)];
            let y = 2.0 * x[0] + 3.0;
            let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i >= 1 {
                want = lam * want + 1.0;
            }
            if st.pred[0] == 0.0 {
                zero_scored += 1;
            }
            assert_eq!(m.sel_w[0], want, "row {i}");
        }
        assert!(
            zero_scored >= 5,
            "the heavy point predicted 0: {zero_scored}"
        );

        // Another target's withheld predictions decide nothing here: target
        // 1's weight grows as if it were alone, target 0 (never seen) has
        // none.
        let mut c = cfg(1, 2, vec![0.1, 0.0]);
        c.decay = Decay::Halflife(20.0);
        let mut m = Lasso::new(c).unwrap();
        let mut s = 5u64;
        let mut seen = 0;
        for i in 0..12 {
            let x = [draw(&mut s)];
            let y = 2.0 * x[0] + 3.0;
            let st = m.step(&x, &[None, Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            assert!(st.pred[..2].iter().all(|p| p.is_nan()));
            if st.pred[2..].iter().all(|p| p.is_finite()) {
                seen += 1;
            }
            assert_eq!(m.sel_w[0], 0.0);
            assert!(m.sel_err[0].iter().all(|e| *e == 0.0));
            // Two rows a clock unit apart at a half-life of 20 are Kish's
            // 1.9996 rows, short of the floor of 2: the third row is the
            // first scored (M7-6).
            if i >= 3 {
                assert!(m.sel_w[1] > 0.0, "row {i}: {:?}", m.sel_w);
            }
        }
        assert!(seen >= 5);

        // A finite prediction whose error's square is beyond the doubles
        // adds nothing, whatever the stream before it: the weight is the
        // old one aged, not grown. The streams are ill-conditioned on
        // purpose (features of 1e100 beside ones of 1), so a coefficient
        // reaches 1e193 and more.
        let mut overflowed = 0;
        for seed in 1..=20u64 {
            let mut s = seed * 7919 + 1;
            let mut c = cfg(2, 1, vec![0.1, 0.0]);
            c.decay = Decay::Halflife(20.0);
            c.min_weight = 3.0;
            let mut m = Lasso::new(c).unwrap();
            let pick = |s: &mut u64| match ((lcg(s).abs() * 1e4) as u32) % 4 {
                0 => 1e100 * lcg(s),
                1 => 1000.0 * lcg(s),
                2 => -1000.0 + 1e-3 * lcg(s),
                _ => lcg(s),
            };
            for i in 0..30 {
                let x = [pick(&mut s), pick(&mut s)];
                let y = pick(&mut s);
                let before = m.sel_w[0];
                let st = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                if st
                    .pred
                    .iter()
                    .any(|p| p.is_finite() && (y - p).abs() > 1.5e154)
                {
                    overflowed += 1;
                    assert_eq!(
                        m.sel_w[0].to_bits(),
                        (lam * before).to_bits(),
                        "seed {seed} row {i}: {:?}",
                        st.pred
                    );
                }
            }
        }
        assert!(overflowed >= 5, "{overflowed} rows reached an overflow");
    }

    /// One path point whose prediction is not a number scores none on that
    /// row and is out of its choice, and the others are scored: the row once
    /// went unscored for every point (review 584, M7-8).
    #[test]
    fn a_point_that_is_not_a_number_leaves_the_others_scored() {
        let mut c = cfg(2, 1, vec![0.5, 0.05, 0.0]);
        c.min_weight = 0.0;
        c.max_rows_between_solves = u32::MAX;
        c.solve_every = f64::INFINITY;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 3u64;
        let row = |s: &mut u64| {
            let x = [lcg(s), lcg(s)];
            (x, 1.0 + 2.0 * x[0] - x[1] + 0.05 * lcg(s))
        };
        for i in 0..20 {
            let (x, y) = row(&mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(m.sel_idx[0], 2, "the fixture: the least penalty chosen");
        // The least penalised point's fit poisoned: its prediction is NaN.
        if let Some(b) = m.beta.as_mut() {
            b[0][2][1] = f64::NAN;
        }
        let (before_w, before_e) = (m.sel_w[0], m.sel_err[0].clone());
        let (x, y) = row(&mut s);
        let st = m.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(st.pred[2].is_nan() && st.pred[0].is_finite() && st.pred[1].is_finite());
        assert!(m.sel_w[0] > before_w, "the row was not scored");
        assert_ne!(m.sel_err[0][0], before_e[0]);
        assert_ne!(m.sel_err[0][1], before_e[1]);
        assert_eq!(m.sel_err[0][2].to_bits(), before_e[2].to_bits());
        assert_ne!(m.sel_idx[0], 2, "a point with no number chosen");
    }

    #[test]
    fn cfg_validation_refuses_a_descent_of_no_sweeps() {
        let with = |max_iter: u32| {
            let mut c = cfg(2, 1, vec![0.1]);
            c.max_iter = max_iter;
            c.validate()
        };
        let err = with(0).unwrap_err();
        assert!(
            err.contains("max_iter must be at least 1, but it is 0"),
            "{err}"
        );
        assert!(Lasso::new(cfg(2, 1, vec![0.1])).is_ok());
        with(1).unwrap();
    }

    /// The share the model runs at is the one it is given, by its cfg or
    /// set on it later.
    #[test]
    fn the_solve_share_is_the_one_set() {
        use crate::OnlineModel;
        let mut c = cfg(2, 1, vec![0.1]);
        c.solve_share = Some(0.25);
        let mut m = Lasso::new(c).unwrap();
        assert_eq!(m.solve_share(), Some(0.25));
        m.set_solve_share(Some(0.75));
        assert_eq!(m.solve_share(), Some(0.75));
        m.set_solve_share(None);
        assert_eq!(m.solve_share(), None);
    }

    /// Under `solve_share` a solve is due once the weight learned since the
    /// last one reaches that share of `n_eff` (the row's own included), and
    /// on the row whose Kish size reaches the floor of a row per
    /// coefficient, three here (task 278, D10; M7-6); only a positive, finite
    /// weight counts toward it, and a row of weight 0 never solves (task
    /// 214). Held to that rule kept beside the model, at weights that move
    /// and with a decay (`max_rows_between_solves` out of reach).
    #[test]
    fn solve_share_solves_when_the_weight_since_reaches_its_share() {
        use crate::OnlineModel;
        let mut c = cfg(2, 1, vec![0.1]);
        c.decay = Decay::Halflife(20.0);
        c.min_weight = 0.0;
        c.max_rows_between_solves = u32::MAX;
        c.solve_share = Some(0.3);
        let mut m = Lasso::new(c).unwrap();
        let (mut w_sum, mut since) = (0.0f64, 0.0f64);
        // Kish's size of the rows learned, `(sum w)^2 / sum w^2` at their
        // decayed weights: the floor's reading (M7-6).
        let (mut k1, mut k2) = (0.0f64, 0.0f64);
        let kish = |k1: f64, k2: f64| if k2 > 0.0 { k1 * k1 / k2 } else { 0.0 };
        let (mut s, mut solves) = (109u64, 0);
        for i in 0..200 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let w = if i % 7 == 3 {
                0.0
            } else {
                0.25 + (lcg(&mut s) + 1.0)
            };
            let d = if i == 0 { 0.0 } else { 1.0 };
            m.step(&x, &[Some(x[0] - x[1])], d, w);
            let lam = 0.5f64.powf(d / 20.0);
            w_sum = lam * w_sum + w;
            since += w;
            let before = kish(k1, k2);
            if w > 0.0 {
                (k1, k2) = (lam * k1 + w, lam * lam * k2 + w * w);
            }
            let reaches = before < 3.0 && kish(k1, k2) >= 3.0;
            let due = w > 0.0 && (since >= 0.3 * w_sum || reaches);
            assert_eq!(w > 0.0 && m.rows_since_solve == 0, due, "row {i}");
            if due {
                (since, solves) = (0.0, solves + 1);
            }
        }
        assert!((20..150).contains(&solves), "{solves} solves");
        // A weight that is not finite does not count toward the share.
        let before = m.weight_since_solve;
        m.step(&[0.1, 0.2], &[Some(0.0)], 1.0, f64::INFINITY);
        assert_eq!(m.weight_since_solve, before);
    }

    /// The ring's shadow is the ring: learning the rows the model learns, it
    /// is past a refusing budget exactly when the model's ring is (docs/PLAN.md
    /// task 115 (d)); a model without a window has none.
    #[test]
    fn the_window_shadow_follows_the_ring() {
        use crate::OnlineModel;
        let plain = Lasso::new(cfg(2, 1, vec![0.01])).unwrap();
        assert!(plain.window_shadow().is_none());
        let mut c = cfg(2, 1, vec![0.01]);
        c.window = Some(40.0);
        c.max_rows_between_snapshots = Some(2);
        c.decay = Decay::Halflife(30.0);
        c.min_weight = 0.0;
        let rows = weighted_rows(2, 30, 117);
        let mut m = run(c, &rows[..10]);
        m.set_window_budget(Some(crate::WindowBudget::Refuse(0.002)));
        let mut shadow = m.window_shadow().expect("a windowed model has a shadow");
        let mut over = 0;
        for (x, y, w) in &rows[10..] {
            shadow.learn(1.0, None);
            m.step(x, &y[..1], 1.0, *w);
            assert_eq!(shadow.over_budget(), m.window_over_budget());
            over += usize::from(m.window_over_budget().is_some());
        }
        assert!(over > 0, "the ring went past its budget");
    }

    /// Task 180: `solve_every` reads the stamps its caller hands: every
    /// 2,000th 1 ms row under 2 s after the first solve, where the clock
    /// summed since the last solve, read when none is handed, is a row late
    /// each time, as it always was. The first solve on row 0 is `min_weight`
    /// 0's, under the gate that holds learning back (task 278, D10).
    #[test]
    fn solve_every_measures_the_stamps_it_is_handed() {
        use crate::OnlineModel;
        for (stamped, want) in [(true, [0, 2000, 4000]), (false, [0, 2001, 4002])] {
            let mut c = cfg(1, 1, vec![0.0]);
            c.min_weight_holds_learning = true;
            c.min_weight = 0.0;
            c.solve_every = 2.0;
            c.max_rows_between_solves = u32::MAX;
            let mut m = Lasso::new(c).unwrap();
            let got = crate::since::events_on_millisecond_rows(4_100, stamped, |i, stamp, d| {
                if let Some(s) = stamp {
                    m.stamp_next(s);
                }
                let x = (i % 7) as f64;
                m.step(&[x], &[Some(1.0 + 2.0 * x)], d, 1.0);
                m.rows_since_solve == 0
            });
            assert_eq!(got, want, "stamped: {stamped}");
        }
    }

    /// Task 278, D13: on the row clock the model's start is a row before
    /// its first row, so before the first solve at `min_weight` (here never
    /// met) `solve_every = 7` solves on the rows `max_rows_between_solves =
    /// 7` does (0-based 6, 13, ...). Stamped as a clock column's rows, whose
    /// start is the first row, the clock's come a row later. Under the gate
    /// that holds learning back, the one form whose first solve a setting
    /// can put off for good (task 278, D10: otherwise the floor's row).
    #[test]
    fn on_the_row_clock_solve_every_is_its_row_cap() {
        use crate::OnlineModel;
        let solves = |every: f64, cap: u32, on_rows: bool| {
            let mut c = cfg(1, 1, vec![0.0]);
            c.min_weight_holds_learning = true;
            c.min_weight = 1e9;
            c.solve_every = every;
            c.max_rows_between_solves = cap;
            let mut m = Lasso::new(c).unwrap();
            crate::since::events_on_the_row_clock(30, |i, stamp, d| {
                if on_rows {
                    m.stamp_next_on_rows(stamp);
                } else {
                    m.stamp_next(stamp);
                }
                let x = (i % 7) as f64;
                m.step(&[x], &[Some(1.0 + 2.0 * x)], d, 1.0);
                m.rows_since_solve == 0
            })
        };
        let rows = [6, 13, 20, 27];
        assert_eq!(solves(7.0, u32::MAX, true), rows);
        assert_eq!(solves(1e18, 7, true), rows);
        assert_eq!(solves(7.0, u32::MAX, false), [7, 14, 21, 28]);
    }

    /// A target's selection errors count from its first predicted row: a
    /// row on which it has no prediction -- here its first, before it has
    /// any weight of its own -- adds no error, whatever the other targets'
    /// predictions. Read off another target's prediction, the row's error
    /// was `y − NaN`, and the NaN it left in each of the target's errors
    /// never washed out: every comparison false, its choice stuck at the
    /// heaviest penalty for good. The oracle is the definition: each path
    /// point's mean squared out-of-sample error over the rows the target
    /// was predicted on once the fit held two of its rows, the model's floor
    /// (a row per coefficient; task 278, D10), with no decay, the choice the
    /// smallest, the first on a tie. Target 1 is null for the first 20 rows,
    /// its threshold 0; the heavier penalty zeroes its slope, the lighter
    /// fits it.
    #[test]
    fn a_target_present_late_selects_on_its_own_predictions() {
        use crate::OnlineModel;
        let path = vec![1.0, 0.0];
        let np = path.len();
        let mut c = cfg(1, 2, path.clone());
        c.min_weight = 0.0;
        let mut m = Lasso::new(c).unwrap();
        let (mut sum, mut scored, mut rows1) = ([0.0f64; 2], 0usize, 0usize);
        let mut s = 127u64;
        for i in 0..120 {
            let x = lcg(&mut s);
            let y1 = (i >= 20).then(|| 0.5 - 3.0 * x + 0.01 * lcg(&mut s));
            let ys = [Some(2.0 * x + 0.1 * lcg(&mut s)), y1];
            let pred = m.step(&[x], &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0).pred;
            let floor_met = rows1 >= 2;
            rows1 += usize::from(y1.is_some());
            if let Some(y) = y1
                && pred[np].is_finite()
                && floor_met
            {
                for (li, e) in sum.iter_mut().enumerate() {
                    *e += (y - pred[np + li]).powi(2);
                }
                scored += 1;
            }
            assert!(
                m.sel_err[1].iter().all(|e| e.is_finite()),
                "row {i}: {:?}",
                m.sel_err[1]
            );
            // Before any error, the lightest penalty, as the model starts.
            let want = if scored == 0 {
                np - 1
            } else {
                usize::from(sum[1] < sum[0])
            };
            assert_eq!(m.lam_selected()[1], path[want], "row {i}");
        }
        assert_eq!(scored, 98, "every row of target 1 but its first two");
        assert_eq!(m.lam_selected()[1], 0.0, "the lighter penalty fits");
    }

    /// Task 252: a path with no penalty, and one that rises, are refused by
    /// name: the warm starts run the path from the heaviest penalty down.
    #[test]
    fn an_empty_or_rising_path_is_refused_by_name() {
        assert_eq!(
            Lasso::new(cfg(2, 1, vec![])).unwrap_err(),
            "lasso: penalties must list at least one value, but it lists none. Set penalties \
             to one or more values, largest first."
        );
        assert_eq!(
            Lasso::new(cfg(2, 1, vec![0.01, 0.1])).unwrap_err(),
            "lasso: penalties must run from the largest to the smallest, but they are \
             [0.01, 0.1]. List the penalties largest first."
        );
        // Every problem at once, each a line of its own.
        let mut two = cfg(2, 1, vec![0.1]);
        two.tol = 0.0;
        two.l1_ratio = 2.0;
        let e = two.validate().unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(lines[0].starts_with("lasso: l1_ratio must be from 0 to 1, but it is 2."));
        assert!(lines[1].starts_with("lasso: tol must be finite and above 0, but it is 0."));
        // A tie is not a rise.
        assert!(Lasso::new(cfg(2, 1, vec![0.1, 0.1, 0.01])).is_ok());
    }

    /// Task 252: a windowed fit exports the window's Grams -- what a fit
    /// with no window and no decay reads from the rows inside the window
    /// alone: the same column means, co-moments, target weights and centred
    /// cross-moments, to rounding. Unit steps under `closed = "right"`: the
    /// rows less than 10 clock units old are the last 10. Two penalties, so
    /// the selection reads the window's errors from the first row, before
    /// any row has left it. A stamp handed to the window keys its next
    /// learned row.
    #[test]
    fn a_windowed_fit_exports_the_windows_moments() {
        let rows = weighted_rows(2, 40, 47);
        let mut c = cfg(2, 2, vec![0.05, 0.01]);
        c.min_weight = 0.0;
        let mut windowed = run(
            LassoCfg {
                window: Some(10.0),
                ..c.clone()
            },
            &rows,
        );
        let inside = run(c, &rows[rows.len() - 10..]);
        let (got, tm) = windowed.gram_parts();
        let (want, _) = inside.gram_parts();
        assert!(tm.is_some(), "the window's target moments");
        assert_eq!(got.len(), want.len());
        let close = |a: f64, b: f64, what: &str| {
            assert!(
                (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                "{what}: {a} against {b}"
            );
        };
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.targets, w.targets);
            for (a, b) in g.target_weights.iter().zip(&w.target_weights) {
                close(*a, *b, "target weight");
            }
            for i in 0..2 {
                close(g.cov.mean(i), w.cov.mean(i), "mean");
                for j in 0..2 {
                    close(g.cov.cov(i, j), w.cov.cov(i, j), "co-moment");
                }
            }
            for (a, b) in g
                .cross_centred
                .iter()
                .flatten()
                .zip(w.cross_centred.iter().flatten())
            {
                close(*a, *b, "centred cross-moment");
            }
        }
        let stamp = crate::Stamp::Raw(42.0, 0.5);
        crate::OnlineModel::stamp_next(&mut windowed, stamp);
        let win = windowed.win.as_ref().expect("windowed");
        assert_eq!(win.snaps.next_at(win.clock, 1.0).stamp, stamp);
    }

    /// Task 281 (mutants), where the gate holds learning back (a state
    /// written before schema 64) and no cadence solves: a target that
    /// joins late is first solved on the row its own weight, `λ·W_j + w`
    /// with the row in, first reaches its own threshold -- not a row
    /// before, not a row after, and not until then. `y1` is present on every
    /// other row from row 4 at weight 1 with no decay, so its weight
    /// reaches 6 on its sixth row, row 14; `y0`, on every row with a
    /// threshold of 2, is solved on row 1, before `y1` has a row.
    #[test]
    fn a_late_targets_first_solve_falls_where_its_own_weight_reaches_its_own() {
        use crate::OnlineModel;
        let mut c = cfg(1, 2, vec![0.0]);
        c.min_weight_holds_learning = true;
        c.min_weight = 2.0;
        c.target_min_weight = vec![2.0, 6.0];
        c.solve_every = 1e18;
        c.max_rows_between_solves = u32::MAX;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 5u64;
        let fitted = |m: &Lasso, j: usize| {
            m.coefficients()
                .is_some_and(|b| b[j].iter().flatten().all(|v| !v.is_nan()))
        };
        let (mut first0, mut first1) = (None, None);
        for i in 0..30 {
            let x = [lcg(&mut s)];
            let y0 = 1.0 + 2.0 * x[0] + 0.1 * lcg(&mut s);
            let y1 = (i >= 4 && i % 2 == 0).then(|| -1.0 + x[0] + 0.1 * lcg(&mut s));
            m.step(&x, &[Some(y0), y1], 1.0, 1.0);
            if first0.is_none() && fitted(&m, 0) {
                first0 = Some(i);
            }
            if first1.is_none() && fitted(&m, 1) {
                first1 = Some(i);
            }
        }
        assert_eq!((first0, first1), (Some(1), Some(14)));
    }

    /// Task 281 (mutants): where the gate holds learning back, a fresh
    /// model's first solve falls on the row its weight -- every row's --
    /// reaches `min_weight`, even where no target's own weight has: the one
    /// target, present on every other row, holds two rows of its own when
    /// the model holds three.
    #[test]
    fn under_the_held_gate_a_fresh_models_first_solve_reads_the_models_weight() {
        let mut c = cfg(1, 1, vec![0.0]);
        c.min_weight_holds_learning = true;
        c.min_weight = 3.0;
        c.solve_every = 1e18;
        c.max_rows_between_solves = u32::MAX;
        let mut m = Lasso::new(c).unwrap();
        let mut s = 5u64;
        let mut solves = Vec::new();
        for i in 0..8 {
            let x = [lcg(&mut s)];
            let y = (i % 2 == 0).then(|| 1.0 + 2.0 * x[0] + 0.1 * lcg(&mut s));
            m.step(&x, &[y], 1.0, 1.0);
            if m.rows_since_solve == 0 {
                solves.push(i);
            }
        }
        assert_eq!(m.acc.wj[0], 4.0);
        assert_eq!(solves.first(), Some(&2), "{solves:?}");
    }

    /// A prediction whose `β·x` is beyond the doubles is withheld (review
    /// fable2, C8), and only such a one: the stream proptest shrank at 40
    /// features (`tests/model_contract.rs`, `generated::lasso_wide`, whose
    /// regressions file replays it), each row's prediction held to `β·x` summed exactly at 1,024 bits from the
    /// coefficients it was read from (`oracle::exact::dot_aug`). On row 7
    /// the exact sum is beyond the largest double, so no order of summation
    /// gives a number, and the prediction read `-inf`; everywhere the exact
    /// sum is a double, the prediction is a number near it. On this stream
    /// the coefficients grow with the rows at the bound (to 8.8e231 by row
    /// 6), and on row 7 the intercept read out of the solve overflows; the
    /// next row's solve, from the Gram, is finite again.
    #[test]
    fn a_prediction_beyond_the_doubles_is_withheld_and_only_that() {
        // `tests/model_contract.proptest-regressions`, `cc d019964d`.
        #[rustfmt::skip]
        let rows: [([f64; 40], Option<f64>, f64, f64); 9] = [
            ([
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -752485.3349881787, -1000.0,
                -299408.9344852609, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.6562236835601, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
            ], Some(-1000.0), 1.0, 0.01),
            ([
                -1e100, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1e100,
                -1000.0, -1000.0, -1000.0, -1000.5, -1001.7060679047262,
                -1000.1510789305412, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1e100, -1000.0,
                -1000.0, -1000.0, -1000.0, -1002.0908282275612, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
            ], None, 1.0, 1.0),
            ([
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1002.5554620285691, -1000.0,
                -1000.0, -1000.0, -1000.5, -1002.5647990324481, -1000.0,
                -1000.6318133278144, -1001.0137167529433, -1000.0, -1000.0, -1000.0,
                -1000.0, -530627.4838507329, -1000.0, -1e100, -1000.0,
                -1000.5, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1002.6298562874457, -1000.0, -1002.7431381774796,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
            ], None, 1.0, 1.0),
            ([
                -1000.0, -1000.0, -1000.640356919306, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1002.0459509792688, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
            ], Some(-1000.0), 1.0, 0.01),
            ([
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
                -1000.0, -1000.0, -1000.0, -1000.0, -1001.3992992858889,
                -1002.9454568542086, -1001.7165312345625, -1000.5, -1002.402676961011, -1000.6802925325584,
                -1000.5, -547799.9412792564, -1000.5, -8.437499670803458e99, -1002.3839611449123,
                -1002.1682101775734, -1000.0292634275654, -1e100, -1000.5, -1001.7961570168655,
                -1001.44809287066, -1001.6317944918529, -1002.0614916899688, -1000.5, -1001.7676941395334,
                -1002.3482769096837, -1000.9412504758433, -465644.1576731508, -1000.9959392902621, -809893.0052400897,
            ], Some(-3.017432341429542e48), 1.0, 1.0),
            ([
                -8.310496851565381e49, -54869.170825334906, -1000.5, -1000.5, -1000.5,
                -893839.196074583, -1002.3736388855358, -1000.5, -1002.8528639305671, -1000.5,
                -1000.5655804171552, -1001.3219742439757, -1001.7165219637559, -1002.908711107498, -1001.7698083952704,
                -1001.7708899306, -1002.8784496982735, -1002.1780509071505, -211928.85417392757, -1000.7969319075561,
                -1e100, -1000.5, -1002.1131734039249, -1001.4948471935552, -960868.0090536095,
                -1002.2756666746135, -1000.5, -1000.5, -1002.8573757646928, -1.0018591401505125e99,
                -9.4875538937153e99, -1000.5, -1000.8926840741979, -756507.362017676, -1002.3630027746954,
                -1000.1809784430595, -1002.1880095380199, -1002.3637737698178, -1e100, -1e100,
            ], Some(-1e100), 12.86458351372224, 3.387114250993295),
            ([
                -1000.3516519135809, -4.316475955911499e49, -1002.3970139393521, -749695.4766988478, -1000.5,
                -4.292462808438624e49, -897901.2500510579, -1001.493785895011, -1001.4604075495535, -1e100,
                -1000.5, -68388.41164342803, -1000.0503314665824, -1000.5, -1000.2256359569901,
                -1000.8547101080893, -1000.5722268201134, -1000.5518417040047, -1000.5, -1000.5,
                -1000.5605792122732, -1002.3051272029406, -1000.2141722464839, -7.550110995613629e49, -1000.5,
                -1002.2809184087725, -1002.424389805599, -1e100, -7.412438324589967e48, -1e100,
                -1000.6803837731785, -7.039915105497569e49, -1002.466251080552, -1000.8154943537559, -1000.182312882913,
                -1002.1070215343552, -1000.0441933394678, -549129.2954592172, -423286.49997502856, -816660.1750706319,
            ], Some(-1002.1316557244008), 1.0, 1.0),
            ([
                -1001.3825714287391, -3.8175982929777225e99, -1002.4142233808346, -1000.9423186200347, -1002.9801253974371,
                -1000.5, -1002.4510036343946, -1002.306474025427, -1000.9183918272952, -1000.5,
                -1000.7202677332887, -1000.3374644918183, -1001.8897869524073, -1002.5677921080766, -1001.2876778416174,
                -1002.0885653904662, -1002.393217706982, -1001.2966545121373, -1001.0150658233495, -1002.6281551623728,
                -1001.6549354313006, -1002.4000153860472, -1000.5, -1000.5, -3.763240375996917e48,
                -1001.3056754485203, -3.7043549639767575e99, -1001.3709128796853, -1000.5, -1e100,
                -1002.0680867700363, -1000.2306550075481, -2.5432281190751313e49, -1002.3739121068809, -1e100,
                -1001.3585698932324, -1002.2655023997493, -1000.5, -1001.7498852807614, -1000.5,
            ], Some(-1000.8533581115585), 10.448993315552771, 1.0),
            ([
                -1001.7853450582576, -1000.5527851627232, -1002.2108440976158, -1001.169375275079, -2.6531200255175293e49,
                -5.819290322607037e49, -1e100, -1001.0769860771535, -1001.1202411513336, -1002.2108850985867,
                -1e100, -1000.5, -1002.1439066081998, -1e100, -1e100,
                -1000.5, -1000.9542313733875, -1002.5486401931631, -1001.7453811373693, -1001.1430349816678,
                -1000.6643910778455, -7.880988935344599e49, -1000.5, -1000.5, -1000.5,
                -1000.5, -1002.1425939132112, -1e100, -54828.488860655234, -1001.896278651073,
                -551962.8695754298, -1000.7266459482189, -1000.5, -1e100, -1000.0205391837015,
                -1001.5566157045148, -1001.8253076678402, -1000.6563344655615, -1000.364726261962, -1000.5,
            ], None, 1.0, 1.8389839887763055),
        ];
        // The contract's lasso (`tests/model_contract.rs`, `lasso_cfg`).
        let mut c = cfg(40, 1, vec![0.1, 0.0]);
        c.decay = Decay::Halflife(20.0);
        c.min_weight = 3.0;
        c.max_iter = 100;
        c.tol = 1e-10;
        let mut m = Lasso::new(c).unwrap();
        let mut beyond = 0;
        for (i, (x, y, d, w)) in rows.iter().enumerate() {
            let d = if i == 0 { 0.0 } else { *d };
            let before = m.beta.clone();
            let st = m.step(x, &[*y], d, *w);
            let Some(beta) = before else { continue };
            for (li, b) in beta[0].iter().enumerate() {
                let got = st.pred[li];
                if !b.iter().all(|v| v.is_finite()) {
                    // An intercept that overflowed, read out of the
                    // coefficients the solve holds: no prediction either.
                    assert!(got.is_nan(), "row {i}, point {li}: {got:e} from {b:?}");
                    continue;
                }
                let exact = crate::oracle::exact::dot_aug(b, x, true);
                if exact.is_infinite() {
                    beyond += 1;
                    assert!(
                        got.is_nan(),
                        "row {i}, point {li}: {got:e} beyond the doubles"
                    );
                } else if !got.is_nan() {
                    let err = (got - exact).abs();
                    let size = b
                        .iter()
                        .zip(std::iter::once(&1.0).chain(x))
                        .map(|(b, x)| (b * x).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        err <= 1e-12 * size,
                        "row {i}, point {li}: {got:e} against {exact:e}"
                    );
                }
            }
        }
        assert!(beyond > 0, "the stream reaches beyond the doubles");
    }

    /// STATE-3: negative or non-finite weights in `lasso` (selection weights
    /// and errors, accumulator/Gram/target-moment weights, and window clock
    /// and snapshots) are refused on load.
    #[test]
    fn state_3_a_weight_no_stream_writes_is_refused_on_load() {
        use crate::{OnlineModel, StateError};

        fn mutate_msgpack<T: serde::Serialize + serde::de::DeserializeOwned>(
            item: &T,
            path: &[&str],
            val: rmpv::Value,
        ) -> T {
            let bytes = rmp_serde::to_vec_named(item).unwrap();
            let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
            let mut cur = &mut v;
            for &key in path {
                if let Ok(idx) = key.parse::<usize>() {
                    let rmpv::Value::Array(arr) = cur else {
                        panic!("expected array at {key}");
                    };
                    cur = &mut arr[idx];
                } else {
                    let rmpv::Value::Map(entries) = cur else {
                        panic!("expected map at {key}");
                    };
                    let (_, next) = entries
                        .iter_mut()
                        .find(|(k, _)| k.as_str() == Some(key))
                        .unwrap_or_else(|| panic!("missing key {key}"));
                    cur = next;
                }
            }
            *cur = val;
            let mut out = Vec::new();
            rmpv::encode::write_value(&mut out, &v).unwrap();
            rmp_serde::from_slice(&out).unwrap()
        }

        let (m, _) = fit(cfg(2, 1, vec![0.1, 0.01]), 15, 29);
        assert!(Lasso::restore(&m.state()).is_ok());

        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            type Edit = (&'static str, fn(&mut Lasso, f64));
            let edits: [Edit; 5] = [
                ("sel_w", |l, v| l.sel_w[0] = v),
                ("sel_err", |l, v| l.sel_err[0][0] = v),
                ("weight_since_solve", |l, v| l.weight_since_solve = v),
                ("acc.cross.w", |l, v| l.acc.cross.w = v),
                ("acc.wj", |l, v| l.acc.wj[0] = v),
            ];
            for (name, edit) in edits {
                let mut damaged = m.clone();
                edit(&mut damaged, bad);
                match Lasso::restore(&damaged.state()) {
                    Err(StateError::Invalid(e)) => {
                        assert!(e.contains("damaged"), "{name} {bad}: {e}");
                    }
                    other => panic!("{name} = {bad}: {other:?}"),
                }
            }
            for (name, path) in [
                ("gram.w_sum", &["acc", "grams", "grams", "0", "w_sum"][..]),
                ("gram.q_sum", &["acc", "grams", "grams", "0", "q_sum"][..]),
                (
                    "gram.precision_scale",
                    &["acc", "grams", "grams", "0", "precision_scale"][..],
                ),
                ("tm.q", &["acc", "tm", "q", "0"][..]),
            ] {
                let damaged = mutate_msgpack(&m, path, rmpv::Value::F64(bad));
                match Lasso::restore(&damaged.state()) {
                    Err(StateError::Invalid(e)) => {
                        assert!(e.contains("damaged"), "{name} {bad}: {e}");
                    }
                    other => panic!("{name} = {bad}: {other:?}"),
                }
            }
        }

        // Windowed lasso: clock and snapshot weights.
        let mut wc = cfg(2, 2, vec![0.1, 0.0]);
        wc.window = Some(10.0);
        wc.min_weight = 0.0;
        let w = run(wc, &weighted_rows(2, 25, 31));
        assert!(Lasso::restore(&w.state()).is_ok());

        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let mut damaged = w.clone();
            damaged.win.as_mut().unwrap().clock = bad;
            assert!(
                Lasso::restore(&damaged.state()).is_err(),
                "win.clock = {bad}"
            );
        }
        for (name, path) in [
            ("snap.sel_w", &["sel_w", "0"][..]),
            ("snap.sel_err", &["sel_err", "0", "0"][..]),
            ("snap.acc.cross.w", &["acc", "cross", "w"][..]),
            ("snap.acc.wj", &["acc", "wj", "0"][..]),
            ("snap.acc.grams.q", &["acc", "grams", "grams", "0", "q"][..]),
            ("snap.acc.tm.q", &["acc", "tm", "q", "0"][..]),
        ] {
            for bad in [-1.0, f64::NAN, f64::INFINITY] {
                let mut damaged = w.clone();
                damaged
                    .win
                    .as_mut()
                    .unwrap()
                    .snaps
                    .edit()
                    .iter_mut()
                    .for_each(|s| *s = mutate_msgpack(s, path, rmpv::Value::F64(bad)));
                assert!(Lasso::restore(&damaged.state()).is_err(), "{name} = {bad}");
            }
        }
    }
}
