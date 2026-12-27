//! How each surface's cost grows with each size it has: the cells of the
//! scaling table (docs/PERFORMANCE.md, "How cost grows").
//!
//! A budget pins what one workload costs at one size, so it catches a change
//! that made the workload slower than before, and never a cost that grew the
//! wrong way from the start: a row whose work walks every group the stream
//! has seen costs nothing measurable at the handful of groups a budget case
//! has. A cell here instead holds the *ratio* of what one workload costs at
//! two sizes of one dimension, `n` and `step·n`, to the growth its algorithm
//! declares: `cost(step·n) / cost(n) <= g(step·n) / g(n)`, `g` the declared
//! growth. That needs no number from an earlier run, so it catches a defect
//! that was there on the first day, and the bound comes from the algorithm,
//! not from a measurement.
//!
//! Each cell measures two things at each size:
//!
//! - **the work of a row**, as the cost of a fixed block of rows (the same
//!   number at both sizes), after a warm-up that brings the state to where a
//!   long stream keeps it. Natively it is timed by the process's CPU time
//!   where the platform reads it, by the wall clock elsewhere (the least of
//!   several blocks, small and large interleaved) and its allocations are
//!   counted;
//!   on CI's Linux runner Callgrind counts its instructions
//!   (`benches/instructions.rs`, the `scale_*` cases, held by
//!   `scripts/budgets.py`'s `scaling` check).
//! - **the state** the surface keeps between rows, as the bytes its saved
//!   state takes (msgpack) and the heap it holds, read from the allocator.
//!
//! The data are generated here from a fixed seed, as the budget cases' are.

use std::collections::HashMap;

use polars::prelude::*;
use rheon_codec::{BankFiles, WindowsFiles};
use rheon_polars::{
    AggKind, AggSpec, AnyModel, Bank, BarThreshold, Bars, BarsConfig, Merge, MergeConfig,
    RefreshCols, RefreshTime, Spec, WindowsConfig, WindowsRun,
};
use serde_json::{Value, json};

use crate::{Lcg, Rows, Shape, names};

/// How a cost grows with a dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Growth {
    /// Not at all: the dimension must not move it.
    Const,
    /// As the logarithm of the size.
    Log,
    /// As the size to this power.
    Pow(u32),
    /// As the size to the power `num / den`.
    Frac(u32, u32),
}

impl Growth {
    /// The most the cost may grow from size `small` to size `large`.
    pub fn bound(self, small: usize, large: usize) -> f64 {
        match self {
            Growth::Const => 1.0,
            Growth::Log => (large as f64).ln() / (small as f64).ln(),
            Growth::Pow(e) => (large as f64 / small as f64).powi(e as i32),
            Growth::Frac(a, b) => (large as f64 / small as f64).powf(f64::from(a) / f64::from(b)),
        }
    }

    /// As the table writes it, in the dimension `d`.
    pub fn show(self, d: &str) -> String {
        match self {
            Growth::Const => "O(1)".to_owned(),
            Growth::Log => format!("O(log {d})"),
            Growth::Pow(1) => format!("O({d})"),
            Growth::Pow(e) => format!("O({d}^{e})"),
            Growth::Frac(a, b) => format!("O({d}^({a}/{b}))"),
        }
    }
}

/// One cell of the table: a surface, a dimension, two sizes of it, and the
/// growth the algorithm declares for a row's work and for the state.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    /// `<surface>.<dimension>`, the id the tests and the bench use.
    pub id: &'static str,
    /// The smaller size; the larger is `small * step`.
    pub small: usize,
    pub step: usize,
    /// A row's work.
    pub work: Growth,
    /// The state kept between rows.
    pub state: Growth,
    /// The finding a cell is ignored for until it is fixed, if any.
    pub finding: Option<&'static str>,
}

impl Cell {
    pub fn large(&self) -> usize {
        self.small * self.step
    }
}

const fn cell(id: &'static str, small: usize, step: usize, work: Growth, state: Growth) -> Cell {
    Cell {
        id,
        small,
        step,
        work,
        state,
        finding: None,
    }
}

/// A cell whose measurement exceeds its declaration: held to the
/// declaration in the extended tier, where it fails until it is fixed. No
/// cell is one now (findings S1 to S3 are fixed).
#[allow(dead_code)]
const fn finding(
    id: &'static str,
    small: usize,
    step: usize,
    work: Growth,
    state: Growth,
    finding: &'static str,
) -> Cell {
    Cell {
        id,
        small,
        step,
        work,
        state,
        finding: Some(finding),
    }
}

use Growth::{Const, Frac, Log, Pow};

/// Every measured cell. docs/PERFORMANCE.md's table holds the reason for
/// each declaration; `tests/scaling.rs` holds every cell to it.
pub const CELLS: &[Cell] = &[
    // --- models, one row of `AnyModel::step_into` --------------------------
    cell("ewridge.k", 4, 8, Pow(2), Pow(2)),
    cell("ewridge.solve_k", 4, 8, Pow(3), Pow(2)),
    cell("ewridge.targets", 1, 8, Pow(1), Pow(1)),
    cell("ewridge.ridge_grid", 1, 8, Pow(1), Pow(1)),
    cell("ewridge.feature_sets", 1, 8, Pow(1), Pow(1)),
    cell("ewridge.window", 500, 8, Const, Pow(1)),
    cell("ewridge.gram_block", 8, 8, Const, Pow(1)),
    cell("ewridge.history", 1000, 8, Const, Const),
    cell("rls.k", 4, 8, Pow(2), Pow(2)),
    cell("rls.targets", 1, 8, Pow(1), Pow(1)),
    cell("rls.history", 1000, 8, Const, Const),
    cell("lasso.k", 4, 8, Pow(2), Pow(2)),
    cell("lasso.path", 2, 8, Pow(1), Pow(1)),
    cell("lasso.history", 1000, 8, Const, Const),
    cell("kalman.k", 4, 8, Pow(2), Pow(2)),
    cell("kalman.targets", 1, 8, Pow(1), Pow(1)),
    cell("kalman.history", 1000, 8, Const, Const),
    cell("huber.k", 4, 8, Pow(2), Pow(2)),
    cell("huber.targets", 1, 8, Pow(1), Pow(1)),
    cell("huber.feature_sets", 1, 8, Pow(1), Pow(1)),
    cell("huber.refit_rows", 1000, 8, Log, Pow(1)),
    cell("huber.history", 1000, 8, Const, Const),
    cell("quantile.k", 4, 8, Pow(2), Pow(2)),
    cell("quantile.refit_rows", 1000, 8, Log, Pow(1)),
    cell("quantile.history", 1000, 8, Const, Const),
    cell("sgd.k", 4, 8, Pow(1), Pow(1)),
    cell("sgd.targets", 1, 8, Pow(1), Pow(1)),
    cell("sgd.refit_rows", 1000, 8, Log, Pow(1)),
    cell("sgd.history", 1000, 8, Const, Const),
    // A factorization machine: the plain form's pair sum and step are
    // O(k n_factors), the field-aware form's, each feature its own field,
    // O(k^2 n_factors); the weights and latents do not grow with the rows.
    cell("fm.k", 4, 8, Pow(1), Pow(1)),
    cell("fm.factors", 2, 8, Pow(1), Pow(1)),
    cell("fm.targets", 1, 8, Pow(1), Pow(1)),
    cell("fm.ffm_k", 4, 8, Pow(2), Pow(2)),
    cell("fm.history", 1000, 8, Const, Const),
    cell("pa.k", 4, 8, Pow(1), Pow(1)),
    cell("pa.targets", 1, 8, Pow(1), Pow(1)),
    cell("pa.history", 1000, 8, Const, Const),
    cell("glm.k", 4, 8, Pow(3), Pow(2)),
    cell("glm.targets", 1, 8, Pow(1), Pow(1)),
    cell("glm.history", 1000, 8, Const, Const),
    cell("expectile.k", 4, 8, Pow(3), Pow(2)),
    cell("expectile.targets", 1, 8, Pow(1), Pow(1)),
    cell("expectile.history", 1000, 8, Const, Const),
    cell("expectile.window", 50, 8, Pow(1), Pow(1)),
    // A row's terms added to the sums, their Cholesky at `k + 2` unknowns
    // and the closed-form root, `k³` a row beside its `k²` numbers;
    // each target its own fit (PLAN 812).
    cell("tobit.k", 4, 8, Pow(3), Pow(2)),
    cell("tobit.targets", 1, 8, Pow(1), Pow(1)),
    cell("tobit.history", 1000, 8, Const, Const),
    cell("ftrl.k", 4, 8, Pow(1), Pow(1)),
    cell("ftrl.history", 1000, 8, Const, Const),
    cell("holt.targets", 1, 8, Pow(1), Pow(1)),
    cell("holt.history", 1000, 8, Const, Const),
    // A rank-one update of each target's Gram and its Cholesky a learned
    // row, `k³` a row beside `k²` numbers, `k` the lags and the features;
    // each target is its own fit; its lags are a ring of `max(lags)`.
    cell("ar.lags", 4, 8, Pow(3), Pow(2)),
    cell("ar.targets", 1, 8, Pow(1), Pow(1)),
    cell("ar.history", 1000, 8, Const, Const),
    // One rank-one update of the shared Gram of `d + k + 1` slots a row and
    // its solve on the schedule's rows, `d = kp`: `d³` a solve beside `d²`
    // numbers, in the lags at a fixed `k` and in the targets at a fixed `p`.
    cell("vector_ar.lags", 2, 8, Pow(3), Pow(2)),
    cell("vector_ar.targets", 2, 8, Pow(3), Pow(2)),
    cell("vector_ar.history", 1000, 8, Const, Const),
    // A rotation of each period's transform a row, `F` a row and `F` held;
    // each target its own.
    cell("spectral.periods", 4, 8, Pow(1), Pow(1)),
    cell("spectral.targets", 1, 8, Pow(1), Pow(1)),
    cell("spectral.history", 1000, 8, Const, Const),
    // Each learned row refits its targets in full over the rows a window
    // holds (or the distinct feature values with none), so a row's work and
    // the state are the window's; a fixed window costs the same at any age
    // (task 573).
    cell("isotonic.window", 100, 8, Pow(1), Pow(1)),
    cell("isotonic.targets", 1, 8, Pow(1), Pow(1)),
    cell("isotonic.history", 1000, 8, Const, Const),
    // A row scans the window once for its scales and once for each row's
    // distance, `O(W k)`, and selects each target's neighbors in `O(W)`;
    // the state is the window's rows, `W (k + t + 1)`. A fixed window costs
    // the same at any age (PLAN 810).
    cell("knn_regressor.window", 100, 8, Pow(1), Pow(1)),
    cell("knn_regressor.k", 2, 8, Pow(1), Pow(1)),
    cell("knn_regressor.history", 1000, 8, Const, Const),
    cell("knn_classifier.window", 100, 8, Pow(1), Pow(1)),
    cell("knn_classifier.history", 1000, 8, Const, Const),
    // Undecayed ALD KRLS updates the whitened upper Cholesky factor in O(M^2)
    // via Givens rotations and stores two M×M triangular factors; kernel evals
    // and atoms are O(M·k); sliding window drops and adds in O(W^2) via Givens
    // Cholesky; fixed max_atoms stays O(1) with history.
    cell("krls.atoms", 8, 8, Pow(2), Pow(2)),
    cell("krls.k", 4, 8, Pow(1), Pow(1)),
    cell("krls.window", 16, 8, Pow(2), Pow(2)),
    cell("krls.history", 1000, 8, Const, Const),
    // Nonlinear dependence: MI + incremental Kendall over a window of W rows
    // scales linearly in features `k` and linearly in window length `W`, and
    // stays constant in stream history.
    cell("dependence.k", 2, 8, Pow(1), Pow(1)),
    cell("dependence.window", 50, 8, Pow(1), Pow(1)),
    cell("dependence.history", 1000, 8, Const, Const),
    // Hoeffding tree regressor: active leaf updates k QO observers per target;
    // under the byte cap state and per-row work stay bounded at any stream age.
    cell("hoeffding_tree_regressor.k", 4, 8, Pow(1), Pow(1)),
    cell("hoeffding_tree_regressor.targets", 1, 8, Pow(1), Pow(1)),
    // A block is judged by the process's CPU time, which counts every
    // thread's. At 200 rows a block of either tree ran 0.03 to 0.1 ms here,
    // short enough that other threads' CPU in the same window, which this
    // Mac never showed in ten runs, read the classifier's 8x history at
    // 3.19x against its 2.83x on CI's macOS runner (2026-11-29). So their
    // blocks are 2,000 rows (about 0.3 and 1 ms), on histories ten times as
    // long, so a block stays a small share of the history it is read at.
    cell("hoeffding_tree_regressor.history", 10_000, 8, Const, Const),
    // Each target's run steps its lags' rings and the parameters' `n x n`
    // information a row: in the season, `L = max(p + sP, q + sQ)` lags read
    // and held; each target its own run; past the start its buffer is gone.
    cell("sarima.season", 4, 8, Pow(1), Pow(1)),
    cell("sarima.targets", 1, 8, Pow(1), Pow(1)),
    cell("sarima.history", 1000, 8, Const, Const),
    cell("ew_cov.k", 4, 8, Pow(2), Pow(2)),
    cell("ew_cov.lags", 1, 8, Pow(1), Pow(1)),
    cell("ew_cov.window", 500, 8, Const, Pow(1)),
    cell("ew_cov.history", 1000, 8, Const, Const),
    // A row of the incremental SVD rotates `q = n_components + 1` rows of
    // `k` in pairs, a few sweeps of `O(q^2 k)`, and keeps them: in the
    // features at a fixed `q`, `O(k)` work and state; in the components at a
    // fixed `k`, `O(q^2)` work and `O(q)` state.
    cell("pca.k", 4, 8, Pow(1), Pow(1)),
    cell("pca.components", 1, 8, Pow(2), Pow(1)),
    cell("pca.history", 1000, 8, Const, Const),
    // A row merges into each summary once and, under a window, a read is
    // one merge of two stacks whatever the window's length, which keeps its
    // rows.
    cell("ewm_moments.window", 100, 8, Const, Pow(1)),
    cell("ewm_moments.history", 1000, 8, Const, Const),
    cell("marginal.k", 4, 8, Pow(1), Pow(1)),
    cell("marginal.targets", 1, 8, Pow(1), Pow(1)),
    cell("marginal.lags", 1, 8, Pow(1), Pow(1)),
    cell("marginal.bins", 4, 8, Log, Pow(1)),
    cell("marginal.history", 1000, 8, Const, Const),
    cell("deco.k", 4, 8, Pow(1), Pow(1)),
    cell("deco.blocks", 1, 8, Pow(2), Pow(2)),
    cell("deco.history", 1000, 8, Const, Const),
    cell("rcov.k", 2, 8, Pow(2), Pow(2)),
    cell("rcov.block_rows", 500, 8, Frac(3, 5), Frac(3, 5)),
    // The covariance at each row, `"lag1"`: the matrix's factorisation that
    // tells a negative eigenvalue, k^3, over a step and a state of k^2.
    cell("rcov.spot_k", 4, 8, Pow(3), Pow(2)),
    cell("rcov.spot_history", 1000, 8, Const, Const),
    cell("hmm.states", 2, 8, Pow(2), Pow(2)),
    cell("hmm.k", 2, 8, Pow(1), Pow(1)),
    cell("hmm.history", 1000, 8, Const, Const),
    cell("kmeans.clusters", 2, 8, Pow(1), Pow(1)),
    cell("kmeans.k", 4, 8, Pow(1), Pow(1)),
    cell("kmeans.history", 1000, 8, Const, Const),
    // Online EM over full covariances: a row's responsibilities cost a
    // triangular solve against each component's factor, so `K p^2` a row
    // and `K p^2` numbers in the state; fixed with history once started.
    // The stream's blobs are three, so up to three components start on it.
    cell("gmm.components", 1, 3, Pow(1), Pow(1)),
    cell("gmm.k", 2, 8, Pow(2), Pow(2)),
    cell("gmm.history", 1000, 8, Const, Const),
    cell("micro.max_clusters", 8, 8, Pow(1), Pow(1)),
    cell("micro.history", 1000, 8, Const, Const),
    cell("ew_class.classes", 2, 8, Pow(1), Pow(1)),
    cell("ew_class.k", 4, 4, Pow(3), Pow(2)),
    cell("ew_class.k_diag", 4, 8, Pow(1), Pow(1)),
    cell("ew_class.history", 1000, 8, Const, Const),
    // Softmax regression: a Newton step on the information over the
    // `(C - 1)(k + 1)` coordinates of the classes past the first, and its
    // Cholesky a row, O(f^3), the information O(f^2); nothing grows with the
    // rows once its start has run. The classes' dimension counts the classes
    // past the first, which is what `f` grows with.
    cell("multinomial.k", 4, 8, Pow(3), Pow(2)),
    cell("multinomial.classes", 2, 4, Pow(3), Pow(2)),
    cell("multinomial.history", 1000, 8, Const, Const),
    // A cumulative-link fit: a Fisher step and the Cholesky of its `k + C
    // - 1` coordinates a row, O(m^3) in the features and in the classes,
    // its Gram O(m^2); nothing grows with the rows once its start has run.
    cell("ordinal.k", 4, 8, Pow(3), Pow(2)),
    cell("ordinal.classes", 4, 8, Pow(3), Pow(2)),
    cell("ordinal.history", 1000, 8, Const, Const),
    // Hoeffding tree classifier: active leaf updates k*C Gaussian observers;
    // under the byte cap state and per-row work stay bounded at any stream age.
    cell("hoeffding_tree_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("hoeffding_tree_classifier.classes", 2, 8, Pow(1), Pow(1)),
    // Its blocks 2,000 rows on histories ten times as long, as the
    // regressor's.
    cell("hoeffding_tree_classifier.history", 10_000, 8, Const, Const),
    // A row walks each of `T` Mondrian trees from the root to a leaf and
    // back (Context Tree Weighting), and each tree holds its nodes: linear in
    // `T` under a cap no tree reaches; at a cap the trees reach, a tree
    // stops cutting, so a row's work and the state are constant in history.
    cell("amf_classifier.n_estimators", 2, 8, Pow(1), Pow(1)),
    cell("amf_classifier.history", 10_000, 8, Const, Const),
    cell("amf_regressor.n_estimators", 2, 8, Pow(1), Pow(1)),
    cell("amf_regressor.targets", 1, 8, Pow(1), Pow(1)),
    cell("amf_regressor.history", 10_000, 8, Const, Const),
    // Hoeffding adaptive trees: a row walks the main and alternate paths,
    // stepping each node's bounded ADWIN detector and, at an active leaf, its
    // k observers (k * C for the classifier); under the byte cap the state
    // and a row's work stay bounded at any stream age.
    cell("hat_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("hat_classifier.classes", 2, 8, Pow(1), Pow(1)),
    cell("hat_classifier.history", 10_000, 8, Const, Const),
    cell("hat_regressor.k", 4, 8, Pow(1), Pow(1)),
    cell("hat_regressor.targets", 1, 8, Pow(1), Pow(1)),
    cell("hat_regressor.history", 10_000, 8, Const, Const),
    // Stochastic gradient trees: a row walks one path a tree and updates its
    // leaf's statistics and, at an active leaf, one bin of each of its k
    // features (one tree a class past two); under the byte cap the state and
    // a row's work stay bounded at any stream age.
    cell("sgt_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("sgt_classifier.classes", 3, 8, Pow(1), Pow(1)),
    cell("sgt_classifier.history", 10_000, 8, Const, Const),
    cell("sgt_regressor.k", 4, 8, Pow(1), Pow(1)),
    cell("sgt_regressor.targets", 1, 8, Pow(1), Pow(1)),
    cell("sgt_regressor.history", 10_000, 8, Const, Const),
    // Adaptive model rules: a row tests each rule's literals, scores the
    // matching rule's k anomaly moments, steps its ADWIN detector and
    // linear model, and updates its k moments and, while it may expand, one
    // bin of each of its k features; under the byte cap the rules, and so a
    // row's work, stay bounded at any stream age.
    cell("amrules.k", 4, 8, Pow(1), Pow(1)),
    cell("amrules.targets", 1, 8, Pow(1), Pow(1)),
    cell("amrules.history", 10_000, 8, Const, Const),
    // Adaptive random forests: a row walks one path in each tree and its
    // background tree, steps two bounded ADWIN detectors a tree and, at an
    // active leaf, its observers of the drawn features (all k here, so the
    // cells read the worst case); under the byte cap the state and a row's
    // work stay bounded at any stream age.
    cell("arf_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("arf_classifier.classes", 2, 8, Pow(1), Pow(1)),
    cell("arf_classifier.history", 10_000, 8, Const, Const),
    cell("arf_regressor.k", 4, 8, Pow(1), Pow(1)),
    cell("arf_regressor.targets", 1, 8, Pow(1), Pow(1)),
    cell("arf_regressor.history", 10_000, 8, Const, Const),
    // Online bagging and boosting over Hoeffding trees: a row reads and
    // steps each member and, under ADWIN, its detector, and the calibration
    // reads its fixed grid once a class; under the byte cap the members'
    // state and a row's work stay bounded at any stream age.
    cell("online_bagging_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("online_bagging_classifier.classes", 2, 8, Pow(1), Pow(1)),
    cell("online_bagging_classifier.members", 2, 8, Pow(1), Pow(1)),
    cell("online_bagging_classifier.history", 10_000, 8, Const, Const),
    cell("online_bagging_regressor.k", 4, 8, Pow(1), Pow(1)),
    cell("online_bagging_regressor.targets", 1, 8, Pow(1), Pow(1)),
    cell("online_bagging_regressor.members", 2, 8, Pow(1), Pow(1)),
    cell("online_bagging_regressor.history", 10_000, 8, Const, Const),
    cell("online_boosting_classifier.k", 4, 8, Pow(1), Pow(1)),
    cell("online_boosting_classifier.classes", 2, 8, Pow(1), Pow(1)),
    cell("online_boosting_classifier.members", 2, 8, Pow(1), Pow(1)),
    cell(
        "online_boosting_classifier.history",
        10_000,
        8,
        Const,
        Const,
    ),
    // Each row scores every arm through its Cholesky factor at the row's
    // decay (`K` factors of `O(d³)` under a decay, which every arm's moves;
    // `K` triangular solves of `O(d²)` without one) and folds the logged arm
    // (`O(d²)`), holding per arm `D`, `d` and the factor, `O(d²)`.
    cell("bandit.arms", 2, 8, Pow(1), Pow(1)),
    cell("bandit.k", 4, 8, Pow(3), Pow(2)),
    cell("bandit.history", 1000, 8, Const, Const),
    // Each row traverses `T` fixed trees of depth `h` (`O(T h)`), holding two
    // mass profiles of `T (2^(h+1) - 1)` nodes; tumbling resets at `window_rows`.
    cell("half_space_trees.n_trees", 2, 8, Pow(1), Pow(1)),
    cell("half_space_trees.history", 1000, 8, Const, Const),
    // Each row scores, evicts and inserts in `T` trees of `tree_size` points;
    // linear in `T`, bounded by tree depth in `tree_size`, constant in history.
    cell("random_cut_forest.n_trees", 4, 8, Pow(1), Pow(1)),
    cell("random_cut_forest.tree_size", 32, 8, Pow(1), Pow(1)),
    cell("random_cut_forest.history", 1000, 8, Const, Const),
    cell("seqtest.targets", 1, 8, Pow(1), Pow(1)),
    cell("seqtest.history", 1000, 8, Const, Const),
    cell("corrchange.k", 2, 8, Pow(2), Pow(2)),
    cell("corrchange.window", 100, 8, Const, Pow(1)),
    cell("corrchange.window_crit", 100, 8, Const, Pow(1)),
    cell("corrchange.history", 1000, 8, Const, Const),
    cell("bocpd.max_run", 25, 8, Pow(1), Pow(1)),
    cell("bocpd.k", 2, 8, Pow(1), Pow(1)),
    cell("bocpd.k_full", 2, 4, Pow(3), Pow(2)),
    cell("bocpd.history", 1000, 8, Const, Const),
    cell("audit.k", 4, 8, Pow(1), Pow(1)),
    cell("audit.pairs", 4, 8, Pow(2), Pow(2)),
    cell("audit.distinct_cap", 32, 8, Const, Pow(1)),
    cell("audit.history", 1000, 8, Const, Log),
    // A row solves a system of `p = 1 + D U` terms for its intensities,
    // `O(p³)`, and the state holds `b` and `Q`, `O(D² U)`.
    cell("hawkes.nodes", 1, 8, Pow(3), Pow(2)),
    cell("hawkes.decays", 1, 8, Pow(3), Pow(1)),
    // A row's removal from the window is `O(D k)`, its older block formed
    // once every `W` rows, so a row's work does not grow with the window,
    // and the window keeps its rows.
    cell("hawkes.window", 100, 8, Const, Pow(1)),
    cell("hawkes.history", 1000, 8, Const, Const),
    // A row steps each target's own series, `O(1)` each; FIGARCH's row is one
    // pass of its `M` lags, and its ring holds them.
    cell("garch.targets", 1, 8, Pow(1), Pow(1)),
    cell("garch.truncation", 100, 8, Pow(1), Pow(1)),
    cell("garch.history", 1000, 8, Const, Const),
    // A row reads and updates each target's mean and variance, O(1) each, and
    // reads each target's quantile and shortfall at each level.
    cell("dist_fit.targets", 1, 8, Pow(1), Pow(1)),
    cell("dist_fit.levels", 1, 8, Pow(1), Pow(1)),
    cell("dist_fit.history", 1000, 8, Const, Const),
    // A row of `dcc` factors and inverts `R` and forms `R⁻¹ ∂R` for each
    // parameter, `O(k³)`, and keeps `Q`, its targets and sensitivities,
    // `O(k²)`.
    cell("dcc.series", 2, 8, Pow(3), Pow(2)),
    cell("dcc.history", 1000, 8, Const, Const),
    // A row of `dynamic_factor` collapses the `n` series to the `r` factors
    // and solves each series' regression on them, `O(n r³)`, and keeps each
    // series' loadings and sums, `O(n r²)`: both linear in the series; past
    // the start its buffer is gone.
    cell("dynamic_factor.series", 4, 8, Pow(1), Pow(1)),
    cell("dynamic_factor.history", 1000, 8, Const, Const),
    // A row adds each target's terms to its sums, `O(1)` each; a window's
    // leaving row takes back its terms, `O(1)`, and the window keeps its
    // rows; Lee and Mykland's ring takes one product in and one out a row.
    cell("realized.targets", 1, 8, Pow(1), Pow(1)),
    cell("realized.window", 100, 8, Const, Pow(1)),
    cell("realized.lm_window", 100, 8, Const, Pow(1)),
    cell("realized.history", 1000, 8, Const, Const),
    // A row adds each target's terms, `O(1)` a multipower term and `O(H)` a
    // kernel term, its rings `O(HK)`; a window's leaving row takes back its
    // credits, `O(1)`, and the window keeps its rows.
    cell("power_variation.targets", 1, 8, Pow(1), Pow(1)),
    cell("power_variation.bandwidth", 10, 8, Pow(1), Pow(1)),
    cell("power_variation.window", 100, 8, Const, Pow(1)),
    cell("power_variation.history", 1000, 8, Const, Const),
    // A row reads each target's digest from a merged copy of its centroids
    // and its buffer of up to `8 delta` rows, sorted: `O(delta log delta)`
    // a target, and the state holds `delta + 1` centroids and the buffer a
    // target, whatever the stream's length (task 544).
    cell("tdigest.targets", 1, 8, Pow(1), Pow(1)),
    cell("tdigest.compression", 50, 8, Frac(5, 4), Pow(1)),
    cell("tdigest.history", 1000, 8, Const, Const),
    // A row walks each target's live buckets, which the values' range bounds,
    // not the stream's length: a stream that keeps widening its range (as an
    // unbounded distribution's extremes do, about 300 buckets a decade of
    // rows for a normal) adds buckets as the log of its rows. A row window's
    // ring holds its rows, the walk over the window's buckets alone (task
    // 544, part 7).
    cell("ddsketch.targets", 1, 8, Pow(1), Pow(1)),
    cell("ddsketch.window", 100, 8, Log, Pow(1)),
    cell("ddsketch.history", 1000, 8, Log, Log),
    // --- the bank, `Bank::fit_predict` on a pool of one thread --------------
    cell("bank.groups_seen", 250, 8, Const, Pow(1)),
    // The same in calls of four rows, each to one group: what a call costs
    // beyond its rows -- finding its groups' streams, taking their notices
    // -- must not grow with the groups behind it either.
    cell("bank.groups_seen_per_call", 1000, 8, Const, Pow(1)),
    // Specs on one stream: over the same columns, each over columns of its
    // own, a mix of five kinds (the size is the mix's copies, five specs
    // each), and the same in calls of four rows, where what a call costs a
    // spec -- its columns looked up, its output assembled -- is the cost.
    cell("bank.specs", 1, 8, Pow(1), Pow(1)),
    cell("bank.specs_wide", 8, 8, Pow(1), Pow(1)),
    cell("bank.specs_distinct", 1, 8, Pow(1), Pow(1)),
    cell("bank.specs_distinct_wide", 8, 8, Pow(1), Pow(1)),
    cell("bank.specs_mixed", 1, 8, Pow(1), Pow(1)),
    cell("bank.specs_per_call", 1, 8, Pow(1), Pow(1)),
    cell("bank.specs_per_call_wide", 8, 8, Pow(1), Pow(1)),
    cell("bank.k", 4, 8, Pow(2), Pow(2)),
    cell("bank.targets", 1, 8, Pow(1), Pow(1)),
    cell("bank.chunk_rows", 64, 8, Const, Const),
    // The same past `PAR_MIN_ROWS` (4,096): 8,192 rows as eight calls of
    // 1,024, read on the calling thread, then as one call, whose columns are
    // read and fields assembled through the pool. A row's cost must not grow
    // with the length of the call it came in (PLAN 748: a test harness's
    // digest that formatted each row's whole struct array read as a bank
    // cost quadratic in the chunk; this cell is the bank's own answer).
    cell("bank.chunk_rows_long", 1024, 8, Const, Const),
    cell("bank.history", 1000, 8, Const, Const),
    cell("bank.embargo", 125, 8, Const, Pow(1)),
    // Each row's label time its clock plus a delay spread evenly up to twice
    // the size, so a short delay often overtakes a long one and a row goes
    // into the held rows' order by label time, not at their end (task 341):
    // placed by moving the shorter side of the buffer, a memmove linear in
    // the rows held, so the work is declared O(n).
    cell("bank.label_clock", 125, 8, Pow(1), Pow(1)),
    cell("bank.formula_window", 125, 8, Const, Pow(1)),
    cell("bank.ljung_box_lags", 2, 8, Pow(1), Pow(1)),
    cell("bank.robust_se_lags", 1, 8, Pow(1), Pow(1)),
    cell("bank.resid_quantiles", 1, 8, Pow(1), Pow(1)),
    // --- the runner behind the command line, `rheon_polars::run` -----------
    // A block is a whole run: `n` rows in calls of 1,024 (the work is read a
    // row; the memory a run holds at its peak must not grow with its rows),
    // and specs on one stream, in calls of 1,024 rows and of 16 (16 specs
    // then 128, where an O(specs²) cost a call reads 13x).
    cell("runner.rows", 4_096, 8, Const, Const),
    cell("runner.specs", 1, 8, Pow(1), Pow(1)),
    cell("runner.specs_per_call", 16, 8, Pow(1), Pow(1)),
    // --- the window operators, `WindowsRun::feed` ---------------------------
    cell("windows.groups", 1000, 8, Const, Pow(1)),
    cell("windows.groups_seen", 1000, 8, Const, Pow(1)),
    // A held row's resolution (review 459, A9; task 455 moved the flush of
    // `groups_seen`'s held rows out of its timed block): each block is one
    // pass over all G groups at one stamp, so every row of it is held until
    // the next block's first row resolves the lot. A block is G rows (its
    // work read a row), so the instruction count CI reads is linear in G.
    cell("windows.rows_held", 1000, 8, Const, Pow(1)),
    cell("windows.kernels", 1, 8, Pow(1), Pow(1)),
    cell("windows.operators", 1, 8, Pow(1), Pow(1)),
    cell("windows.window_mean", 1250, 8, Const, Pow(1)),
    cell("windows.window_var", 1250, 8, Const, Pow(1)),
    cell("windows.window_quantile", 1250, 8, Log, Pow(1)),
    cell("windows.forward", 1250, 8, Const, Pow(1)),
    cell("windows.history", 1000, 8, Const, Const),
    // --- refresh_time, `RefreshTime::feed` ----------------------------------
    cell("refresh.series", 2, 8, Pow(1), Pow(1)),
    cell("refresh.pairs", 8, 8, Pow(1), Pow(2)),
    cell("refresh.groups", 100, 8, Const, Pow(1)),
    cell("refresh.history", 1000, 8, Const, Const),
    // Each value's age (PLAN 556): the clock of each series' last tick, one
    // a series a group, beside its value.
    cell("refresh.age_groups", 100, 8, Const, Pow(1)),
    cell("refresh.age_history", 1000, 8, Const, Const),
    // --- rp.stream.bars, `Bars::feed` -----------------------------------------
    // A group's open bar is bytes fixed by the call, so the state is flat in
    // the rows the stream has seen and linear in its groups (review 584,
    // P4b-19: the design argued it; these cells hold it).
    cell("bars.groups", 100, 8, Const, Pow(1)),
    cell("bars.history", 1000, 8, Const, Const),
    // --- rp.stream.merge's `carry`, `Merge::pull` ----------------------------
    // Two columns filled forward over groups (PLAN 556): one value a column
    // a group, whatever the rows already merged.
    cell("merge.carry_groups", 100, 8, Const, Pow(1)),
    cell("merge.carry_history", 1000, 8, Const, Const),
    // --- rheon.polars._gbdt's sample of the rows, `Sampler::push_frame` ----------------
    cell("gbdt.history", 10_000, 8, Const, Const),
    cell("gbdt.sample", 1000, 8, Log, Pow(1)),
];

/// The cells CI's Callgrind counts at both sizes (`benches/instructions.rs`,
/// the `scale_*` cases), each held by `scripts/budgets.py` to the growth
/// `budgets.toml`'s `[scaling.cells]` declares: the cells where a count
/// sees what a timing cannot -- a growth hidden under the cache's, or a
/// constant only a few percent off -- and that are cheap under Valgrind.
/// Each runs on the thread Callgrind counts: `rheon.polars._gbdt`'s sample pushes its
/// rows on a pool of its own, whose thread the count would miss, so it has
/// none here.
pub const BENCH_CELLS: &[&str] = &[
    "ewridge.k",
    "ewridge.history",
    "huber.history",
    "quantile.history",
    "glm.history",
    "expectile.history",
    "hawkes.history",
    "garch.history",
    "sgd.k",
    "ew_cov.k",
    "ew_cov.window",
    "marginal.k",
    "bank.groups_seen",
    "bank.groups_seen_per_call",
    "bank.chunk_rows_long",
    "bank.history",
    "bank.embargo",
    "bank.label_clock",
    "bank.formula_window",
    "bank.specs",
    "bank.specs_distinct",
    "bank.specs_mixed",
    "bank.specs_per_call",
    "windows.groups_seen",
    "windows.rows_held",
    "windows.history",
    "windows.window_mean",
    "windows.kernels",
    "refresh.groups",
    "refresh.history",
];

/// The bench id of one size of a cell: `scale_<surface>_by_<dimension>_small`
/// or `..._large`, as `scripts/budgets.py` reads it back.
pub fn bench_id(cell: &str, size: &str) -> String {
    format!("scale_{}_{size}", cell.replacen('.', "_by_", 1))
}

/// The cell of an id.
pub fn cell_of(id: &str) -> &'static Cell {
    CELLS
        .iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("no scaling cell {id:?}"))
}

/// A cell's workload at one size, warmed up, with the blocks it is
/// measured on.
pub struct ScaleRun {
    pub id: &'static str,
    pub size: usize,
    work: Work,
    /// Rows a block steps: the same at both sizes of a cell.
    pub block_rows: usize,
    blocks: usize,
    next: usize,
}

enum Work {
    Model {
        model: Box<AnyModel>,
        step: rheon_polars::rheon_core::Step,
        rows: Rows,
        warm: usize,
    },
    Bank {
        bank: Box<Bank>,
        /// Each block's calls: one frame each, but for the `bank.chunk_rows` cells.
        frames: Vec<Vec<DataFrame>>,
    },
    Windows {
        run: Box<WindowsRun>,
        frames: Vec<DataFrame>,
    },
    /// A block is a run of its calls through the runner, into a sink.
    Runner {
        bank: Box<Bank>,
        frames: Vec<Vec<DataFrame>>,
        schema: Schema,
    },
    Refresh {
        rt: Box<RefreshTime>,
        frames: Vec<DataFrame>,
        grouped: bool,
    },
    Merge {
        merge: Box<Merge>,
        frames: Vec<DataFrame>,
    },
    Bars {
        bars: Box<Bars>,
        frames: Vec<DataFrame>,
    },
    Gbdt {
        sampler: Box<rheon_polars::gbdt::Sampler>,
        layout: rheon_polars::gbdt::Layout,
        pool: rayon::ThreadPool,
        frames: Vec<DataFrame>,
    },
}

impl ScaleRun {
    /// Whether a block runs through the bank, on its pool.
    pub fn on_the_pool(&self) -> bool {
        matches!(self.work, Work::Bank { .. })
    }

    /// Whether a block is a whole run, whose memory is read at its peak.
    pub fn is_run(&self) -> bool {
        matches!(self.work, Work::Runner { .. })
    }

    /// Blocks left to run.
    pub fn blocks_left(&self) -> usize {
        self.blocks - self.next
    }

    /// The bytes of the saved state: named msgpack, as a state file holds
    /// it (a state is read by its fields' names; the positional form is not
    /// supported).
    pub fn state_bytes(&self) -> usize {
        match &self.work {
            Work::Model { model, .. } => rmp_serde::to_vec_named(model.as_ref())
                .expect("a model's state serializes")
                .len(),
            Work::Bank { bank, .. } | Work::Runner { bank, .. } => {
                bank.save_bytes().expect("a bank saves").len()
            }
            Work::Windows { run, .. } => run.save_bytes().expect("a window core saves").len(),
            Work::Refresh { rt, .. } => rt.save_bytes().expect("a sampler saves").len(),
            Work::Merge { merge, .. } => merge.save_bytes().expect("a merge saves").len(),
            Work::Bars { bars, .. } => bars.save_bytes().expect("bars save").len(),
            // The sampler is never saved: its state is its kept rows,
            // `rows_kept` of them, each a float a feature.
            Work::Gbdt {
                sampler, layout, ..
            } => sampler.rows_kept() * layout.names.len() * 4,
        }
    }

    /// Whether the run is on the path its cell is for, read once its
    /// blocks have run: a refit cell's refit still waits, so its rows are
    /// held; `micro`'s summaries fill their cap; a window cell's window holds
    /// rows. `Err` names what is not so.
    pub fn on_its_path(&self) -> Result<(), String> {
        let id = self.id;
        match &self.work {
            Work::Model { model, .. } if id.ends_with(".refit_rows") => {
                let s = model.refit_status();
                if s.is_empty() || s.iter().any(|r| r.done) {
                    return Err(format!("{id}: the refit ran inside the blocks: {s:?}"));
                }
            }
            Work::Model { model, .. } if id == "micro.max_clusters" => {
                if let AnyModel::Micro(m) = model.as_ref()
                    && m.micro_clusters().len() + 1 < self.size
                {
                    let n = m.micro_clusters().len();
                    return Err(format!("{id}: {n} summaries under a cap of {}", self.size));
                }
            }
            Work::Windows { run, .. }
                if (id.starts_with("windows.window") || id == "windows.forward")
                    && run.queued() < self.size / 2 =>
            {
                return Err(format!("{id}: the window holds {} rows", run.queued()));
            }
            Work::Windows { run, .. } if id == "windows.rows_held" && run.held() != self.size => {
                return Err(format!(
                    "{id}: {} rows held after a block, not the {} of a pass",
                    run.held(),
                    self.size
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Drop the rows not yet stepped, and a bank's kept run buffers (a cache
    /// of up to 16 MiB that grows with the chunks fed, not with the state), so
    /// what the allocator holds after is the state alone.
    pub fn drop_data(&mut self) {
        match &mut self.work {
            Work::Model { rows, .. } => *rows = Rows::empty(),
            Work::Bank { bank, frames } | Work::Runner { bank, frames, .. } => {
                *frames = Vec::new();
                bank.drop_spares();
            }
            Work::Windows { frames, .. }
            | Work::Refresh { frames, .. }
            | Work::Merge { frames, .. }
            | Work::Bars { frames, .. }
            | Work::Gbdt { frames, .. } => *frames = Vec::new(),
        }
    }
}

/// The measured block of a scaling case: the next block of its rows. Its
/// checksum keeps the work from being optimized away.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn rheon_budget_scale_rows(run: &mut ScaleRun) -> f64 {
    assert!(run.next < run.blocks, "{}: no block left", run.id);
    let b = run.next;
    run.next += 1;
    let n = run.block_rows;
    match &mut run.work {
        Work::Model {
            model,
            step,
            rows,
            warm,
        } => {
            let mut sum = 0.0;
            for i in *warm + b * n..*warm + (b + 1) * n {
                let (x, y, d) = rows.row(i);
                model.step_into(x, y, d, 1.0, step);
                sum += step.pred.iter().filter(|p| p.is_finite()).sum::<f64>() + step.n_eff;
            }
            sum
        }
        Work::Bank { bank, frames } => {
            let mut sum = 0.0;
            for f in &frames[b] {
                let out = bank.fit_predict(f).unwrap_or_else(|e| panic!("{e}"));
                sum += out.len() as f64;
            }
            sum
        }
        Work::Runner {
            bank,
            frames,
            schema,
        } => {
            let calls = std::mem::take(&mut frames[b]);
            let mut rows = 0usize;
            let mut sink = |df: DataFrame| {
                rows += df.height();
                Ok(())
            };
            rheon_polars::run(
                bank,
                rheon_polars::Input::Batches {
                    frames: Box::new(calls.into_iter().map(Ok)),
                    schema: schema.clone(),
                },
                rheon_polars::Output::Batches(&mut sink),
                rheon_polars::RunOptions::default(),
                |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            rows as f64
        }
        Work::Windows { run: w, frames } => {
            let out = w.feed(&frames[b], None).unwrap_or_else(|e| panic!("{e}"));
            out.height() as f64
        }
        Work::Refresh {
            rt,
            frames,
            grouped,
        } => {
            let cols = refresh_cols(*grouped);
            let out = rt.feed(&frames[b], &cols).unwrap_or_else(|e| panic!("{e}"));
            out.height() as f64
        }
        Work::Merge { merge, frames } => merge_block(merge, frames[b].clone()),
        Work::Bars { bars, frames } => {
            let out = bars
                .feed(&frames[b], None)
                .unwrap_or_else(|e| panic!("{e}"));
            out.height() as f64
        }
        Work::Gbdt {
            sampler,
            layout,
            pool,
            frames,
        } => {
            sampler
                .push_frame(&frames[b], layout, pool)
                .unwrap_or_else(|e| panic!("{e}"));
            sampler.rows_kept() as f64
        }
    }
}

// --- the workloads -------------------------------------------------------------

/// An upper expectile's model: one pass, or a window of `rows` rows.
fn expectile(rows: Option<usize>) -> Value {
    match rows {
        Some(n) => json!({"type": "expectile", "expectile": 0.9, "window_rows": n}),
        None => json!({"type": "expectile", "expectile": 0.9}),
    }
}

/// A model spec over `k` features and `t` targets, as the budget cases'
/// (`case_spec`'s `fit`).
fn fit(model: Value, k: usize, t: usize) -> Value {
    json!({
        "name": "m",
        "model": model,
        "targets": names("y", t),
        "features": names("x", k),
        "clock": "t",
        "half_life": 1000.0,
        "gap_cap": 100.0,
        "min_weight": k as f64,
    })
}

/// A spec with no targets: the moment and clustering families.
fn untargeted(model: Value, k: usize, decays: bool) -> Value {
    let mut s = json!({
        "name": "m",
        "model": model,
        "features": names("x", k),
        "clock": "t",
        "gap_cap": 100.0,
    });
    if decays {
        s["half_life"] = json!(1000.0);
    }
    s
}

/// What a model cell steps: its spec, the shape of its rows, the warm-up
/// and the block.
struct ModelCase {
    spec: Value,
    shape: Shape,
    warm: usize,
    block: usize,
    /// The row a refit runs on, which the last block must end before: the
    /// warm-up is then set from the blocks asked for, so every block steps
    /// with about this many rows held.
    refit_at: Option<usize>,
}

impl ModelCase {
    fn new(spec: Value, shape: Shape) -> Self {
        Self {
            spec,
            shape,
            warm: 2_000,
            block: 1_000,
            refit_at: None,
        }
    }

    fn warm(mut self, warm: usize) -> Self {
        self.warm = warm;
        self
    }

    fn block(mut self, block: usize) -> Self {
        self.block = block;
        self
    }
}

fn model_case(id: &str, n: usize) -> ModelCase {
    let lin = Shape::Linear;
    let (kind, dim) = id.split_once('.').expect("<kind>.<dimension>");
    match (kind, dim) {
        ("ewridge", "k") => ModelCase::new(
            fit(json!({"type": "ewridge", "solve_every": 1e18}), n, 1),
            lin,
        ),
        ("ewridge", "solve_k") => ModelCase::new(
            fit(
                json!({"type": "ewridge", "max_rows_between_solves": 1}),
                n,
                1,
            ),
            lin,
        )
        .block(200),
        ("ewridge", "targets") => ModelCase::new(fit(json!({"type": "ewridge"}), 8, n), lin),
        ("ewridge", "ridge_grid") => {
            let grid: Vec<f64> = (0..n).map(|i| 1e-3 * (i + 1) as f64).collect();
            ModelCase::new(
                fit(
                    json!({"type": "ewridge", "ridge": grid, "max_rows_between_solves": 1}),
                    8,
                    1,
                ),
                lin,
            )
            .block(200)
        }
        ("ewridge" | "huber", "feature_sets") => {
            let sets: Vec<Value> = (0..n)
                .map(|i| json!([format!("s{i}"), names("x", 8)]))
                .collect();
            let model = if kind == "ewridge" {
                json!({"type": "ewridge", "feature_sets": sets, "max_rows_between_solves": 1})
            } else {
                json!({"type": "huber", "feature_sets": sets, "max_rows_between_solves": 1})
            };
            ModelCase::new(fit(model, 8, 1), lin).block(200)
        }
        // A window of `n` clock units, about `n / 1.25` rows, a snapshot a
        // row (the default): the warm-up fills it twice over.
        ("ewridge" | "ew_cov", "window") => {
            let spec = if kind == "ewridge" {
                fit(json!({"type": "ewridge", "window_size": n as f64}), 4, 1)
            } else {
                untargeted(json!({"type": "ew_cov", "window_size": n as f64}), 4, true)
            };
            ModelCase::new(spec, lin).warm(2 * n + 1_000)
        }
        ("ewridge", "gram_block") => ModelCase::new(
            fit(
                json!({"type": "ewridge", "gram_block_rows": n, "solve_every": 400.0}),
                16,
                1,
            ),
            lin,
        ),
        ("ewridge", "history") => {
            ModelCase::new(fit(json!({"type": "ewridge"}), 8, 1), lin).warm(n)
        }
        ("rls", "k") => ModelCase::new(fit(json!({"type": "rls", "delta": 1.0}), n, 1), lin),
        ("rls", "targets") => ModelCase::new(fit(json!({"type": "rls", "delta": 1.0}), 8, n), lin),
        ("rls", "history") => {
            ModelCase::new(fit(json!({"type": "rls", "delta": 1.0}), 8, 1), lin).warm(n)
        }
        ("lasso", "k") => ModelCase::new(
            fit(
                json!({"type": "lasso", "penalties": [0.1, 0.01, 0.0], "solve_every": 1e18}),
                n,
                1,
            ),
            lin,
        ),
        ("lasso", "path") => {
            let path: Vec<f64> = (0..n).map(|i| 0.1 / (1 << i.min(40)) as f64).collect();
            ModelCase::new(fit(json!({"type": "lasso", "penalties": path}), 8, 1), lin)
        }
        ("lasso", "history") => ModelCase::new(
            fit(
                json!({"type": "lasso", "penalties": [0.1, 0.01, 0.0]}),
                8,
                1,
            ),
            lin,
        )
        .warm(n),
        ("kalman", "k") => ModelCase::new(
            fit(json!({"type": "kalman", "coef_half_life": 2000.0}), n, 1),
            lin,
        ),
        ("kalman", "targets") => ModelCase::new(
            fit(json!({"type": "kalman", "coef_half_life": 2000.0}), 8, n),
            lin,
        ),
        ("kalman", "history") => ModelCase::new(
            fit(json!({"type": "kalman", "coef_half_life": 2000.0}), 8, 1),
            lin,
        )
        .warm(n),
        ("huber", "k") => ModelCase::new(
            fit(json!({"type": "huber", "solve_every": 1e18}), n, 1),
            lin,
        ),
        ("huber", "targets") => ModelCase::new(fit(json!({"type": "huber"}), 8, n), lin),
        ("huber", "history") => ModelCase::new(fit(json!({"type": "huber"}), 8, 1), lin).warm(n),
        // The rows of the first refit held: the last block ends before the
        // refit runs, with about `n` rows held (the refit's buffer).
        ("huber" | "quantile" | "sgd", "refit_rows") => {
            let model = match kind {
                "huber" => json!({"type": "huber", "huber_refit_rows": n}),
                "quantile" => {
                    json!({"type": "quantile", "quantile": 0.5, "quantile_refit_rows": n})
                }
                _ => {
                    json!({"type": "sgd", "learning_rate": 0.01, "loss": "huber", "huber_refit_rows": n})
                }
            };
            let mut c = ModelCase::new(fit(model, 4, 1), lin).block(200);
            c.refit_at = Some(n);
            c
        }
        ("quantile", "k") => ModelCase::new(
            fit(
                json!({"type": "quantile", "quantile": 0.5, "solve_every": 1e18}),
                n,
                1,
            ),
            lin,
        )
        .block(200),
        ("quantile", "history") => {
            ModelCase::new(fit(json!({"type": "quantile", "quantile": 0.5}), 8, 1), lin).warm(n)
        }
        ("sgd", "k") => ModelCase::new(
            fit(json!({"type": "sgd", "learning_rate": 0.01}), n, 1),
            lin,
        ),
        ("sgd", "targets") => ModelCase::new(
            fit(json!({"type": "sgd", "learning_rate": 0.01}), 8, n),
            lin,
        ),
        ("sgd", "history") => ModelCase::new(
            fit(json!({"type": "sgd", "learning_rate": 0.01}), 8, 1),
            lin,
        )
        .warm(n),
        ("fm", "k") => ModelCase::new(fit(json!({"type": "fm", "n_factors": 4}), n, 1), lin),
        ("fm", "factors") => ModelCase::new(fit(json!({"type": "fm", "n_factors": n}), 8, 1), lin),
        ("fm", "targets") => ModelCase::new(fit(json!({"type": "fm", "n_factors": 4}), 8, n), lin),
        ("fm", "ffm_k") => {
            let fields: Vec<String> = (0..n).map(|j| j.to_string()).collect();
            let model = json!({"type": "fm", "n_factors": 4, "fields": fields});
            ModelCase::new(fit(model, n, 1), lin)
        }
        ("fm", "history") => {
            ModelCase::new(fit(json!({"type": "fm", "n_factors": 4}), 8, 1), lin).warm(n)
        }
        ("pa", "k") => ModelCase::new(fit(json!({"type": "pa"}), n, 1), lin),
        ("pa", "targets") => ModelCase::new(fit(json!({"type": "pa"}), 8, n), lin),
        ("pa", "history") => ModelCase::new(fit(json!({"type": "pa"}), 8, 1), lin).warm(n),
        // Counts, the labels 0-2: a Cholesky of `G + R I` a learned row and
        // target, so `k³` a row, beside `G`'s `k²` numbers.
        ("glm", "k") => ModelCase::new(fit(json!({"type": "glm"}), n, 1), Shape::Labelled),
        ("glm", "targets") => ModelCase::new(fit(json!({"type": "glm"}), 8, n), Shape::Labelled),
        ("glm", "history") => {
            ModelCase::new(fit(json!({"type": "glm"}), 8, 1), Shape::Labelled).warm(n)
        }
        // A rank-one update of the mean-form Gram and its Cholesky a row and
        // target, so `k³` a row beside `G`'s `k²` numbers.
        ("expectile", "k") => ModelCase::new(fit(expectile(None), n, 1), lin),
        ("expectile", "targets") => ModelCase::new(fit(expectile(None), 8, n), lin),
        ("expectile", "history") => ModelCase::new(fit(expectile(None), 8, 1), lin).warm(n),
        // A window of `n` rows refit on every row: a pass is a WLS solve over
        // the window's rows, so `n` a row and `n` rows held.
        ("expectile", "window") => {
            let mut s = fit(expectile(Some(n)), 4, 1);
            s["half_life"] = json!("inf");
            ModelCase::new(s, lin)
        }
        // Censored at 0, about a quarter of the rows: a Newton step and a
        // Cholesky of `k + 2` unknowns a row and target once the start has
        // committed.
        ("tobit", "k") => ModelCase::new(fit(json!({"type": "tobit", "left": 0.0}), n, 1), lin),
        ("tobit", "targets") => {
            ModelCase::new(fit(json!({"type": "tobit", "left": 0.0}), 8, n), lin)
        }
        ("tobit", "history") => {
            ModelCase::new(fit(json!({"type": "tobit", "left": 0.0}), 8, 1), lin).warm(n)
        }
        // On the row clock, so every row is a slot; no decay; the bound
        // loose, so the start opens in the warm-up and every block steps.
        // The targets an AR(1) alone: target `j`'s level is `j`, which no
        // constant takes up, and a seasonal ARMA's factors on it come near
        // cancelling, so its start would wait past the warm-up.
        ("sarima", "season" | "targets" | "history") => {
            let season = if dim == "season" { n } else { 4 };
            let t = if dim == "targets" { n } else { 1 };
            // The bound loose: this checks the plumbing, not the accuracy, which the oracle tests
            // hold at the default max_se.
            // The stationarity transform off: a target's level, which no constant takes up,
            // is read by an AR(1) near 1, never two standard errors inside the region with the
            // transform on (PLAN 584 M12-6).
            let model = if dim == "targets" {
                json!({"type": "sarima", "order": [1, 0, 0], "max_se": 1000.0,
                    "enforce_stationarity": false})
            } else {
                // No factor pair: the targets have no ARMA structure, and a pair the rows do
                // not support is withheld by the start's likelihood-ratio test (PLAN 584 M12-6).
                json!({"type": "sarima", "order": [1, 0, 0],
                    "seasonal_order": [0, 0, 1, season], "max_se": 1000.0,
                    "enforce_stationarity": false})
            };
            let mut s = fit(model, 0, t);
            let o = s.as_object_mut().expect("an object");
            for key in ["clock", "gap_cap", "half_life", "min_weight"] {
                o.remove(key);
            }
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("spectral", "periods" | "targets" | "history") => {
            let f = if dim == "periods" { n } else { 8 };
            let periods: Vec<f64> = (0..f).map(|k| 2.0 + k as f64).collect();
            let t = if dim == "targets" { n } else { 1 };
            let mut s = fit(json!({"type": "spectral", "periods": periods}), 0, t);
            s["features"] = json!([]);
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("isotonic", "window" | "targets" | "history") => {
            let w = if dim == "window" { n } else { 100 };
            let t = if dim == "targets" { n } else { 1 };
            let mut s = fit(json!({"type": "isotonic", "window_rows": w}), 1, t);
            s["min_weight"] = json!(0.0);
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n.max(1000)),
                // a window filled before the block
                _ => c.warm(2 * w),
            }
        }
        ("knn_regressor" | "knn_classifier", "window" | "k" | "history") => {
            let classify = kind == "knn_classifier";
            let w = if dim == "window" { n } else { 100 };
            let k = if dim == "k" { n } else { 4 };
            let mut model = json!({"type": kind, "window_rows": w});
            if classify {
                model["classes"] = json!(["0", "1"]);
            }
            let mut s = fit(model, k, 1);
            s["min_weight"] = json!(0.0);
            let shape = if classify { Shape::Classes(2) } else { lin };
            let c = ModelCase::new(s, shape);
            match dim {
                "history" => c.warm(n.max(1000)),
                // a window filled before the block
                _ => c.warm(2 * w),
            }
        }
        ("krls", "atoms" | "k" | "window" | "history") => {
            let (model, k, warm) = match dim {
                "atoms" => (
                    json!({"type": "krls", "max_atoms": n, "ald_threshold": 0.0}),
                    4,
                    2 * n,
                ),
                "k" => (
                    json!({"type": "krls", "max_atoms": 20, "ald_threshold": 0.0}),
                    n,
                    40,
                ),
                "window" => (json!({"type": "krls", "window_rows": n}), 4, 2 * n),
                _ => (
                    json!({"type": "krls", "max_atoms": 30, "ald_threshold": 0.0}),
                    4,
                    n.max(1000),
                ),
            };
            let mut s = fit(model, k, 1);
            s["half_life"] = json!("inf");
            s["min_weight"] = json!(0.0);
            ModelCase::new(s, lin).warm(warm)
        }
        ("ar", "lags") => ModelCase::new(fit(json!({"type": "ar", "lags": n}), 0, 1), lin),
        ("ar", "targets") => ModelCase::new(fit(json!({"type": "ar", "lags": 8}), 0, n), lin),
        ("ar", "history") => {
            ModelCase::new(fit(json!({"type": "ar", "lags": 8}), 0, 1), lin).warm(n)
        }
        ("vector_ar", "lags") => {
            ModelCase::new(fit(json!({"type": "vector_ar", "lags": n}), 0, 2), lin)
        }
        ("vector_ar", "targets") => {
            ModelCase::new(fit(json!({"type": "vector_ar", "lags": 2}), 0, n), lin)
        }
        ("vector_ar", "history") => {
            ModelCase::new(fit(json!({"type": "vector_ar", "lags": 2}), 0, 2), lin).warm(n)
        }
        ("dependence", "k" | "window" | "history") => {
            let k = if dim == "k" { n } else { 4 };
            let w = if dim == "window" { n } else { 100 };
            let mut s = fit(
                json!({
                    "type": "dependence",
                    "measures": ["mi", "mi_mm", "kendall"],
                    "bins": 8,
                    "bin_warm_rows": 20,
                    "window_rows": w,
                }),
                k,
                1,
            );
            s["half_life"] = json!("inf");
            s["min_weight"] = json!(0.0);
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n.max(1000)),
                _ => c.warm(2 * w),
            }
        }
        ("hoeffding_tree_regressor", "k" | "targets" | "history") => {
            let (k, t, grace, cap) = match dim {
                "k" => (n, 1, 100_000.0, 4_194_304u64),
                "targets" => (4, n, 100_000.0, 4_194_304u64),
                _ => (4, 1, 50.0, 32_768u64),
            };
            let mut model = json!({
                "type": "hoeffding_tree_regressor",
                "grace_period": grace,
                "max_slots": 16,
                "max_state_bytes": cap,
            });
            if dim == "history" {
                model["delta"] = json!(1e-2);
                model["tau"] = json!(0.25);
                model["grace_period"] = json!(20.0);
                model["max_depth"] = json!(1);
            }
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let c = ModelCase::new(s, lin).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("ftrl", "k") => ModelCase::new(fit(json!({"type": "ftrl"}), n, 1), lin),
        ("ftrl", "history") => ModelCase::new(fit(json!({"type": "ftrl"}), 8, 1), lin).warm(n),
        ("holt", "targets" | "history") => {
            let t = if dim == "targets" { n } else { 1 };
            let mut s = fit(json!({"type": "holt"}), 0, t);
            s.as_object_mut().expect("an object").remove("min_weight");
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("ew_cov", "k") => ModelCase::new(untargeted(json!({"type": "ew_cov"}), n, true), lin),
        ("ew_cov", "lags") => {
            let lags: Vec<usize> = (1..=n).collect();
            ModelCase::new(
                untargeted(
                    json!({"type": "ew_cov", "stats": ["mean", "cov"], "lags": lags}),
                    4,
                    true,
                ),
                lin,
            )
        }
        ("ew_cov", "history") => {
            ModelCase::new(untargeted(json!({"type": "ew_cov"}), 8, true), lin).warm(n)
        }
        ("pca", "k") => ModelCase::new(
            untargeted(json!({"type": "pca", "n_components": 2}), n, true),
            lin,
        ),
        ("pca", "components") => ModelCase::new(
            untargeted(json!({"type": "pca", "n_components": n}), 16, true),
            lin,
        ),
        ("pca", "history") => ModelCase::new(
            untargeted(json!({"type": "pca", "n_components": 2}), 8, true),
            lin,
        )
        .warm(n),
        ("ewm_moments", "window" | "history") => {
            let mut model = json!({
                "type": "ewm_moments",
                "terms": {"skew": {"x0": 3}, "kurt": {"x0": 4}, "ac": {"x1": 1, "x1@1": 1}},
                "kind": "standardized",
            });
            if dim == "window" {
                model["window_rows"] = json!(n);
            }
            let c = ModelCase::new(untargeted(model, 2, true), lin);
            match dim {
                "history" => c.warm(n),
                _ => c.warm(4 * n + 2_000).block(200),
            }
        }
        ("marginal", "k") => ModelCase::new(fit(json!({"type": "marginal"}), n, 1), lin),
        ("marginal", "targets") => ModelCase::new(fit(json!({"type": "marginal"}), 8, n), lin),
        ("marginal", "lags") => {
            let lags: Vec<usize> = (1..=n).collect();
            ModelCase::new(fit(json!({"type": "marginal", "lags": lags}), 4, 1), lin)
        }
        // `n` bins a feature, from `n - 1` edges spread over the features'
        // range.
        ("marginal", "bins") => {
            let edges: Vec<f64> = (1..n).map(|i| -1.0 + 2.0 * i as f64 / n as f64).collect();
            ModelCase::new(
                fit(
                    json!({"type": "marginal", "bin_edges": vec![edges; 4]}),
                    4,
                    1,
                ),
                lin,
            )
        }
        ("marginal", "history") => {
            ModelCase::new(fit(json!({"type": "marginal"}), 8, 1), lin).warm(n)
        }
        ("deco", "k") => ModelCase::new(untargeted(json!({"type": "deco"}), n, true), lin),
        // `n` blocks of four series each.
        ("deco", "blocks") => {
            let blocks: Vec<(String, Vec<String>)> = (0..n)
                .map(|b| {
                    (
                        format!("b{b}"),
                        (4 * b..4 * b + 4).map(|j| format!("x{j}")).collect(),
                    )
                })
                .collect();
            ModelCase::new(
                untargeted(json!({"type": "deco", "blocks": blocks}), 4 * n, true),
                lin,
            )
        }
        ("deco", "history") => {
            ModelCase::new(untargeted(json!({"type": "deco"}), 8, true), lin).warm(n)
        }
        // The kernel estimator's block, never closed here: the bank closes
        // it, so a model alone holds every row it is fed.
        ("rcov", "k") => {
            let mut s = untargeted(
                json!({"type": "rcov", "kind": "kernel", "block_rows": 2000}),
                n,
                false,
            );
            s["group"] = json!("g");
            s["group_close"] = json!("monotone");
            ModelCase::new(s, Shape::Blobs)
        }
        ("rcov", "block_rows") => {
            let mut s = untargeted(
                json!({"type": "rcov", "kind": "kernel", "block_rows": n}),
                4,
                false,
            );
            s["group"] = json!("g");
            s["group_close"] = json!("monotone");
            ModelCase::new(s, Shape::Blobs).warm(n).block(200)
        }
        ("rcov", "spot_k") => ModelCase::new(
            untargeted(json!({"type": "rcov", "spot_bandwidth": 1000.0}), n, false),
            lin,
        ),
        ("rcov", "spot_history") => ModelCase::new(
            untargeted(json!({"type": "rcov", "spot_bandwidth": 1000.0}), 4, false),
            lin,
        )
        .warm(n),
        ("hmm", "states") => ModelCase::new(
            untargeted(
                json!({"type": "hmm", "n_components": n, "precision_prior": 1.0}),
                4,
                true,
            ),
            Shape::Blobs,
        )
        .block(200),
        ("hmm", "k") => ModelCase::new(
            untargeted(
                json!({"type": "hmm", "n_components": 2, "precision_prior": 1.0, "covariance_type": "diag"}),
                n,
                true,
            ),
            Shape::Blobs,
        ),
        ("hmm", "history") => ModelCase::new(
            untargeted(
                json!({"type": "hmm", "n_components": 2, "precision_prior": 1.0}),
                4,
                true,
            ),
            Shape::Blobs,
        )
        .warm(n),
        ("kmeans", "clusters") => ModelCase::new(
            untargeted(json!({"type": "kmeans", "n_clusters": n}), 4, true),
            Shape::Blobs,
        ),
        ("kmeans", "k") => ModelCase::new(
            untargeted(json!({"type": "kmeans", "n_clusters": 4}), n, true),
            Shape::Blobs,
        ),
        ("gmm", "components") => ModelCase::new(
            untargeted(json!({"type": "gmm", "n_components": n}), 4, true),
            Shape::Blobs,
        ),
        ("gmm", "k") => ModelCase::new(
            untargeted(json!({"type": "gmm", "n_components": 2}), n, true),
            Shape::Blobs,
        ),
        ("gmm", "history") => ModelCase::new(
            untargeted(json!({"type": "gmm", "n_components": 2}), 2, true),
            Shape::Blobs,
        )
        .warm(n),
        ("kmeans", "history") => ModelCase::new(
            untargeted(json!({"type": "kmeans", "n_clusters": 8}), 4, true),
            Shape::Blobs,
        )
        .warm(n),
        // Uniform rows and a radius a sixth of their range a coordinate, so
        // the summaries fill to their cap (a smaller radius opens an outlier
        // a row, pruned before it grows).
        ("micro", "max_clusters") => ModelCase::new(
            untargeted(
                json!({"type": "micro", "eps": 0.3, "max_clusters": n}),
                4,
                true,
            ),
            Shape::Linear,
        ),
        ("micro", "history") => ModelCase::new(
            untargeted(json!({"type": "micro", "eps": 1.0}), 4, true),
            Shape::Blobs,
        )
        .warm(n),
        ("ew_class", "classes" | "k" | "k_diag" | "history") => {
            let (classes, k) = match dim {
                "classes" => (n, 8),
                "k" | "k_diag" => (3, n),
                _ => (3, 8),
            };
            let labels: Vec<String> = (0..classes).map(|c| c.to_string()).collect();
            let mut model = json!({"type": "ew_class", "classes": labels, "precision_prior": 1.0});
            if dim == "k_diag" {
                model["covariance_type"] = json!("diag");
            }
            let mut s = fit(model, k, 1);
            s.as_object_mut().expect("an object").remove("min_weight");
            let c = ModelCase::new(s, Shape::Classes(classes)).block(200);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("multinomial", "k" | "classes" | "history") => {
            let (classes, k) = match dim {
                "classes" => (n + 1, 8),
                "k" => (3, n),
                _ => (3, 8),
            };
            let labels: Vec<String> = (0..classes).map(|c| c.to_string()).collect();
            // A room of 1,500 rows. These classes are separated, so the
            // replay rarely passes and the start slides at the room until
            // the decay's plateau ends it, several half-lives after its last
            // try (5,500 to 10,500 rows on such streams): a warm-up of
            // 20,000 rows holds that at every size, so the block counts the
            // recursion alone.
            let cap = 8 * (k + 3) * 1_500;
            let model = json!({"type": "multinomial", "classes": labels, "max_state_bytes": cap});
            let c = ModelCase::new(fit(model, k, 1), Shape::Classes(classes)).block(200);
            if dim == "history" {
                c.warm(n)
            } else {
                c.warm(20_000)
            }
        }
        ("ordinal", "k" | "classes" | "history") => {
            let (classes, k) = match dim {
                "classes" => (n, 8),
                "k" => (3, n),
                _ => (3, 8),
            };
            let labels: Vec<String> = (0..classes).map(|c| c.to_string()).collect();
            // A room of 1,500 rows, so the start has run inside the warm-up
            // at every size and the block counts the recursion alone. With
            // many classes (32), whose one pass stays 0.4 to 0.8 of a
            // standard error from the batch fit, the replay does not pass by
            // the room; the start slides there until the decay's plateau,
            // which a half-life of 100 brings inside the warm-up.
            let cap = 8 * (k + 3) * 1_500;
            let model = json!({"type": "ordinal", "classes": labels, "max_state_bytes": cap});
            let mut spec = fit(model, k, 1);
            if dim == "classes" {
                spec["half_life"] = json!(100.0);
            }
            let c = ModelCase::new(spec, Shape::Classes(classes)).block(200);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("hoeffding_tree_classifier", "k" | "classes" | "history") => {
            let (classes, k, grace, cap) = match dim {
                "classes" => (n, 4, 100_000.0, 4_194_304u64),
                "k" => (3, n, 100_000.0, 4_194_304u64),
                _ => (3, 4, 50.0, 32_768u64),
            };
            let labels: Vec<String> = (0..classes).map(|c| c.to_string()).collect();
            let mut model = json!({
                "type": "hoeffding_tree_classifier",
                "classes": labels,
                "leaf_prediction": "naive_bayes",
                "grace_period": grace,
                "max_state_bytes": cap,
            });
            if dim == "history" {
                model["delta"] = json!(1e-2);
                model["tau"] = json!(0.25);
                model["grace_period"] = json!(20.0);
                model["max_depth"] = json!(1);
            }
            let mut s = fit(model, k, 1);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let c = ModelCase::new(s, Shape::Classes(classes)).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("amf_classifier" | "amf_regressor", "n_estimators" | "targets" | "history") => {
            let classify = kind == "amf_classifier";
            // A cap no tree reaches in the block for the sizes; a small one
            // every tree reaches during the warm-up for the history.
            let (trees, t, cap) = match dim {
                "n_estimators" => (n, 1, 67_108_864u64),
                "targets" => (4, n, 67_108_864u64),
                _ => (4, 1, 32_768u64),
            };
            let mut model = json!({
                "type": kind,
                "n_estimators": trees,
                "seed": 7,
                "max_state_bytes": cap,
            });
            if classify {
                model["classes"] = json!(["0", "1"]);
            }
            let mut s = fit(model, 4, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let shape = if classify { Shape::Classes(2) } else { lin };
            let c = ModelCase::new(s, shape).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c.warm(256)
            }
        }
        ("hat_classifier", "k" | "classes" | "history")
        | ("hat_regressor", "k" | "targets" | "history") => {
            let classify = kind == "hat_classifier";
            // A grace no leaf reaches in the block for the sizes, under a cap
            // that holds the root's observers at the largest; the history's
            // small cap the tree reaches in its warm-up, as the Hoeffding
            // trees' cells have it.
            let (k, wide, grace, cap) = match dim {
                "k" => (n, 1, 100_000.0, 4_194_304u64),
                "classes" | "targets" => (4, n, 100_000.0, 4_194_304u64),
                _ => (4, if classify { 3 } else { 1 }, 20.0, 32_768u64),
            };
            let mut model = json!({
                "type": kind,
                "grace_period": grace,
                "seed": 7,
                "max_state_bytes": cap,
            });
            if classify {
                let wide = if dim == "k" { 3 } else { wide };
                let labels: Vec<String> = (0..wide).map(|c| c.to_string()).collect();
                model["classes"] = json!(labels);
                model["leaf_prediction"] = json!("naive_bayes");
            } else {
                model["max_slots"] = json!(16);
            }
            if dim == "history" {
                model["delta"] = json!(1e-2);
                model["tau"] = json!(0.25);
                model["max_depth"] = json!(1);
            }
            let t = if classify { 1 } else { wide };
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let shape = if classify {
                let wide = if dim == "k" { 3 } else { wide };
                Shape::Classes(wide)
            } else {
                lin
            };
            let c = ModelCase::new(s, shape).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("sgt_classifier", "k" | "classes" | "history")
        | ("sgt_regressor", "k" | "targets" | "history") => {
            let classify = kind == "sgt_classifier";
            // A grace no leaf reaches in the block for the sizes, under a cap
            // that holds the roots' bins at the largest; the history's small
            // cap the trees reach in their warm-up.
            let (k, wide, grace, cap) = match dim {
                "k" => (n, if classify { 3 } else { 1 }, 100_000.0, 4_194_304u64),
                "classes" | "targets" => (4, n, 100_000.0, 4_194_304u64),
                _ if classify => (4, 3, 20.0, 49_152u64),
                _ => (4, 1, 20.0, 32_768u64),
            };
            let mut model = json!({
                "type": kind,
                "grace_period": grace,
                "max_state_bytes": cap,
            });
            if classify {
                let labels: Vec<String> = (0..wide).map(|c| c.to_string()).collect();
                model["classes"] = json!(labels);
            }
            if dim == "history" {
                model["delta"] = json!(1e-2);
                model["gamma"] = json!(0.1);
            }
            let t = if classify { 1 } else { wide };
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let shape = if classify { Shape::Classes(wide) } else { lin };
            let c = ModelCase::new(s, shape).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("arf_classifier", "k" | "classes" | "history")
        | ("arf_regressor", "k" | "targets" | "history") => {
            let classify = kind == "arf_classifier";
            // As the adaptive trees' cells, for a forest of three trees that
            // each observe every feature: a grace no leaf reaches in the
            // block for the sizes, the history's small cap the trees reach in
            // their warm-up.
            let (k, wide, grace, cap) = match dim {
                "k" => (n, 1, 100_000.0, 4_194_304u64),
                "classes" | "targets" => (4, n, 100_000.0, 4_194_304u64),
                _ => (4, if classify { 3 } else { 1 }, 20.0, 65_536u64),
            };
            let mut model = json!({
                "type": kind,
                "n_models": 3,
                "max_features": "all",
                "grace_period": grace,
                "seed": 7,
                "max_state_bytes": cap,
            });
            if classify {
                let wide = if dim == "k" { 3 } else { wide };
                let labels: Vec<String> = (0..wide).map(|c| c.to_string()).collect();
                model["classes"] = json!(labels);
                model["leaf_prediction"] = json!("naive_bayes");
            } else {
                model["max_slots"] = json!(16);
            }
            if dim == "history" {
                model["delta"] = json!(1e-2);
                model["tau"] = json!(0.25);
                model["max_depth"] = json!(1);
            }
            let t = if classify { 1 } else { wide };
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let shape = if classify {
                let wide = if dim == "k" { 3 } else { wide };
                Shape::Classes(wide)
            } else {
                lin
            };
            let c = ModelCase::new(s, shape).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        (
            "online_bagging_classifier" | "online_boosting_classifier",
            "k" | "classes" | "members" | "history",
        )
        | ("online_bagging_regressor", "k" | "targets" | "members" | "history") => {
            let classify = kind != "online_bagging_regressor";
            // As the forests' cells, for three trees under ADWIN that each
            // observe every feature: a grace no leaf reaches in the block for
            // the sizes, the history's small cap the trees reach in their
            // warm-up.
            let (k, wide, members, grace, cap) = match dim {
                "k" => (n, if classify { 3 } else { 1 }, 3, 100_000.0, 4_194_304u64),
                "classes" | "targets" => (4, n, 3, 100_000.0, 4_194_304u64),
                "members" => (4, if classify { 3 } else { 1 }, n, 100_000.0, 4_194_304u64),
                _ => (4, if classify { 3 } else { 1 }, 3, 20.0, 65_536u64),
            };
            let mut base = json!({
                "type": if classify { "hoeffding_tree_classifier" } else { "hoeffding_tree_regressor" },
                "grace_period": grace,
            });
            if classify {
                base["leaf_prediction"] = json!("naive_bayes");
            }
            if dim == "history" {
                base["delta"] = json!(1e-2);
                base["tau"] = json!(0.25);
                base["max_depth"] = json!(1);
            }
            let mut model = json!({
                "type": kind,
                "base": base,
                "n_models": members,
                "method": "adwin",
                "seed": 7,
                "max_state_bytes": cap,
            });
            if classify {
                let labels: Vec<String> = (0..wide).map(|c| c.to_string()).collect();
                model["classes"] = json!(labels);
            }
            let t = if classify { 1 } else { wide };
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let shape = if classify { Shape::Classes(wide) } else { lin };
            let c = ModelCase::new(s, shape).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("amrules", "k" | "targets" | "history") => {
            // An n_min no rule reaches in the block for the sizes, under a cap
            // that holds the default rules' bins at the largest; the
            // history's small cap the rules reach in their warm-up.
            let (k, t, n_min, cap) = match dim {
                "k" => (n, 1, 100_000.0, 4_194_304u64),
                "targets" => (4, n, 100_000.0, 4_194_304u64),
                _ => (4, 1, 20.0, 32_768u64),
            };
            let mut model = json!({
                "type": kind,
                "n_min": n_min,
                "max_state_bytes": cap,
            });
            if dim == "history" {
                // Two rules besides the default fill within the warm-up, so
                // the history cell reads a full rule set at both lengths.
                model["delta"] = json!(1e-2);
                model["max_rules"] = json!(2);
            }
            let mut s = fit(model, k, t);
            let obj = s.as_object_mut().expect("an object");
            obj.remove("half_life");
            obj.remove("min_weight");
            let c = ModelCase::new(s, lin).block(200);
            if dim == "history" {
                c.warm(n).block(2_000)
            } else {
                c
            }
        }
        ("bandit", "arms" | "k" | "history") => {
            let (arms, k) = match dim {
                "arms" => (n, 4),
                "k" => (3, n),
                _ => (3, 4),
            };
            let names_arm: Vec<String> = (0..arms).map(|a| format!("a{a}")).collect();
            let model = json!({
                "type": "bandit",
                "arms": names_arm,
                "policy": "linucb",
                "alpha": 1.0,
                "ridge": 1.0,
                "seed": 7,
            });
            let mut s = fit(model, k, 2);
            s["min_weight"] = json!(0.0);
            let c = ModelCase::new(s, Shape::Classes(arms)).block(200);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("half_space_trees", "n_trees" | "history") => {
            let n_trees = if dim == "n_trees" { n } else { 10 };
            let model = json!({
                "type": "half_space_trees",
                "n_trees": n_trees,
                "height": 6,
                "window_rows": 200,
                "seed": 7,
            });
            let s = untargeted(model, 4, false);
            let c = ModelCase::new(s, lin).block(200);
            if dim == "history" {
                c.warm(n)
            } else {
                c.warm(400)
            }
        }
        ("random_cut_forest", "n_trees" | "tree_size" | "history") => {
            let (n_trees, tree_size) = match dim {
                "n_trees" => (n, 64),
                "tree_size" => (8, n),
                _ => (8, 64),
            };
            let model = json!({
                "type": "random_cut_forest",
                "n_trees": n_trees,
                "tree_size": tree_size,
                "shingle_size": 1,
                "seed": 7,
            });
            let s = untargeted(model, 4, false);
            let c = ModelCase::new(s, lin).block(200);
            match dim {
                "history" => c.warm(n),
                "tree_size" => c.warm(2 * tree_size),
                _ => c.warm(256),
            }
        }
        ("seqtest", "targets" | "history") => {
            let t = if dim == "targets" { n } else { 1 };
            let s = json!({
                "name": "m",
                "model": {"type": "seqtest"},
                "targets": names("y", t),
                "features": [],
                "clock": "t",
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("corrchange", "k") => ModelCase::new(
            untargeted(
                json!({"type": "corrchange", "kind": "monitor", "window_rows": 500}),
                n,
                false,
            ),
            lin,
        ),
        ("corrchange", "window") => ModelCase::new(
            untargeted(
                json!({"type": "corrchange", "kind": "window", "window_rows": n,
                       "n_perm": 100, "permute_every_rows": 250}),
                4,
                false,
            ),
            lin,
        )
        .warm(2 * n + 2_000)
        .block(200),
        // A fixed threshold: no permutation drawn, the report alone.
        ("corrchange", "window_crit") => ModelCase::new(
            untargeted(
                json!({"type": "corrchange", "kind": "window", "window_rows": n, "crit": 1.0}),
                4,
                false,
            ),
            lin,
        )
        .warm(2 * n + 2_000)
        .block(200),
        ("corrchange", "history") => ModelCase::new(
            untargeted(
                json!({"type": "corrchange", "kind": "window", "window_rows": 100,
                       "n_perm": 100, "permute_every_rows": 250}),
                4,
                false,
            ),
            lin,
        )
        .warm(n),
        ("bocpd", "max_run") => ModelCase::new(
            untargeted(
                json!({"type": "bocpd", "prune_below": 0.0, "max_run": n}),
                4,
                false,
            ),
            Shape::Blobs,
        ),
        ("bocpd", "k") => ModelCase::new(
            untargeted(
                json!({"type": "bocpd", "prune_below": 0.0, "max_run": 50}),
                n,
                false,
            ),
            Shape::Blobs,
        ),
        ("bocpd", "k_full") => ModelCase::new(
            untargeted(
                json!({"type": "bocpd", "covariance_type": "full",
                       "degrees_of_freedom_prior": n as f64 + 2.0,
                       "prune_below": 0.0, "max_run": 50}),
                n,
                false,
            ),
            Shape::Blobs,
        )
        .block(200),
        // The prior from a fixed count of rows (`d + 2`), so the cell
        // measures the history's growth and not the prior the default
        // warm-up sets, whose live runs reach `max_run` later (PLAN 584
        // M16-6); either way `max_run` bounds them.
        ("bocpd", "history") => ModelCase::new(
            untargeted(
                json!({"type": "bocpd", "prune_below": 1e-6, "max_run": 200, "warm_rows": 6}),
                4,
                false,
            ),
            Shape::Blobs,
        )
        .warm(n),
        ("audit", "k" | "pairs" | "distinct_cap" | "history") => {
            let (k, pairs, cap) = match dim {
                "k" => (n, false, 256),
                "pairs" => (n, true, 256),
                "distinct_cap" => (4, false, n),
                _ => (4, false, 256),
            };
            let s = json!({
                "name": "m",
                "model": {"type": "audit", "pairs": pairs, "distinct_cap": cap},
                "features": names("x", k),
                "clock": "t",
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        ("hawkes", "nodes" | "decays" | "window" | "history") => {
            let (d, u) = match dim {
                "nodes" => (n, 2),
                "decays" => (1, n),
                _ => (2, 2),
            };
            let decays: Vec<f64> = (0..u).map(|i| 0.5 * 3f64.powi(i as i32)).collect();
            let mut model = json!({"type": "hawkes", "kernel_decays": decays});
            let half_life = if dim == "window" {
                model["window_events"] = json!(n);
                json!("inf")
            } else {
                json!(1000.0)
            };
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", d),
                "features": [],
                "clock": "t",
                "half_life": half_life,
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n),
                "window" => c.warm(4 * n + 2_000).block(200),
                _ => c,
            }
        }
        ("garch", "targets" | "truncation" | "history") => {
            let figarch = dim == "truncation";
            let mut model = json!({"type": "garch", "warm_rows": 50});
            if figarch {
                model = json!({"type": "garch", "vol": "figarch", "truncation": n});
            }
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
            });
            // a GARCH series a target: on returns with no conditional
            // variance a start waits, and the rows timed would be its buffer
            let c = ModelCase::new(s, Shape::Garch);
            // every start fitted, its refits included, before the rows timed
            match dim {
                "history" => c.warm(n.max(1000)),
                "truncation" => c.warm(9_000),
                _ => c.warm(1_000),
            }
        }
        ("dcc", "series" | "history") => {
            let s = json!({
                "name": "m",
                "model": {"type": "dcc", "margins": "none", "asymmetric": true, "warm_rows": 200},
                "targets": names("y", if dim == "series" { n } else { 2 }),
                "features": [],
                "half_life": "inf",
            });
            let c = ModelCase::new(s, Shape::Dcc(false));
            match dim {
                // the start, 200 rows, or twice or four times that where its
                // fit waited on its evidence, done before the rows timed
                "history" => c.warm(n.max(1000)),
                _ => c.warm(2_000),
            }
        }
        ("dynamic_factor", "series" | "history") => {
            let s = json!({
                "name": "m",
                "model": {"type": "dynamic_factor", "n_factors": 1},
                "targets": names("y", if dim == "series" { n } else { 4 }),
                "features": [],
                "half_life": 1000.0,
            });
            let c = ModelCase::new(s, Shape::Dcc(false));
            // The start, accepted on its correlated series, done before the
            // rows timed.
            match dim {
                "history" => c.warm(n.max(1000)),
                _ => c.warm(2_000),
            }
        }
        ("realized", "targets" | "window" | "lm_window" | "history") => {
            let mut model = json!({"type": "realized"});
            let mut half_life = json!(1000.0);
            match dim {
                "window" => {
                    model["window_rows"] = json!(n);
                    half_life = json!("inf");
                }
                "lm_window" => model["lm_window_rows"] = json!(n),
                _ => {}
            }
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
                "clock": "t",
                "half_life": half_life,
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n),
                "window" | "lm_window" => c.warm(2 * n + 1_000),
                _ => c,
            }
        }
        ("power_variation", "targets" | "bandwidth" | "window" | "history") => {
            let h = if dim == "bandwidth" { n } else { 10 };
            let mut model = json!({
                "type": "power_variation",
                "terms": [
                    {"name": "rv", "powers": [2.0]},
                    {"name": "bv", "powers": [1.0, 1.0], "normalize": true},
                    {"name": "lrv", "kernel": "parzen", "bandwidth": h, "center": true},
                ],
            });
            let mut half_life = json!(1000.0);
            if dim == "window" {
                model["window_rows"] = json!(n);
                half_life = json!("inf");
            }
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
                "clock": "t",
                "half_life": half_life,
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n),
                "window" => c.warm(2 * n + 1_000),
                _ => c.warm(1_000),
            }
        }
        ("tdigest", "targets" | "compression" | "history") => {
            // The smallest compression but where it is the dimension: its
            // buffer of 80 rows merges many times in each block, so a block
            // reads every fill of it.
            let compression = if dim == "compression" { n } else { 10 };
            let s = json!({
                "name": "m",
                "model": {"type": "tdigest", "compression": compression,
                          "quantiles": [0.05, 0.25, 0.95]},
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
            });
            let c = ModelCase::new(s, lin);
            match dim {
                // whole buffers of 80 rows, so both sizes save a buffer
                // filled alike
                "history" => c.warm(n.max(1000) / 80 * 80),
                // a block of two buffers' rows, so each reads every fill
                "compression" => c.warm(16 * n).block(16 * n),
                _ => c,
            }
        }
        ("ddsketch", "targets" | "window" | "history") => {
            let mut model = json!({"type": "ddsketch", "quantiles": [0.05, 0.25, 0.95]});
            if dim == "window" {
                model["window_rows"] = json!(n);
            }
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
            });
            let c = ModelCase::new(s, lin);
            match dim {
                "history" => c.warm(n.max(1000)),
                // a window filled before the block
                "window" => c.warm(2 * n),
                _ => c,
            }
        }
        // `n` quantile levels and `n` shortfall levels, read a target a row.
        ("dist_fit", "targets" | "levels" | "history") => {
            let levels: Vec<f64> = (1..=n).map(|i| i as f64 / (n + 1) as f64).collect();
            let model = if dim == "levels" {
                json!({"type": "dist_fit", "quantiles": levels, "es_levels": levels})
            } else {
                json!({"type": "dist_fit", "quantiles": [0.05, 0.5, 0.95], "es_levels": [0.05]})
            };
            let s = json!({
                "name": "m",
                "model": model,
                "targets": names("y", if dim == "targets" { n } else { 1 }),
                "features": [],
                "clock": "t",
                "half_life": 1000.0,
                "gap_cap": 100.0,
            });
            let c = ModelCase::new(s, lin);
            if dim == "history" { c.warm(n) } else { c }
        }
        _ => panic!("no model cell {id:?}"),
    }
}

fn built(id: &str, value: Value) -> Spec {
    let mut spec: Spec = serde_json::from_value(value).unwrap_or_else(|e| panic!("{id}: {e}"));
    spec.check().unwrap_or_else(|e| panic!("{id}: {e}"));
    spec
}

fn model_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let mut case = model_case(id, n);
    if let Some(at) = case.refit_at {
        case.warm = at
            .checked_sub(blocks * case.block + 100)
            .unwrap_or_else(|| {
                panic!("{id}: {n} rows too few for {blocks} blocks before the refit")
            });
    }
    let spec = built(id, case.spec);
    let mut models = rheon_polars::build_models(&spec).unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(models.len(), 1, "{id}: one instance");
    let (_, mut model) = models.pop().expect("one instance");
    let rows = Rows::generate(
        case.shape,
        spec.k(),
        spec.m(),
        case.warm + blocks * case.block,
        0,
        7,
    );
    let mut step = rheon_polars::rheon_core::Step::default();
    for i in 0..case.warm {
        let (x, y, d) = rows.row(i);
        model.step_into(x, y, d, 1.0, &mut step);
    }
    rayon::current_num_threads();
    ScaleRun {
        id,
        size: n,
        work: Work::Model {
            model: Box::new(model),
            step,
            rows,
            warm: case.warm,
        },
        block_rows: case.block,
        blocks,
        next: 0,
    }
}

// --- frames for the bank, the window core and the samplers -----------------------

/// `n` rows of `k` features and `t` targets as a frame, with the clock `t`
/// and, when `group_of` is given, the group `g` of each row, each group
/// keeping a clock of its own, a unit a row.
fn frame(
    k: usize,
    t: usize,
    n: usize,
    seed: u64,
    group_of: Option<&dyn Fn(usize) -> usize>,
) -> DataFrame {
    let rows = Rows::generate(Shape::Linear, k, t, n, 0, seed);
    let mut df = rows.frame(0, n);
    if let Some(group_of) = group_of {
        let mut clocks: HashMap<usize, f64> = HashMap::new();
        let (mut g, mut c) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let gi = group_of(i);
            let clock = clocks.entry(gi).or_insert(1_000.0);
            *clock += 1.0;
            g.push(gi as i64);
            c.push(*clock);
        }
        df.with_column(Column::new("g".into(), g))
            .expect("a column");
        df.with_column(Column::new("t".into(), c))
            .expect("a column");
    }
    df
}

/// Rows `from..from + n` of `df` as a frame of their own buffers, as a
/// stream's chunks arrive: a slice shares its parent's, so a state that
/// keeps a row of a slice would keep every row of the parent.
fn owned(df: &DataFrame, from: usize, n: usize) -> DataFrame {
    let part = df.slice(from as i64, n);
    let cols: Vec<Column> = part
        .columns()
        .iter()
        .map(|c| {
            let s = c.as_materialized_series().rechunk();
            let fresh: Series = match s.dtype() {
                DataType::Float64 => {
                    let v = s
                        .f64()
                        .expect("floats")
                        .cont_slice()
                        .expect("no nulls")
                        .to_vec();
                    Series::new(c.name().clone(), v)
                }
                DataType::Int64 => {
                    let v = s
                        .i64()
                        .expect("integers")
                        .cont_slice()
                        .expect("no nulls")
                        .to_vec();
                    Series::new(c.name().clone(), v)
                }
                other => panic!("no copy for {other:?}"),
            };
            fresh.with_name(c.name().clone()).into_column()
        })
        .collect();
    DataFrame::new_infer_height(cols).expect("columns of one length")
}

/// `frame`'s rows `[warm, warm + blocks·block)` cut into blocks.
fn blocks_of(df: &DataFrame, warm: usize, block: usize, blocks: usize) -> Vec<DataFrame> {
    (0..blocks)
        .map(|b| owned(df, warm + b * block, block))
        .collect()
}

/// `frame`'s first `warm` rows, as chunks of `chunk` rows.
fn chunks_of(df: &DataFrame, warm: usize, chunk: usize) -> Vec<DataFrame> {
    (0..warm)
        .step_by(chunk)
        .map(|from| owned(df, from, chunk.min(warm - from)))
        .collect()
}

fn bank_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let ewridge = |k: usize, t: usize| fit(json!({"type": "ewridge"}), k, t);
    let (dim, block) = (id.split_once('.').expect("bank.<dimension>").1, 1_000);
    let mut warm = 2_000;
    let mut chunk = block;
    let mut specs: Vec<Value> = vec![ewridge(4, 1)];
    let mut group_of: Option<Box<dyn Fn(usize) -> usize>> = None;
    let (mut k, mut t) = (4, 1);
    match dim {
        // Every group seen in the warm-up, then a block that touches the
        // first 50 alone: a row's work must not grow with the groups behind
        // it.
        "groups_seen" => {
            specs[0]["group"] = json!("g");
            warm = 10 * n;
            group_of = Some(Box::new(move |i| if i < 10 * n { i % n } else { i % 50 }));
        }
        // Every group seen twice in the warm-up, then calls of four rows,
        // each call one group's, the first 50 in turn.
        "groups_seen_per_call" => {
            specs[0]["group"] = json!("g");
            warm = 2 * n;
            chunk = 4;
            group_of = Some(Box::new(move |i| {
                if i < 2 * n {
                    i % n
                } else {
                    ((i - 2 * n) / 4) % 50
                }
            }));
        }
        "specs" | "specs_wide" | "specs_per_call" | "specs_per_call_wide" => {
            specs = (0..n)
                .map(|s| {
                    let mut v = ewridge(4, 1);
                    v["name"] = json!(format!("m{s}"));
                    v
                })
                .collect();
            if dim.starts_with("specs_per_call") {
                chunk = 4;
            }
        }
        // Spec `s` reads features `x{4s}..x{4s+3}` and target `y{s}`.
        "specs_distinct" | "specs_distinct_wide" => {
            (k, t) = (4 * n, n);
            specs = (0..n)
                .map(|s| {
                    let mut v = ewridge(4, 1);
                    v["name"] = json!(format!("m{s}"));
                    v["features"] = json!(
                        (4 * s..4 * s + 4)
                            .map(|j| format!("x{j}"))
                            .collect::<Vec<_>>()
                    );
                    v["targets"] = json!([format!("y{s}")]);
                    v
                })
                .collect();
        }
        // `n` copies of a mix of five kinds over the same four features.
        "specs_mixed" => {
            let four = |model: Value, decays: bool| untargeted(model, 4, decays);
            specs = (0..n)
                .flat_map(|c| {
                    let mix = [
                        fit(json!({"type": "ewridge"}), 4, 1),
                        fit(json!({"type": "huber"}), 4, 1),
                        four(json!({"type": "ew_cov"}), true),
                        four(json!({"type": "kmeans", "n_clusters": 4}), true),
                        four(
                            json!({"type": "bocpd", "prune_below": 1e-6, "max_run": 50}),
                            false,
                        ),
                    ];
                    mix.into_iter().enumerate().map(move |(i, mut v)| {
                        v["name"] = json!(format!("m{c}_{i}"));
                        v
                    })
                })
                .collect();
        }
        "k" => {
            k = n;
            specs = vec![ewridge(n, 1)];
        }
        "targets" => {
            t = n;
            specs = vec![ewridge(4, n)];
        }
        // The same rows in calls of `n` rows each: a block is 4,096 rows at
        // either size.
        "chunk_rows" | "chunk_rows_long" => chunk = n,
        "history" => warm = n,
        "embargo" => specs[0]["embargo"] = json!(n as f64),
        "label_clock" => specs[0]["label_clock"] = json!("avail"),
        "formula_window" => {
            specs[0]["targets"] = json!([{
                "name": "fwd",
                "formula": ["rewm_mean", ["col", "y0"], {"half_life": 1000.0, "window_size": n as f64}],
            }]);
            specs[0]["embargo"] = json!(n as f64);
            warm = 2_000 + 2 * n;
        }
        "ljung_box_lags" => {
            specs[0]["emit_specification"] = json!(true);
            specs[0]["ljung_box_lags"] = json!(n);
        }
        "robust_se_lags" => {
            specs[0]["emit_robust_se"] = json!(true);
            specs[0]["robust_se_lags"] = json!(n);
        }
        "resid_quantiles" => {
            let q: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
            specs[0]["resid_quantiles"] = json!(q);
        }
        other => panic!("no bank cell {other:?}"),
    }
    let block = if dim == "chunk_rows" {
        4_096
    } else if dim == "chunk_rows_long" {
        8_192
    } else if chunk == 4 {
        1_024
    } else {
        block
    };
    let specs: Vec<Spec> = specs.into_iter().map(|v| built(id, v)).collect();
    let mut bank = Bank::new(specs).unwrap_or_else(|e| panic!("{id}: {e}"));
    rheon_polars::pool().unwrap_or_else(|e| panic!("{id}: {e}"));
    bank.set_threads(Some(1))
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    let mut df = frame(k, t, warm + blocks * block, 7, group_of.as_deref());
    if dim == "label_clock" {
        // The label times: the clock plus `(i·7919) mod 2n` clock units.
        let avail: Vec<f64> = df
            .column("t")
            .and_then(|c| c.f64().cloned())
            .unwrap_or_else(|e| panic!("{id}: {e}"))
            .into_no_null_iter()
            .enumerate()
            .map(|(i, t)| t + ((i * 7919) % (2 * n)) as f64)
            .collect();
        df.with_column(Column::new("avail".into(), avail))
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    for part in chunks_of(&df, warm, 4_096) {
        bank.fit_predict(&part)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    // Each block fed as calls of `chunk` rows (all of it in one call but
    // for the `bank.chunk_rows` cells).
    let frames = blocks_of(&df, warm, block, blocks)
        .into_iter()
        .map(|f| {
            (0..block / chunk)
                .map(|c| owned(&f, c * chunk, chunk))
                .collect()
        })
        .collect();
    ScaleRun {
        id,
        size: n,
        work: Work::Bank {
            bank: Box::new(bank),
            frames,
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

fn windows_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let dim = id.split_once('.').expect("windows.<dimension>").1;
    let mut block = 1_000;
    let sum = |col: &str| json!(["ewm_sum", ["col", col], {"half_life": 1000.0}]);
    let windowed =
        |op: &str| json!([op, ["col", "x0"], {"half_life": 1000.0, "window_size": n as f64}]);
    let mut warm = 2_000;
    let mut k = 1;
    let mut group_of: Option<Box<dyn Fn(usize) -> usize>> = None;
    let formulas: Vec<Value> = match dim {
        "groups" => {
            warm = 2 * n;
            group_of = Some(Box::new(move |i| i % n));
            vec![sum("x0")]
        }
        // Every group twice in the warm-up, then a row of the first group
        // at a later stamp, then blocks of the first 50. Each group has its
        // own clock, so the warm-up's second pass leaves a row of every group
        // pending at the stream's last stamp, and the first row at a later
        // stamp resolves and emits all of them (the groups seen, each a row
        // held, an output of its own): a cost of the rows held, not of a
        // block's groups, which the warm-up's last row pays in the setup
        // where the measured block would.
        "groups_seen" => {
            warm = 2 * n + 1;
            group_of = Some(Box::new(move |i| if i < 2 * n { i % n } else { i % 50 }));
            vec![sum("x0")]
        }
        // Passes over all `n` groups, a group's clock a step a pass, so a
        // pass is `n` rows at one stamp: each is held until the next pass's
        // first row, which resolves and emits all `n` of them. A block is a
        // pass; the warm-up's second pass leaves the first block `n` rows to
        // resolve, as every later block leaves the next.
        "rows_held" => {
            warm = 2 * n;
            block = n;
            group_of = Some(Box::new(move |i| i % n));
            vec![sum("x0")]
        }
        // `n` kernels: one operator each, at `n` half-lives.
        "kernels" => (0..n)
            .map(|i| json!(["ewm_sum", ["col", "x0"], {"half_life": 100.0 * (i + 1) as f64}]))
            .collect(),
        // `n` operators on one kernel, one a column.
        "operators" => {
            k = n;
            (0..n).map(|j| sum(&format!("x{j}"))).collect()
        }
        "window_mean" => {
            warm = 2 * n;
            vec![windowed("ewm_mean")]
        }
        "window_var" => {
            warm = 2 * n;
            vec![windowed("ewm_var")]
        }
        "window_quantile" => {
            warm = 2 * n;
            vec![
                json!(["ewm_quantile", ["col", "x0"], {"half_life": 1000.0, "window_size": n as f64, "quantile": 0.5}]),
            ]
        }
        "forward" => {
            warm = 2 * n;
            vec![windowed("rewm_mean")]
        }
        "history" => {
            warm = n;
            vec![sum("x0")]
        }
        other => panic!("no windows cell {other:?}"),
    };
    let mut config = json!({
        "formulas": formulas
            .into_iter()
            .enumerate()
            .map(|(i, tree)| json!({"name": format!("w{i}"), "tree": tree}))
            .collect::<Vec<_>>(),
        "clock": "t",
        "gap_cap": 100.0,
    });
    if group_of.is_some() {
        config["group"] = json!("g");
        config["gap_cap"] = json!(1e12);
    }
    let config: WindowsConfig =
        serde_json::from_value(config).unwrap_or_else(|e| panic!("{id}: {e}"));
    let df = frame(k, 0, warm + blocks * block, 7, group_of.as_deref());
    let mut run = WindowsRun::new(config, df.schema()).unwrap_or_else(|e| panic!("{id}: {e}"));
    // The warm-up in chunks of the block's size, as a stream arrives: a
    // chunk's scratch is sized to the chunk, whatever the stream's length.
    for part in chunks_of(&df, warm, block) {
        run.feed(&part, None)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    ScaleRun {
        id,
        size: n,
        work: Work::Windows {
            run: Box::new(run),
            frames: blocks_of(&df, warm, block, blocks),
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

fn refresh_cols(grouped: bool) -> RefreshCols<'static> {
    RefreshCols {
        series: "series",
        clock: "t",
        value: "v",
        group: grouped.then_some("g"),
        keep: &[],
    }
}

/// Ticks of `m` series in turn, a clock unit apart, each a random value;
/// over `groups` groups (0: none), tick `i` is group `(i / m) % groups`'s.
fn ticks(m: usize, n: usize, groups: usize, from: usize) -> DataFrame {
    let mut g = Lcg(5 + from as u64);
    let series: Vec<String> = (from..from + n).map(|i| format!("s{}", i % m)).collect();
    let t: Vec<f64> = (from..from + n)
        .map(|i| match groups {
            0 => i as f64,
            gs => ((i / m) / gs * m + i % m) as f64,
        })
        .collect();
    let v: Vec<f64> = (0..n).map(|_| g.signed()).collect();
    let mut cols = vec![
        Column::new("series".into(), series),
        Column::new("t".into(), t),
        Column::new("v".into(), v),
    ];
    if groups > 0 {
        let gc: Vec<i64> = (from..from + n)
            .map(|i| ((i / m) % groups) as i64)
            .collect();
        cols.push(Column::new("g".into(), gc));
    }
    DataFrame::new_infer_height(cols).expect("columns of one length")
}

fn refresh_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let dim = id.split_once('.').expect("refresh.<dimension>").1;
    let block = 1_000;
    let (m, groups, pairs, warm) = match dim {
        "series" => (n, 0, false, 2_000),
        "pairs" => (n, 0, true, 2_000),
        "groups" | "age_groups" => (4, n, false, 8 * n),
        "history" | "age_history" => (4, 0, false, n),
        other => panic!("no refresh cell {other:?}"),
    };
    let names: Vec<String> = (0..m).map(|i| format!("s{i}")).collect();
    let mut rt = RefreshTime::new(names, pairs)
        .unwrap_or_else(|e| panic!("{id}: {e}"))
        .with_age(dim.starts_with("age_"));
    let cols = refresh_cols(groups > 0);
    rt.feed(&ticks(m, warm, groups, 0), &cols)
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    let frames = (0..blocks)
        .map(|b| ticks(m, block, groups, warm + b * block))
        .collect();
    ScaleRun {
        id,
        size: n,
        work: Work::Refresh {
            rt: Box::new(rt),
            frames,
            grouped: groups > 0,
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

/// Trades over `groups` groups in turn (0: none), a clock unit apart: a
/// price and a size, rows `from..from + n`.
fn trades(n: usize, groups: usize, from: usize) -> DataFrame {
    let mut g = Lcg(13 + from as u64);
    let rows = from..from + n;
    let mut cols = vec![
        Column::new(
            "t".into(),
            rows.clone().map(|i| i as i64).collect::<Vec<_>>(),
        ),
        Column::new(
            "p".into(),
            (0..n).map(|_| 100.0 + g.signed()).collect::<Vec<_>>(),
        ),
        Column::new(
            "q".into(),
            (0..n).map(|_| 1.0 + g.signed().abs()).collect::<Vec<_>>(),
        ),
    ];
    if groups > 0 {
        cols.push(Column::new(
            "g".into(),
            rows.map(|i| (i % groups) as i64).collect::<Vec<_>>(),
        ));
    }
    DataFrame::new_infer_height(cols).expect("columns of one length")
}

/// Volume bars of OHLC and a float sum, over `n` groups (`bars.groups`) or
/// after `n` rows (`bars.history`).
fn bars_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let dim = id.split_once('.').expect("bars.<dimension>").1;
    let block = 1_000;
    let (groups, warm) = match dim {
        "groups" => (n, 8 * n),
        "history" => (0, n),
        other => panic!("no bars cell {other:?}"),
    };
    let agg = |kind, column: Option<&str>, name: &str| AggSpec {
        kind,
        column: column.map(str::to_string),
        name: name.into(),
    };
    let cfg = BarsConfig {
        kind: rheon_polars::rheon_core::bars::BarKind::Sum,
        clock: "t".into(),
        threshold: BarThreshold::Value(50.0),
        quantity: Some("q".into()),
        group: (groups > 0).then(|| "g".into()),
        weight: None,
        session: None,
        gap_cap: None,
        max_span: None,
        restart_after_step_back: None,
        on_step_back: None,
        keep_partial: true,
        monotone: false,
        max_state_bytes: 256 * 1024,
        max_total_bytes: 1 << 30,
        aggregates: vec![
            agg(AggKind::First, Some("p"), "open"),
            agg(AggKind::Max, Some("p"), "high"),
            agg(AggKind::Min, Some("p"), "low"),
            agg(AggKind::Last, Some("p"), "close"),
            agg(AggKind::Sum, Some("q"), "volume"),
        ],
        call: Default::default(),
    };
    let first = trades(warm, groups, 0);
    let mut bars = Bars::new(cfg, first.schema()).unwrap_or_else(|e| panic!("{id}: {e}"));
    bars.feed(&first, None)
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    let frames = (0..blocks)
        .map(|b| trades(block, groups, warm + b * block))
        .collect();
    ScaleRun {
        id,
        size: n,
        work: Work::Bars {
            bars: Box::new(bars),
            frames,
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

/// One input's rows: over `groups` groups in turn, a clock unit apart, a
/// float `x` null every third row and a text `s` null every other.
fn merge_rows(n: usize, groups: usize, from: usize) -> DataFrame {
    let mut g = Lcg(9 + from as u64);
    let rows = from..from + n;
    df!(
        "t" => rows.clone().map(|i| i as f64).collect::<Vec<_>>(),
        "g" => rows.clone().map(|i| (i % groups) as i64).collect::<Vec<_>>(),
        "x" => rows.clone().map(|i| (i % 3 != 0).then(|| g.signed())).collect::<Vec<_>>(),
        "s" => rows.map(|i| (i % 2 == 0).then(|| format!("v{}", i % 7))).collect::<Vec<_>>(),
    )
    .expect("columns of one length")
}

/// One block of a merge: its input's chunk pushed and every row pulled, up
/// to the merge's call for the next chunk.
fn merge_block(m: &mut Merge, chunk: DataFrame) -> f64 {
    m.push(0, chunk).unwrap_or_else(|e| panic!("{e}"));
    let mut rows = 0;
    loop {
        let (out, want) = m.pull(None, false).unwrap_or_else(|e| panic!("{e}"));
        rows += out.height();
        if want.is_some() {
            return rows as f64;
        }
    }
}

fn merge_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let dim = id.split_once('.').expect("merge.<dimension>").1;
    let block = 1_000;
    let (groups, warm) = match dim {
        "carry_groups" => (n, 8 * n),
        "carry_history" => (16, n),
        other => panic!("no merge cell {other:?}"),
    };
    let first = merge_rows(warm, groups, 0);
    let cfg = MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: Some("g".into()),
        restart: None,
        restart_text: None,
        carry: vec!["x".into(), "s".into()],
        skip_step_back: false,
        monotone: false,
        close: Default::default(),
    };
    let mut merge = Merge::new(
        vec!["in".into()],
        vec![first.schema().as_ref().clone()],
        cfg,
    )
    .unwrap_or_else(|e| panic!("{id}: {e}"));
    // Asked for its first chunk, then fed the warm-up.
    let _ = merge.pull(None, false);
    merge_block(&mut merge, first);
    let frames = (0..blocks)
        .map(|b| merge_rows(block, groups, warm + b * block))
        .collect();
    ScaleRun {
        id,
        size: n,
        work: Work::Merge {
            merge: Box::new(merge),
            frames,
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

fn gbdt_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    use rheon_polars::gbdt::{Kind, Layout, Sampler};
    let dim = id.split_once('.').expect("gbdt.<dimension>").1;
    let block = 1_000;
    let (sample, warm) = match dim {
        "history" => (1_000, n),
        "sample" => (n, 2 * n),
        other => panic!("no gbdt cell {other:?}"),
    };
    let k = 4;
    let layout = Layout {
        names: names("x", k),
        kinds: vec![Kind::Float; k],
        label: "y0".to_owned(),
        weight: None,
        margin: None,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let mut sampler = Sampler::new(vec![Kind::Float; k], sample, 7, false);
    let df = frame(k, 1, warm + blocks * block, 7, None)
        .select(names("x", k).into_iter().chain(["y0".to_owned()]))
        .expect("the columns");
    for part in chunks_of(&df, warm, block) {
        sampler
            .push_frame(&part, &layout, &pool)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    ScaleRun {
        id,
        size: n,
        work: Work::Gbdt {
            sampler: Box::new(sampler),
            layout,
            pool,
            frames: blocks_of(&df, warm, block, blocks),
        },
        block_rows: block,
        blocks,
        next: 0,
    }
}

fn runner_setup(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    let dim = id.split_once('.').expect("runner.<dimension>").1;
    let (specs, rows, call) = match dim {
        "rows" => (1, n, 1_024),
        "specs" => (n, 4_096, 1_024),
        "specs_per_call" => (n, 512, 16),
        other => panic!("no runner cell {other:?}"),
    };
    let specs: Vec<Spec> = (0..specs)
        .map(|s| {
            let mut v = fit(json!({"type": "ewridge"}), 4, 1);
            v["name"] = json!(format!("m{s}"));
            built(id, v)
        })
        .collect();
    let mut bank = Bank::new(specs).unwrap_or_else(|e| panic!("{id}: {e}"));
    rheon_polars::pool().unwrap_or_else(|e| panic!("{id}: {e}"));
    bank.set_threads(Some(1))
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    let warm = 2_048;
    let df = frame(4, 1, warm + blocks * rows, 7, None);
    for part in chunks_of(&df, warm, 1_024) {
        bank.fit_predict(&part)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    let frames = blocks_of(&df, warm, rows, blocks)
        .into_iter()
        .map(|f| {
            (0..rows.div_ceil(call))
                .map(|c| owned(&f, c * call, call.min(rows - c * call)))
                .collect()
        })
        .collect();
    ScaleRun {
        id,
        size: n,
        work: Work::Runner {
            bank: Box::new(bank),
            frames,
            schema: df.schema().as_ref().clone(),
        },
        block_rows: rows,
        blocks,
        next: 0,
    }
}

/// A cell's workload at size `n`, warmed up, with `blocks` blocks to run.
pub fn scale_setup_blocks(id: &'static str, n: usize, blocks: usize) -> ScaleRun {
    match id.split_once('.').expect("<surface>.<dimension>").0 {
        "bank" => bank_setup(id, n, blocks),
        "runner" => runner_setup(id, n, blocks),
        "windows" => windows_setup(id, n, blocks),
        "refresh" => refresh_setup(id, n, blocks),
        "merge" => merge_setup(id, n, blocks),
        "bars" => bars_setup(id, n, blocks),
        "gbdt" => gbdt_setup(id, n, blocks),
        _ => model_setup(id, n, blocks),
    }
}

/// The bench's setup: `"<cell>:small"` or `"<cell>:large"`, one block.
pub fn scale_setup(arg: &str) -> ScaleRun {
    let (id, which) = arg.split_once(':').expect("<cell>:small or <cell>:large");
    let c = cell_of(id);
    let n = match which {
        "small" => c.small,
        "large" => c.large(),
        other => panic!("{other:?}: small or large"),
    };
    scale_setup_blocks(c.id, n, 1)
}

#[cfg(test)]
mod case_tests;
