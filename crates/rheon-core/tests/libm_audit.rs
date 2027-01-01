//! Audit table for every production `libm::` call in `rheon-core` and
//! `rheon-polars` (see `docs/TESTING.md#the-math-librarys-last-bits`).
//!
//! Each production file that calls the pure-Rust `libm` crate must appear in
//! [`AUDIT`] with its exact sorted set of `libm::*` functions and its case
//! under the four-case rule:
//!
//! 1. **Discrete outcome** — a comparison at rounding decides a discrete
//!    branch (optimizer stop, model-order tie, split test, drift/jump alarm,
//!    integer `ceil()` ring size).
//! 2. **Accumulates with rows** — a last-bit difference compounds across rows
//!    through a running phase or recursive nonlinear/Fisher state.
//! 3. **Bytes compared** — values are compared byte for byte across platforms
//!    (held Arrow window bytes or deterministic PRNG draws).
//! 4. **No platform counterpart** — Rust's `f64` has no equivalent (`erf`,
//!    `erfc`, `tgamma`, `frexp`, `scalbn`, or special functions built on them).
//!
//! Setup-only calls that execute once at construction/cache fill (`CostsNothingSetup`)
//! cost nothing on the per-row path. Files without a case that are still on
//! `libm` while awaiting macOS fixture regeneration or active-branch merge are
//! explicitly marked so no new `libm::` call can enter unreviewed.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    /// A rounding comparison decides a discrete outcome (Case 1).
    DiscreteOutcome,
    /// A last-bit difference accumulates across rows (Case 2).
    AccumulatesWithRows,
    /// Bytes are compared across platforms (Case 3).
    BytesCompared,
    /// No platform counterpart on Rust `f64` (Case 4).
    NoPlatformCounterpart,
    /// Called only once at plan/cache construction, zero per-row cost.
    CostsNothingSetup,
    /// No four-case reason; queued to move to platform `f64::*` once the
    /// committed `macos-aarch64` state fixtures that exercise it can be
    /// refreshed on `macos-aarch64`.
    PendingPlatformMoveMacOsFixtures,
    /// In an overlapping active branch; left untouched until merge.
    DeferredOverlap,
}

impl Case {
    fn requires_module_doc(self) -> bool {
        matches!(
            self,
            Self::DiscreteOutcome
                | Self::AccumulatesWithRows
                | Self::BytesCompared
                | Self::NoPlatformCounterpart
                | Self::CostsNothingSetup
        )
    }

    /// Keywords acceptable in the module's `//!` doc as naming this case.
    fn doc_keywords(self) -> &'static [&'static str] {
        match self {
            Self::DiscreteOutcome => &[
                "discrete",
                "optimizer",
                "split",
                "alarm",
                "tie",
                "threshold",
                "stopping",
                "ceil",
                "verdict",
                "jump flag",
                "order",
            ],
            Self::AccumulatesWithRows => &["accumulate", "accumulat", "recursive", "across rows"],
            Self::BytesCompared => &["byte for byte", "bit-identical", "arrow", "bytes"],
            Self::NoPlatformCounterpart => &["no platform counterpart", "special function"],
            Self::CostsNothingSetup => &["costing nothing", "never per row", "costs nothing"],
            Self::PendingPlatformMoveMacOsFixtures | Self::DeferredOverlap => &[],
        }
    }
}

struct Entry {
    path: &'static str,
    case: Case,
    fns: &'static [&'static str],
    note: &'static str,
}

/// Complete registry of production files calling `libm::`, sorted by path.
const AUDIT: &[Entry] = &[
    Entry {
        path: "rheon-core/src/amf.rs",
        case: Case::AccumulatesWithRows,
        fns: &["exp", "log1p"],
        note: "AMF Context Tree Weighting log_weight_tree and stopping probabilities accumulate recursively across rows",
    },
    Entry {
        path: "rheon-core/src/amf/classifier.rs",
        case: Case::AccumulatesWithRows,
        fns: &["log"],
        note: "AMF classifier prequential log-loss accumulates into node CTW log_weight across rows",
    },
    Entry {
        path: "rheon-core/src/amrules.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "AMRules Hoeffding expansion bound and Cantelli anomaly score decide discrete rule expansions and skips",
    },
    Entry {
        path: "rheon-core/src/ar.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "BIC/HQIC lag-order selection chooses discrete lag order p",
    },
    Entry {
        path: "rheon-core/src/arf.rs",
        case: Case::DiscreteOutcome,
        fns: &["log2"],
        note: "ArfMaxFeatures::Log2 computes discrete feature subspace count m",
    },
    Entry {
        path: "rheon-core/src/arf/classifier.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log2"],
        note: "ARF classifier Hoeffding bound and info-gain split tests decide discrete tree structure",
    },
    Entry {
        path: "rheon-core/src/arf/regressor.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "ARF regressor FIMT-DD Hoeffding bound decides discrete tree splits",
    },
    Entry {
        path: "rheon-core/src/audit/hll.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "linear-counting threshold lc <= THRESHOLDS[p] selects discrete estimator branch",
    },
    Entry {
        path: "rheon-core/src/bocpd/start.rs",
        case: Case::DiscreteOutcome,
        fns: &["expm1"],
        note: "the limit past which a first row's value is left out of the prior, for the stream's life",
    },
    Entry {
        path: "rheon-core/src/boundary.rs",
        case: Case::DiscreteOutcome,
        fns: &["cos", "erfc", "exp", "log"],
        note: "mixture boundary inversion and Chebyshev evaluation decide discrete sequential alarm threshold",
    },
    Entry {
        path: "rheon-core/src/breaks/pit.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["copysign", "erfc", "exp", "log", "log1p", "sqrt"],
        note: "chi-square probability integral transform (Temme uniform expansion and log-tail normal quantile), special functions with no platform counterpart",
    },
    Entry {
        path: "rheon-core/src/breaks/read.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["erfc", "exp", "log", "log1p", "pow"],
        note: "the breaks' reads under a horizon: chi2's closed-form tails, Hill's t transform and the F tail, special functions with no platform counterpart",
    },
    Entry {
        path: "rheon-core/src/clock.rs",
        case: Case::BytesCompared,
        fns: &["exp2", "pow"],
        note: "Decay::portable_factor only: for values serialized verbatim in held Arrow bytes (bytes compared), and for tdigest_model's and isotonic's decay factors, weights that decide discrete merges at the rounding (named in those modules' docs)",
    },
    Entry {
        path: "rheon-core/src/cluster/gmm.rs",
        case: Case::DeferredOverlap,
        fns: &["log"],
        note: "BIC penalty (Case 1 discrete component count); deferred for active gmm branch",
    },
    Entry {
        path: "rheon-core/src/conformal_variants.rs",
        case: Case::DiscreteOutcome,
        fns: &["log2"],
        note: "Decay::Lam -> half-life feeds ceil() discrete integer default ring length",
    },
    Entry {
        path: "rheon-core/src/corrchange.rs",
        case: Case::DiscreteOutcome,
        fns: &["atanh"],
        note: "Fisher-z statistic compared against critical threshold for discrete change alarm",
    },
    Entry {
        path: "rheon-core/src/corrchange/crit_table.rs",
        case: Case::DiscreteOutcome,
        fns: &["log", "sqrt"],
        note: "critical-value table interpolation decides discrete correlation-change alarm",
    },
    Entry {
        path: "rheon-core/src/dcc.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "log-likelihood shared with Fisher-scoring start optimizer and grid argmax",
    },
    Entry {
        path: "rheon-core/src/dcc/mat.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "log-determinant inside dcc::fit Fisher-scoring optimizer stop",
    },
    Entry {
        path: "rheon-core/src/ddsketch.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "Bernoulli-KL divergence decides discrete band-bounded bucket collapse threshold",
    },
    Entry {
        path: "rheon-core/src/deco/level.rs",
        case: Case::CostsNothingSetup,
        fns: &["exp", "log1p"],
        note: "Nodes::new runs once per column count n (cached), 0% per-row cost",
    },
    Entry {
        path: "rheon-core/src/dependence/mi.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["log"],
        note: "read-only MI sum; move to f64::ln when macos-aarch64 fixtures and golden check_bits refresh",
    },
    Entry {
        path: "rheon-core/src/dist_fit.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "hypot", "log"],
        note: "start optimizer stop (Case 1) + recursive Fisher state accumulation (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/fit4.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "sqrt"],
        note: "four-parameter start optimizer stop (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/gamma.rs",
        case: Case::DiscreteOutcome,
        fns: &["ceil", "exp", "expm1", "log", "log1p", "sqrt"],
        note: "Gamma MLE shape solver, density, and lattice start/Fisher steps (Case 1 + Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/ged.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "pow"],
        note: "GED density/scores for start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/ged/fit.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "pow"],
        note: "GED fit start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/johnson_su.rs",
        case: Case::DiscreteOutcome,
        fns: &[
            "asinh", "ceil", "cosh", "exp", "expm1", "log", "log1p", "sinh", "sqrt",
        ],
        note: "Johnson SU density/scores for start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/lattice.rs",
        case: Case::DiscreteOutcome,
        fns: &["ceil", "exp", "log", "sqrt"],
        note: "lattice interval likelihood start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/lognormal.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "sqrt"],
        note: "lognormal density/scores and lattice start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/nig.rs",
        case: Case::DiscreteOutcome,
        fns: &[
            "acosh", "asinh", "ceil", "cos", "cosh", "exp", "hypot", "log", "log1p", "sinh", "sqrt",
        ],
        note: "NIG density/scores for start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/skew_t.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log1p"],
        note: "skew-t density/scores for start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/skewt_fit.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log1p"],
        note: "skew-t fit start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/start.rs",
        case: Case::DiscreteOutcome,
        fns: &["ceil"],
        note: "discrete start-buffer size and optimizer start verdicts",
    },
    Entry {
        path: "rheon-core/src/dist_fit/student_t.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log1p"],
        note: "Student-t density/scores for start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/t_fit.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log"],
        note: "Student-t fit start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/dist_fit/weibull.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "expm1", "log", "log1p", "sqrt"],
        note: "Weibull density/scores and start optimizer (Case 1) + recursive Fisher state (Case 2)",
    },
    Entry {
        path: "rheon-core/src/drift/adwin.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "ADWIN's bound term d = ln(2 ln(width) / delta) decides each cut, and a cut changes the window for good",
    },
    Entry {
        path: "rheon-core/src/drift/calibrate.rs",
        case: Case::CostsNothingSetup,
        fns: &[
            "ceil", "erf", "erfc", "exp", "expm1", "log", "log1p", "sqrt",
        ],
        note: "calibrates detector thresholds and KSWIN window sizes from false_alarm_rate once at construction, never per row",
    },
    Entry {
        path: "rheon-core/src/dynamic_factor/filter.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "the start's EM stopping rule and its test read the log-density",
    },
    Entry {
        path: "rheon-core/src/dynamic_factor/lin.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "the log-determinant in the density the start's test reads",
    },
    Entry {
        path: "rheon-core/src/dynamic_factor/start.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "the series' units in the log-likelihood EM stops by",
    },
    Entry {
        path: "rheon-core/src/dynamic_factor/trial.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "lgamma", "log", "log1p"],
        note: "the evidence that starts the model, against its level",
    },
    Entry {
        path: "rheon-core/src/ensemble/boosting.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "online boosting vote weights ln((1 - eps) / eps) decide discrete argmax class predictions",
    },
    Entry {
        path: "rheon-core/src/ewm_moments/layout.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["scalbn"],
        note: "Rust f64 has no scalbn method",
    },
    Entry {
        path: "rheon-core/src/family.rs",
        case: Case::AccumulatesWithRows,
        fns: &["exp", "expm1", "log", "log1p", "pow"],
        note: "LibmMath only (for recursive nonlinear Kalman filter); StdMath uses platform f64",
    },
    Entry {
        path: "rheon-core/src/garch/horizons.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["erfc"],
        note: "Rust f64 has no erfc method",
    },
    Entry {
        path: "rheon-core/src/garch/math.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log1p"],
        note: "start optimizer on flat ridge stops at rounding comparisons",
    },
    Entry {
        path: "rheon-core/src/glm/risk.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["erfc"],
        note: "the normal distribution function in the logit gate's expected error of a probability",
    },
    Entry {
        path: "rheon-core/src/gramfit/shard_merge/whole.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["scalbn"],
        note: "Rust f64 has no scalbn method",
    },
    Entry {
        path: "rheon-core/src/hat/classifier.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log2"],
        note: "HAT classifier Hoeffding split and alternate-subtree switch bounds decide discrete tree structure",
    },
    Entry {
        path: "rheon-core/src/hat/regressor.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "HAT regressor FIMT-DD Hoeffding bound decides discrete tree splits",
    },
    Entry {
        path: "rheon-core/src/health_ks.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["exp", "sqrt"],
        note: "Smirnov asymptotic two-sample KS survival special function and series stop",
    },
    Entry {
        path: "rheon-core/src/hoeffding_tree_classifier.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log"],
        note: "Hoeffding bound and naive Bayes softmax decide discrete tree splits and class predictions",
    },
    Entry {
        path: "rheon-core/src/hoeffding_tree_classifier/nb_prior.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log", "log1p"],
        note: "two-part hurdle prior log-odds and Beta marginal likelihoods drive discrete class predictions and adaptive Brier lean",
    },
    Entry {
        path: "rheon-core/src/hoeffding_tree_classifier/observer.rs",
        case: Case::DiscreteOutcome,
        fns: &["erf", "log", "log2"],
        note: "Gaussian CDF (erf, Case 4) and entropy split tests (Case 1)",
    },
    Entry {
        path: "rheon-core/src/hoeffding_tree_classifier/split.rs",
        case: Case::DiscreteOutcome,
        fns: &["log2"],
        note: "info-gain range log2(C) feeds the Hoeffding bound deciding discrete tree splits",
    },
    Entry {
        path: "rheon-core/src/hoeffding_tree_regressor.rs",
        case: Case::DiscreteOutcome,
        fns: &["log", "sqrt"],
        note: "FIMT-DD Hoeffding bound and t-test decide discrete tree splits",
    },
    Entry {
        path: "rheon-core/src/holt/ets.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["expm1"],
        note: "damped_steps already calls platform exp2 above it; move expm1 -> exp_m1 on macOS fixture refresh",
    },
    Entry {
        path: "rheon-core/src/kalman.rs",
        case: Case::AccumulatesWithRows,
        fns: &["exp2"],
        note: "portable discount factor 2^(d/(2h)) compounds recursively across rows in P <- S P S^T",
    },
    Entry {
        path: "rheon-core/src/kalman/discount.rs",
        case: Case::AccumulatesWithRows,
        fns: &["exp2"],
        note: "eigen-direction capped discount factor 2^(d/(2h)) compounds recursively across rows in P <- S P S^T",
    },
    Entry {
        path: "rheon-core/src/kalman/discount/graded.rs",
        case: Case::AccumulatesWithRows,
        fns: &["exp2"],
        note: "each slot's own discount factor 2^(d/(2h)), its whole powers of two held apart, compounds recursively across rows as discount.rs's does",
    },
    Entry {
        path: "rheon-core/src/kalman/innovation.rs",
        case: Case::DeferredOverlap,
        fns: &["log"],
        note: "candidate to move to f64::ln; deferred for active kalman branch",
    },
    Entry {
        path: "rheon-core/src/kalman/nonlinear.rs",
        case: Case::DeferredOverlap,
        fns: &["exp", "expm1", "log", "pow"],
        note: "recursive nonlinear filter (Case 2); deferred for active kalman/UKF branch",
    },
    Entry {
        path: "rheon-core/src/krls/ald.rs",
        case: Case::DeferredOverlap,
        fns: &["hypot"],
        note: "ALD Cholesky update; deferred for active krls branch",
    },
    Entry {
        path: "rheon-core/src/krls/kernel.rs",
        case: Case::DeferredOverlap,
        fns: &["exp"],
        note: "RBF/Laplacian kernel; deferred for active krls branch",
    },
    Entry {
        path: "rheon-core/src/krls/scale.rs",
        case: Case::DiscreteOutcome,
        fns: &["expm1", "log"],
        note: "dyadic block-means freeze threshold RMSE(ln s) <= precision and post-freeze scale drift warning decide discrete state transitions",
    },
    Entry {
        path: "rheon-core/src/krls/window.rs",
        case: Case::DeferredOverlap,
        fns: &["hypot"],
        note: "windowed Cholesky downdate; deferred for active krls branch",
    },
    Entry {
        path: "rheon-core/src/philox.rs",
        case: Case::BytesCompared,
        fns: &["exp", "lgamma", "log"],
        note: "deterministic cross-OS PRNG normal, exponential, and Poisson draws",
    },
    Entry {
        path: "rheon-core/src/power_variation.rs",
        case: Case::CostsNothingSetup,
        fns: &["cos"],
        note: "Tukey-Hanning kernel weights built once in Plan::of, 0% per-row cost",
    },
    Entry {
        path: "rheon-core/src/power_variation/series.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["exp2", "frexp", "pow", "scalbn", "tgamma"],
        note: "frexp/scalbn/tgamma have no f64 counterpart; per-row pow queued for macOS fixture refresh",
    },
    Entry {
        path: "rheon-core/src/rcov/spot.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp"],
        note: "spot kernel decay feeds discrete NotIdentified (V / D^2 < 1) and psd_clipped threshold checks",
    },
    Entry {
        path: "rheon-core/src/realized/series.rs",
        case: Case::DiscreteOutcome,
        fns: &["cbrt", "erfc", "log", "log1p"],
        note: "lm_jump erfc (Case 4) + discrete jump flag (Case 1); per-row cbrt queued for macOS fixture refresh",
    },
    Entry {
        path: "rheon-core/src/refit_rule.rs",
        case: Case::DiscreteOutcome,
        fns: &["pow"],
        note: "plateaued(kept, kept_mid) compares kept_mid >= kept^0.65 to decide a discrete start-buffer handover",
    },
    Entry {
        path: "rheon-core/src/robust/norms.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "sin"],
        note: "Andrews/Ramsay weights drive the redescending IRLS refit's converged() stop at the rounding and feed the saved Gram",
    },
    Entry {
        path: "rheon-core/src/robust/quantile_band.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp"],
        note: "the band's table, built once a level, and its threshold, which decides whether a row is a least-squares row",
    },
    Entry {
        path: "rheon-core/src/robust/quantile_bet.rs",
        case: Case::DiscreteOutcome,
        fns: &["pow"],
        note: "a bet's step at the rows' design effect: the wealth past its bound lets the level's rows go",
    },
    Entry {
        path: "rheon-core/src/root.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["scalbn"],
        note: "Rust f64 has no scalbn method",
    },
    Entry {
        path: "rheon-core/src/sandwich.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["cbrt", "exp"],
        note: "Hall-Sheather continuous bandwidth; move to f64::exp/cbrt on macOS bank_robust_se_types refresh",
    },
    Entry {
        path: "rheon-core/src/sarima/est.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "conditional likelihood optimizer stops at rounding comparisons",
    },
    Entry {
        path: "rheon-core/src/scores.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["log"],
        note: "continuous per-row binary log loss; move to f64::ln on macOS bank_diagnostics_ext refresh",
    },
    Entry {
        path: "rheon-core/src/sgd/variants.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["expm1"],
        note: "continuous VW invariant step; move to f64::exp_m1 on macOS sgd_variants refresh",
    },
    Entry {
        path: "rheon-core/src/sgt.rs",
        case: Case::DiscreteOutcome,
        fns: &["tanh"],
        note: "a certain row's Hessian feeds a leaf's steps and discrete F-test splits",
    },
    Entry {
        path: "rheon-core/src/sgt/classifier.rs",
        case: Case::DiscreteOutcome,
        fns: &["exp", "log"],
        note: "SGT classifier sigmoid/softmax probabilities and margins feed gradients/Hessians into discrete F-test splits",
    },
    Entry {
        path: "rheon-core/src/special.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["erfc", "exp", "log", "log1p"],
        note: "special functions and tail probabilities with no Rust f64 counterpart",
    },
    Entry {
        path: "rheon-core/src/special/bessel.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["exp", "log", "sqrt"],
        note: "modified Bessel K0/K1 special functions",
    },
    Entry {
        path: "rheon-core/src/special/beta.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["exp", "log", "log1p", "pow", "tgamma"],
        note: "tgamma and regularized incomplete beta special functions",
    },
    Entry {
        path: "rheon-core/src/special/gamma.rs",
        case: Case::NoPlatformCounterpart,
        fns: &[
            "copysign", "erfc", "exp", "expm1", "log", "log1p", "pow", "sqrt", "tgamma",
        ],
        note: "tgamma and regularized incomplete gamma special functions",
    },
    Entry {
        path: "rheon-core/src/special/normal.rs",
        case: Case::NoPlatformCounterpart,
        fns: &["erfc", "exp"],
        note: "erfc and Halley inverse normal special functions",
    },
    Entry {
        path: "rheon-core/src/spectral.rs",
        case: Case::DeferredOverlap,
        fns: &["cos", "hypot", "sin"],
        note: "running phase rotation (Case 2), and `hypot` in the linear sums' certificate, \
               which decides a restart at the rounding (Case 1); deferred for active spectral \
               branch",
    },
    Entry {
        path: "rheon-core/src/streampca.rs",
        case: Case::DeferredOverlap,
        fns: &["log"],
        note: "discrete eigenvalue-gap test (Case 1); deferred for active pca branch",
    },
    Entry {
        path: "rheon-core/src/tree_drift.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "Hoeffding drift flag and the alternate's swap/prune verdict decide discrete tree changes",
    },
    Entry {
        path: "rheon-core/src/vector_ar/fit.rs",
        case: Case::DiscreteOutcome,
        fns: &["log"],
        note: "AIC/BIC/HQIC/FPE order selection chooses discrete lag order p",
    },
    Entry {
        path: "rheon-polars/src/spec/conformal.rs",
        case: Case::DiscreteOutcome,
        fns: &["log2"],
        note: "Decay::Lam -> half-life feeds ceil() discrete integer default ring length",
    },
    Entry {
        path: "rheon-polars/src/windows/profile/harm.rs",
        case: Case::PendingPlatformMoveMacOsFixtures,
        fns: &["cos", "sin"],
        note: "Fourier basis already paired with platform exp2 decay; move to f64::sin_cos on macOS fixture refresh",
    },
];

/// Files migrated off `libm::` to platform `f64::*` in this audit: must stay
/// free of production `libm::` calls.
const MOVED_TO_PLATFORM: &[&str] = &[
    "rheon-core/src/vector_ar.rs",
    "rheon-core/src/vector_ar/reads.rs",
];

fn crates_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ parent")
        .to_path_buf()
}

fn is_test_source_file(rel: &str, name: &str) -> bool {
    name == "tests.rs"
        || name.ends_with("_tests.rs")
        || name.starts_with("tests_")
        || name == "paper.rs"
        || name == "guard.rs"
        || rel.contains("/tests/")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Extract sorted `libm::<ident>` function names called in production code
/// (excluding line/block comments and `#[cfg(test)]` blocks).
fn production_libm_calls(src: &str) -> BTreeSet<String> {
    let mut fns = BTreeSet::new();
    let mut in_cfg_test = false;
    let mut cfg_pending = false;
    let mut depth: i32 = 0;
    let mut in_block_comment = false;

    for line in src.lines() {
        let mut clean = String::with_capacity(line.len());
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block_comment {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
            } else {
                clean.push(bytes[i] as char);
                i += 1;
            }
        }

        let trimmed = clean.trim();
        if trimmed.contains("#[cfg(test)]") {
            cfg_pending = true;
        }
        let opens = clean.bytes().filter(|&b| b == b'{').count() as i32;
        let closes = clean.bytes().filter(|&b| b == b'}').count() as i32;
        if cfg_pending {
            if opens > 0 {
                in_cfg_test = true;
                cfg_pending = false;
                depth = opens - closes;
                if depth <= 0 {
                    in_cfg_test = false;
                }
            } else if trimmed.contains(';') {
                // A test-only statement or `mod x;`, without a block of its own.
                cfg_pending = false;
                continue;
            }
        } else if in_cfg_test {
            depth += opens - closes;
            if depth <= 0 {
                in_cfg_test = false;
            }
        }

        if in_cfg_test {
            continue;
        }

        let mut rest = clean.as_str();
        while let Some(pos) = rest.find("libm::") {
            let after = &rest[pos + "libm::".len()..];
            let prev_ok = pos == 0
                || !rest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                    && rest.as_bytes()[pos - 1] != b'_';
            if prev_ok {
                let end = after
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count();
                if end > 0 {
                    fns.insert(after[..end].to_string());
                }
            }
            rest = after;
        }
    }
    fns
}

fn module_doc(src: &str) -> String {
    let mut lines = Vec::new();
    let mut started = false;
    for line in src.lines() {
        if let Some(rest) = line.strip_prefix("//!") {
            started = true;
            lines.push(rest.trim());
        } else if started && !line.trim().is_empty() {
            break;
        }
    }
    lines.join(" ").to_ascii_lowercase()
}

#[test]
fn every_production_libm_call_is_audited_and_documented() {
    let root = crates_root();
    let mut actual: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for crate_name in ["rheon-core", "rheon-polars"] {
        let mut files = Vec::new();
        collect_rs_files(&root.join(crate_name).join("src"), &mut files);
        for file in files {
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let name = file.file_name().unwrap().to_string_lossy();
            if is_test_source_file(&rel, &name) {
                continue;
            }
            let src = fs::read_to_string(&file)
                .unwrap_or_else(|e| panic!("read {}: {e}", file.display()));
            let calls = production_libm_calls(&src);
            if !calls.is_empty() {
                actual.insert(rel, calls);
            }
        }
    }

    // 1. Table hygiene: sorted, unique paths, non-empty notes and function lists.
    let mut table: BTreeMap<&str, &Entry> = BTreeMap::new();
    for pair in AUDIT.windows(2) {
        assert!(
            pair[0].path < pair[1].path,
            "AUDIT must stay sorted without duplicates: {} vs {}",
            pair[0].path,
            pair[1].path
        );
    }
    for e in AUDIT {
        assert!(!e.fns.is_empty(), "{}: empty function list", e.path);
        assert!(!e.note.is_empty(), "{}: empty audit note", e.path);
        for pair in e.fns.windows(2) {
            assert!(
                pair[0] < pair[1],
                "{}: fns must be sorted without duplicates: {:?}",
                e.path,
                e.fns
            );
        }
        assert!(table.insert(e.path, e).is_none(), "duplicate {}", e.path);
    }

    // 2. Moved-to-platform files stay free of production `libm::` calls.
    for &moved in MOVED_TO_PLATFORM {
        assert!(
            !actual.contains_key(moved),
            "{moved} was moved to platform f64::* and must not call libm:: in production: {:?}",
            actual.get(moved)
        );
        assert!(
            root.join(moved).exists(),
            "{moved}: moved-to-platform path no longer exists"
        );
    }

    // 3. Exact 1-to-1 file and function-set match between source tree and AUDIT.
    let mut errors = Vec::new();
    for (path, calls) in &actual {
        match table.get(path.as_str()) {
            None => errors.push(format!(
                "unaudited production file calling libm::: {path} ({calls:?})"
            )),
            Some(entry) => {
                let expected: BTreeSet<String> = entry.fns.iter().map(|s| (*s).into()).collect();
                if calls != &expected {
                    errors.push(format!(
                        "{path}: libm:: calls changed: found {calls:?}, table has {expected:?}"
                    ));
                }
            }
        }
    }
    for &path in table.keys() {
        if !actual.contains_key(path) {
            errors.push(format!(
                "stale AUDIT entry (no longer calls libm:: in production): {path}"
            ));
        }
    }

    // 4. Every kept audited module states `libm` and its case in its `//!` doc.
    for e in AUDIT {
        if !e.case.requires_module_doc() {
            continue;
        }
        let src = fs::read_to_string(root.join(e.path))
            .unwrap_or_else(|err| panic!("read {}: {err}", e.path));
        let doc = module_doc(&src);
        if !doc.contains("libm") {
            errors.push(format!(
                "{}: module doc (`//!`) must mention `libm` and name its {:?} case",
                e.path, e.case
            ));
            continue;
        }
        let keywords = e.case.doc_keywords();
        if !keywords.iter().any(|kw| doc.contains(kw)) {
            errors.push(format!(
                "{}: module doc (`//!`) mentions `libm` but does not state its {:?} case \
                 (expected one of {keywords:?})",
                e.path, e.case
            ));
        }
    }

    assert!(
        errors.is_empty(),
        "libm audit failed ({} issue(s)):\n  - {}",
        errors.len(),
        errors.join("\n  - ")
    );
}

/// A test-only statement without a block hides nothing after it, and a
/// test-only block hides itself alone.
#[test]
fn a_test_only_line_hides_no_production_call_after_it() {
    let calls = |src: &str| {
        production_libm_calls(src)
            .into_iter()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let after = "fn f(x: f64) -> f64 {\n    libm::exp(x)\n}\n";
    for line in [
        "COUNT.with(|c| c.set(c.get() + 1));",
        "mod tests;",
        "use a::b;",
    ] {
        assert_eq!(calls(&format!("#[cfg(test)]\n{line}\n{after}")), "exp");
        assert_eq!(calls(&format!("#[cfg(test)] {line}\n{after}")), "exp");
    }
    let block = "#[cfg(test)]\nmod tests {\n    fn g() { libm::sin(1.0); }\n}\n";
    assert_eq!(calls(&format!("{block}{after}")), "exp");
}
