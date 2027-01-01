//! The core contract every model implements (docs/PLAN.md §2).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{MIN_SCHEMA_VERSION, SCHEMA_VERSION, loads_schema};

/// Output of one [`OnlineModel::step`]. The default is empty, a buffer for
/// [`OnlineModel::step_into`] to fill.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Step {
    /// Per output slot (targets, or targets x grid combos); NaN when not ready.
    pub pred: Vec<f64>,
    /// EW count of observations (with the model's decay).
    pub n_eff: f64,
    /// Model-specific extras.
    pub extra: Option<Extra>,
    /// Why the model wrote a null on this row, in its own words: set by the
    /// model where it withholds a value for a cause of its own, at the read
    /// that withholds it, so it names the read the row reports and not the
    /// state before or after it. [`Reason::None`] where it withheld
    /// nothing, or only by its `min_weight`, which the weights below say.
    /// [`OnlineModel::step_into`] clears it before the model's row.
    pub withheld: Reason,
    /// Per target, the weight the row's read gated that target on: the
    /// state's [`OnlineModel::target_n_eff_into`] before the row, which
    /// [`OnlineModel::step_into`] puts here, but where the read moves it --
    /// a window of clock units drops, at the row's stamp, the rows that have
    /// left it, and the read, its `min_weight` gate and `weight_sum` are
    /// then of the rows left (hard rule 8), which the model writes here in
    /// their place. Empty for a model that keeps only the shared weight,
    /// and where every target's is the shared `n_eff` to the bit
    /// ([`Self::share_weights`]): a reader takes `n_eff` for a target the
    /// vector does not hold.
    pub target_n_eff: Vec<f64>,
    /// Per target, Kish's effective size `(Σw)²/Σw²` of the same rows as
    /// [`Self::target_n_eff`]'s weight, where the model's `min_weight` floor
    /// reads it ([`OnlineModel::min_weight_kish`]): the default floor, a
    /// count of unknowns, is a count of rows whatever the weights' scale.
    /// [`OnlineModel::step_into`] puts the state's
    /// [`OnlineModel::target_kish_into`] here before the row; a model whose
    /// read trims a window writes the trimmed rows' size over it. Empty for
    /// a model whose floor reads the weight, and in the `Step`
    /// [`OnlineModel::step`] returns: a gate's input, not an output.
    pub target_kish: Vec<f64>,
}

thread_local! {
    /// The vector [`OnlineModel::step`] reads the targets' weights into:
    /// kept across its rows, as the bank keeps a `Step`, so a new `Step` a
    /// row does not make a vector a row of weights its `n_eff` already says
    /// (rheon-bench's `allocations`).
    static STEP_WEIGHTS: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    /// The vector [`OnlineModel::step`] reads the targets' Kish sizes into,
    /// kept across its rows likewise: a gate's input, which a caller that
    /// gates on it reads through [`OnlineModel::step_into`], so an owned
    /// `Step` hands none back.
    static STEP_KISH: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
}

impl Step {
    /// Empty [`Self::target_n_eff`] where every target's weight is `n_eff`
    /// to the bit: a reader takes `n_eff` for a target the vector does not
    /// hold, so the report is the same number, and a `Step` made a row
    /// carries no second vector that says nothing. The vector keeps its
    /// room for the next row.
    #[inline]
    pub fn share_weights(&mut self) {
        let shared = self.n_eff.to_bits();
        if self.target_n_eff.iter().all(|w| w.to_bits() == shared) {
            self.target_n_eff.clear();
        }
    }

    /// Target `t`'s weight, as a reader takes it: its own where the step
    /// holds one, else the shared `n_eff` ([`Self::target_n_eff`]).
    #[inline]
    pub fn target_weight(&self, t: usize) -> f64 {
        self.target_n_eff.get(t).copied().unwrap_or(self.n_eff)
    }

    /// Name `reason` for a null the model wrote, unless a reason is named
    /// already: the first stands, as the model's own wait
    /// ([`OnlineModel::own_reason`]) does before any read's.
    #[inline]
    pub fn withhold(&mut self, reason: Reason) {
        if self.withheld == Reason::None {
            self.withheld = reason;
        }
    }

    /// [`Self::withhold`] where any slot of `pred` is not a number: for a
    /// model whose every null past its floor has the one cause.
    #[inline]
    pub fn withhold_nan(&mut self, reason: Reason) {
        if self.withheld == Reason::None && self.pred.iter().any(|p| p.is_nan()) {
            self.withheld = reason;
        }
    }
}

/// A model's own reason for a null it wrote ([`Step::withheld`]): one per
/// row, the model's first where it has several. The caller names it where
/// none of its own gates withheld the row first.
/// Exhaustive, so a reason added here is a compile error in every caller
/// that names reasons until it names this one too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Reason {
    /// Nothing withheld for a cause of the model's own.
    #[default]
    None,
    /// The model is still in its own warm-up: it holds its first rows to
    /// seed itself from, or the values its read needs (its lags, a ring's
    /// rows since a break) are not in hand yet.
    WarmRows,
    /// The rows so far do not identify the fit the read needs: a start
    /// whose likelihood does not tell its process from a constant one, a
    /// singular system, a read beyond the rows that identify it.
    NotIdentified,
    /// The fit was solved from a system past the condition at which a solve
    /// keeps a digit.
    IllConditioned,
    /// A target's learning rate is past its stability bound.
    UnstableRate,
    /// A flag withheld because the two columns' scale ratio moved inside
    /// the span.
    ScaleRatioMoved,
    /// A component the rows have not yet told apart from its neighbour.
    NotSeparated,
    /// A quantile level beyond what the rows identify.
    LevelBeyondSample,
    /// The row's input is one the model cannot read (a GARCH-X input below
    /// 0 under GARCH or GJR).
    FeatureNegative,
    /// A multiplicative form's row predicted and not learned: its target,
    /// or the level or factor its update would make, is 0 or below.
    TargetNotPositive,
    /// A start whose fit still moves: not at its optimum.
    NotConverged,
    /// A buffer at its `max_state_bytes` with no start.
    AboveMaxStateBytes,
    /// A fit whose link gives no mean at the row.
    OutsideLinkRange,
    /// A start whose fit sits on a stationarity or invertibility bound.
    OnBound,
    /// A quantile level read from a sketch's collapsed bucket, or a tail
    /// that takes in its weight: the bucket a sketch at its
    /// `max_state_bytes` merged its smallest magnitudes into, which states
    /// no accuracy.
    LevelCollapsed,
    /// The row's feature is no category its likelihood declares: a code
    /// under `ew_class`'s categorical naive Bayes that is not an integer
    /// from 0 to its feature's count of categories less one.
    FeatureNotACategory,
    /// One series of a panel is fitted exactly, or nearly: it is a line of
    /// the others (a total beside its parts, a copy), or a factor has been
    /// spent on it alone, so nothing is left to say how it varies.
    SeriesFittedExactly,
}

/// Model-specific step extras (docs/PLAN.md §4).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Extra {
    /// Lasso path: selected lambda per target (docs/PLAN.md §4.3).
    Lasso { lam_selected: Vec<f64> },
    /// Huber: each target's residual scale as the row reads it, before its
    /// own residual, NaN where there is none yet (`RobustCfg::emit_scale`;
    /// docs/PLAN.md task 272 (a)).
    Huber { scale: Vec<f64> },
    /// `vector_ar`: each declared Granger test's statistic and p-value, then
    /// the order in force under `select`, read from the fit before the row.
    VectorAr { values: Vec<f64> },
    /// `krls`: number of dictionary atoms (ALD) or rows held (window) before
    /// the row's update (`emit_n_atoms = true`); `NaN` on a refused row.
    Krls { n_atoms: f64 },
    /// `kalman`: out-of-sample Gaussian innovation log-likelihood per target
    /// (`emit_loglik`) followed by innovation Mahalanobis distance per target
    /// (`emit_mahal`); `NaN` where withheld, missing, zero-weight, diffuse, or
    /// before the target has a noise estimate.
    Kalman { values: Vec<f64> },
    /// `ewridge` with `evidence=True`: predictive standard deviation per output
    /// slot, read from the last evidence solve before the row, NaN where no
    /// prediction is served.
    EwRidge { pred_std: Vec<f64> },
    /// `hoeffding_tree_regressor` with `leaf_interval`: per target, per
    /// coverage in ascending order, the lower then the upper bound of the
    /// interval its leaf's sketch of out-of-sample residuals gives about the
    /// prediction, read before the row; NaN where the prediction is withheld
    /// or the leaf's sketch is still empty.
    LeafInterval { values: Vec<f64> },
    /// `glm` with `emit_se_eta`: per target, the standard error of the
    /// linear predictor the gate reads at the row, before the row is
    /// learned; NaN where the prediction is withheld or not served under the
    /// gate.
    Glm { se_eta: Vec<f64> },
    /// The trees' and the rules' own changes on a drift, counted in the
    /// state before the row, a count per target (one for a classifier):
    /// `arf_*`'s trees replaced, `hat_*`'s and `hoeffding_tree_*`'s subtrees
    /// replaced by their alternates (`emit_n_replaced`), and `amrules`' rules
    /// dropped (`emit_n_dropped`). Never NaN: the count is the state's, known
    /// at every row.
    Counts { counts: Vec<f64> },
    /// `hoeffding_tree_regressor` with both `leaf_interval` and
    /// `emit_n_replaced`: per-target, per-coverage interval bounds (NaN where
    /// withheld or empty) paired with per-target subtrees replaced before the
    /// row (never NaN).
    LeafIntervalAndCounts { values: Vec<f64>, counts: Vec<f64> },
    /// `tobit`: per target the censored mean `E[y | x]`, then per target
    /// the chance of censoring, read before the row; NaN where the
    /// prediction is withheld or the row's limits are not ordered.
    Tobit { values: Vec<f64> },
}

/// The coefficients' sampling variances ([`OnlineModel::coef_variance`]),
/// per output slot and laid out like the coefficients, in their units, in
/// one of two scales (docs/PLAN.md task 116, F).
#[derive(Debug, Clone, PartialEq)]
pub enum CoefVariance {
    /// Over the noise variance `σ²`: `diag(T M Tᵀ)` for a fit linear in the
    /// targets, whose covariance is `σ² M` with `M` known and `σ²` not.
    /// The caller multiplies by its own estimate of `σ²`.
    PerNoise(Vec<Vec<f64>>),
    /// A variance already: `kalman`'s posterior `P`, which carries the
    /// noise in it.
    Absolute(Vec<Vec<f64>>),
}

/// Versioned, serializable model state. The bank wraps this with its own header
/// (its magic, kind, schema and format versions, and the specs) before
/// writing msgpack (docs/PLAN.md §5).
///
/// **A state is serialized by name**: named msgpack
/// (`rmp_serde::to_vec_named`), as every file the library writes is, or JSON.
/// The positional form (`rmp_serde::to_vec`, a struct as a bare array) is not
/// supported: a field that is skipped while empty -- the way a state keeps
/// an optional part it seldom holds out of every file -- takes its place in
/// the array with it, so a later field that is written slides into the
/// skipped one's slot, and no reader can tell which. A state read by name
/// has no such ambiguity, and a field may be added, or skipped, anywhere.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub schema_version: u32,
    pub model: ModelState,
}

impl State {
    pub fn new(model: ModelState) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            model,
        }
    }
}

/// One variant per model; grows as models land (tasks 4-14).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ModelState {
    EwCov(Box<crate::EwCov>),
    EwRidge(Box<crate::EwRidge>),
    Rls(Box<crate::Rls>),
    Lasso(Box<crate::Lasso>),
    Kalman(Box<crate::Kalman>),
    Robust(Box<crate::Robust>),
    Ftrl(Box<crate::Ftrl>),
    EwCovModel(Box<crate::EwCovModel>),
    Sgd(Box<crate::Sgd>),
    Pa(Box<crate::Pa>),
    Holt(Box<crate::Holt>),
    KMeans(Box<crate::KMeans>),
    Micro(Box<crate::Micro>),
    EwClass(Box<crate::EwClass>),
    SeqTest(Box<crate::SeqTest>),
    Marginal(Box<crate::Marginal>),
    Deco(Box<crate::Deco>),
    Rcov(Box<crate::Rcov>),
    Hmm(Box<crate::Hmm>),
    CorrChange(Box<crate::CorrChange>),
    Bocpd(Box<crate::Bocpd>),
    Audit(Box<crate::Audit>),
    Glm(Box<crate::Glm>),
    Hawkes(Box<crate::Hawkes>),
    Expectile(Box<crate::Expectile>),
    Garch(Box<crate::Garch>),
    Dcc(Box<crate::Dcc>),
    Realized(Box<crate::Realized>),
    StreamPca(Box<crate::StreamPca>),
    PowerVariation(Box<crate::PowerVariation>),
    TDigest(Box<crate::TDigestModel>),
    DdSketch(Box<crate::DdSketchModel>),
    EwmMoments(Box<crate::EwmMoments>),
    Ar(Box<crate::Ar>),
    Spectral(Box<crate::Spectral>),
    Isotonic(Box<crate::Isotonic>),
    VectorAr(Box<crate::VectorAr>),
    Krls(Box<crate::Krls>),
    Dependence(Box<crate::Dependence>),
    HoeffdingTreeClassifier(Box<crate::HoeffdingTreeClassifier>),
    HoeffdingTreeRegressor(Box<crate::HoeffdingTreeRegressor>),
    Bandit(Box<crate::Bandit>),
    HalfSpaceTrees(Box<crate::HalfSpaceTrees>),
    RandomCutForest(Box<crate::RandomCutForest>),
    DistFit(Box<crate::DistFit>),
    Sarima(Box<crate::Sarima>),
    Gmm(Box<crate::Gmm>),
    AmfClassifier(Box<crate::AmfClassifier>),
    AmfRegressor(Box<crate::AmfRegressor>),
    HatClassifier(Box<crate::HatClassifier>),
    HatRegressor(Box<crate::HatRegressor>),
    SgtClassifier(Box<crate::SgtClassifier>),
    SgtRegressor(Box<crate::SgtRegressor>),
    AmRules(Box<crate::AmRules>),
    ArfClassifier(Box<crate::ArfClassifier>),
    ArfRegressor(Box<crate::ArfRegressor>),
    OnlineBaggingClassifier(Box<crate::BaggingClassifierModel>),
    OnlineBaggingRegressor(Box<crate::BaggingRegressorModel>),
    OnlineBoostingClassifier(Box<crate::BoostingClassifierModel>),
    KnnRegressor(Box<crate::KnnRegressor>),
    KnnClassifier(Box<crate::KnnClassifier>),
    Fm(Box<crate::Fm>),
    DynamicFactor(Box<crate::DynamicFactor>),
    Multinomial(Box<crate::Multinomial>),
    Tobit(Box<crate::Tobit>),
    Ordinal(Box<crate::Ordinal>),
}

#[derive(Debug, Error)]
pub enum StateError {
    /// A version [`check_schema`] does not accept: older than
    /// [`MIN_SCHEMA_VERSION`], newer than [`SCHEMA_VERSION`], a file a
    /// later build wrote, or between them at a schema no release carried
    /// ([`crate::RELEASED_SCHEMA_VERSIONS`]), which only a development build
    /// wrote. The message says which of the three it is (review 2026-10-06,
    /// CF11; task 791), and what to do.
    #[error("{}", schema_refusal(*.found, *.current))]
    SchemaVersion { found: u32, current: u32 },
    /// The saved model is of another kind than the one restoring it. Each
    /// message is a body the loader names the state file and the spec in
    /// front of, as `state file: spec "m": ...`.
    #[error("{expected}: it is damaged, since it holds a model of another kind. {DAMAGED}")]
    WrongModel {
        expected: &'static str,
        found: &'static str,
    },
    /// A state its own model refuses, the whole message: the model's kind,
    /// what is wrong and the remedy ([`damaged`] writes most of them).
    #[error("{0}")]
    Invalid(String),
}

/// The remedy for a state file a model refuses as it loads.
pub const DAMAGED: &str = "Load an undamaged copy of the state file, or rebuild it from its input.";

/// A state `kind` refuses as it loads, since `since`: the model's kind,
/// what is wrong, and [`DAMAGED`].
pub(crate) fn damaged(kind: &str, since: impl std::fmt::Display) -> StateError {
    StateError::Invalid(format!("{kind}: it is damaged, since {since}. {DAMAGED}"))
}

/// [`StateError::SchemaVersion`]'s message: a state from a newer build is
/// told to upgrade, where it was told the version was not supported in
/// the words an old one is.
fn schema_refusal(found: u32, current: u32) -> String {
    if found > current {
        "it was written by a newer version of rheon than this one reads. Upgrade \
         rheon to load it."
            .into()
    } else if found >= MIN_SCHEMA_VERSION {
        format!(
            "it was written at schema {found} by a development build of rheon: no release \
             carried that schema, and this version does not read it. Rebuild it from its input."
        )
    } else {
        "it was written by a version of rheon older than this one reads. Rebuild it \
         from its input."
            .into()
    }
}

/// A restored state's configuration, held to what the model's `new` holds
/// a fresh one to: every `restore` runs its cfg's `validate` (which runs
/// [`crate::Decay::check`]) before it reads anything the cfg sizes or
/// divides by. No `restore` did, so a state whose cfg its own `new` refuses
/// -- `k = 0`, a half-life of 0, a feature index past the features, a lag
/// of 0 -- loaded and failed at a later row, as a panic or as a NaN for
/// good (review 2026-10-06, CF4, CA6, CD14).
pub(crate) fn check_cfg(kind: &str, checked: Result<(), String>) -> Result<(), StateError> {
    checked.map_err(|e| refused_settings(kind, &e))
}

/// [`check_cfg`]'s message: each problem of the settings' own refusal,
/// without its model's name, which leads, or its remedy, which tells the
/// reader to change a setting a state file does not let them reach.
fn refused_settings(kind: &str, refusal: &str) -> StateError {
    let (problems, _) = crate::Refusals::parse(refusal);
    let what: Vec<&str> = problems
        .iter()
        .map(|p| {
            let p = p.trim();
            let p = p
                .strip_prefix(kind)
                .and_then(|p| p.strip_prefix(": "))
                .unwrap_or(p);
            // The remedy is the problem's last sentence, where it has more
            // than one.
            p.rfind(". ").map_or(p, |i| &p[..=i])
        })
        .collect();
    match what.as_slice() {
        [one] => StateError::Invalid(format!(
            "{kind}: it is damaged, since it saved a setting {kind} refuses: {one} \
             {DAMAGED}"
        )),
        many => StateError::Invalid(format!(
            "{kind}: it is damaged, since it saved settings {kind} refuses:\n- {}\n\
             {DAMAGED}",
            many.join("\n- ")
        )),
    }
}

impl ModelState {
    pub fn kind(&self) -> &'static str {
        match self {
            // The bare accumulator, which the bank does not run; "ew_cov" is
            // the model, and a `WrongModel` must say which it found (review
            // 2026-09-12, S4).
            ModelState::EwCov(_) => "ew_cov_accumulator",
            ModelState::EwRidge(_) => "ewridge",
            ModelState::Rls(_) => "rls",
            ModelState::Lasso(_) => "lasso",
            ModelState::Kalman(_) => "kalman",
            ModelState::Robust(_) => "robust",
            ModelState::Ftrl(_) => "ftrl",
            ModelState::EwCovModel(_) => "ew_cov",
            ModelState::Sgd(_) => "sgd",
            ModelState::Pa(_) => "pa",
            ModelState::Holt(_) => "holt",
            ModelState::KMeans(_) => "kmeans",
            ModelState::Micro(_) => "micro",
            ModelState::EwClass(_) => "ew_class",
            ModelState::SeqTest(_) => "seqtest",
            ModelState::Marginal(_) => "marginal",
            ModelState::Deco(_) => "deco",
            ModelState::Rcov(_) => "rcov",
            ModelState::Hmm(_) => "hmm",
            ModelState::CorrChange(_) => "corrchange",
            ModelState::Bocpd(_) => "bocpd",
            ModelState::Audit(_) => "audit",
            ModelState::Glm(_) => "glm",
            ModelState::Hawkes(_) => "hawkes",
            ModelState::Expectile(_) => "expectile",
            ModelState::Garch(_) => "garch",
            ModelState::Dcc(_) => "dcc",
            ModelState::Realized(_) => "realized",
            ModelState::StreamPca(_) => "pca",
            ModelState::PowerVariation(_) => "power_variation",
            ModelState::TDigest(_) => "tdigest",
            ModelState::DdSketch(_) => "ddsketch",
            ModelState::EwmMoments(_) => "ewm_moments",
            ModelState::Ar(_) => "ar",
            ModelState::Spectral(_) => "spectral",
            ModelState::Isotonic(_) => "isotonic",
            ModelState::VectorAr(_) => "vector_ar",
            ModelState::Krls(_) => "krls",
            ModelState::Dependence(_) => "dependence",
            ModelState::HoeffdingTreeClassifier(_) => "hoeffding_tree_classifier",
            ModelState::HoeffdingTreeRegressor(_) => "hoeffding_tree_regressor",
            ModelState::Bandit(_) => "bandit",
            ModelState::HalfSpaceTrees(_) => "half_space_trees",
            ModelState::RandomCutForest(_) => "random_cut_forest",
            ModelState::DistFit(_) => "dist_fit",
            ModelState::Sarima(_) => "sarima",
            ModelState::Gmm(_) => "gmm",
            ModelState::AmfClassifier(_) => "amf_classifier",
            ModelState::AmfRegressor(_) => "amf_regressor",
            ModelState::HatClassifier(_) => "hat_classifier",
            ModelState::HatRegressor(_) => "hat_regressor",
            ModelState::SgtClassifier(_) => "sgt_classifier",
            ModelState::SgtRegressor(_) => "sgt_regressor",
            ModelState::AmRules(_) => "amrules",
            ModelState::ArfClassifier(_) => "arf_classifier",
            ModelState::ArfRegressor(_) => "arf_regressor",
            ModelState::OnlineBaggingClassifier(_) => "online_bagging_classifier",
            ModelState::OnlineBaggingRegressor(_) => "online_bagging_regressor",
            ModelState::OnlineBoostingClassifier(_) => "online_boosting_classifier",
            ModelState::KnnRegressor(_) => "knn_regressor",
            ModelState::KnnClassifier(_) => "knn_classifier",
            ModelState::Fm(_) => "fm",
            ModelState::DynamicFactor(_) => "dynamic_factor",
            ModelState::Multinomial(_) => "multinomial",
            ModelState::Tobit(_) => "tobit",
            ModelState::Ordinal(_) => "ordinal",
        }
    }
}

/// Age each target's own weight by this row's decay and add the row's weight
/// to the targets it carried: the weight a target's `min_weight` is checked
/// against (hard rule 8, docs/PLAN.md task 115 (d)), where the emitted
/// `n_eff` is every row's. For the update-form models, `pa`, `sgd`, `ftrl`
/// and `rls`, whose coefficients a row with a null target does not move; a
/// zero weight only ages it (hard rule 9).
pub(crate) fn age_target_weights(
    w: &mut [f64],
    carried: impl Fn(usize) -> bool,
    lam: f64,
    weight: f64,
) {
    for (j, wt) in w.iter_mut().enumerate() {
        *wt = lam * *wt + if carried(j) { weight } else { 0.0 };
    }
}

/// Each target's own `min_weight`, as a bank holds a list of them: none,
/// for the model's one threshold everywhere, or one value `>= 0` per target
/// (`lasso`'s `target_min_weight`, and the solving models' own first solve,
/// docs/PLAN.md task 195, S9b).
pub(crate) fn check_target_min_weight(
    who: &str,
    own: &[f64],
    n_targets: usize,
) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    if !(own.is_empty() || own.len() == n_targets) {
        no.refuse(format!(
            "{who}: min_weight must be one value, or one value for each target, but it \
             lists {} for {}. Give one min_weight, or one for each target.",
            own.len(),
            count(n_targets, "target"),
        ));
    }
    let bad: Vec<String> = own
        .iter()
        .filter(|t| t.is_nan() || **t < 0.0)
        .map(f64::to_string)
        .collect();
    if !bad.is_empty() {
        no.refuse(format!(
            "{who}: each target's min_weight must be at least 0, but {} {}. Set each to 0 \
             for no floor, or to the weight a target must have learned before it is \
             predicted.",
            if bad.len() == 1 {
                "one is"
            } else {
                "these are not:"
            },
            listed(&bad),
        ));
    }
    no.finish()
}

/// A `min_weight` that is not a number of at least 0: a NaN one is never
/// reached and a negative one is no floor. `inf` withholds every
/// prediction, which is legal.
pub(crate) fn check_min_weight(kind: &str, min_weight: f64) -> Result<(), String> {
    if min_weight.is_nan() || min_weight < 0.0 {
        return Err(format!(
            "{kind}: min_weight must be at least 0, but it is {min_weight}. Set min_weight \
             to 0 for no floor on weight_sum, or to the weight_sum a prediction needs."
        ));
    }
    Ok(())
}

/// The memory of a Huber cut's scale, `huber_scale_half_life`, held to
/// what a model's own decay is held to ([`crate::Decay::check`]).
pub(crate) fn check_scale_decay(kind: &str, decay: crate::Decay) -> Result<(), String> {
    if decay.check().is_ok() {
        return Ok(());
    }
    Err(match decay {
        crate::Decay::Halflife(h) => format!(
            "{kind}: huber_scale_half_life must be above 0, but it is {h}. Set \
             huber_scale_half_life to a positive number of clock units, or to inf to forget \
             no residual."
        ),
        crate::Decay::Lam(l) => format!(
            "{kind}: the decay factor of huber_scale_half_life must be above 0 and at most 1, \
             but it is {l}. Set it above 0 and below 1, or to 1 for no decay."
        ),
    })
}

/// A model with no feature or no target to fit, naming what it lacks.
pub(crate) fn check_dims(kind: &str, n_features: usize, n_targets: usize) -> Result<(), String> {
    let (lacks, missing) = match (n_features == 0, n_targets == 0) {
        (false, false) => return Ok(()),
        (true, true) => ("no feature and no target", "features and one in targets"),
        (true, false) => ("no feature", "features"),
        (false, true) => ("no target", "targets"),
    };
    Err(format!(
        "{kind}: the model needs at least one feature and one target, but it has {lacks}. \
         Name at least one column in {missing}."
    ))
}

/// `coef_prior`, `ewridge`'s and `rls`'s: one list of `k_total`
/// coefficients for each target, the intercept first, each finite.
pub(crate) fn check_coef_prior(
    kind: &str,
    c: &[Vec<f64>],
    n_targets: usize,
    k_total: usize,
    fit_intercept: bool,
) -> Result<(), String> {
    if c.len() != n_targets || c.iter().any(|v| v.len() != k_total) {
        let lengths: Vec<String> = c.iter().map(|v| v.len().to_string()).collect();
        let held = match lengths.as_slice() {
            [] => "no list".to_string(),
            [one] => format!("1 list, of length {one}"),
            many => format!("{} lists, of lengths {}", many.len(), listed(many)),
        };
        let (each, order) = if fit_intercept {
            (
                format!(
                    "the intercept and one for each {}",
                    per_feature(k_total - 1)
                ),
                "the intercept first, then the features in order",
            )
        } else {
            (
                format!("one for each {}", per_feature(k_total)),
                "the features in order",
            )
        };
        let whose = if n_targets == 1 {
            "the target".to_string()
        } else {
            format!("each of the {n_targets} targets")
        };
        return Err(format!(
            "{kind}: coef_prior must hold one list of {} for {whose}, {each}, but it holds \
             {held}. Give one list for each target, {order}.",
            count(k_total, "coefficient"),
        ));
    }
    let mut bad: Vec<String> = c
        .iter()
        .flatten()
        .filter(|v| !v.is_finite())
        .map(f64::to_string)
        .collect();
    bad.sort();
    bad.dedup();
    if !bad.is_empty() {
        return Err(format!(
            "{kind}: coef_prior must be finite, but it holds {}. Set each coefficient of \
             coef_prior to a finite number.",
            listed(&bad)
        ));
    }
    Ok(())
}

/// `feature`, or `of the 3 features`.
fn per_feature(n: usize) -> String {
    if n == 1 {
        "feature".into()
    } else {
        format!("of the {n} features")
    }
}

/// `1 target`, `2 targets`: a count with its noun.
pub(crate) fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// `a`, `a and b`, `a, b and c`.
pub(crate) fn listed(v: &[String]) -> String {
    match v.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
        _ => v.join(""),
    }
}

/// A solving model's weight-share cadence: the share of the fit's weight
/// learned since the last solve that brings the next one due.
pub(crate) fn check_solve_share(kind: &str, share: Option<f64>) -> Result<(), String> {
    match share {
        Some(f) if !(f.is_finite() && f > 0.0) => Err(format!(
            "{kind}: solve_share must be finite and above 0, but it is {f}. Set solve_share \
             to the share of the fit's weight that brings a solve due, or to None to solve on \
             the solve_every schedule alone."
        )),
        _ => Ok(()),
    }
}

/// A solving model's clock cadence: a NaN one never comes due, and left
/// the row cap alone to schedule the solves. `<= 0` solves every row and
/// `inf` leaves the solves to the row cap on purpose.
pub(crate) fn check_solve_every(kind: &str, solve_every: f64) -> Result<(), String> {
    if solve_every.is_nan() {
        return Err(format!(
            "{kind}: solve_every must be a number, but it is NaN. Set solve_every to the \
             clock units between solves, 0 to solve every row, or inf to leave the solves \
             to max_rows_between_solves."
        ));
    }
    Ok(())
}

/// A feature set of a model that fits several, as indices of its
/// features: at least one, each in range, and, where `once`, each once.
pub(crate) fn check_feature_set(
    kind: &str,
    name: &str,
    idx: &[usize],
    n_features: usize,
    once: bool,
) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    if idx.is_empty() {
        no.refuse(format!(
            "{kind}: feature set {name:?} names no feature. Name at least one feature in \
             it, or remove the set."
        ));
    }
    if let Some(i) = idx.iter().find(|&&i| i >= n_features) {
        no.refuse(format!(
            "{kind}: feature set {name:?} names feature {i}, but the model has {n_features} \
             features, numbered from 0. Name only features below {n_features} in it."
        ));
    }
    let mut seen = idx.to_vec();
    seen.sort_unstable();
    if let Some(w) = seen.windows(2).find(|w| once && w[0] == w[1]) {
        no.refuse(format!(
            "{kind}: feature set {name:?} names feature {} more than once. Name each \
             feature once in it.",
            w[0]
        ));
    }
    no.finish()
}

/// Target `j`'s own threshold: its entry of `own`, or `min_weight`.
pub(crate) fn min_weight_of(own: &[f64], min_weight: f64, j: usize) -> f64 {
    own.get(j).copied().unwrap_or(min_weight)
}

/// A solving model's coefficients, `ewridge`'s, `huber`'s and `quantile`'s
/// and `lasso`'s, written as the vectors themselves and compared by their
/// bits. A slot nothing solved is NaN by definition -- no fit, which
/// predicts nothing (review round 4, CC1) -- so it is tagged in a
/// human-readable export ([`crate::humanfloat`]; msgpack's bytes are the
/// vectors' own), and `NaN != NaN` would make a model holding one unequal
/// to its own clone, as the readiness shares' NaN would (`ewridge`'s
/// `same_bits`). `robust`'s data shares ride on it too (task 116), the
/// intercept's NaN being their rule.
#[derive(Debug, Default)]
pub(crate) struct Fit<T>(pub(crate) T);

/// Its value cloned into the destination's ([`crate::clone_fields`]).
impl<T: Clone> Clone for Fit<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }

    fn clone_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0);
    }
}

impl Serialize for Fit<Vec<Vec<f64>>> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        crate::humanfloat::vec_vec_f64_or_tag::serialize(&self.0, s)
    }
}

impl<'de> Deserialize<'de> for Fit<Vec<Vec<f64>>> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        crate::humanfloat::vec_vec_f64_or_tag::deserialize(d).map(Fit)
    }
}

impl Serialize for Fit<Vec<Vec<Vec<f64>>>> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        crate::humanfloat::vec_vec_vec_f64_or_tag::serialize(&self.0, s)
    }
}

impl<'de> Deserialize<'de> for Fit<Vec<Vec<Vec<f64>>>> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        crate::humanfloat::vec_vec_vec_f64_or_tag::deserialize(d).map(Fit)
    }
}

/// Floats compared by their bits, through any nesting of vectors.
pub(crate) trait SameBits {
    fn same_bits(&self, other: &Self) -> bool;
}

impl SameBits for f64 {
    fn same_bits(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl<T: SameBits> SameBits for Vec<T> {
    fn same_bits(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a.same_bits(b))
    }
}

impl<T: SameBits> PartialEq for Fit<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0.same_bits(&other.0)
    }
}

impl<T> std::ops::Deref for Fit<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Fit<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Check a state's schema version before dispatching to a model's `restore`.
///
/// Layout migrations do not live here: a model whose layout changed accepts
/// every version it can convert in its own `Deserialize`, so by the time a
/// `State` exists the migration has already happened. The version is not
/// visible inside a model's `Deserialize`, so a loader tells the old layout
/// by its shape, the way `sgd`'s `SgdV3` checks the current one. No
/// converter is live at the minimum schema (docs/PLAN.md tasks 194-202).
/// This gate rejects versions no model can convert, and a version between
/// two releases that only a development build wrote ([`loads_schema`]).
pub fn check_schema(state: &State) -> Result<(), StateError> {
    if !loads_schema(state.schema_version) {
        return Err(StateError::SchemaVersion {
            found: state.schema_version,
            current: SCHEMA_VERSION,
        });
    }
    Ok(())
}

/// The largest magnitude of a feature, target or weight a model has to cope
/// with. Any value beyond it is missing, like a null or a NaN ([`usable`]):
/// to the plumbing (`rheon-polars`), which hands one to no model but
/// [`crate::Audit`], and to every model itself, which refuses one by the rule
/// [`OnlineModel`] states (docs/PLAN.md task 183) -- `audit` counts it.
///
/// Every model must keep a finite state, and go on learning, through any row
/// within the bound -- including a weight of `1e100` and a feature of `1e100`
/// on the same row -- and its predictions must return to a clean copy's once
/// such a row has decayed (`tests/model_contract.rs`, docs/IMPROVEMENTS.md
/// C2). The bound is where that is provable with `f64`: squares of `1e100`
/// still fit, products of a weight and a square (`1e300`) still fit.
pub const INPUT_BOUND: f64 = 1e100;

/// Is a feature, target or weight value one a model learns from? Null
/// (extracted as NaN), NaN, infinities and magnitudes beyond [`INPUT_BOUND`]
/// are all "missing": a feature or weight that is not usable makes the row
/// one of weight 0 that keeps nothing of its own, and a target that is not
/// usable is absent, predict-only ([`OnlineModel`]'s rule; docs/PLAN.md §3,
/// docs/IMPROVEMENTS.md C2). The plumbing (`rheon-polars`) reads values by
/// this one definition too: it skips such a row, and makes such a target
/// predict-only.
#[inline]
pub fn usable(v: f64) -> bool {
    // One comparison: it is false for a NaN and for either infinity, so it
    // is `v.is_finite() && v.abs() <= INPUT_BOUND` without a second test.
    v.abs() <= INPUT_BOUND
}

/// The smallest magnitude of a weight other than 0 that a model is handed,
/// the bound [`INPUT_BOUND`] sets from above mirrored below: a raw weight is
/// exactly 0 or in `[1e-100, 1e100]` in magnitude. A weight below it in
/// magnitude is missing, as one past [`INPUT_BOUND`] is ([`usable_weight`]).
///
/// The floor is where every weighted sum the models keep stays a normal
/// double at no cost a row: the square of a weight (`1e-200`), which the
/// Kish counts, a sandwich's meat and the windowed moments sum, and a weight
/// carried through a held median's rescales of `2^-512`, all stay above the
/// least normal double (`2.2e-308`). Below about `1e-162` a weight's square
/// is 0, and below `2.2e-308` the weight itself has lost precision, so each
/// of those sums would read a row as nothing or as noise. A weight of 0 is a
/// row that learns nothing (hard rule 9), not a small weight.
pub const WEIGHT_FLOOR: f64 = 1e-100;

/// Is a weight one a model learns from: exactly 0 (a row that learns
/// nothing), or [`usable`] and at least [`WEIGHT_FLOOR`] in magnitude. A
/// weight that is not is missing, as a null is: the plumbing skips the row,
/// as it skips one whose weight is past [`INPUT_BOUND`]. Two compares
/// beside [`usable`]'s one, without a branch.
#[inline]
pub fn usable_weight(w: f64) -> bool {
    let a = w.abs();
    (a <= INPUT_BOUND) & ((a >= WEIGHT_FLOOR) | (a == 0.0))
}

/// Is a float clock value one a stream takes: finite and within
/// [`INPUT_BOUND`] in magnitude, as a feature is. A float clock past it is
/// refused where a clock that is not finite is: the span between two such
/// values (`1e308 - (-1e308)`) is past the largest double, where two values
/// within the bound are at most `2e100` apart.
#[inline]
pub fn usable_clock(t: f64) -> bool {
    usable(t)
}

/// [`usable`] over every value of a row. Not `Iterator::all`: its early
/// exit is worth nothing on rows that are nearly always usable, and a plain
/// fold over the compare vectorises where the exit does not.
#[inline]
pub fn all_usable(row: &[f64]) -> bool {
    row.iter().fold(true, |ok, &v| ok & usable(v))
}

/// Every present target [`usable`]: a fold, as [`all_usable`] is.
#[inline]
fn targets_usable(y: &[Option<f64>]) -> bool {
    y.iter().fold(true, |ok, v| ok & v.is_none_or(usable))
}

/// The targets as a model reads them: one that is not [`usable`] is absent.
fn usable_targets(y: &[Option<f64>]) -> Vec<Option<f64>> {
    y.iter().map(|v| v.filter(|t| usable(*t))).collect()
}

/// The [`Step`] of a row with a feature that is not usable: `s` with NaN in
/// every slot and in every number of its `extra`, and its `n_eff`.
pub(crate) fn reports_nothing(mut s: Step) -> Step {
    s.pred.fill(f64::NAN);
    // Every variant by name, so a new one is filled here or fails to build
    // (review 584 M22-7: `Huber`'s scale passed through a wildcard).
    match s.extra.as_mut() {
        Some(Extra::Lasso { lam_selected }) => lam_selected.fill(f64::NAN),
        Some(Extra::Huber { scale }) => scale.fill(f64::NAN),
        Some(Extra::VectorAr { values })
        | Some(Extra::Kalman { values })
        | Some(Extra::LeafInterval { values })
        | Some(Extra::LeafIntervalAndCounts { values, .. })
        | Some(Extra::Tobit { values }) => values.fill(f64::NAN),
        Some(Extra::Krls { n_atoms }) => *n_atoms = f64::NAN,
        Some(Extra::EwRidge { pred_std }) => pred_std.fill(f64::NAN),
        Some(Extra::Glm { se_eta }) => se_eta.fill(f64::NAN),
        // A count of the state's own changes reads no input.
        Some(Extra::Counts { .. }) => {}
        None => {}
    }
    s
}

/// What every model's [`OnlineModel::step`] does first: the rule the trait
/// states for a value that is not [`usable`]. `None` for a row whose every
/// value is usable, which the model then learns as it stands. Otherwise the
/// row's [`Step`], the row learned by the rule:
///
/// - a target that is not usable is absent;
/// - a row with a feature or a weight that is not usable is the same row at
///   weight 0, with every feature 0. What a row of weight 0 leaves does not
///   depend on its features, which a zero weight reads into no moment, ring,
///   warm-up buffer or likelihood (hard rule 9, held by
///   `tests/model_contract.rs` against the row itself at weight 0), so this
///   is that row's state with nothing of the row's own in it. And no `0 · d`
///   meets a feature that is not a number: a zero-weight update forms one
///   for each feature, and `0 · NaN` is NaN (docs/PLAN.md tasks 181-183);
/// - such a row reports nothing where a feature is not usable, and what
///   [`OnlineModel::predict_with`] reports, which never reads a weight,
///   where only the weight is not.
///
/// The row goes back through the model's own `step`, every value usable,
/// so the zero-weight path it takes is the one every row of weight 0 takes.
/// A model that reads no features hands in an empty `x`.
///
/// The check is inlined into every `step` and the refusal is not: the
/// refusal steps the row again, so a `step` that called the whole of it
/// called into a cycle the compiler would not inline, and a step of two
/// features paid 12% for it (docs/PLAN.md task 183).
#[inline(always)]
pub(crate) fn refused_step<M: OnlineModel>(
    m: &mut M,
    x: &[f64],
    y: &[Option<f64>],
    d_clock: f64,
    weight: f64,
) -> Option<Step> {
    if all_usable(x) & usable(weight) & targets_usable(y) {
        return None;
    }
    Some(refuse(m, x, y, d_clock, weight, M::step))
}

/// [`refused_step`] for a model with a second way to step a row
/// (`Marginal::step_sharded`), which goes back through `step`, as `step`
/// goes back through itself.
#[inline(always)]
pub(crate) fn refused_by<M: OnlineModel>(
    m: &mut M,
    x: &[f64],
    y: &[Option<f64>],
    d_clock: f64,
    weight: f64,
    step: impl FnOnce(&mut M, &[f64], &[Option<f64>], f64, f64) -> Step,
) -> Option<Step> {
    if all_usable(x) & usable(weight) & targets_usable(y) {
        return None;
    }
    Some(refuse(m, x, y, d_clock, weight, step))
}

/// The refusal [`refused_step`] makes, for a row it found a value in that
/// is not usable.
#[cold]
#[inline(never)]
fn refuse<M: OnlineModel>(
    m: &mut M,
    x: &[f64],
    y: &[Option<f64>],
    d_clock: f64,
    weight: f64,
    step: impl FnOnce(&mut M, &[f64], &[Option<f64>], f64, f64) -> Step,
) -> Step {
    let (readable, weighed) = (all_usable(x), usable(weight));
    let y = usable_targets(y);
    if readable && weighed {
        return step(m, x, &y, d_clock, weight);
    }
    // The read reports the targets' weights before the row, as a step's
    // does, where the read itself gives none.
    let out = readable.then(|| {
        let mut read = m.predict_with(x, &y, d_clock);
        if read.target_n_eff.is_empty() {
            m.target_n_eff_into(&mut read.target_n_eff);
        }
        read.share_weights();
        read
    });
    let learned = step(m, &vec![0.0; x.len()], &y, d_clock, 0.0);
    out.unwrap_or_else(|| reports_nothing(learned))
}

/// What every model's [`OnlineModel::predict`] that reads its features does
/// first: `None` for a row whose features are all [`usable`], and for one
/// that is not, its [`Step`] -- nothing reported, `n_eff` as on any row,
/// read off the model with every feature 0, as [`refused_step`] learns it.
#[inline(always)]
pub(crate) fn refused_predict<M: OnlineModel>(m: &M, x: &[f64], d_clock: f64) -> Option<Step> {
    if all_usable(x) {
        return None;
    }
    Some(refuse_reading(m, x, d_clock))
}

/// The answer [`refused_predict`] gives for a row it refuses.
#[cold]
#[inline(never)]
fn refuse_reading<M: OnlineModel>(m: &M, x: &[f64], d_clock: f64) -> Step {
    reports_nothing(m.predict(&vec![0.0; x.len()], d_clock))
}

/// [`refused_predict`] for a model that reads a number out of the targets
/// slot ([`OnlineModel::predict_with`]), which is absent where it is not
/// [`usable`], as a target is.
#[inline(always)]
pub(crate) fn refused_predict_with<M: OnlineModel>(
    m: &M,
    x: &[f64],
    y: &[Option<f64>],
    d_clock: f64,
) -> Option<Step> {
    if all_usable(x) & targets_usable(y) {
        return None;
    }
    Some(refuse_reading_with(m, x, y, d_clock))
}

/// The answer [`refused_predict_with`] gives for a row it refuses.
#[cold]
#[inline(never)]
fn refuse_reading_with<M: OnlineModel>(m: &M, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
    let y = usable_targets(y);
    if all_usable(x) {
        m.predict_with(x, &y, d_clock)
    } else {
        reports_nothing(m.predict_with(&vec![0.0; x.len()], &y, d_clock))
    }
}

/// What a chunk's rows can do to the size of a window's snapshots
/// ([`OnlineModel::window_could_outgrow`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowGrowth {
    /// A row may have one target and lack another, which parts the Grams of
    /// targets that shared one.
    pub parts: bool,
    /// A row may have a weight other than 1, or be learned late, which gives
    /// a fit with a `prior_weight` a mean weight to keep.
    pub weighs: bool,
}

/// One row in, one [`Step`] out (docs/PLAN.md §2).
///
/// Invariants:
/// - `pred` uses state *before* the update with this row (out-of-sample by
///   construction);
/// - deterministic given input order;
/// - no allocation in the hot path after warmup (buffers preallocated);
/// - the state stays finite, and the model keeps learning, after any row.
///
/// `x` excludes the intercept (the model adds it if configured); `y[j] = None`
/// means predict-only for target j; `d_clock` is already capped/gap-adjusted
/// (see [`crate::ClockState`]); `weight >= 0` scales the row, and `0`
/// learns nothing: `step` at weight 0 ages the state by `d_clock`. To give
/// a zero-weight row no place in any clock (CLAUDE.md's rule 9: it counts
/// in no clock), score it with [`Self::predict`] and carry its step into
/// the next row's `d_clock`, as the bank does; what else a stepped
/// zero-weight row does to a model's own clock window is the model's.
///
/// **A value that is not [`usable`]** -- not a number, infinite, or beyond
/// [`INPUT_BOUND`] -- is refused, by every model the same way
/// (docs/PLAN.md task 183), but [`crate::Audit`], which counts it
/// (task 223 (b)):
///
/// 1. A target that is not usable is absent: predict-only for that target.
///    So is a number read out of the targets slot (`bocpd`'s hazard,
///    `hmm`'s exogenous value), in [`Self::predict_with`] too.
/// 2. A row with a feature or a weight that is not usable is learned as a
///    row of weight 0 that keeps nothing of its own. Its `d_clock` ages the
///    state as a zero weight does, and nothing of its values enters the
///    state: no moment, ring slot, warm-up row, count, cluster or
///    likelihood. `n_eff` and every decayed weight are `λ^d` times what they
///    were: the row is not counted, as the plumbing, which skips it, never
///    counts it.
/// 3. A row with a feature that is not usable reports nothing, NaN in every
///    slot and in `extra`, from `step` and `predict` alike, and `n_eff` as
///    any row does. A row whose weight alone is not usable reports what
///    `predict` does, which never reads a weight.
///
/// `tests/model_contract.rs` holds every model to the three, against the
/// same row at weight 0 with the feature finite, whose state the refused
/// row's must equal byte for byte.
///
/// ```
/// use rheon_core::{Holt, HoltCfg, OnlineModel};
///
/// // Holt's linear trend has no features, so `x` is empty.
/// let mut model = Holt::new(HoltCfg {
///     horizons: Vec::new(),
///     n_targets: 1,
///     level_half_life: 2.0,
///     trend_half_life: 4.0,
///     min_weight: 2.0,
///     trend: true,
///     ..Default::default()
/// })?;
/// for t in 0..60 {
///     model.step(&[], &[Some(t as f64)], 1.0, 1.0);
/// }
///
/// // A missing target is predict-only: the forecast extrapolates one clock
/// // unit ahead and nothing is learned from the row.
/// let step = model.step(&[], &[None], 1.0, 1.0);
/// assert!((step.pred[0] - 60.0).abs() < 1e-3);
///
/// // A zero weight learns nothing, however wild the target: the
/// // coefficients (here `[level, trend]`) do not move.
/// let before = model.coefficients();
/// model.step(&[], &[Some(1e9)], 1.0, 0.0);
/// assert_eq!(model.coefficients(), before);
///
/// // `predict` is the step's answer without the step: the forecast three
/// // clock units past the last row. Neither row above was learned from, so
/// // `holt` extrapolates from its last observation (level 59, trend 1) over
/// // their two clock units as well, `59 + 5·1`. Nothing -- not even the
/// // clock -- has moved.
/// let ahead = model.predict(&[], 3.0);
/// assert!((ahead.pred[0] - 64.0).abs() < 1e-3);
/// assert_eq!(model.predict(&[], 3.0), ahead);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait OnlineModel: Sized {
    /// One row: the [`Step`] predicted before the row's update, then the
    /// update. The step into a new [`Step`] ([`Self::step_into`]), which a
    /// model does not override.
    ///
    /// The targets' weights are read into a vector this thread keeps
    /// ([`STEP_WEIGHTS`]) and handed back with the `Step` only where they
    /// say something its `n_eff` does not ([`Step::share_weights`]), so a
    /// model whose targets all read the shared weight makes one vector a
    /// row here, its `pred`, as a model that keeps no weight per target.
    fn step(&mut self, x: &[f64], y: &[Option<f64>], d_clock: f64, weight: f64) -> Step {
        let mut out = Step {
            target_n_eff: STEP_WEIGHTS.take(),
            target_kish: STEP_KISH.take(),
            ..Step::default()
        };
        self.step_into(x, y, d_clock, weight, &mut out);
        STEP_KISH.set(std::mem::take(&mut out.target_kish));
        let kept = if out.target_n_eff.is_empty() {
            std::mem::take(&mut out.target_n_eff)
        } else {
            let own = out.target_n_eff.clone();
            std::mem::replace(&mut out.target_n_eff, own)
        };
        STEP_WEIGHTS.set(kept);
        out
    }

    /// [`Self::step`], its [`Step`] written into `out` in place of a new
    /// one: every slot of `pred` (resized to the row's slot count), `n_eff`
    /// and `extra`, whatever `out` held before. A caller that keeps one
    /// `Step` across rows -- the bank does, one per model instance -- reuses
    /// its buffers, `pred` and any `extra`'s, where a new `Step` a row is a
    /// heap allocation and a free a row: on Linux, a third of the cheapest
    /// model's row (`holt`'s, 250 of its 679 instructions). The numbers and
    /// the state are `step`'s to the bit, which `tests/model_contract.rs`
    /// holds for every model on a buffer left with another row's values.
    ///
    /// Every model implements this, and `step` is provided from it, so no
    /// model's row allocates its answer: a model writes into `out.pred`
    /// (`clear` and `resize`, or its own fill), sets `out.n_eff`, and
    /// reuses `out.extra`'s vector where the variant it emits is already
    /// there. The model's report of why it withheld -- [`Step::withheld`]
    /// and [`Step::target_n_eff`] -- is this method's: the model's own wait
    /// ([`Self::own_reason`]) and its targets' weights, read before the row,
    /// unless the row's read names its own (the weights of a window trimmed
    /// at the row; a reason where it waits for none), then the nulls it can
    /// name from the read ([`Self::name_nulls`]). A model implements
    /// [`Self::step_row_into`], which this wraps.
    #[inline]
    fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // Both read from the state before the row. The weights go into the
        // buffer the row reports, which a model whose read moves them writes
        // over in place: a buffer taken out and put back was a new vector a
        // row for every such model (rheon-bench's `allocations`). A row with
        // a value that is not usable is refused (`refused_step`), which
        // writes the `Step` anew from the step of the row without them,
        // weights and all.
        let own = self.own_reason();
        out.withheld = Reason::None;
        out.target_n_eff.clear();
        if !self.row_writes_weights() {
            self.target_n_eff_into(&mut out.target_n_eff);
        }
        out.target_kish.clear();
        self.target_kish_into(&mut out.target_kish);
        self.step_row_into(x, y, d_clock, weight, out);
        if own != Reason::None {
            out.withheld = own;
        }
        self.name_nulls(out);
        out.share_weights();
    }

    /// Whether [`Self::step_row_into`] writes `out.target_n_eff` on every
    /// row, whatever path it takes, so that the weights [`Self::step_into`]
    /// reads before the row would only be written over: such a model is
    /// spared that read. `false` -- hence the default -- reads them.
    #[inline]
    fn row_writes_weights(&self) -> bool {
        false
    }

    /// Name the nulls of a read whose cause the model knows from the read
    /// itself ([`Step::withhold`]): a `pca` component it has not told apart
    /// from a neighbour, an `isotonic` fit read beyond the rows that
    /// identify it, a lag model's read whose lags are not in hand. It reads
    /// the report and the model's configuration, never its state, which a
    /// step has moved past the read by the time it is called. Called after
    /// every step ([`Self::step_into`]) and every read without one
    /// ([`Self::report_read`]); a model whose every null is named in its
    /// read, or by its floor, does nothing -- hence the default.
    #[inline]
    fn name_nulls(&self, _out: &mut Step) {}

    /// The reason the model's next read withholds for, from its state as it
    /// stands, whatever the row: a warm-up holding its first rows to seed
    /// itself from, a start waiting on rows that identify or settle its fit,
    /// a fit solved past the condition that keeps a digit. A step reports
    /// it ([`Self::step_into`] sets it before the model's row, which may
    /// name a reason of the read's own in its place), and so does a read
    /// without the step ([`Self::predict_reported`]). [`Reason::None`] for
    /// a model with no such wait -- hence the default.
    #[inline]
    fn own_reason(&self) -> Reason {
        Reason::None
    }

    /// [`Self::predict_with`] with the model's report of why it withholds:
    /// [`Self::own_reason`] where the model waits, else the read's own
    /// reason ([`Step::withhold`]). What a step reports for the row, but for a
    /// reason that names the row's update rather than its read
    /// ([`Reason::TargetNotPositive`]).
    fn predict_reported(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        let mut s = self.predict_with(x, y, d_clock);
        self.report_read(&mut s);
        s
    }

    /// Complete a read's report ([`Self::predict_reported`]) on `s`, a read
    /// without the step: the model's own wait over the read's reason, and
    /// the targets' weights as the state has them where the read gave none.
    #[inline]
    fn report_read(&self, s: &mut Step) {
        self.name_nulls(s);
        let own = self.own_reason();
        if own != Reason::None {
            s.withheld = own;
        }
        if s.target_n_eff.is_empty() {
            self.target_n_eff_into(&mut s.target_n_eff);
        }
        if s.target_kish.is_empty() {
            self.target_kish_into(&mut s.target_kish);
        }
        s.share_weights();
    }

    /// The row's step into `out` ([`Self::step_into`]), on a buffer whose
    /// `withheld` is [`Reason::None`] and whose `target_n_eff` holds the
    /// targets' weights before the row ([`Self::target_n_eff_into`]): every
    /// slot of `pred`, `n_eff` and `extra` written whatever `out` held
    /// before, and the read's own reason, and its weights written over those
    /// in place, where the model has them.
    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    );
    /// The [`Step`] that [`Self::step`] would return for this row, without
    /// the update: the same `pred`, the same `n_eff`, the same `extra`, and
    /// the state untouched. `d_clock` is the clock elapsed since the last
    /// learned row -- a trend model (`holt`) extrapolates over it, on top of
    /// the clock since its target was last observed, and a proximal model
    /// (`ftrl`) sees its accumulators decayed by it; the
    /// coefficient models ignore it, since decay alone never moves a mean.
    ///
    /// `tests/model_contract.rs` holds every model to the equality
    /// `predict(x, d) == step(x, y, d, w)` on `pred`, `n_eff` and `extra`,
    /// row by row (docs/ENHANCEMENTS.md E31).
    fn predict(&self, x: &[f64], d_clock: f64) -> Step;

    /// [`Self::predict`] for a model that reads a number out of the
    /// **targets** slot rather than regressing it: `bocpd`'s hazard column
    /// and `hmm`'s exogenous column ride there, the way a label does, and
    /// `predict` alone cannot see them -- so it answered from the
    /// configured default and disagreed with the step on every row where
    /// the column differed from it.
    ///
    /// The default ignores `y`, which is right for every model that only
    /// regresses its targets: `predict` is out-of-sample precisely because
    /// it does not read the row's answer.
    fn predict_with(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        let _ = y;
        self.predict(x, d_clock)
    }

    /// [`Self::predict_with`] into the caller's buffer, which it overwrites
    /// in full: the same `pred`, `n_eff` and `extra`, bit for bit. The
    /// default forms the step and moves it in, so only a model that fills
    /// the buffer in place (`ewridge`) keeps the buffer's `pred` list
    /// between rows.
    fn predict_with_into(&self, x: &[f64], y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        *out = self.predict_with(x, y, d_clock);
    }

    /// [`Self::predict_with`] as the same model built with `min_weight =
    /// floor` and no target's own floor gives it, from the state as it
    /// stands: at `floor = 0`, the model's own prediction for the row, which
    /// its floor withholds from the output and nothing else. A bank folds it
    /// into the statistics that rank and scale its slots, so that a floor,
    /// which withholds output only, does not move them (task 278, batch
    /// 17). The floor is set for the read and put back, so the model is left
    /// as it was, to the bit.
    ///
    /// `tests/model_contract.rs` holds every model that predicts a target
    /// to it: on every row, the twin built with `min_weight = floor` and fed
    /// the same rows predicts this, to the bit. The default is
    /// `predict_with`, right for a model with no floor, and kept by the
    /// models whose output a bank forms no residual from (the unsupervised
    /// ones, `ew_class`, `seqtest`, `marginal`).
    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let _ = floor;
        self.predict_with(x, y, d_clock)
    }

    /// Drop whatever this model keeps that is indexed by *rows back* -- a
    /// ring of past feature vectors, a partially filled window -- because
    /// the rows behind it are no longer adjacent to the next one
    /// (docs/PLAN.md task 47).
    ///
    /// The stream calls it on a **session change** and on a **capped clock
    /// gap** ([`crate::ClockAdvance::capped`]), and on nothing else: a reset
    /// already rebuilds the model, and an ordinary gap is what decay is for.
    /// A model with no row-lagged state does nothing, which is every model
    /// but the ones that keep one -- hence the default.
    ///
    /// It is **not** a reset: means, co-moments, coefficients and `n_eff`
    /// are untouched. Only the lags go.
    fn clear_lags(&mut self) {}

    /// The next learned row's place on the decayed clock, held exactly
    /// ([`crate::Stamp`], docs/PLAN.md task 175). A caller that keeps one
    /// hands it before each [`Self::step`] -- the stream does, from
    /// [`crate::ClockState::advance_stamped`] -- and a model with a window
    /// keys that row's snapshot by it, and decides its edge and its snapshot
    /// spacing from it. A step handed none takes the model's own clock,
    /// summed from the `d_clock`s it is stepped with, as every window did
    /// before. Decay reads `d_clock` either way. A model without a window has
    /// no edge to decide -- hence the default, which ignores it.
    fn stamp_next(&mut self, _stamp: crate::Stamp) {}

    /// [`Self::stamp_next`] on a stream with no clock column, whose clock
    /// is the row count: each row is one clock unit and the first row is 1,
    /// so the model's start is a row before its first row, as the stream
    /// counts `coef_every` (task 278, D13). A cadence counted from the start
    /// on the stamps -- `micro`'s `prune_every`, `ewridge`'s `solve_every`
    /// -- is then reached on the row its row cap is: `prune_every = n` on
    /// the `n`-th row, as `max_rows_between_prunes = n`, not the row after.
    /// A window reads the stamp as it reads any, hence the default.
    fn stamp_next_on_rows(&mut self, stamp: crate::Stamp) {
        self.stamp_next(stamp);
    }

    /// Bring the model to the read of a row about to be predicted at
    /// `stamp` (PLAN 688; TIME-RULES rule 4): a model that cuts a window
    /// from snapshots of its running sums drops the snapshots that have left
    /// the window there, and runs a solve a learned row brought due, or
    /// solves again where its fit was solved at a cut that has since moved
    /// ([`crate::FitAge`]). The caller settles a row with weight before it
    /// reads anything of the model for the row; a step settles at its own
    /// stamp first ([`Self::settle_step`]), so a caller that settled at that
    /// stamp has the step find nothing to do. It learns nothing and moves no
    /// clock and no schedule. A model without such a window does nothing --
    /// hence the default.
    fn settle(&mut self, _stamp: crate::Stamp) {}

    /// [`Self::settle`] at the stamp the next step takes: the one
    /// [`Self::stamp_next`] handed, or the model's clock `d_clock` on.
    fn settle_step(&mut self, _d_clock: f64) {}

    /// The next step neither settles nor reads a settled fit: it predicts
    /// from the model as it stands. A row learned only after its target is
    /// known, under a delay, is not the row predicted, and a burst of such
    /// rows is read by the one settle of the row that releases them (PLAN
    /// 688). Not state: it applies to the next step and the step clears it.
    fn hold_settle(&mut self) {}

    /// The next step's row is learned late, behind rows already learned, and
    /// its weight is the row's own times `age`, the decay between the two
    /// (above 0, and 1 where the model decays nothing), and `clock` how far
    /// apart they are in clock units. A model that reads the rows' mean
    /// weight counts the row at `age`, not as a light row; a sum with a decay
    /// of its own takes the row's own weight at that decay over `clock`,
    /// which `age` does not say where the model decays nothing. Not state: it
    /// applies to the next step and the step clears it. Hence the default,
    /// for a model whose sums take the decayed weight and nothing else: one
    /// that keeps a count of rows, a mean weight, an undecayed sum, a sum with
    /// a decay of its own, or one with the decay and the weight at different
    /// powers takes it.
    fn hold_row_age(&mut self, _age: f64, _clock: f64) {}

    /// The next step's row was predicted at the place `at` on the stream's
    /// elapsed clock and is learned at the place `learned`, that of the row
    /// that released it or its own ([`crate::ClockAdvance::elapsed_stamp`]):
    /// the rows predicted before `learned` waited beside it, and what happened
    /// meanwhile is in all of their targets. Handed at every learned row of a
    /// stream that may hold rows back, and at none of one that cannot. Not
    /// state: it applies to the next step and the step clears it. Hence the
    /// default, for a model that does not judge how far its rows are apart.
    fn hold_places(&mut self, _at: crate::Stamp, _learned: crate::Stamp) {}

    /// A copy of the model that a read at `stamp` without the step reads,
    /// where it differs from the model itself (PLAN 688; TIME-RULES rule
    /// 5): the window cut at `stamp`, and a due solve run, or a fit solved at
    /// a cut that has moved solved again, in the copy alone. A row of weight
    /// 0 and `predict` read the copy, its fit and its readiness both, and
    /// leave the model as it was, so a row that teaches nothing moves no
    /// state (hard rule 9). `None` where the model's own read is the read:
    /// every model without such a window -- hence the default.
    fn read_copy_at(&self, _stamp: crate::Stamp) -> Option<Self> {
        None
    }

    /// Which window a read at `stamp` reads, where it differs from the
    /// model's own read ([`Self::read_copy_at`]): two reads with the same
    /// key, with nothing learned between them, read the same copy, so a run
    /// of reads makes one. `None` where the model's own read is the read.
    fn read_key_at(&self, _stamp: crate::Stamp) -> Option<crate::CutKey> {
        None
    }

    /// Whether a read at `stamp` reads the copy `key` was made for:
    /// [`Self::read_key_at`]`(stamp)` the same as `key`, which was that of
    /// an earlier read with nothing learned since. A model with a ring of
    /// snapshots answers without walking it ([`crate::Snapshots::cut_holds`]);
    /// the default walks it.
    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.read_key_at(stamp).is_some_and(|k| k.same(key))
    }

    /// [`Self::read_copy_at`], handed `old`, an earlier copy no longer
    /// read, whose buffers that are not state the new copy may take rather
    /// than form afresh. The copy is the same to the bit. The default drops
    /// `old`.
    fn read_copy_reusing(&self, stamp: crate::Stamp, _old: Self) -> Option<Self> {
        self.read_copy_at(stamp)
    }

    /// [`Self::stamp_next`] (or [`Self::stamp_next_on_rows`], `on_rows`)
    /// for a row the model is about to learn, handed `read`: the copy
    /// [`Self::read_copy_at`] made for an earlier read with nothing learned
    /// since, whose [`Self::read_key_at`] is this row's. That copy is the
    /// model settled at this row's read in everything but its ring and the
    /// stamps it is handed, so a model may take its settled fit from it
    /// rather than run the same solve a second time: a run of rows of
    /// weight 0 then costs one solve, not two (PLAN 688's cost). The model
    /// is left bit for bit as `stamp_next` leaves it. The default ignores
    /// the copy.
    fn stamp_next_taking(&mut self, stamp: crate::Stamp, on_rows: bool, _read: Self) {
        if on_rows {
            self.stamp_next_on_rows(stamp);
        } else {
            self.stamp_next(stamp);
        }
    }

    /// The read of a model already settled at the row's stamp, or of the
    /// copy [`Self::read_copy_at`] gave for it: [`Self::predict_with_into`]
    /// without the check for a copy. The default is that read.
    fn predict_settled_into(&self, x: &[f64], y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        self.predict_with_into(x, y, d_clock, out);
    }

    /// [`Self::predict_with_floor`] of a model already settled at the row's
    /// stamp, or of the copy [`Self::read_copy_at`] gave for it.
    fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let _ = floor;
        let mut out = Step::default();
        self.predict_settled_into(x, y, d_clock, &mut out);
        out
    }

    /// A copy whose fit holds every learned row, for a field read after the
    /// row is learned (`coef`, `support_coef`, `se_coef`, the coefficient
    /// accessors): where a solve is due and waits for the next read, the
    /// copy runs it at the cut of the last read (PLAN 688). `None` where the
    /// model's fit is that fit -- hence the default.
    fn solved_copy(&self) -> Option<Self> {
        None
    }

    /// Whether the last read found the model's window empty, no snapshot
    /// inside it ([`crate::Snapshots::settle`]; PLAN 671): the read is then
    /// withheld. `false` for a model without such a window.
    fn window_emptied(&self) -> bool {
        false
    }

    /// The raw clock value of the row the next step or prediction is for,
    /// as the clock column gives it: integer nanoseconds, the integer or the
    /// double, never the decayed clock that `gap_cap` and `session_gap`
    /// shorten (task 488). A seasonal `holt` reads its row's phase from it;
    /// a stream with no clock column hands none, and the model reads its
    /// own clock, the sum of its steps. Every other model ignores it --
    /// hence the default.
    fn clock_next(&mut self, _clock: crate::ClockValue) {}

    /// A row with a weight that the stream passed over, so that the model
    /// never sees it: at raw clock `clock` for a row with a missing value,
    /// and `None` for one whose place in the stream is not known, a step
    /// back skipped. `rcov`'s spot reading takes the clock a return covers
    /// from the row before it, whether or not that row was learned. Every
    /// other model ignores it -- hence the default.
    fn row_skipped(&mut self, _clock: Option<crate::ClockValue>) {}

    /// [`Self::predict_with_into`] for a row at raw clock `clock`
    /// ([`Self::clock_next`]), on a model shared for scoring, which no hook
    /// can be handed to. The default ignores the clock.
    fn predict_at_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        clock: Option<crate::ClockValue>,
        out: &mut Step,
    ) {
        let _ = clock;
        self.predict_with_into(x, y, d_clock, out);
    }

    /// Bound this model's window, if it has one ([`crate::WindowBudget`]).
    /// Configuration, not state: a caller sets it after building or
    /// restoring the model, and a model without a window ignores it --
    /// hence the default.
    fn set_window_budget(&mut self, _budget: Option<crate::WindowBudget>) {}

    /// Run the model's `k²` co-moment work on up to `threads` threads of
    /// the current rayon pool, never more than it has, [`usize::MAX`] being
    /// all of them ([`crate::EwCov::set_threads`]; docs/PLAN.md tasks 225
    /// and 253), to the same bits as on one. Configuration, not state: a
    /// caller sets it after building or restoring the model, and a model
    /// with no such work ignores it -- hence the default.
    fn set_gram_threads(&mut self, _threads: usize) {}

    /// Which edge of this model's window holds a row exactly one window old
    /// ([`crate::WindowClosed`]; docs/PLAN.md task 196): `Right`, the
    /// default a window is built with, or `Both`. Configuration that travels
    /// with the state, since what the ring has trimmed follows it: a caller
    /// sets it once, after building the model and before its first row, and a
    /// restored model keeps the one it was saved with. A model without a
    /// window ignores it -- hence the default.
    fn set_window_closed(&mut self, _closed: crate::WindowClosed) {}

    /// Set the weight-share cadence of a model that solves on a schedule
    /// (`ewridge`, `lasso`, `huber`, `quantile`; docs/PLAN.md task 115 (b)).
    /// Configuration from the spec: a caller sets it after building or
    /// restoring, so a state saved before the rule existed takes it on load;
    /// a model with no schedule ignores it -- hence the default.
    fn set_solve_share(&mut self, _share: Option<f64>) {}

    /// Let an explicit solve cadence's first period run on the default
    /// weight-share schedule (`since::FirstPeriod`; task 278): set by a
    /// spec on every model it builds, and taken by a model whose schedule
    /// is an explicit `solve_every` with no weight share. Configuration a
    /// state keeps, so a state written before it goes on as it was fitted;
    /// a model with no solve cadence ignores it -- hence the default.
    fn set_first_period_by_share(&mut self, _on: bool) {}

    /// The weight-share cadence this model runs by, if any.
    fn solve_share(&self) -> Option<f64> {
        None
    }

    /// What a refusing budget saw the window reach: its snapshots' bytes,
    /// and its cadence (`window_every` and `max_rows_between_snapshots`,
    /// doubled by any thinning). `None` while under budget, and for a model
    /// without a window.
    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        None
    }

    /// The bytes of state this model holds past half of its cap, once, as a
    /// pair `(bytes, cap)`, taken: the state's size is the data's where a
    /// window spans a stretch of the clock and holds the events in it, so it
    /// is read as the rows go in, and the first row to take it past half of
    /// the cap is said (the caller makes a notice of it). `None` for a model
    /// whose state the settings fix, and after it was taken.
    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        None
    }

    /// The bytes a row would have taken the state to, past its cap, as a
    /// pair `(bytes, cap)`: the model learns no row after it, and the caller
    /// refuses the run. `None` while under the cap, and for a model whose
    /// state the settings fix.
    fn state_over_cap(&self) -> Option<(u64, u64)> {
        None
    }

    /// Hold the state the data sizes to `cap` bytes: the group's
    /// `max_state_bytes` as the caller resolves it, `None` for the model's
    /// default. A cap is a setting of the run, not of the fit (review 584,
    /// P5-1): a state that fits under a smaller cap is a valid state under a
    /// larger one, as a state fitted on four shards is on eight. So a
    /// caller sets it again after restoring a model, and a state saved under
    /// one cap continues under another, checked against it at once
    /// ([`Self::held_state`]). A model whose state its settings fix ignores
    /// it -- they are checked against the cap when the model is built --
    /// hence the default.
    fn set_state_cap(&mut self, _cap: Option<u64>) {}

    /// Whether the half-of-the-cap warning of the state the data sizes was
    /// raised: the latch a caller reads to say a notice once a group. `false`
    /// for a model whose state the settings fix.
    fn state_warned(&self) -> bool {
        false
    }

    /// Set that latch with no warning of the model's own: the caller said
    /// it for the group the model's state is a part of. No change of what
    /// the model learns or refuses.
    fn mark_state_warned(&mut self) {}

    /// The bytes the state the data sizes holds now, counted as its run-time
    /// check counts them, and the cap they are held to: `(held, cap)`. A
    /// load refuses a state past the caller's cap in the cap's own words,
    /// and the bank's total reads the held bytes. `None` for a model whose
    /// state its settings fix.
    fn held_state(&self) -> Option<(u64, u64)> {
        None
    }

    /// The bytes the state holds now, as the model's own accountant counts
    /// them, for a model whose rows grow its state within what its settings
    /// or its cap allow and stop there -- a tree's leaves, a forest's
    /// points, a sketch's centroids, live runs, atoms, a start's buffer --
    /// so that it is not a state the cap refuses ([`Self::held_state`]) but
    /// is not the size of a fresh one either. What the bank's total counts
    /// the model at, in place of [`Self::held_state`]'s bytes where both are
    /// given (2.1.0 counted such a group at a fresh group's bytes, 40-730
    /// times below its file). `None` for a model whose state its settings
    /// fix at the first row.
    fn grown_bytes(&self) -> Option<u64> {
        None
    }

    /// For a model whose settings fix its state, the bytes its first solve
    /// adds, at most, while it has not solved yet, as the compact encoding
    /// counts them (9 a number, 5 a header): a fit of several slots, the
    /// statistics a solve leaves, a `k x k` posterior. So too what its first
    /// rows add (a scaler's warm-up, the weights' own sizes). A caller that sizes
    /// a fresh model against a cap adds them to the state it holds, so the
    /// count is what the model will hold once it has learned. 0 for a model
    /// whose state holds at its first row all it will, and once a solve has
    /// run.
    fn unsolved_fit_bytes(&self) -> u64 {
        0
    }

    /// The most one learned row can add to [`Self::held_state`]'s bytes, so
    /// a caller knows before it runs `n` rows whether they could take the
    /// state past its cap: if so it runs them on a copy first and refuses
    /// the chunk whole, the state left as it was (review 584, P5-1). `None`
    /// where no bound is known -- a sketch whose buckets the values place,
    /// or a model whose state its settings fix -- and there the run's own
    /// refusal stops it.
    fn state_row_bytes(&self) -> Option<u64> {
        None
    }

    /// Sliding clock-span occupancy bound for [`Self::held_state`], where the
    /// model's data-sized state is bounded by a single sliding clock window.
    /// `None` falls back to the eviction-free row bound in the cap pre-pass.
    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        None
    }

    /// The window's ring as a [`crate::WindowShadow`], for a caller that
    /// must know before it runs rows whether they would take the ring past
    /// a refusing budget (docs/PLAN.md task 115 (d)). `None` for a model
    /// without a window.
    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        None
    }

    /// Whether `rows` learned rows could take this model's window past a
    /// refusing budget: [`crate::WindowShadow::could_refuse`] of its shadow,
    /// read from the ring without copying it, so a caller asks this of every
    /// chunk and forms a shadow only where it answers yes. `false` for a
    /// model without a window.
    fn window_could_refuse(&self, _rows: usize) -> bool {
        false
    }

    /// Whether this model's snapshots can grow on `rows` learned rows of the
    /// kind `growth` says, and the ring then pass a refusing budget: the
    /// most bytes one can reach ([`crate::WindowShadow::grown`]). A row can
    /// split a Gram its targets shared, in the model and, learned late, in
    /// the snapshots after it. `None` where no snapshot can grow, or the
    /// ring fits every one at its largest.
    fn window_could_outgrow(&self, _rows: usize, _growth: WindowGrowth) -> Option<usize> {
        None
    }

    /// The bytes a hard window's ring of snapshots holds, as its
    /// `window_budget` counts them: what the bank's total adds up beside the
    /// other parts of a group's state (review 584, P5-4). 0 for a model
    /// without a window.
    fn window_bytes(&self) -> u64 {
        0
    }

    /// Each target's own accumulated weight, with `n_eff`'s meaning --
    /// before this row's update and before its own decay, and inside the
    /// window under one -- for the per-target `min_weight` gate: the stream
    /// checks each target's threshold against its own weight, where the
    /// shared `n_eff` is the feature side's, the same for every target
    /// (review 2026-09-12, S2). Clears and fills `out`, an entry a target,
    /// and says whether it did; a model that keeps no weight per target
    /// leaves every target on the shared `n_eff` -- hence the default.
    fn target_n_eff_into(&self, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Whether the model's `min_weight` floor reads each target's Kish
    /// effective size `(Σw)²/Σw²` of the rows its fit is read from, rather
    /// than their weight `Σw`: set where the floor is the default, a count
    /// of the fit's unknowns, which a count of rows meets whatever the
    /// weights' scale ([`Self::set_min_weight_kish`]). The weight a row
    /// reports, `n_eff`, is the weight either way (hard rule 8). `false`
    /// for a model whose floor reads the weight -- hence the default.
    fn min_weight_kish(&self) -> bool {
        false
    }

    /// Have the `min_weight` floor read Kish's size ([`Self::min_weight_kish`])
    /// or the weight. A model that reads Kish's size from sums it keeps for
    /// another purpose needs nothing more; one that keeps none starts them
    /// here, from the weight it holds read as a count of rows. A model with
    /// no such floor ignores it -- hence the default.
    fn set_min_weight_kish(&mut self, _on: bool) {}

    /// Each target's Kish effective size of the rows [`Self::target_n_eff_into`]'s
    /// weight is of, before this row's update, where the floor reads it
    /// ([`Self::min_weight_kish`]): `(Σw)²/Σw²`, both sums aged alike (the
    /// squares by the square of the decay), inside the window under one,
    /// and 0 for a target with no weight. Clears and fills `out`, an entry
    /// a target, and says whether it did; `false` where the floor reads the
    /// weight -- hence the default.
    fn target_kish_into(&self, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Per output slot, how much estimation error is expected to inflate a
    /// prediction's error over the noise floor, read from the state before
    /// the row: `sqrt(1 + estimation variance / noise)`
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.1). For the stream, without a row:
    /// `ewridge`'s `sqrt(1 + edf / n_kish)`, the effective degrees of
    /// freedom the last solve used over Kish's effective sample size behind
    /// the slot's Gram; `rls`'s bound `sqrt(1 + k_total / n_kish)`; `lasso`'s
    /// `sqrt(1 + df / n_kish)` per path point, `df` the active count; and
    /// `kalman`'s mean field over the design, whose own statistic is per
    /// row ([`Self::error_inflation_gate_into`]). Infinite where it cannot
    /// be formed: before the first solve, where the Gram has no weight, and
    /// for `kalman` while `P` is unsized or the noise unknown. Clears and
    /// fills `out`, an entry a slot, and says whether it did. Every other
    /// model keeps the default, `false` -- `huber` and `quantile`, whose
    /// fits are not linear in the targets, the gradient models, which keep
    /// no second moment, and the scalar EW models, for which `1/n_kish` is
    /// a mean's variance -- and the spec refuses `max_error_inflation` for
    /// them (docs/PLAN.md task 116).
    fn error_inflation_into(&self, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// The noise gate's statistic for the row about to be stepped, `x` at
    /// `d_clock` after the last, for the gate at `limit`. Most models gate
    /// on the stream's [`Self::error_inflation_into`] and ignore the row;
    /// `kalman`'s is the row's own `sqrt(1 + z' P⁻ z / R)`, which needs the
    /// row's features and the process noise its clock gap adds. The gate
    /// reads only which side of `limit` each slot is on: exact wherever the
    /// ratio could reach `limit`, while below it a bound may stand in, so a
    /// model can skip work the gate would not look at (docs/PLAN.md task
    /// 140). The largest value is then exact whenever any slot is at or
    /// above `limit`. The default is the exact stream statistic.
    fn error_inflation_gate_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        let _ = (x, d_clock, limit);
        self.error_inflation_into(out)
    }

    /// Per output slot, the inflation `eps` a residual's spread is folded
    /// by, read from the state before the row ([`crate::inflation`]): the
    /// stream folds `resid² / eps²`, an estimate of the noise's variance
    /// from every row, and reports `sigma = eps · sqrt(fold)`, the error
    /// scale of the row it is shown on. `eps = sqrt(1 + p / (n_kish - p -
    /// 1))` with `p` the coefficients the slot's solve determines, not the
    /// exact `edf`, which is read lazily and only where a gate needs it, so
    /// `sigma` would move with which outputs a spec asks for. Infinite where
    /// it is not finite: the row is folded nowhere. `false`, and no row
    /// deflated, for a model with no such inflation or under
    /// [`crate::InflationForm::InSample`] -- hence the default.
    fn spread_inflation_into(&self, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Which statistic the noise gate reads and whether the spread is
    /// deflated ([`crate::InflationForm`]): set by a spec on every model it
    /// builds. Configuration a state keeps, so a state written before it
    /// goes on as it was fitted; a model with no gate ignores it -- hence
    /// the default.
    fn set_inflation_form(&mut self, _form: crate::InflationForm) {}

    /// Set the limit the noise gate withholds at, for a model that keeps
    /// whether its gate has opened (`rls` and a linear-Gaussian `kalman`
    /// under [`crate::InflationForm::Bound`]): a setting, not state, given as
    /// a spec builds the model and as a state loads. `√2` until it is. No
    /// other model has a use for it.
    fn set_inflation_limit(&mut self, _limit: f64) {}

    /// The same for *this* row's features, `x` at `d_clock` after the last
    /// row: `sqrt(1 + h(x))` per slot, `h(x)` the estimation variance of
    /// the row's prediction over the noise, so a row whose `x` leans on a
    /// direction the data never showed reads large where the stream average
    /// cannot see it. `ewridge`: `x' Σ̂⁻¹ x / n_kish` against the factor its
    /// fit came from; `rls`: `‖R⁻ᵀ z‖² s₂ / s₁` against its kept factor;
    /// `kalman`: `z' P⁻ z / R`, exact. One triangular solve or quadratic
    /// form per slot, `O(k²)`, which is why it rides on an opt-in field
    /// (`emit_error_inflation`). `false` for a model without one, `lasso`
    /// among them: it keeps no factor to read a leverage from.
    fn row_error_inflation_into(&self, _x: &[f64], _d_clock: f64, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Per output slot, the row's unscaled Gram leverage `x' Gd⁻¹ x` against
    /// the decayed Gram `Gd = lam * G` before this row (`h_unit`, length
    /// `n_slots`), and when `need_vec` is true the caller-unit vectors `Gd⁻¹ x`
    /// and `diag(Gd⁻¹)` (each length `n_slots * k_total`, laid out like
    /// `coefficients`). Implemented by `ewridge`, `rls`, and `kalman` for
    /// Cook's distance and DFBETAS.
    fn row_gram_leverage_into(
        &self,
        _x: &[f64],
        _d_clock: f64,
        _need_vec: bool,
        _h_unit: &mut Vec<f64>,
        _g_inv_x: &mut Vec<f64>,
        _diag_g_inv: &mut Vec<f64>,
    ) -> bool {
        false
    }

    /// Per output slot, the sampling variance of each coefficient in
    /// `coefficients`' own units and layout (`k_total` per slot), as the
    /// state stands after the last row: `T Cov Tᵀ`'s diagonal, `T` the map
    /// the coefficients are read out by (docs/PLAN.md task 116, F). NaN for
    /// a coefficient no data estimates. `None` before there is a fit, and
    /// for a model that keeps no such covariance.
    fn coef_variance(&self) -> Option<CoefVariance> {
        None
    }

    /// Slot `slot`'s penalty: the diagonal the fit adds to the matrix it
    /// inverts, one entry a coefficient in `coefficients`' layout
    /// (`k_total`), in the units of a sum over rows whose weights sum to
    /// `w`, written over `out`. That is what a robust sandwich over those
    /// rows adds to its bread `B`, so that `(B + P)⁻¹ M (B + P)⁻¹` is the
    /// penalized fit's covariance and not an unpenalized one's: a ridge
    /// `λ` on the means is `λ w` on each slope, `λ w d²` under
    /// `standardize` (`d²` the fit's scale of the feature), and a ridge on
    /// the sums is the ridge left after the decays it has aged by, the
    /// intercept penalized too. An infinite one is a coefficient the fit holds
    /// where it is, whatever the rows say. `false`, with `out` unread, for a
    /// model with no penalty, before a fit, or for a slot it does not have.
    fn bread_penalty_into(&self, _slot: usize, _w: f64, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Whether the fit takes a step of refinement against that penalty, so
    /// that it is `(I + A⁻¹P)A⁻¹b` with `A = B + P` and not `A⁻¹b`
    /// ([`crate::Penalty::refined`]).
    fn bread_penalty_refined(&self) -> bool {
        false
    }

    /// Per output slot, each coefficient's data share
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.2): `1 − λ (Σ̂⁻¹)_jj`, the fraction
    /// of the coefficient the data determined rather than the ridge, in
    /// `[0, 1]`, laid out like the coefficients (`k_total` per slot). NaN in
    /// the intercept slot, which is not a share, and for a coefficient
    /// outside the slot's feature set; 0 for a column the standardiser
    /// dropped. `None` before the first solve, and for a model with no
    /// ridge system to read it from: `ewridge`, `huber` and `quantile` have
    /// one (docs/PLAN.md task 116); `lasso`'s L1 penalty has no shrinkage
    /// matrix, and `ew_cov` no coefficients.
    fn support_coef(&self) -> Option<Vec<Vec<f64>>> {
        None
    }

    /// [`Self::support_coef`] as one list, slot after slot, written over
    /// `out`; `false` (and `out` cleared) where it is `None`. The default
    /// forms the lists and joins them; a model that holds its shares in
    /// one place (`ewridge`) writes them straight in, so a caller that
    /// reads them every row forms no list of lists.
    fn support_coef_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.support_coef() {
            Some(slots) => {
                out.extend(slots.into_iter().flatten());
                true
            }
            None => false,
        }
    }

    /// Per-target Kish effective sample size `n_kish` of the Gram each target's
    /// [`Self::support_coef`] is read from, or `None` when the model emits no
    /// `support_coef`. Used by the undecayed support-dominance notice to form
    /// the data share's chi-squared upper confidence bound.
    fn support_kish(&self) -> Option<Vec<Option<f64>>> {
        None
    }

    /// What this row's fixed-lag smoother emitted ([`crate::Smoothed`]),
    /// written over `out`, and whether the model has one: `kalman`'s
    /// `smooth_lag`. Every other model keeps the default, `false`.
    fn smoothed_into(&self, _out: &mut crate::Smoothed) -> bool {
        false
    }

    /// The next stepped row's clock label, as the caller shows the row's
    /// clock (the clock column's value, or its row number), which a
    /// fixed-lag smoother keeps beside each observation to say which row a
    /// smoothed value describes. Every other model ignores it -- hence the
    /// default.
    fn label_next(&mut self, _label: crate::ClockValue) {}

    /// The predictions the row about to be stepped was served, slot for
    /// slot as its [`Step::pred`] reports them, by a caller that held the
    /// row for its label (an `embargo`, a label clock) and served it before
    /// the rows released since were learned. A model that scores its own
    /// predictions -- `lasso`'s penalty selection -- scores these, not the
    /// step's own read of a fit that has learned those rows: that one was
    /// never shown. Without a delay the row's step is the read it was served,
    /// and no caller hands any. Every other model ignores it -- hence the
    /// default.
    fn score_served_next(&mut self, _served: &[f64]) {}

    /// The caller's `min_weight` gate withheld `target`'s prediction on the
    /// row just stepped: a fixed-lag smoother does not report the
    /// observation that row added. Every other model ignores it -- hence
    /// the default.
    fn hold_smoothed(&mut self, _target: usize) {}

    /// Under a smoother of the clock (`smooth_span = Δ`): close every
    /// observation whose stamp `now` is at least `Δ - delay` past, its
    /// value read from the state as it stands, before anything more is
    /// learned. A step closes the spans its own row reaches by itself; a
    /// caller that learns a row late calls this before the release, with
    /// the delay, and before a row it only scores, with `delay = 0`. Every
    /// other model ignores it -- hence the default.
    fn smooth_close(&mut self, _now: crate::Stamp, _delay: f64) {}

    /// The values a smoother of the clock closed and the caller has not
    /// taken, appended to `out`, oldest first, and whether the model has
    /// such a smoother. Every other model keeps the default, `false`.
    fn take_span_smoothed(&mut self, _out: &mut Vec<crate::SmoothedRow>) -> bool {
        false
    }

    fn state(&self) -> State;
    fn restore(s: &State) -> Result<Self, StateError>;
    /// [`Self::restore`] taking the state, for a model that can move its
    /// own out of it rather than copy it.
    fn restore_owned(s: State) -> Result<Self, StateError> {
        Self::restore(&s)
    }

    fn n_targets(&self) -> usize;
    fn n_features(&self) -> usize;
    /// Number of prediction slots (`n_targets * grid combos`; usually `n_targets`).
    fn n_outputs(&self) -> usize {
        self.n_targets()
    }
}

#[cfg(test)]
#[path = "model_default_tests.rs"]
mod default_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A list in a refusal reads as a reader writes one, and `coef_prior`'s
    /// length refusal counts the features apart from the intercept, one
    /// feature as "each feature" (task 358).
    #[test]
    fn a_refusal_lists_and_counts_as_a_reader_writes() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(listed(&s(&[])), "");
        assert_eq!(listed(&s(&["a"])), "a");
        assert_eq!(listed(&s(&["a", "b"])), "a and b");
        assert_eq!(listed(&s(&["a", "b", "c"])), "a, b and c");
        let wrong = |k_total, fit_intercept| {
            check_coef_prior("rls", &[vec![0.0]], 1, k_total, fit_intercept).unwrap_err()
        };
        assert_eq!(
            wrong(2, true),
            "rls: coef_prior must hold one list of 2 coefficients for the target, the \
             intercept and one for each feature, but it holds 1 list, of length 1. Give one \
             list for each target, the intercept first, then the features in order."
        );
        assert_eq!(
            wrong(4, true),
            "rls: coef_prior must hold one list of 4 coefficients for the target, the \
             intercept and one for each of the 3 features, but it holds 1 list, of length 1. \
             Give one list for each target, the intercept first, then the features in order."
        );
        assert_eq!(
            wrong(3, false),
            "rls: coef_prior must hold one list of 3 coefficients for the target, one for each \
             of the 3 features, but it holds 1 list, of length 1. Give one list for each \
             target, the features in order."
        );
    }

    /// Each state names its own kind, so a `WrongModel` says which one it
    /// found: the bare accumulator answered "ew_cov", the name of the bank
    /// model it is not (review 2026-09-12, S4).
    #[test]
    fn the_bare_accumulator_is_not_named_as_the_ew_cov_model() {
        let bare = State::new(ModelState::EwCov(Box::new(crate::EwCov::new(1))));
        assert_ne!(bare.model.kind(), "ew_cov");
        match crate::EwCovModel::restore(&bare) {
            Err(StateError::WrongModel { expected, found }) => {
                assert_eq!(expected, "ew_cov");
                assert_ne!(found, expected, "the error must say what it found");
            }
            other => panic!("{other:?}"),
        }
    }

    /// A model that keeps none of the optional statistics answers as the
    /// trait's defaults say: no schedule, no window, no noise inflation, no
    /// data shares, no coefficient variances -- and says so, leaving each
    /// buffer it was handed as it found it. `pa` overrides none of them
    /// (task 158: the defaults were changed to answers no test noticed;
    /// `rls`, which this read until task 116, now has the noise statistic).
    #[test]
    fn a_model_without_the_optional_statistics_reports_none_of_them() {
        let mut pa = crate::Pa::new(crate::PaCfg {
            n_features: 1,
            n_targets: 2,
            fit_intercept: true,
            decay: crate::Decay::Lam(0.9),
            mode: crate::PaMode::Pa,
            c: 1.0,
            eps: 0.0,
            min_weight: 0.0,
            constraint: None,
            standardize: false,
            average: false,
        })
        .unwrap();
        pa.step(&[1.0], &[Some(2.0), Some(-1.0)], 0.0, 1.0);
        pa.step(&[3.0], &[Some(5.0), None], 1.0, 1.0);
        assert_eq!(pa.solve_share(), None);
        assert_eq!(pa.window_over_budget(), None);
        assert!(pa.window_shadow().is_none());
        assert_eq!(pa.support_coef(), None);
        assert_eq!(pa.coef_variance(), None);
        let mut out = vec![7.0];
        assert!(!pa.error_inflation_into(&mut out));
        assert!(!pa.error_inflation_gate_into(&[1.0], 1.0, &mut out, 2.0));
        assert!(!pa.row_error_inflation_into(&[1.0], 1.0, &mut out));
        assert_eq!(out, [7.0], "a model with none fills nothing");
        // `pa` keeps a weight per target, the rows it was present on,
        // decayed by `lam` per clock unit: the first target both rows, the
        // second the first row alone.
        assert!(pa.target_n_eff_into(&mut out));
        assert_eq!(out, [0.9 + 1.0, 0.9]);
        // A model that keeps only the shared weight fills nothing.
        let mut seq = crate::SeqTest::new(crate::SeqTestCfg {
            n_targets: 2,
            min_weight: 0.0,
        })
        .unwrap();
        seq.step(&[], &[Some(1.0), Some(-1.0)], 0.0, 1.0);
        let mut out = vec![7.0];
        assert!(!seq.target_n_eff_into(&mut out));
        assert_eq!(out, [7.0]);
    }

    /// The noise gate's default is the exact statistic: a model that reports
    /// [`OnlineModel::error_inflation_into`] and keeps no bound of its own
    /// hands the gate that statistic, whatever the limit.
    #[test]
    fn the_noise_gates_default_is_the_exact_statistic() {
        struct Inflated;
        impl OnlineModel for Inflated {
            fn step_row_into(
                &mut self,
                x: &[f64],
                _: &[Option<f64>],
                d: f64,
                _: f64,
                out: &mut Step,
            ) {
                *out = self.predict(x, d);
            }
            fn predict(&self, _: &[f64], _: f64) -> Step {
                Step {
                    pred: vec![f64::NAN; 2],
                    n_eff: 0.0,
                    extra: None,
                    ..Default::default()
                }
            }
            fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
                out.clear();
                out.extend([1.25, f64::INFINITY]);
                true
            }
            fn state(&self) -> State {
                State::new(ModelState::EwCov(Box::new(crate::EwCov::new(1))))
            }
            fn restore(_: &State) -> Result<Self, StateError> {
                Err(StateError::Invalid("a test model keeps no state".into()))
            }
            fn n_targets(&self) -> usize {
                2
            }
            fn n_features(&self) -> usize {
                0
            }
        }
        for limit in [0.5, 1.25, 2.0, f64::INFINITY] {
            let mut out = Vec::new();
            assert!(Inflated.error_inflation_gate_into(&[], 0.0, &mut out, limit));
            assert_eq!(out, [1.25, f64::INFINITY], "at the limit {limit}");
        }
    }

    #[test]
    fn schema_check() {
        let s = State::new(ModelState::EwCov(Box::new(crate::EwCov::new(1))));
        assert!(check_schema(&s).is_ok());
        let old = State {
            schema_version: MIN_SCHEMA_VERSION,
            ..s.clone()
        };
        assert!(check_schema(&old).is_ok());
        for v in [MIN_SCHEMA_VERSION - 1, SCHEMA_VERSION + 1] {
            let bad = State {
                schema_version: v,
                ..s.clone()
            };
            assert!(matches!(
                check_schema(&bad),
                Err(StateError::SchemaVersion { .. })
            ));
        }
    }

    /// Between the minimum and the current schema, a state loads at a
    /// schema a release carried and is refused at one only a development
    /// build wrote, by its number (the user, 2026-12-18; task 791).
    #[test]
    fn only_a_released_schema_or_the_current_one_loads() {
        let s = State::new(ModelState::EwCov(Box::new(crate::EwCov::new(1))));
        let at = |v: u32| State {
            schema_version: v,
            ..s.clone()
        };
        let released = crate::RELEASED_SCHEMA_VERSIONS;
        let mut refused = Vec::new();
        for v in MIN_SCHEMA_VERSION..=SCHEMA_VERSION {
            let checked = check_schema(&at(v));
            if released.contains(&v) || v == SCHEMA_VERSION {
                assert!(checked.is_ok(), "schema {v}: {checked:?}");
                assert!(loads_schema(v), "schema {v}");
            } else {
                assert!(!loads_schema(v), "schema {v}");
                assert_eq!(
                    checked.unwrap_err().to_string(),
                    format!(
                        "it was written at schema {v} by a development build of rheon: no \
                         release carried that schema, and this version does not read it. \
                         Rebuild it from its input."
                    )
                );
                refused.push(v);
            }
        }
        // The schemas between 1.0's and 2.2.0's that no release carried.
        let before_2_2: Vec<u32> = refused.iter().copied().filter(|v| *v < 75).collect();
        assert_eq!(before_2_2, [65, 66, 68, 69, 70, 71, 73, 74]);
        assert!(!loads_schema(MIN_SCHEMA_VERSION - 1));
        assert!(!loads_schema(SCHEMA_VERSION + 1));
    }

    /// The refusal names the oldest version the gate accepts, and a state
    /// from a newer build is told so: it was told "not supported (current:
    /// N)", which names neither the floor nor the cause (review 2026-10-06,
    /// CF11).
    #[test]
    fn a_schema_refusal_names_the_range_and_a_newer_build() {
        let s = State::new(ModelState::EwCov(Box::new(crate::EwCov::new(1))));
        let refused = |v: u32| {
            check_schema(&State {
                schema_version: v,
                ..s.clone()
            })
            .unwrap_err()
            .to_string()
        };
        let (min, now) = (MIN_SCHEMA_VERSION, SCHEMA_VERSION);
        assert_eq!(
            refused(min - 1),
            "it was written by a version of rheon older than this one reads. Rebuild it \
             from its input."
        );
        assert_eq!(
            refused(now + 1),
            "it was written by a newer version of rheon than this one reads. Upgrade \
             rheon to load it."
        );
    }

    /// A state its settings contradict says it is damaged, with the one
    /// remedy; a setting the model refuses is said without the model's name
    /// or the remedy its own refusal gives, each problem on its line where
    /// there are several.
    #[test]
    fn a_damaged_state_says_so_with_its_remedy() {
        assert_eq!(
            damaged("ftrl", "its running sums have the wrong shape").to_string(),
            "ftrl: it is damaged, since its running sums have the wrong shape. Load an undamaged \
             copy of the state file, or rebuild it from its input."
        );
        let one = check_cfg(
            "hmm",
            Err(
                "hmm: n_components must be at most 1024, but it is 2000. Set n_components to \
                 1024 or fewer."
                    .into(),
            ),
        );
        assert_eq!(
            one.unwrap_err().to_string(),
            "hmm: it is damaged, since it saved a setting hmm refuses: n_components must be \
             at most 1024, but it is 2000. Load an undamaged copy of the state file, or rebuild \
             it from its input."
        );
        let two = check_cfg(
            "deco",
            Err(format!(
                "deco: a must be at least 1, but it is 0. Set a to 1.\ndeco: b must be finite, \
                 but it is NaN. Set b.\n{}",
                crate::STOPPED_MANY
            )),
        );
        assert_eq!(
            two.unwrap_err().to_string(),
            "deco: it is damaged, since it saved settings deco refuses:\n- a must be at \
             least 1, but it is 0.\n- b must be finite, but it is NaN.\nLoad an undamaged copy \
             of the state file, or rebuild it from its input."
        );
        let other = StateError::WrongModel {
            expected: "ewridge",
            found: "sgd",
        };
        assert_eq!(
            other.to_string(),
            "ewridge: it is damaged, since it holds a model of another kind. Load an undamaged \
             copy of the state file, or rebuild it from its input."
        );
    }

    /// A fit with a slot nothing solved, NaN (review round 4, CC1), writes
    /// the vectors' own msgpack bytes, tags the NaN in JSON and reads both
    /// back to the same bits; and two such fits are equal, where `NaN !=
    /// NaN` made a model holding one unequal to its own clone.
    #[test]
    fn a_fit_of_nan_round_trips_and_equals_itself() {
        let raw = vec![vec![1.5, -0.25], vec![f64::NAN, f64::NAN]];
        let fit = Fit(raw.clone());
        assert_eq!(fit, fit.clone());
        assert_ne!(fit, Fit(vec![vec![1.5, -0.25], vec![0.0, 0.0]]));
        let bytes = rmp_serde::to_vec(&fit).unwrap();
        assert_eq!(
            bytes,
            rmp_serde::to_vec(&raw).unwrap(),
            "msgpack is the vectors'"
        );
        assert_eq!(
            rmp_serde::from_slice::<Fit<Vec<Vec<f64>>>>(&bytes).unwrap(),
            fit
        );
        let json = serde_json::to_string(&fit).unwrap();
        assert_eq!(json, r#"[[1.5,-0.25],["nan","nan"]]"#);
        assert_eq!(
            serde_json::from_str::<Fit<Vec<Vec<f64>>>>(&json).unwrap(),
            fit
        );
        let path = Fit(vec![raw.clone(), raw]);
        let json = serde_json::to_string(&path).unwrap();
        assert_eq!(
            serde_json::from_str::<Fit<Vec<Vec<Vec<f64>>>>>(&json).unwrap(),
            path
        );
    }

    /// A model whose state the settings fix has no warning to take and no
    /// cap to pass: the trait's defaults say `None` (`holt` keeps them).
    #[test]
    fn a_model_of_fixed_state_has_no_warning_and_no_overrun() {
        let mut m = crate::Holt::new(crate::HoltCfg {
            horizons: Vec::new(),
            n_targets: 1,
            level_half_life: 10.0,
            trend_half_life: 20.0,
            min_weight: 0.0,
            trend: true,
            ..Default::default()
        })
        .unwrap();
        for i in 0..5 {
            m.step(&[], &[Some(i as f64)], 1.0, 1.0);
            assert_eq!(m.take_state_warning(), None);
            assert_eq!(m.state_over_cap(), None);
        }
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;

    /// The supported range on both sides of each bound (PLAN 657): a weight
    /// is 0, or `[1e-100, 1e100]` in magnitude; a float clock is within
    /// `1e100`. The next double past each bound is out, as NaN and the
    /// infinities are.
    #[test]
    fn a_weight_and_a_clock_are_usable_within_the_range_and_no_further() {
        let below = |x: f64| f64::from_bits(x.to_bits() - 1);
        let above = |x: f64| f64::from_bits(x.to_bits() + 1);
        for w in [0.0, -0.0, WEIGHT_FLOOR, 1.0, INPUT_BOUND] {
            assert!(usable_weight(w), "{w:e}");
            assert!(usable_weight(-w), "{:e}", -w);
        }
        for w in [
            below(WEIGHT_FLOOR),
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1e-200,
            above(INPUT_BOUND),
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(!usable_weight(w), "{w:e}");
            assert!(!usable_weight(-w), "{:e}", -w);
        }
        for t in [0.0, 1e-300, INPUT_BOUND, -INPUT_BOUND] {
            assert!(usable_clock(t), "{t:e}");
        }
        for t in [
            above(INPUT_BOUND),
            -above(INPUT_BOUND),
            1e308,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(!usable_clock(t), "{t:e}");
        }
    }
}

#[cfg(test)]
mod provided_tests;

#[cfg(test)]
#[path = "model/outgrow_tests.rs"]
mod outgrow_tests;
