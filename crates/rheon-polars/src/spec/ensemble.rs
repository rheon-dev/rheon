//! Online bagging and boosting specs (`online_bagging_classifier`,
//! `online_bagging_regressor`, `online_boosting_classifier`): their
//! settings, the base model they hold, their validation, and their
//! `rheon-core` configuration builders.
//!
//! **The base is a model table.** A wrapper's `base` is the table a spec's
//! `model` would be for the base alone (`{"type": "hoeffding_tree_classifier",
//! "grace_period": 50}`), and the rest of the spec -- the columns, the clock,
//! the weight, the decay and `min_weight` -- is written once, on the wrapper:
//! the members are the spec's model with `model` replaced by the base
//! ([`Spec::base_spec`]). A classifier's `classes` is the wrapper's, written
//! into the base; the base's byte cap is the wrapper's to split among its
//! members, and a window is a wrapper's to hold, which no wrapper does yet,
//! so the base table sets none of the three.

use rheon_core::{
    BaggingMethod, BoostingMethod, Decay, EnsembleAggregation, LeveragingRule,
    OnlineBaggingClassifierCfg, OnlineBaggingRegressorCfg, OnlineBoostingClassifierCfg, Refusals,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use super::{FloatOrList, ModelKind, Num, Spec};

/// A base model's table, as a spec's `model` table writes it, and the model
/// it reads as.
///
/// The table is what a spec writes and saves, and what the wrapper's checks
/// read; the model is read from it once, as the spec is read, by the
/// deserializer the spec is read with. That keeps the decoding of a model
/// table out of this crate (`src/codec.rs`): `deserialize` is generic over
/// its deserializer, so it is compiled where a spec is read, never here.
/// The classifier kinds that take classes are read with none, and are
/// handed the wrapper's in [`Spec::base_spec`].
#[derive(Debug, Clone)]
pub struct BaseTable {
    table: Map<String, Value>,
    model: Result<Box<ModelKind>, String>,
}

/// The base kinds that take the wrapper's classes.
const TAKES_CLASSES: [&str; 4] = [
    "ew_class",
    "hoeffding_tree_classifier",
    "hat_classifier",
    "sgt_classifier",
];

impl BaseTable {
    /// The table as written.
    pub fn table(&self) -> &Map<String, Value> {
        &self.table
    }

    /// The model the table reads as, where it reads as one.
    pub(super) fn model(&self) -> Option<&ModelKind> {
        self.model.as_deref().ok()
    }

    /// `rls`'s `delta` given in the table, which the model is read from; any
    /// other base is left as it is.
    pub(super) fn put_rls_delta(&mut self, v: f64) {
        if let Ok(m) = &mut self.model
            && let ModelKind::Rls { delta, .. } = &mut **m
        {
            *delta = Some(v);
            self.table.insert("delta".into(), v.into());
        }
    }

    /// `pa`'s or `sgd`'s `eps_outlier_threshold` given in the table, as
    /// [`Self::put_rls_delta`]; `inf` is written as a spec writes it.
    pub(super) fn put_eps_outlier_threshold(&mut self, v: Num) {
        if let Ok(m) = &mut self.model
            && let ModelKind::Pa {
                eps_outlier_threshold,
                ..
            }
            | ModelKind::Sgd {
                eps_outlier_threshold,
                ..
            } = &mut **m
            && let Ok(written) = serde_json::to_value(v)
        {
            *eps_outlier_threshold = Some(v);
            self.table.insert("eps_outlier_threshold".into(), written);
        }
    }

    /// `sgd`'s `start_outlier_threshold` given in the table, likewise.
    pub(super) fn put_start_outlier_threshold(&mut self, v: Num) {
        if let Ok(m) = &mut self.model
            && let ModelKind::Sgd {
                start_outlier_threshold,
                ..
            } = &mut **m
            && let Ok(written) = serde_json::to_value(v)
        {
            *start_outlier_threshold = Some(v);
            self.table
                .insert("start_outlier_threshold".into(), written);
        }
    }
}

impl std::ops::Deref for BaseTable {
    type Target = Map<String, Value>;
    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl PartialEq for BaseTable {
    /// The model is read from the table: two equal tables read alike.
    fn eq(&self, other: &Self) -> bool {
        self.table == other.table
    }
}

impl Serialize for BaseTable {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.table.serialize(s)
    }
}

impl<'de> Deserialize<'de> for BaseTable {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let table = Map::<String, Value>::deserialize(d)?;
        let mut read = table.clone();
        if read
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|k| TAKES_CLASSES.contains(&k))
            && read.get("classes").is_none_or(Value::is_null)
        {
            read.insert("classes".into(), Value::Array(Vec::new()));
        }
        // Compiled where `D` is, with the spec's own decoding (the type's
        // docs).
        let model = ModelKind::deserialize(Value::Object(read))
            .map(Box::new)
            .map_err(|e| e.to_string());
        Ok(Self { table, model })
    }
}

/// Settings for online bagging over a base classifier
/// (`rheon_core::OnlineBaggingClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnlineBaggingClassifierSpec {
    /// Ordered class labels the label column takes, handed to the base.
    pub classes: Vec<String>,
    /// The base model's table.
    pub base: BaseTable,
    /// `"oza"` (default), `"adwin"` or `"leveraging"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Under `method = "leveraging"`: `"bag"` (default), `"me"`, `"half"`,
    /// `"wt"` or `"subag"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leveraging_rule: Option<String>,
    /// Members (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_models: Option<usize>,
    /// Mean of each member's `Poisson` weight on a row (default `1`, and `6`
    /// under `method = "leveraging"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// Confidence of each member's drift detector in `(0, 1)` (default
    /// `0.002`), under `"adwin"` and `"leveraging"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Seed of the members' weights (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the
    /// run's max_total_bytes), split among the members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Calibrate the pooled class probabilities (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<bool>,
    /// Emit `n_replaced` (`Int64`): the members replaced on a drift before
    /// the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Settings for online bagging over a base regressor
/// (`rheon_core::OnlineBaggingRegressor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnlineBaggingRegressorSpec {
    /// The base model's table.
    pub base: BaseTable,
    /// `"oza"` (default), `"adwin"` or `"leveraging"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Under `method = "leveraging"`: `"bag"` (default), `"half"`, `"wt"`
    /// or `"subag"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leveraging_rule: Option<String>,
    /// Members (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_models: Option<usize>,
    /// Mean of each member's `Poisson` weight on a row (default `1`, and `6`
    /// under `method = "leveraging"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_value: Option<f64>,
    /// How the members' predictions are pooled: `"mean"` (default) or
    /// `"median"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregation: Option<String>,
    /// Confidence of each member's drift detector in `(0, 1)` (default
    /// `0.002`), under `"adwin"` and `"leveraging"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Seed of the members' weights (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the
    /// run's max_total_bytes), split among the members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Emit `n_replaced` (`Int64`): the members replaced on a drift before
    /// the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// Settings for online boosting over a base classifier
/// (`rheon_core::OnlineBoostingClassifier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnlineBoostingClassifierSpec {
    /// Ordered class labels the label column takes, handed to the base.
    pub classes: Vec<String>,
    /// The base model's table.
    pub base: BaseTable,
    /// `"oza"` (default), `"adwin"` or `"bole"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Members (default `10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_models: Option<usize>,
    /// The weighted error at or above which a member's vote is 0 (default
    /// `0.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_bound: Option<f64>,
    /// Confidence of each member's drift detector in `(0, 1)`, or `0` for
    /// none under `"bole"` (default `0.002`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adwin_delta: Option<f64>,
    /// Seed of the members' weights (default `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-group packed state cap in bytes (default 256 KB, at most the
    /// run's max_total_bytes), split among the members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Calibrate the pooled class probabilities (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<bool>,
    /// Emit `n_replaced` (`Int64`): the members replaced on a drift before
    /// the row. Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emit_n_replaced: bool,
}

/// The base kinds a classifier wrapper holds, and the regressor's.
const CLASSIFIER_BASES: &str = "ew_class, hoeffding_tree_classifier, hat_classifier, \
                                sgt_classifier, and on two classes sgd or ftrl under \
                                loss=\"logistic\" or glm under family=\"binomial\"";
const REGRESSOR_BASES: &str = "ewridge, rls, lasso, ftrl or sgd under a loss other than \
                               \"logistic\", glm under a family other than \"binomial\", pa, huber, \
                               quantile, expectile, isotonic, krls, amrules, \
                               hoeffding_tree_regressor, hat_regressor, sgt_regressor";

/// The kinds of [`CLASSIFIER_BASES`] and [`REGRESSOR_BASES`] (`sgd` and
/// `ftrl` by loss and `glm` by family, and by classes besides).
const CLASSIFIER_KINDS: &[&str] = &[
    "ew_class",
    "hoeffding_tree_classifier",
    "hat_classifier",
    "sgd",
    "ftrl",
    "sgt_classifier",
    "glm",
];
const REGRESSOR_KINDS: &[&str] = &[
    "ewridge",
    "rls",
    "ftrl",
    "sgd",
    "pa",
    "krls",
    "hoeffding_tree_regressor",
    "hat_regressor",
    "lasso",
    "glm",
    "huber",
    "quantile",
    "expectile",
    "isotonic",
    "sgt_regressor",
    "amrules",
];

/// The keys a base table leaves to the wrapper, and why.
const WRAPPER_KEYS: [(&str, &str); 3] = [
    ("classes", "the wrapper's classes are handed to its base"),
    (
        "max_state_bytes",
        "the wrapper splits its own cap among its members",
    ),
    (
        "window_size",
        "a wrapper holds no window: its own sums decay with its base",
    ),
];

/// The settings of a base that a member cannot hold, and why: another
/// window's, a refit whose rows a span of the clock counts, which no share
/// of the cap bounds beforehand, a second budget for bytes the wrapper's cap
/// already holds, a column a wrapper hands no member, and an output a
/// wrapper does not emit.
fn unheld(base: &ModelKind) -> Vec<(&'static str, &'static str)> {
    const WINDOW: &str = "a wrapper holds no window: its own sums decay with its base";
    const SPAN: &str = "its rows are counted by the clock, so no member's share of \
                        max_state_bytes bounds them beforehand";
    const BUDGET: &str = "the rows a member's refit holds are inside the wrapper's max_state_bytes";
    const COLUMN: &str = "a wrapper hands its members the features alone";
    let set = match base {
        ModelKind::Glm {
            refit_span,
            refit_budget,
            offset,
            exposure,
            emit_se_eta,
            ..
        } => vec![
            (
                "emit_se_eta",
                "a wrapper emits its pooled prediction, not a member's standard error",
                *emit_se_eta,
            ),
            ("refit_span", SPAN, refit_span.is_some()),
            ("refit_budget", BUDGET, refit_budget.is_some()),
            ("offset", COLUMN, offset.is_some()),
            ("exposure", COLUMN, exposure.is_some()),
        ],
        ModelKind::Huber {
            huber_refit_span,
            refit_budget,
            emit_huber_scale,
            ..
        } => vec![
            ("huber_refit_span", SPAN, huber_refit_span.is_some()),
            ("refit_budget", BUDGET, refit_budget.is_some()),
            (
                "emit_huber_scale",
                "a wrapper emits its pooled prediction, not a member's scale",
                *emit_huber_scale,
            ),
        ],
        ModelKind::Quantile {
            quantile_refit_span,
            refit_budget,
            ..
        } => vec![
            ("quantile_refit_span", SPAN, quantile_refit_span.is_some()),
            ("refit_budget", BUDGET, refit_budget.is_some()),
        ],
        ModelKind::Expectile {
            refit_span,
            refit_budget,
            window_rows,
            ..
        } => vec![
            ("refit_span", SPAN, refit_span.is_some()),
            ("refit_budget", BUDGET, refit_budget.is_some()),
            ("window_rows", WINDOW, window_rows.is_some()),
        ],
        ModelKind::Sgd {
            huber_refit_span,
            refit_budget,
            ..
        } => vec![
            ("huber_refit_span", SPAN, huber_refit_span.is_some()),
            ("refit_budget", BUDGET, refit_budget.is_some()),
        ],
        ModelKind::Isotonic { window_rows, .. } => {
            vec![("window_rows", WINDOW, window_rows.is_some())]
        }
        ModelKind::Krls(k) => vec![("window_rows", WINDOW, k.window_rows.is_some())],
        _ => Vec::new(),
    };
    set.into_iter()
        .filter(|(_, _, is)| *is)
        .map(|(key, why, _)| (key, why))
        .collect()
}

/// The predictions a base makes a target, and the settings that make them,
/// for a base that may fit several.
fn fits_a_target(base: &ModelKind) -> Option<(usize, String, &'static str)> {
    let sets = |f: &Option<Vec<(String, Vec<String>)>>| f.as_ref().map_or(1, |f| f.len().max(1));
    match base {
        ModelKind::EwRidge {
            ridge,
            feature_sets,
            ..
        } => {
            let ridges = ridge.as_ref().map_or(1, |r| r.to_vec().len());
            let sets = sets(feature_sets);
            Some((
                ridges * sets,
                format!("{ridges} ridge(s) and {sets} feature set(s)"),
                "one ridge and at most one feature set",
            ))
        }
        ModelKind::Lasso { penalties, .. } => Some((
            penalties.len(),
            format!("{} penalties", penalties.len()),
            "one penalty",
        )),
        ModelKind::Huber { feature_sets, .. } => {
            let sets = sets(feature_sets);
            Some((
                sets,
                format!("{sets} feature sets"),
                "at most one feature set",
            ))
        }
        _ => None,
    }
}

impl ModelKind {
    /// A wrapper's kind name, base table and classes; `None` for a model
    /// that wraps none.
    pub(crate) fn wrapper_parts(&self) -> Option<(&'static str, &BaseTable, Option<&[String]>)> {
        match self {
            ModelKind::OnlineBaggingClassifier(w) => {
                Some(("online_bagging_classifier", &w.base, Some(&w.classes)))
            }
            ModelKind::OnlineBaggingRegressor(w) => {
                Some(("online_bagging_regressor", &w.base, None))
            }
            ModelKind::OnlineBoostingClassifier(w) => {
                Some(("online_boosting_classifier", &w.base, Some(&w.classes)))
            }
            _ => None,
        }
    }
}

impl ModelKind {
    /// The seed a wrapper's spec sets.
    fn wrapper_seed(&self) -> Option<u64> {
        match self {
            ModelKind::OnlineBaggingClassifier(w) => w.seed,
            ModelKind::OnlineBaggingRegressor(w) => w.seed,
            ModelKind::OnlineBoostingClassifier(w) => w.seed,
            _ => None,
        }
    }
}

/// Whether a wrapper over `classes` (none for a regressor) holds `base`.
fn holds(base: &ModelKind, classes: Option<&[String]>) -> bool {
    let logistic =
        |loss: &Option<String>, default: &str| loss.as_deref().unwrap_or(default) == "logistic";
    let binomial = |family: &Option<String>| family.as_deref() == Some("binomial");
    match classes {
        Some(c) => match base {
            ModelKind::EwClass { .. }
            | ModelKind::HoeffdingTreeClassifier(_)
            | ModelKind::HatClassifier(_)
            | ModelKind::SgtClassifier(_) => true,
            ModelKind::Glm { family, .. } => c.len() == 2 && binomial(family),
            ModelKind::Sgd { loss, .. } => c.len() == 2 && logistic(loss, "squared"),
            ModelKind::Ftrl { loss, .. } => c.len() == 2 && logistic(loss, "logistic"),
            _ => false,
        },
        None => match base {
            ModelKind::EwRidge { .. }
            | ModelKind::Rls { .. }
            | ModelKind::Pa { .. }
            | ModelKind::Krls(_)
            | ModelKind::HoeffdingTreeRegressor(_)
            | ModelKind::HatRegressor(_)
            | ModelKind::Lasso { .. }
            | ModelKind::Huber { .. }
            | ModelKind::Quantile { .. }
            | ModelKind::Expectile { .. }
            | ModelKind::Isotonic { .. }
            | ModelKind::SgtRegressor(_)
            | ModelKind::AmRules(_) => true,
            ModelKind::Glm { family, .. } => !binomial(family),
            ModelKind::Sgd { loss, .. } => !logistic(loss, "squared"),
            ModelKind::Ftrl { loss, .. } => !logistic(loss, "logistic"),
            _ => false,
        },
    }
}

impl Spec {
    /// The spec a wrapper's members are built from: this one with `model`
    /// replaced by the base, the wrapper's classes written into it, and a
    /// `min_weight` of 0, since the wrapper holds the floor. `None` for a
    /// model that wraps none.
    pub fn base_spec(&self) -> Option<Result<Spec, String>> {
        let (owner, table, classes) = self.model.wrapper_parts()?;
        Some(self.resolve_base(owner, table, classes))
    }

    fn resolve_base(
        &self,
        owner: &str,
        table: &BaseTable,
        classes: Option<&[String]>,
    ) -> Result<Spec, String> {
        let name = &self.name;
        for (key, why) in WRAPPER_KEYS {
            // A key written as null is a setting left at its default.
            let set = table.get(key).is_some_and(|v| !v.is_null());
            if set && !(key == "classes" && classes.is_none()) {
                return Err(format!(
                    "spec {name:?}: {owner}: base sets {key}, which is the wrapper's: {why}. \
                     Leave {key} out of base."
                ));
            }
        }
        // A kind outside the set is named as such before its table is read,
        // whose own refusal (a key the wrapper writes) would say less.
        let held = if classes.is_some() {
            CLASSIFIER_KINDS
        } else {
            REGRESSOR_KINDS
        };
        if let Some(kind) = table.get("type").and_then(Value::as_str)
            && ModelKind::KINDS.contains(&kind)
            && !held.contains(&kind)
        {
            return Err(format!(
                "spec {name:?}: {owner}: base is a {kind} model, which this wrapper does not \
                 hold. Use one of {}.",
                if classes.is_some() {
                    CLASSIFIER_BASES
                } else {
                    REGRESSOR_BASES
                }
            ));
        }
        let mut base = *table.model.clone().map_err(|e| {
            format!(
                "spec {name:?}: {owner}: base is not a model table ({e}). Write base as a model \
                 table, its type one of {}.",
                if classes.is_some() {
                    CLASSIFIER_BASES
                } else {
                    REGRESSOR_BASES
                }
            )
        })?;
        // A base that draws is seeded by the wrapper's seed unless its table
        // names one, so a wrapper's seed moves every draw in it. The members
        // draw apart whatever the seed: each has a stream of its own
        // (`rheon_core::EnsembleBase`).
        let seed = self.model.wrapper_seed();
        match &mut base {
            ModelKind::HatClassifier(s) if s.bootstrap_sampling != Some(false) => {
                s.seed = s.seed.or(seed);
            }
            ModelKind::HatRegressor(s) if s.bootstrap_sampling != Some(false) => {
                s.seed = s.seed.or(seed);
            }
            _ => {}
        }
        // The kinds with classes of their own take the wrapper's; `sgd`,
        // `ftrl` and `glm` fit one probability to a 0/1 target and take none.
        if let Some(c) = classes {
            match &mut base {
                ModelKind::EwClass { classes, .. } => *classes = c.to_vec(),
                ModelKind::HoeffdingTreeClassifier(s) => s.classes = c.to_vec(),
                ModelKind::HatClassifier(s) => s.classes = c.to_vec(),
                ModelKind::SgtClassifier(s) => s.classes = c.to_vec(),
                _ => {}
            }
        }
        if !holds(&base, classes) {
            return Err(format!(
                "spec {name:?}: {owner}: base is a {} model, which this wrapper does not hold. \
                 Use one of {}.",
                base.kind_name(),
                if classes.is_some() {
                    CLASSIFIER_BASES
                } else {
                    REGRESSOR_BASES
                }
            ));
        }
        if let Some((key, why)) = unheld(&base).first() {
            return Err(format!(
                "spec {name:?}: {owner}: base sets {key}, which a {} base does not take in a \
                 wrapper: {why}. Leave {key} out of base.",
                base.kind_name()
            ));
        }
        // A regressor reads a member's output `t` as target `t`'s prediction,
        // so a base that fits several models a target -- an `ewridge` over a
        // ridge grid or feature sets, a `lasso` over several penalties, laid
        // out target by target -- would be read off the wrong fit.
        if classes.is_none()
            && let Some((fits, of, one)) = fits_a_target(&base)
            && fits > 1
        {
            return Err(format!(
                "spec {name:?}: {owner}: base fits {fits} models a target ({of}), and the \
                 wrapper reads one prediction a target. Give base {one}.",
            ));
        }
        let mut spec = self.clone();
        spec.model = base;
        spec.min_weight = Some(FloatOrList::Float(Num(0.0)));
        // The stream judges a row before the wrapper is handed it.
        spec.outlier_threshold = None;
        spec.outlier_features = true;
        // `krls` holds its own settings to a cap, which here is the whole
        // group's and not the member's: the wrapper counts each member at
        // its full dictionary against its share, and refuses by both.
        if matches!(spec.model, ModelKind::Krls(_)) {
            spec.probe_model_cap = Some(u64::MAX);
        }
        Ok(spec)
    }
}

/// A word of `words`, or the refusal naming them.
fn word<'a>(
    who: &str,
    key: &str,
    set: Option<&'a str>,
    default: &'a str,
    words: &[&str],
) -> Result<&'a str, String> {
    let w = set.unwrap_or(default);
    if words.contains(&w) {
        return Ok(w);
    }
    let quoted: Vec<String> = words.iter().map(|w| format!("{w:?}")).collect();
    let list = match quoted.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    };
    Err(format!(
        "{who}: {key} must be {list}, but it is {w:?}. Use one of those words."
    ))
}

/// The bagging method a wrapper's words name; `rules` are the leveraging
/// rules it takes (`"me"` weighs a misclassified row, a classifier's alone).
fn bagging_method(
    who: &str,
    method: Option<&str>,
    rule: Option<&str>,
    rules: &[&str],
) -> Result<BaggingMethod, String> {
    let m = word(
        who,
        "method",
        method,
        "oza",
        &["oza", "adwin", "leveraging"],
    )?;
    if m != "leveraging" && rule.is_some() {
        return Err(format!(
            "{who}: leveraging_rule is read only under method = \"leveraging\", but method is \
             {m:?}. Leave leveraging_rule out, or set method to \"leveraging\"."
        ));
    }
    Ok(match m {
        "adwin" => BaggingMethod::Adwin,
        "leveraging" => {
            BaggingMethod::Leveraging(match word(who, "leveraging_rule", rule, "bag", rules)? {
                "me" => LeveragingRule::Me,
                "half" => LeveragingRule::Half,
                "wt" => LeveragingRule::Wt,
                "subag" => LeveragingRule::Subag,
                _ => LeveragingRule::Bag,
            })
        }
        _ => BaggingMethod::Oza,
    })
}

/// The default `lambda_value` of a bagging method: leveraging's 6, Oza's 1.
fn default_lambda(method: BaggingMethod) -> f64 {
    match method {
        BaggingMethod::Leveraging(_) => 6.0,
        _ => 1.0,
    }
}

/// Build and validate an [`OnlineBaggingClassifierCfg`] from a spec.
pub fn online_bagging_classifier_cfg(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
    slot: u64,
) -> Result<OnlineBaggingClassifierCfg, String> {
    const OWNER: &str = "online_bagging_classifier";
    let ModelKind::OnlineBaggingClassifier(w) = &spec.model else {
        return Err(not_this(spec, OWNER));
    };
    let d = OnlineBaggingClassifierCfg::default();
    let method = bagging_method(
        OWNER,
        w.method.as_deref(),
        w.leveraging_rule.as_deref(),
        &["bag", "me", "half", "wt", "subag"],
    )?;
    let cfg = OnlineBaggingClassifierCfg {
        n_classes: w.classes.len(),
        n_models: w.n_models.unwrap_or(d.n_models),
        method,
        lambda_value: w.lambda_value.unwrap_or(default_lambda(method)),
        adwin_delta: w.adwin_delta.unwrap_or(d.adwin_delta),
        adwin_max_width: d.adwin_max_width,
        adwin_max_buckets: d.adwin_max_buckets,
        seed: w.seed.unwrap_or(d.seed),
        group_id: group_hash,
        slot_id: slot,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        calibration: w.calibration.unwrap_or(d.calibration),
        decay,
        emit_n_replaced: w.emit_n_replaced,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate an [`OnlineBaggingRegressorCfg`] from a spec.
pub fn online_bagging_regressor_cfg(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
    slot: u64,
) -> Result<OnlineBaggingRegressorCfg, String> {
    const OWNER: &str = "online_bagging_regressor";
    let ModelKind::OnlineBaggingRegressor(w) = &spec.model else {
        return Err(not_this(spec, OWNER));
    };
    let d = OnlineBaggingRegressorCfg::default();
    let method = bagging_method(
        OWNER,
        w.method.as_deref(),
        w.leveraging_rule.as_deref(),
        &["bag", "half", "wt", "subag"],
    )?;
    let aggregation = match word(
        OWNER,
        "aggregation",
        w.aggregation.as_deref(),
        "mean",
        &["mean", "median"],
    )? {
        "median" => EnsembleAggregation::Median,
        _ => EnsembleAggregation::Mean,
    };
    let cfg = OnlineBaggingRegressorCfg {
        n_targets: spec.m(),
        n_models: w.n_models.unwrap_or(d.n_models),
        method,
        lambda_value: w.lambda_value.unwrap_or(default_lambda(method)),
        aggregation,
        adwin_delta: w.adwin_delta.unwrap_or(d.adwin_delta),
        adwin_max_width: d.adwin_max_width,
        adwin_max_buckets: d.adwin_max_buckets,
        seed: w.seed.unwrap_or(d.seed),
        group_id: group_hash,
        slot_id: slot,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        decay,
        emit_n_replaced: w.emit_n_replaced,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Build and validate an [`OnlineBoostingClassifierCfg`] from a spec.
pub fn online_boosting_classifier_cfg(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
    slot: u64,
) -> Result<OnlineBoostingClassifierCfg, String> {
    const OWNER: &str = "online_boosting_classifier";
    let ModelKind::OnlineBoostingClassifier(w) = &spec.model else {
        return Err(not_this(spec, OWNER));
    };
    let d = OnlineBoostingClassifierCfg::default();
    let method = match word(
        OWNER,
        "method",
        w.method.as_deref(),
        "oza",
        &["oza", "adwin", "bole"],
    )? {
        "adwin" => BoostingMethod::Adwin,
        "bole" => BoostingMethod::Bole,
        _ => BoostingMethod::Oza,
    };
    let cfg = OnlineBoostingClassifierCfg {
        n_classes: w.classes.len(),
        n_models: w.n_models.unwrap_or(d.n_models),
        method,
        error_bound: w.error_bound.unwrap_or(d.error_bound),
        adwin_delta: match w.adwin_delta {
            None => d.adwin_delta,
            Some(0.0) => None,
            Some(v) => Some(v),
        },
        adwin_max_width: d.adwin_max_width,
        adwin_max_buckets: d.adwin_max_buckets,
        seed: w.seed.unwrap_or(d.seed),
        group_id: group_hash,
        slot_id: slot,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        calibration: w.calibration.unwrap_or(d.calibration),
        decay,
        emit_n_replaced: w.emit_n_replaced,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn not_this(spec: &Spec, owner: &str) -> String {
    format!(
        "{owner}_cfg: spec {:?} is a {} spec, not an {owner} spec. Pass an {owner} spec.",
        spec.name,
        spec.model.kind_name()
    )
}

/// Spec-level validation of a wrapper: its own settings, under the spec's
/// first decay, and its base's, as the base's own model checks read them
/// (each problem named `base:`).
pub(super) fn validate_wrapper(spec: &Spec, no: &mut Refusals) {
    let Some(base) = spec.base_spec() else {
        return;
    };
    let base = match base {
        Ok(b) => b,
        Err(e) => {
            no.refuse(e);
            return;
        }
    };
    let mut inner = Refusals::new();
    base.validate_model(&mut inner);
    let prefix = format!("spec {:?}: ", spec.name);
    let where_base = format!("{prefix}base: ");
    for p in inner.problems() {
        let p = p.strip_prefix(prefix.as_str()).unwrap_or(p);
        no.refuse(format!("{where_base}{p}"));
    }
    let decay = spec
        .decays()
        .ok()
        .and_then(|d| d.first().map(|(_, d)| *d))
        .unwrap_or(Decay::Halflife(f64::INFINITY));
    let owner = spec.model.kind_name();
    let own = match &spec.model {
        ModelKind::OnlineBaggingClassifier(_) => {
            online_bagging_classifier_cfg(spec, decay, 0, 0).map(|_| ())
        }
        ModelKind::OnlineBaggingRegressor(_) => {
            online_bagging_regressor_cfg(spec, decay, 0, 0).map(|_| ())
        }
        _ => online_boosting_classifier_cfg(spec, decay, 0, 0).map(|_| ()),
    };
    no.take(
        own.map_err(|e| super::wired_trees::prefix_lines(&spec.name, &format!("{owner}: "), e)),
    );
}
