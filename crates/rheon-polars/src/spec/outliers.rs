//! `outlier_threshold` and `outlier_features`: what a row far from the rows
//! before it is learned at, and which kinds of model take which part.
//!
//! The option has two parts ([`rheon_core::outlier`] has the equations). The
//! **target** part judges a row's residual from the model's own prediction,
//! the **feature** part each feature from the range it has kept to.
//! [`ModelKind::outlier_parts`] says which a kind takes, and why not.
//!
//! # Which kinds take a part
//!
//! The target part: where the model predicts the target's value, a far one
//! would move the fit in proportion to its distance, and one scale fits every
//! row. So too where a far one moves the unit of a tube: `sgd` under
//! `epsilon_insensitive`, and `pa`, learn nothing from a residual inside one,
//! and each far value widens it. The tube holds a few by itself
//! (`rheon_core`'s `spread` module); a stream of them needs this part.
//!
//! The feature part: where the factor `L²/d²`, `d` the feature's distance and
//! `L` its limit, caps what a far row adds. The cap is what the same row would
//! add with its far value at the limit. What the row adds fades below it, as
//! the value grows, only where something else shrinks too: a second factor,
//! the target's, or a bounded score.
//!
//! - **Refused where the cap fails**, which is where a row adds more than in
//!   proportion to `d²`. The score under the log link and a variance of `μ^p`
//!   is `y μ^(1−p) − μ^(2−p)` with `μ = exp(x'β)`. The second term grows
//!   exponentially with the mean for `p < 2`, and the first as the mean falls
//!   for `p > 1`, so no `p` has the cap (1 is the Poisson, 2 the gamma, 3 the
//!   inverse Gaussian). The complementary log-log's score is exponential on
//!   one side.
//! - **Refused where the part is inert**: the first row in a cell of an
//!   aggregated Mondrian forest sets the cell's prediction at any weight.
//! - **Refused where the option does harm**: `glm` under the identity link,
//!   where one wild row in 50 left every later prediction outside the link's
//!   range, and the fit without the option still predicted.
//! - **Kept, and stated in the option's docstring, where the cap holds and
//!   nothing makes it fade**: `ordinal` under the probit, `tobit` where the
//!   fit is past a censoring limit (its prediction stops there, so the
//!   residual stays small), and the covariances of `ew_class`.
//!
//! The negative binomial's score, `(y − μ)/(1 + αμ)`, is bounded by the
//! larger of `y` and `1/α`. At a small `α` that bound is far away, and it
//! behaves as the Poisson does. `sgd`'s Poisson step is capped by the row's
//! own curvature, `max(μ, y)`, which bounds it.
//!
//! `fm` multiplies its features, so two far ones of a row make a product that
//! grows as `d⁴`. It takes the part all the same: it steps by the row's own
//! curvature, which bounds what any one row moves, and it passes over a row
//! whose feature is past a bound of its own.
//!
//! One sign of a wild feature says nothing of the other: a new kind is tried
//! on both (`tests/test_outliers_every_kind.py`).
//!
//! `amrules` and `isotonic` keep the option though each can read a level from
//! one row at any weight: 1 wild target in 600 passed that way on `amrules`,
//! where it opened a rule, and none of 1,200 on `isotonic`, where the row has
//! to lie past every other. `tests/test_outliers_light_rows.py` holds how much
//! a row of weight `1e-30` moves on every kind.

use rheon_core::Decay;
use rheon_core::outlier::Threshold;

use super::diagnostics::window_half_life;
use super::{KnnClassifierSpec, KnnRegressorSpec, KrlsSpec, ModelKind, Spec};

/// The parts of the outlier option a kind of model takes, and why it does
/// not take the others: each reason completes "since ...".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlierParts {
    Both,
    /// The features alone.
    Features(&'static str),
    Neither(&'static str),
    /// Neither, in this form of a kind that takes the option in others.
    Form(RefusedForm),
}

/// A family or a link the option is refused for, where the kind's other
/// families or links take it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefusedForm {
    /// The setting, `"family"` or `"link"`.
    pub key: &'static str,
    /// Its refused value.
    pub value: &'static str,
    pub why: &'static str,
    /// The values that take the option.
    pub takes: &'static str,
}

/// What a spec's option judges a row by: the threshold, and the parts it
/// applies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlierRule {
    pub threshold: Threshold,
    pub features: bool,
    pub target: bool,
}

/// How the ranges a row is judged by age.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RangeDecay {
    /// Over the clock.
    Clock(Decay),
    /// By this factor a learned row: a window of a count of rows on a clock
    /// column, which is no span of the clock.
    PerRow(f64),
}

const EPSILON_INSENSITIVE: &str = "epsilon_insensitive";
const BOUNDED: &str = "its loss already bounds what a far target adds";
const CLASS: &str = "a class has no distance from its prediction to judge";
const COUNTS: &str = "the spread of its targets grows with their mean, so one scale for every row \
                      would take each large value for an outlier";
const MOMENTS: &str = "it estimates the values' own moments, and rows given less weight for being \
                       far would make it understate their spread";
const VARIANCE: &str = "a large return enters its variance whatever the row's weight";
const JUMPS: &str = "a jump is part of what it measures";
const ORDERED: &str = "it describes the values' own distribution, far values among them";
const FAR_POINTS: &str = "a point far from the others is what it looks for";
const SEQUENCE: &str = "it reads the values as evidence, each as it comes";
const FIRST_IN_CELL: &str = "the first row in a cell sets the cell's prediction, however little \
                             that row weighs";
const CLASS_FIRST_IN_CELL: &str = "a class has no distance from its prediction to judge, and less \
                                   weight on a row with a far feature value does not change what \
                                   its trees learn";
const EXPONENTIAL: &str = "a far feature value moves the predicted mean exponentially, up or down, \
                           so a row of little weight still moves the fit";
const EDGE: &str = "a far feature value takes the predicted mean to the edge of its range, where a \
                    row of little weight still moves the fit";
const EXPONENTIAL_SCORE: &str = "under it a far feature value pulls on the fit exponentially, so a \
                                 row of little weight still moves the fit";

/// Why a family of a mean that is not its linear predictor is refused under
/// `link`, `None` its default, the log.
fn far_mean(link: Option<&str>) -> &'static str {
    match link {
        None | Some("log") => EXPONENTIAL,
        Some(_) => EDGE,
    }
}

/// `glm`'s parts: the binomial under a link that keeps its mean inside
/// `(0, 1)`, and the negative binomial under the log.
fn glm_parts(family: Option<&str>, link: Option<&str>) -> OutlierParts {
    let refused = |value| {
        OutlierParts::Form(RefusedForm {
            key: "family",
            value,
            why: far_mean(link),
            takes: "\"binomial\" or \"negative_binomial\"",
        })
    };
    let identity = |takes| {
        OutlierParts::Form(RefusedForm {
            key: "link",
            value: "identity",
            why: EDGE,
            takes,
        })
    };
    match (family, link) {
        (None | Some("poisson"), _) => refused("poisson"),
        (Some("gamma"), _) => refused("gamma"),
        (Some("tweedie"), _) => refused("tweedie"),
        (Some("inverse_gaussian"), _) => refused("inverse_gaussian"),
        (Some("binomial"), Some("identity")) => identity("\"logit\", \"probit\" or \"cloglog\""),
        (Some("binomial"), _) => OutlierParts::Features(CLASS),
        (Some(_), Some("identity")) => identity("\"log\""),
        // The negative binomial, or a name `check` refuses.
        (Some(_), _) => OutlierParts::Features(COUNTS),
    }
}

fn kalman_parts(family: Option<&str>, link: Option<&str>) -> OutlierParts {
    let refused = |value| {
        OutlierParts::Form(RefusedForm {
            key: "family",
            value,
            why: far_mean(link),
            takes: "\"gaussian\" or \"binomial\"",
        })
    };
    match family {
        Some("binomial") => OutlierParts::Features(CLASS),
        Some("poisson") => refused("poisson"),
        Some("gamma") => refused("gamma"),
        Some("tweedie") => refused("tweedie"),
        // The gaussian, or a name `check` refuses.
        None | Some(_) => OutlierParts::Both,
    }
}

fn ordinal_parts(link: Option<&str>) -> OutlierParts {
    match link {
        Some("cloglog") => OutlierParts::Form(RefusedForm {
            key: "link",
            value: "cloglog",
            why: EXPONENTIAL_SCORE,
            takes: "\"logit\" or \"probit\"",
        }),
        _ => OutlierParts::Features(CLASS),
    }
}

impl ModelKind {
    /// Which parts of the outlier option this kind takes, every kind in one
    /// arm.
    pub fn outlier_parts(&self) -> OutlierParts {
        use OutlierParts::{Both, Features, Neither};
        match self {
            ModelKind::EwRidge { .. }
            | ModelKind::Rls { .. }
            | ModelKind::Lasso { .. }
            | ModelKind::Pa { .. }
            | ModelKind::Krls(_)
            | ModelKind::KnnRegressor(_)
            | ModelKind::HoeffdingTreeRegressor(_)
            | ModelKind::HatRegressor(_)
            | ModelKind::SgtRegressor(_)
            | ModelKind::AmRules(_)
            | ModelKind::ArfRegressor(_)
            | ModelKind::Isotonic { .. }
            | ModelKind::Expectile { .. }
            | ModelKind::Tobit(_)
            | ModelKind::Holt { .. }
            | ModelKind::Ar { .. }
            | ModelKind::Sarima { .. }
            | ModelKind::VectorAr(_)
            | ModelKind::DynamicFactor(_) => Both,
            ModelKind::AmfRegressor(_) => Neither(FIRST_IN_CELL),
            ModelKind::AmfClassifier(_) => Neither(CLASS_FIRST_IN_CELL),
            ModelKind::Kalman { family, link, .. } => {
                kalman_parts(family.as_deref(), link.as_deref())
            }
            ModelKind::Sgd { loss, .. } => match loss.as_deref() {
                None | Some("squared" | EPSILON_INSENSITIVE) => Both,
                Some("logistic") => Features(CLASS),
                Some("poisson") => Features(COUNTS),
                Some(_) => Features(BOUNDED),
            },
            ModelKind::Ftrl { loss, .. } => match loss.as_deref() {
                Some("squared") => Both,
                _ => Features(CLASS),
            },
            ModelKind::Fm(f) => match f.loss.as_deref() {
                Some("logistic") => Features(CLASS),
                _ => Both,
            },
            ModelKind::Huber { .. } | ModelKind::Quantile { .. } => Features(BOUNDED),
            ModelKind::Glm { family, link, .. } => glm_parts(family.as_deref(), link.as_deref()),
            ModelKind::Ordinal(o) => ordinal_parts(o.link.as_deref()),
            ModelKind::EwClass { .. }
            | ModelKind::Multinomial(_)
            | ModelKind::KnnClassifier(_)
            | ModelKind::HoeffdingTreeClassifier(_)
            | ModelKind::HatClassifier(_)
            | ModelKind::SgtClassifier(_)
            | ModelKind::ArfClassifier(_) => Features(CLASS),
            // A wrapper's members are its base, and it learns as they do. A
            // base that does not read is refused in its own words.
            ModelKind::OnlineBaggingClassifier(_)
            | ModelKind::OnlineBaggingRegressor(_)
            | ModelKind::OnlineBoostingClassifier(_) => self
                .wrapper_parts()
                .and_then(|(_, base, _)| base.model())
                .map_or(Both, ModelKind::outlier_parts),
            ModelKind::Garch { .. } | ModelKind::Dcc { .. } | ModelKind::Deco { .. } => {
                Neither(VARIANCE)
            }
            ModelKind::EwCov { .. }
            | ModelKind::EwmMoments { .. }
            | ModelKind::Pca { .. }
            | ModelKind::CorrChange { .. }
            | ModelKind::Dependence(_)
            | ModelKind::Spectral(_) => Neither(MOMENTS),
            ModelKind::Realized { .. }
            | ModelKind::PowerVariation { .. }
            | ModelKind::Rcov { .. } => Neither(JUMPS),
            ModelKind::TDigest { .. }
            | ModelKind::DdSketch { .. }
            | ModelKind::Marginal { .. }
            | ModelKind::DistFit { .. } => Neither(ORDERED),
            ModelKind::KMeans { .. }
            | ModelKind::Micro { .. }
            | ModelKind::Gmm(_)
            | ModelKind::HalfSpaceTrees(_)
            | ModelKind::RandomCutForest(_)
            | ModelKind::Bocpd { .. } => Neither(FAR_POINTS),
            ModelKind::SeqTest { .. }
            | ModelKind::Hmm { .. }
            | ModelKind::Hawkes { .. }
            | ModelKind::Bandit(_)
            | ModelKind::Audit { .. } => Neither(SEQUENCE),
        }
    }
}

impl ModelKind {
    /// Whether a build before schema 78 judged this kind's features alone
    /// under the option: `sgd` under `epsilon_insensitive`, whose states then
    /// hold no scale of their targets, and a wrapper of it. A state saved so
    /// goes on so (the pin `outlier_parts`).
    pub(crate) fn target_part_since_78(&self) -> bool {
        match self {
            ModelKind::Sgd { loss, .. } => loss.as_deref() == Some(EPSILON_INSENSITIVE),
            _ => self
                .wrapper_parts()
                .and_then(|(_, base, _)| base.model())
                .is_some_and(ModelKind::target_part_since_78),
        }
    }
}

impl Spec {
    /// The rule this spec judges its rows by; `None` where the option is
    /// off.
    pub fn outlier_rule(&self) -> Option<OutlierRule> {
        let threshold = Threshold::new(self.outlier_threshold?)?;
        let (features, target) = match self.model.outlier_parts() {
            OutlierParts::Both => (true, !self.outlier_features_only()),
            OutlierParts::Features(_) => (true, false),
            OutlierParts::Neither(_) | OutlierParts::Form(_) => return None,
        };
        let features = features && self.outlier_features && self.k() > 0;
        (features || target).then_some(OutlierRule {
            threshold,
            features,
            target,
        })
    }

    /// How the ranges of an instance of decay `model` age: as its fit does,
    /// at the instance's decay, or under a window at the half-life whose
    /// weights have the window's Kish size.
    pub fn outlier_decay(&self, model: Decay) -> RangeDecay {
        if let Some(w) = self.memory_window().filter(|w| w.is_finite() && *w > 0.0) {
            return RangeDecay::Clock(Decay::Halflife(window_half_life(
                w,
                model,
                self.clock.is_some(),
            )));
        }
        match self.memory_window_rows() {
            // Kish's size of the weights `λ^age` is `(1 + λ)/(1 − λ)`.
            Some(n) => RangeDecay::PerRow((n as f64 - 1.0) / (n as f64 + 1.0)),
            None => RangeDecay::Clock(model),
        }
    }

    /// The rows a fit is read over where its window is a count of them
    /// ([`Self::memory_window`] reads the same count as a span where there
    /// is no clock column).
    fn memory_window_rows(&self) -> Option<usize> {
        match &self.model {
            ModelKind::Expectile { window_rows, .. }
            | ModelKind::Isotonic { window_rows, .. }
            | ModelKind::Krls(KrlsSpec { window_rows, .. })
            | ModelKind::KnnRegressor(KnnRegressorSpec { window_rows, .. })
            | ModelKind::KnnClassifier(KnnClassifierSpec { window_rows, .. }) => *window_rows,
            _ => None,
        }
    }

    /// The checks of the option's two settings, each problem added to `no`.
    pub(super) fn check_outliers(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        let kind = self.model.kind_name();
        let Some(c) = self.outlier_threshold else {
            if !self.outlier_features {
                no.refuse(format!(
                    "spec {name:?}: outlier_features applies only when outlier_threshold is set, \
                     but it is not. Set outlier_threshold, or leave out outlier_features."
                ));
            }
            return;
        };
        let parts = self.model.outlier_parts();
        if let OutlierParts::Neither(why) = parts {
            no.refuse(format!(
                "spec {name:?}: outlier_threshold does not apply to {kind}, since {why}. Leave \
                 out outlier_threshold."
            ));
            return;
        }
        if let OutlierParts::Form(f) = parts {
            // A wrapper's members are its base, whose family or link it is.
            let kind = match self.model.wrapper_parts().map(|(_, base, _)| base.model()) {
                Some(Some(base)) => format!("{kind} of {}", base.kind_name()),
                _ => kind.to_string(),
            };
            let RefusedForm {
                key,
                value,
                why,
                takes,
            } = f;
            no.refuse(format!(
                "spec {name:?}: outlier_threshold does not apply to {kind} with {key}={value:?}, \
                 since {why}. Leave out outlier_threshold, or set a {key} that takes it: {takes}."
            ));
            return;
        }
        if Threshold::new(c).is_none() {
            no.refuse(format!(
                "spec {name:?}: outlier_threshold must be a finite number above 1, but it is {c}. \
                 Set it to 5 to guard against wild values alone, to a lower number to give more \
                 rows less weight, or leave it out to learn every row at its own weight."
            ));
        }
        match parts {
            OutlierParts::Features(why) if !self.outlier_features => no.refuse(format!(
                "spec {name:?}: outlier_features=False leaves outlier_threshold only the target, \
                 which it does not judge here, since {why}. Leave out outlier_features to judge \
                 the features, or leave out outlier_threshold."
            )),
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "outliers_tests.rs"]
mod tests;
