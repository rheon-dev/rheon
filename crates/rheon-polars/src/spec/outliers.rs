//! `outlier_threshold` and `outlier_features`: what a row far from the rows
//! before it is learned at, and which kinds of model take which part.
//!
//! The option has two parts ([`rheon_core::outlier`] has the equations). The
//! **target** part judges a row's residual from the model's own prediction,
//! the **feature** part each feature from the range it has kept to. A model
//! takes a part where a row of a small weight teaches it a small amount, and
//! where the distance the part reads means something for it.
//! [`ModelKind::outlier_parts`] says which, for every kind, and why not.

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
    /// The target alone.
    Target(&'static str),
    Neither(&'static str),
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
/// The one place `fm`'s features are refused: a wild feature on a row of a
/// tiny weight moves its fit. Once a light row teaches `fm` lightly, its two
/// arms become `Both` and `Features(CLASS)`.
const FM_FEATURES: &str = "a wild feature value still moves its fit on a row of little weight";

impl ModelKind {
    /// Which parts of the outlier option this kind takes, every kind in one
    /// arm.
    pub fn outlier_parts(&self) -> OutlierParts {
        use OutlierParts::{Both, Features, Neither, Target};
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
            | ModelKind::AmfRegressor(_)
            | ModelKind::ArfRegressor(_)
            | ModelKind::Isotonic { .. }
            | ModelKind::Expectile { .. }
            | ModelKind::Tobit(_)
            | ModelKind::Holt { .. }
            | ModelKind::Ar { .. }
            | ModelKind::Sarima { .. }
            | ModelKind::VectorAr(_)
            | ModelKind::DynamicFactor(_) => Both,
            ModelKind::Kalman { family, .. } => match family.as_deref() {
                None | Some("gaussian") => Both,
                Some("binomial") => Features(CLASS),
                Some(_) => Features(COUNTS),
            },
            ModelKind::Sgd { loss, .. } => match loss.as_deref() {
                None | Some("squared") => Both,
                Some("logistic") => Features(CLASS),
                Some("poisson") => Features(COUNTS),
                Some(_) => Features(BOUNDED),
            },
            ModelKind::Ftrl { loss, .. } => match loss.as_deref() {
                Some("squared") => Both,
                _ => Features(CLASS),
            },
            ModelKind::Fm(f) => match f.loss.as_deref() {
                Some("logistic") => Neither(FM_FEATURES),
                _ => Target(FM_FEATURES),
            },
            ModelKind::Huber { .. } | ModelKind::Quantile { .. } => Features(BOUNDED),
            ModelKind::Glm { family, .. } => match family.as_deref() {
                Some("binomial") => Features(CLASS),
                _ => Features(COUNTS),
            },
            ModelKind::EwClass { .. }
            | ModelKind::Multinomial(_)
            | ModelKind::Ordinal(_)
            | ModelKind::KnnClassifier(_)
            | ModelKind::HoeffdingTreeClassifier(_)
            | ModelKind::HatClassifier(_)
            | ModelKind::SgtClassifier(_)
            | ModelKind::AmfClassifier(_)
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

impl Spec {
    /// Whether a target of this spec has more than one prediction: a grid of
    /// penalties or of feature sets, whose fits share each row's weight.
    ///
    /// The one place a grid's target part is held back: which of its
    /// residuals a row's one weight should follow is not settled.
    fn outlier_grid(&self) -> bool {
        crate::stream::combos(self).len() > 1
    }

    /// The parts this spec's option can apply: its kind's
    /// ([`ModelKind::outlier_parts`]), without the target part on a grid
    /// ([`Self::outlier_grid`]).
    fn outlier_parts(&self) -> OutlierParts {
        const GRID: &str = "each target has several predictions, one for each penalty or feature \
                            set, and a row has one weight for them all";
        match self.model.outlier_parts() {
            OutlierParts::Both if self.outlier_grid() => OutlierParts::Features(GRID),
            parts => parts,
        }
    }

    /// The rule this spec judges its rows by; `None` where the option is
    /// off.
    pub fn outlier_rule(&self) -> Option<OutlierRule> {
        let threshold = Threshold::new(self.outlier_threshold?)?;
        let (features, target) = match self.outlier_parts() {
            OutlierParts::Both => (true, true),
            OutlierParts::Features(_) => (true, false),
            OutlierParts::Target(_) => (false, true),
            OutlierParts::Neither(_) => return None,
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
        let parts = self.outlier_parts();
        if let OutlierParts::Neither(why) = parts {
            no.refuse(format!(
                "spec {name:?}: outlier_threshold does not apply to {kind}, since {why}. Leave \
                 out outlier_threshold."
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
            OutlierParts::Target(why) if self.outlier_features => no.refuse(format!(
                "spec {name:?}: outlier_threshold does not cover the features of {kind}, since \
                 {why}. Set outlier_features to False to judge the target alone."
            )),
            _ => {}
        }
    }

    /// What a grid under the option is told as its bank is built: its
    /// targets are not judged.
    pub fn outlier_notices(&self) -> Vec<String> {
        if self.outlier_threshold.is_none()
            || self.model.outlier_parts() != OutlierParts::Both
            || !self.outlier_grid()
        {
            return Vec::new();
        }
        vec![format!(
            "outlier_threshold judges the features alone here, so a row with a wild target is \
             learned at its full weight: each target has {} predictions, one for each penalty or \
             feature set, and a row has one weight for them all. To judge the targets too, give \
             each penalty or feature set a spec of its own.",
            crate::stream::combos(self).len()
        )]
    }
}

#[cfg(test)]
#[path = "outliers_tests.rs"]
mod tests;
