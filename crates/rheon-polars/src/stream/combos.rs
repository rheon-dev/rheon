//! A spec's grid combos: the label each instance's fields carry and the
//! machine values it encodes.

use crate::spec::{ModelKind, Spec};

/// One grid combo: the rendered label plus the machine values it encodes, so
/// metadata can never drift from the string (docs/RELEASE-READINESS.md, "What
/// the API snapshot pins").
#[derive(Debug, Clone, Default)]
pub struct Combo {
    /// Rendered suffix ("" when there is only one combo).
    pub label: String,
    pub ridge: Option<f64>,
    pub feature_set: Option<String>,
    /// Lasso path point.
    pub lambda: Option<f64>,
}

/// Combo labels per model instance ("" when there is only one combo).
pub fn combo_labels(spec: &Spec) -> Vec<String> {
    combos(spec).into_iter().map(|c| c.label).collect()
}

/// The combos with their machine values.
pub fn combos(spec: &Spec) -> Vec<Combo> {
    match &spec.model {
        ModelKind::EwRidge {
            ridge,
            feature_sets,
            evidence,
            ..
        } => {
            let nf = feature_sets.as_ref().map(|f| f.len()).unwrap_or(0).max(1);
            let ridges = spec.ridge_or_default(ridge.as_ref());
            let nr = ridges.len();
            let fs_names: Vec<String> = feature_sets
                .as_ref()
                .map(|f| f.iter().map(|(n, _)| n.clone()).collect())
                .unwrap_or_else(|| vec!["all".to_string()]);
            let mut out = Vec::new();
            for f in &fs_names {
                for r in &ridges {
                    // The label names what varies; the machine values say what
                    // the slot is, whatever the count. A single combo carried
                    // none, and a single named set was dropped from a ridge
                    // grid's (review 2026-09-12, S5).
                    let label = if nr * nf == 1 {
                        String::new()
                    } else if nf == 1 {
                        format!("__r{}", crate::spec::num_label(*r))
                    } else if nr == 1 {
                        format!("__{f}")
                    } else {
                        format!("__{f}_r{}", crate::spec::num_label(*r))
                    };
                    out.push(Combo {
                        label,
                        ridge: if *evidence { None } else { Some(*r) },
                        feature_set: feature_sets.is_some().then(|| f.clone()),
                        lambda: None,
                    });
                }
            }
            out
        }
        // One combo per feature set, labelled by its name where there are
        // two or more, as `ewridge`'s single ridge has them.
        ModelKind::Huber {
            feature_sets: Some(sets),
            ..
        } => sets
            .iter()
            .map(|(name, _)| Combo {
                label: if sets.len() == 1 {
                    String::new()
                } else {
                    format!("__{name}")
                },
                ridge: None,
                feature_set: Some(name.clone()),
                lambda: None,
            })
            .collect(),
        ModelKind::Rls { .. }
        | ModelKind::Kalman { .. }
        | ModelKind::Huber { .. }
        | ModelKind::Quantile { .. }
        | ModelKind::Ftrl { .. }
        | ModelKind::EwCov { .. }
        | ModelKind::Sgd { .. }
        | ModelKind::Pa { .. }
        | ModelKind::Holt { .. }
        | ModelKind::KMeans { .. }
        | ModelKind::Gmm(_)
        | ModelKind::Micro { .. }
        | ModelKind::EwClass { .. }
        | ModelKind::SeqTest { .. }
        | ModelKind::Marginal { .. }
        | ModelKind::Deco { .. }
        | ModelKind::Rcov { .. }
        | ModelKind::Hmm { .. }
        | ModelKind::CorrChange { .. }
        | ModelKind::Bocpd { .. }
        | ModelKind::Audit { .. }
        | ModelKind::Glm { .. }
        | ModelKind::Hawkes { .. }
        | ModelKind::Expectile { .. }
        | ModelKind::Garch { .. }
        | ModelKind::DistFit { .. }
        | ModelKind::Dcc { .. }
        | ModelKind::Realized { .. }
        | ModelKind::PowerVariation { .. }
        | ModelKind::TDigest { .. }
        | ModelKind::DdSketch { .. }
        | ModelKind::EwmMoments { .. }
        | ModelKind::Ar { .. }
        | ModelKind::VectorAr(_)
        | ModelKind::Sarima { .. }
        | ModelKind::DynamicFactor(_)
        | ModelKind::Tobit(_)
        | ModelKind::Spectral(_)
        | ModelKind::Isotonic { .. }
        | ModelKind::KnnRegressor(_)
        | ModelKind::KnnClassifier(_)
        | ModelKind::Krls(_)
        | ModelKind::HoeffdingTreeClassifier(_)
        | ModelKind::HoeffdingTreeRegressor(_)
        | ModelKind::AmfClassifier(_)
        | ModelKind::AmfRegressor(_)
        | ModelKind::HatClassifier(_)
        | ModelKind::HatRegressor(_)
        | ModelKind::ArfClassifier(_)
        | ModelKind::ArfRegressor(_)
        | ModelKind::OnlineBaggingClassifier(_)
        | ModelKind::OnlineBaggingRegressor(_)
        | ModelKind::OnlineBoostingClassifier(_)
        | ModelKind::SgtClassifier(_)
        | ModelKind::SgtRegressor(_)
        | ModelKind::AmRules(_)
        | ModelKind::Bandit(_)
        | ModelKind::Fm(_)
        | ModelKind::Multinomial(_)
        | ModelKind::Ordinal(_)
        | ModelKind::HalfSpaceTrees(_)
        | ModelKind::RandomCutForest(_) => vec![Combo::default()],
        ModelKind::Dependence(_) => vec![Combo::default()],
        ModelKind::Pca { .. } => vec![Combo::default()],
        // `p` for the penalty, since `l` is a lag's (`lag_corr_l1_a_b`); and
        // no label for a path of one point, as a single ridge or half-life
        // writes none, while the machine value says which it is.
        ModelKind::Lasso { penalties, .. } => penalties
            .iter()
            .map(|l| Combo {
                label: if penalties.len() == 1 {
                    String::new()
                } else {
                    format!("__p{}", crate::spec::num_label(*l))
                },
                ridge: None,
                feature_set: None,
                lambda: Some(*l),
            })
            .collect(),
    }
}
