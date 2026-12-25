//! A wrapper's `min_weight` floor, where it is the default, is a count of rows
//! and reads Kish's size `(Σw)²/Σw²` of the labelled rows rather than their
//! weight, and `target_kish_into` reports that size (PLAN 753, hard rule 8).

use super::bagging::{
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg,
};
use super::boosting::{OnlineBoostingClassifier, OnlineBoostingClassifierCfg};
use crate::model::Step;
use crate::{
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, HoeffdingTreeRegressor,
    HoeffdingTreeRegressorCfg,
};

/// The wrappers' own floor methods, which the bank reaches through
/// [`super::wired::Wired`].
trait Floor {
    fn reads(&self) -> bool;
    fn set_reads(&mut self, on: bool);
    fn kish_into(&self, out: &mut Vec<f64>) -> bool;
    fn row(&mut self, x: &[f64], y: Option<f64>, w: f64) -> Step;
}

macro_rules! floor {
    ($($ty:ty),*) => {$(
        impl Floor for $ty {
            fn reads(&self) -> bool {
                self.min_weight_kish()
            }
            fn set_reads(&mut self, on: bool) {
                self.set_min_weight_kish(on);
            }
            fn kish_into(&self, out: &mut Vec<f64>) -> bool {
                self.target_kish_into(out)
            }
            fn row(&mut self, x: &[f64], y: Option<f64>, w: f64) -> Step {
                self.step(x, &[y], 1.0, w)
            }
        }
    )*};
}

floor!(
    OnlineBaggingClassifier<HoeffdingTreeClassifier>,
    OnlineBaggingRegressor<HoeffdingTreeRegressor>,
    OnlineBoostingClassifier<HoeffdingTreeClassifier>
);

fn classifier_base() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        ..Default::default()
    })
    .unwrap()
}

fn bagging_classifier(min_weight: f64) -> OnlineBaggingClassifier<HoeffdingTreeClassifier> {
    let cfg = OnlineBaggingClassifierCfg {
        n_models: 2,
        min_weight,
        ..Default::default()
    };
    OnlineBaggingClassifier::new(cfg, classifier_base()).unwrap()
}

fn bagging_regressor(min_weight: f64) -> OnlineBaggingRegressor<HoeffdingTreeRegressor> {
    let cfg = OnlineBaggingRegressorCfg {
        n_models: 2,
        min_weight,
        ..Default::default()
    };
    let base = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 2,
        ..Default::default()
    })
    .unwrap();
    OnlineBaggingRegressor::new(cfg, base).unwrap()
}

fn boosting_classifier(min_weight: f64) -> OnlineBoostingClassifier<HoeffdingTreeClassifier> {
    let cfg = OnlineBoostingClassifierCfg {
        n_models: 2,
        min_weight,
        ..Default::default()
    };
    OnlineBoostingClassifier::new(cfg, classifier_base()).unwrap()
}

/// Each row's features and label (every row labelled).
fn row(i: usize) -> ([f64; 2], f64) {
    let x = [(i as f64 * 0.7).sin(), (i as f64 * 1.3).cos()];
    (x, f64::from(u8::from(i.is_multiple_of(2))))
}

/// The rows weigh `weights`, and `y` is the label or nothing. Before each row
/// the model reports `(Σw)²/Σw²` of the labelled rows before it, 0 before the
/// first.
fn reports_kishs_size<M: Floor>(mut m: M, name: &str) {
    let mut out = vec![7.0];
    assert!(!m.reads(), "{name}");
    assert!(!m.kish_into(&mut out), "{name}");
    assert!(out.is_empty(), "{name}: {out:?}");
    m.set_reads(true);
    assert!(m.reads(), "{name}");
    let (mut sum, mut squares) = (0.0, 0.0);
    for (i, w) in [1.0, 3.0, 1.0, 5.0, 2.0].into_iter().enumerate() {
        assert!(m.kish_into(&mut out), "{name}");
        let want = if sum > 0.0 { sum * sum / squares } else { 0.0 };
        assert_eq!(out.len(), 1, "{name}");
        assert!(
            (out[0] - want).abs() <= 1e-12 * want,
            "{name}: {out:?} {want}"
        );
        let (x, y) = row(i);
        // The third row has no label and adds nothing to the labelled rows.
        let y = (i != 2).then_some(y);
        m.row(&x, y, w);
        if y.is_some() {
            sum += w;
            squares += w * w;
        }
    }
    m.set_reads(false);
    assert!(!m.reads(), "{name}");
    assert!(!m.kish_into(&mut out) && out.is_empty(), "{name}");
}

/// A floor of 4 rows, against rows of weight 10: the weight passes it at once,
/// Kish's size only once four rows are in.
fn floor_reads<M: Floor>(make: impl Fn(f64) -> M, name: &str) {
    let first_emitted = |kish: bool| {
        let mut m = make(4.0);
        m.set_reads(kish);
        (0..12)
            .find(|&i| {
                let (x, y) = row(i);
                let out = m.row(&x, Some(y), 10.0);
                out.pred.iter().any(|p| p.is_finite())
            })
            .unwrap_or_else(|| panic!("{name}: never predicts"))
    };
    // Before row `i` the model holds `i` rows: a weight of `10 i`, a size of `i`.
    assert_eq!(first_emitted(false), 1, "{name}");
    assert_eq!(first_emitted(true), 4, "{name}");
}

#[test]
fn a_bagged_classifiers_default_floor_counts_kishs_rows() {
    reports_kishs_size(bagging_classifier(0.0), "bagging classifier");
    floor_reads(bagging_classifier, "bagging classifier");
}

#[test]
fn a_bagged_regressors_default_floor_counts_kishs_rows() {
    reports_kishs_size(bagging_regressor(0.0), "bagging regressor");
    floor_reads(bagging_regressor, "bagging regressor");
}

#[test]
fn a_boosted_classifiers_default_floor_counts_kishs_rows() {
    reports_kishs_size(boosting_classifier(0.0), "boosting classifier");
    floor_reads(boosting_classifier, "boosting classifier");
}
