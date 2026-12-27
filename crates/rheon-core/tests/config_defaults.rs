//! Registry test of `rheon-core`'s configuration defaults (review 584, X5-7).
//!
//! Every `pub struct *Cfg` in `crates/rheon-core/src/` is accounted for in one
//! registry, and every one that implements `Default` (plus the optional
//! configuration extensions `BocpdCfgExtras`, `EwClassOpts`, `HmmCfgExtras`,
//! `KalmanObs`, and `SarimaEstimate`) has its default fields pinned to the
//! documented values, checked for validity, and round-tripped through named
//! msgpack.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use rheon_core::{
    Adwin, AdwinCfg, AdwinRange, AmRules, AmRulesCfg, AmfClassifier, AmfClassifierCfg,
    AmfRegressor, AmfRegressorCfg, AmfStepScale, ArfAggregation, ArfClassifier, ArfClassifierCfg,
    ArfMaxFeatures, ArfRegressor, ArfRegressorCfg, AuditCfg, AuditDistinctCfg, BaggingMethod,
    BocpdCfgExtras, BoostingMethod, ClockCfg, DEFAULT_AMRULES_ADWIN_MAX_WIDTH,
    DEFAULT_ARF_ADWIN_MAX_WIDTH, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS,
    DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH, DEFAULT_ENSEMBLE_N_MODELS, DEFAULT_HAT_ADWIN_MAX_WIDTH,
    Decay, Dependence, DependenceCfg, DependenceMeasure, EnsembleAggregation, EvidenceCfg,
    EwClassOpts, Fm, FmCfg, FmLoss, HatClassifier, HatClassifierCfg, HatRegressor, HatRegressorCfg,
    HmmCfgExtras, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, HoeffdingTreeRegressor,
    HoeffdingTreeRegressorCfg, Holt, HoltCfg, HoltSeason, HoltStart, KalmanFilter, KalmanObs,
    KnnAggregation, KnnCfg, KnnClassifier, KnnClassifierCfg, KnnMetric, KnnRegressor,
    KnnRegressorCfg, KnnWeights, Kswin, KswinCfg, LeafIntervalKind, LeafLinearCfg, LeafLinearKind,
    LeafPrediction, LeafQuantileCfg, LearningRate, Multinomial, MultinomialCfg, NbPrior,
    NudgeGuardCfg, OnClockReset, OnlineBaggingClassifier, OnlineBaggingClassifierCfg,
    OnlineBaggingRegressor, OnlineBaggingRegressorCfg, OnlineBoostingClassifier,
    OnlineBoostingClassifierCfg, Ordinal, OrdinalCfg, OrdinalLink, RbfCfg, RbfKernel,
    RegLeafPrediction, SarimaEstimate, SgtClassifier, SgtClassifierCfg, SgtRegressor,
    SgtRegressorCfg, SplitCriterion, Tobit, TobitCfg, WindowClosed,
};

/// Every `pub struct *Cfg` in `crates/rheon-core/src/`, sorted: a new config
/// struct fails the registry test until it is accounted for here (and if it
/// implements `Default`, checked below).
const ALL_CORE_CFGS: &[&str] = &[
    "AdwinCfg",
    "AlternateCfg",
    "AmfClassifierCfg",
    "AmfRegressorCfg",
    "AmRulesCfg",
    "ArCfg",
    "ArfClassifierCfg",
    "ArfRegressorCfg",
    "AuditCfg",
    "AuditDistinctCfg",
    "BanditCfg",
    "BinCfg",
    "BocpdCfg",
    "ClockCfg",
    "CorrChangeCfg",
    "DccCfg",
    "DdSketchModelCfg",
    "DecoCfg",
    "DependenceCfg",
    "DistFitCfg",
    "DynamicFactorCfg",
    "EwClassCfg",
    "EwCovCfg",
    "EwRidgeCfg",
    "EvidenceCfg",
    "EwmMomentsCfg",
    "ExpectileCfg",
    "FmCfg",
    "FtrlCfg",
    "GarchCfg",
    "GlmCfg",
    "GmmCfg",
    "HalfSpaceTreesCfg",
    "HatClassifierCfg",
    "HatRegressorCfg",
    "HawkesCfg",
    "HmmCfg",
    "HoeffdingTreeClassifierCfg",
    "HoeffdingTreeRegressorCfg",
    "HoltCfg",
    "IsotonicCfg",
    "KMeansCfg",
    "KalmanCfg",
    "KnnCfg",
    "KnnClassifierCfg",
    "KnnRegressorCfg",
    "KrlsCfg",
    "KswinCfg",
    "LassoCfg",
    "LeafLinearCfg",
    "LeafQuantileCfg",
    "MarginalCfg",
    "MicroCfg",
    "MultinomialCfg",
    "NudgeGuardCfg",
    "OnlineBaggingClassifierCfg",
    "OnlineBaggingRegressorCfg",
    "OnlineBoostingClassifierCfg",
    "OrdinalCfg",
    "PaCfg",
    "PowerVariationCfg",
    "RandomCutForestCfg",
    "RbfCfg",
    "RcovCfg",
    "RcovSpotCfg",
    "RealizedCfg",
    "RlsCfg",
    "RobustCfg",
    "SarimaCfg",
    "SeqTestCfg",
    "SgdCfg",
    "SgtClassifierCfg",
    "SgtRegressorCfg",
    "SpectralCfg",
    "StlCfg",
    "StreamPcaCfg",
    "SwitchingCfg",
    "TDigestModelCfg",
    "TobitCfg",
    "VectorArCfg",
];

/// Every `pub struct *Cfg` in `crates/rheon-core/src/` that implements
/// `Default` (either by `#[derive(...Default...)]` or `impl Default for ...`).
const DEFAULT_CORE_CFGS: &[&str] = &[
    "AdwinCfg",
    "AmfClassifierCfg",
    "AmfRegressorCfg",
    "AmRulesCfg",
    "ArfClassifierCfg",
    "ArfRegressorCfg",
    "AuditDistinctCfg",
    "ClockCfg",
    "DependenceCfg",
    "EvidenceCfg",
    "FmCfg",
    "HatClassifierCfg",
    "HatRegressorCfg",
    "HoeffdingTreeClassifierCfg",
    "HoeffdingTreeRegressorCfg",
    "HoltCfg",
    "KnnCfg",
    "KnnClassifierCfg",
    "KnnRegressorCfg",
    "KswinCfg",
    "LeafLinearCfg",
    "LeafQuantileCfg",
    "MultinomialCfg",
    "NudgeGuardCfg",
    "OnlineBaggingClassifierCfg",
    "OnlineBaggingRegressorCfg",
    "OnlineBoostingClassifierCfg",
    "OrdinalCfg",
    "RbfCfg",
    "SgtClassifierCfg",
    "SgtRegressorCfg",
    "TobitCfg",
];

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Scans `crates/rheon-core/src/` for every `pub struct *Cfg` and returns
/// `(all_cfgs, default_cfgs)`.
fn scan_core_cfgs() -> (BTreeSet<String>, BTreeSet<String>) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();

    let mut all = BTreeSet::new();
    let mut with_default = BTreeSet::new();

    for path in files {
        let text = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("pub struct ") else {
                continue;
            };
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.ends_with("Cfg") {
                continue;
            }
            let after = rest[name.len()..].trim_start();
            if !after.starts_with('{') {
                continue;
            }
            all.insert(name.clone());

            // Walk preceding attribute/doc lines for `#[derive(...Default...)]`.
            let mut derive_default = false;
            for prev in lines[..idx].iter().rev() {
                let p = prev.trim();
                if p.starts_with("#[derive(") && p.contains("Default") {
                    derive_default = true;
                }
                if !(p.is_empty() || p.starts_with("#[") || p.starts_with("///")) {
                    break;
                }
            }
            let impl_marker = format!("impl Default for {name}");
            let impl_default = text.contains(&impl_marker);
            if derive_default || impl_default {
                with_default.insert(name);
            }
        }
    }
    (all, with_default)
}

fn roundtrip_named<T>(val: &T, label: &str)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let bytes = rmp_serde::to_vec_named(val)
        .unwrap_or_else(|e| panic!("{label}: named msgpack serialize failed: {e}"));
    let back: T = rmp_serde::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("{label}: named msgpack deserialize failed: {e}"));
    assert_eq!(
        &back, val,
        "{label}: named msgpack round-trip changed value"
    );
}

#[test]
fn every_core_config_and_default_impl_is_in_the_registry() {
    let (found_all, found_default) = scan_core_cfgs();
    let expected_all: BTreeSet<String> = ALL_CORE_CFGS.iter().map(|s| (*s).to_owned()).collect();
    let expected_default: BTreeSet<String> =
        DEFAULT_CORE_CFGS.iter().map(|s| (*s).to_owned()).collect();

    assert_eq!(
        found_all, expected_all,
        "core *Cfg registry drift: update ALL_CORE_CFGS and check any new Default impl"
    );
    assert_eq!(
        found_default, expected_default,
        "core Default *Cfg registry drift: update DEFAULT_CORE_CFGS and pin its default fields"
    );
}

#[test]
fn every_default_core_config_matches_its_documented_defaults_and_validates() {
    // ClockCfg
    let clock = ClockCfg::default();
    assert_eq!(clock.gap_cap, f64::INFINITY);
    assert_eq!(clock.on_clock_reset, OnClockReset::Error);
    assert_eq!(clock.session_gap, None);
    assert_eq!(clock.min_backwards_jump, 0.0);
    roundtrip_named(&clock, "ClockCfg::default()");

    // AuditDistinctCfg
    let audit_dist = AuditDistinctCfg::default();
    assert_eq!(audit_dist.precision, None);
    assert_eq!(audit_dist.window_rows, None);
    assert_eq!(audit_dist.window_clock, None);
    assert_eq!(audit_dist.closed, WindowClosed::Right);
    assert_eq!(audit_dist.max_state_bytes, None);
    let audit_cfg = AuditCfg {
        n_columns: 1,
        pairs: false,
        distinct_cap: rheon_core::DISTINCT_CAP,
        gap_cap: None,
        has_clock: false,
        distinct: Some(Box::new(audit_dist.clone())),
    };
    audit_cfg.validate().unwrap();
    roundtrip_named(&audit_dist, "AuditDistinctCfg::default()");

    // EvidenceCfg
    let evidence = EvidenceCfg::default();
    assert_eq!(evidence, EvidenceCfg::ml2());
    assert_eq!(evidence.alpha_1, 0.0);
    assert_eq!(evidence.alpha_2, 0.0);
    assert_eq!(evidence.lambda_1, 0.0);
    assert_eq!(evidence.lambda_2, 0.0);
    evidence.validate().unwrap();
    roundtrip_named(&evidence, "EvidenceCfg::default()");

    // NudgeGuardCfg
    let guard = NudgeGuardCfg::default();
    assert_eq!(guard.nudge_leverage_cap, None);
    assert_eq!(guard.nudge_budget_scale, None);
    assert_eq!(guard.max_solve_step_scale, None);
    assert_eq!(guard.band_collapse_floor, None);
    assert!(!guard.is_active());
    guard.validate("quantile").unwrap();
    roundtrip_named(&guard, "NudgeGuardCfg::default()");

    // AdwinCfg
    let adwin = AdwinCfg::default();
    assert_eq!(adwin.delta, 0.002);
    assert_eq!(adwin.clock, 32);
    assert_eq!(adwin.max_buckets, 5);
    assert_eq!(adwin.min_window_length, 5);
    assert_eq!(adwin.grace_period, 10);
    assert_eq!(adwin.max_width, Adwin::DEFAULT_MAX_WIDTH);
    assert!(adwin.restart);
    assert_eq!(adwin.range, AdwinRange::Window);
    let adwin_det = Adwin::new(adwin);
    roundtrip_named(&adwin_det, "Adwin::new(AdwinCfg::default())");

    // KswinCfg
    let kswin = KswinCfg::default();
    assert_eq!(kswin.alpha, rheon_core::DEFAULT_DRIFT_FALSE_ALARM_RATE);
    assert_eq!(kswin.stat_size, 97);
    assert_eq!(kswin.window_size, 291);
    assert_eq!(kswin.seed, 0);
    assert!(kswin.restart);
    let kswin_det = Kswin::new(kswin);
    roundtrip_named(&kswin_det, "Kswin::new(KswinCfg::default())");

    // DependenceCfg
    let dep = DependenceCfg::default();
    assert_eq!(dep.n_features, 1);
    assert_eq!(dep.n_targets, 1);
    assert_eq!(dep.measures, vec![DependenceMeasure::MiMm]);
    assert_eq!(dep.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!(dep.min_weight, 0.0);
    assert_eq!(dep.bins, rheon_core::DEPENDENCE_DEFAULT_BINS);
    assert_eq!(dep.target_bins, rheon_core::DEPENDENCE_DEFAULT_BINS);
    assert_eq!(dep.bin_rule, rheon_core::BinRule::Quantile);
    assert_eq!(dep.bin_warm_rows, None);
    assert_eq!(dep.bin_warm_span, None);
    assert_eq!(dep.bin_edges, None);
    assert_eq!(dep.target_bin_edges, None);
    assert_eq!(dep.window_rows, None);
    assert_eq!(dep.window_clock, None);
    assert_eq!(dep.closed, WindowClosed::Right);
    assert_eq!(dep.rank_every_rows, None);
    assert_eq!(dep.rank_every_clock, None);
    assert_eq!(dep.max_state_bytes, None);
    Dependence::new(dep.clone()).unwrap();
    roundtrip_named(&dep, "DependenceCfg::default()");

    // HoeffdingTreeClassifierCfg
    let htc = HoeffdingTreeClassifierCfg::default();
    assert_eq!(htc.n_features, 1);
    assert_eq!(htc.n_classes, 2);
    assert_eq!(htc.grace_period, 200.0);
    assert_eq!(htc.delta, 1e-7);
    assert_eq!(htc.tau, 0.05);
    assert_eq!(htc.split_criterion, SplitCriterion::InfoGain);
    assert_eq!(htc.leaf_prediction, LeafPrediction::NaiveBayesAdaptive);
    assert_eq!(htc.nb_threshold, 0.0);
    assert_eq!(htc.n_splits, 10);
    assert_eq!(htc.min_branch_fraction, 0.01);
    assert_eq!(htc.max_share_to_split, 0.99);
    assert!(htc.merit_preprune);
    assert_eq!(htc.max_depth, None);
    assert_eq!(htc.min_weight, 0.0);
    assert_eq!(htc.max_state_bytes, None);
    assert_eq!(htc.nb_prior, NbPrior::Laplace);
    assert_eq!(htc.nb_prior_odds, None);
    assert_eq!(htc.split_test, rheon_core::SplitTest::ClassMeans);
    assert_eq!(htc.alternates, None);
    HoeffdingTreeClassifier::new(htc.clone()).unwrap();
    roundtrip_named(&htc, "HoeffdingTreeClassifierCfg::default()");

    // HoeffdingTreeRegressorCfg
    let htr = HoeffdingTreeRegressorCfg::default();
    assert_eq!(htr.n_features, 1);
    assert_eq!(htr.n_targets, 1);
    assert_eq!(htr.grace_period, 200.0);
    assert_eq!(htr.delta, 1e-7);
    assert_eq!(htr.tau, 0.05);
    assert_eq!(htr.min_child_weight, 5.0);
    assert_eq!(htr.radius, None);
    assert_eq!(htr.max_slots, 32);
    assert!(htr.merit_preprune);
    assert_eq!(htr.max_depth, None);
    assert_eq!(htr.min_weight, 0.0);
    assert_eq!(htr.max_state_bytes, None);
    // Adaptive leaves, as the Python builder writes (the user, 2026-12-19).
    assert_eq!(htr.leaf_prediction, RegLeafPrediction::Adaptive);
    assert_eq!(htr.leaf_model, LeafLinearCfg::default());
    assert_eq!(htr.leaf_quantiles, None);
    assert!(htr.leaf_interval.is_empty());
    assert_eq!(htr.leaf_interval_kind, LeafIntervalKind::Quantile);
    assert_eq!(htr.leaf_conformal_window_rows, None);
    HoeffdingTreeRegressor::new(htr.clone()).unwrap();
    roundtrip_named(&htr, "HoeffdingTreeRegressorCfg::default()");
    // A saved state omits `leaf_prediction` when its leaves are means, so a
    // missing field keeps meaning `Mean` on load, whatever the default a new
    // config takes (hard rule 5, tier (a)).
    let mut mean = htr.clone();
    mean.leaf_prediction = RegLeafPrediction::Mean;
    let bytes = rmp_serde::to_vec_named(&mean).unwrap();
    let text = format!("{:?}", rmpv::decode::read_value(&mut &bytes[..]).unwrap());
    assert!(!text.contains("leaf_prediction"), "{text}");
    let back: HoeffdingTreeRegressorCfg = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back.leaf_prediction, RegLeafPrediction::Mean);

    // LeafLinearCfg
    let ll = LeafLinearCfg::default();
    assert_eq!(ll.kind, LeafLinearKind::Perceptron);
    assert_eq!(ll.learning_rate, 0.01);
    assert_eq!(ll.l2, 0.0);
    assert_eq!(ll.ridge, 1.0);
    assert!(ll.standardize);
    assert_eq!(ll.leaf_selector_decay, 0.95);
    ll.validate("leaf_linear").unwrap();
    roundtrip_named(&ll, "LeafLinearCfg::default()");

    // LeafQuantileCfg
    let lq = LeafQuantileCfg::default();
    assert_eq!(
        lq.relative_accuracy,
        rheon_core::LEAF_QUANTILE_DEFAULT_RELATIVE_ACCURACY
    );
    assert_eq!(lq.max_bins, 128);
    lq.validate("leaf_quantiles").unwrap();
    roundtrip_named(&lq, "LeafQuantileCfg::default()");

    // AmfClassifierCfg
    let amfc = AmfClassifierCfg::default();
    assert_eq!(amfc.n_features, 1);
    assert_eq!(amfc.n_classes, 2);
    assert_eq!(amfc.n_estimators, 10);
    assert_eq!(amfc.step, 1.0);
    assert!(amfc.use_aggregation);
    assert_eq!(amfc.dirichlet, 0.5);
    assert!(!amfc.split_pure);
    assert_eq!(amfc.max_nodes, None);
    assert_eq!(amfc.min_weight, 0.0);
    assert_eq!(amfc.max_state_bytes, None);
    assert_eq!(amfc.seed, 0);
    assert_eq!(amfc.group_hash, 0);
    assert_eq!(amfc.slot, 0);
    AmfClassifier::new(amfc.clone()).unwrap();
    roundtrip_named(&amfc, "AmfClassifierCfg::default()");

    // AmfRegressorCfg
    let amfr = AmfRegressorCfg::default();
    assert_eq!(amfr.n_features, 1);
    assert_eq!(amfr.n_targets, 1);
    assert_eq!(amfr.n_estimators, 10);
    assert_eq!(amfr.step, 1.0);
    assert_eq!(amfr.step_scale, AmfStepScale::Residual);
    assert!(amfr.use_aggregation);
    assert_eq!(amfr.max_nodes, None);
    assert_eq!(amfr.min_weight, 0.0);
    assert_eq!(amfr.max_state_bytes, None);
    assert_eq!(amfr.seed, 0);
    assert_eq!(amfr.group_hash, 0);
    assert_eq!(amfr.slot, 0);
    AmfRegressor::new(amfr.clone()).unwrap();
    roundtrip_named(&amfr, "AmfRegressorCfg::default()");

    // KnnCfg, KnnRegressorCfg, KnnClassifierCfg, RbfCfg: scikit-learn's
    // five uniform Euclidean neighbors, river's 50-row window, scipy's
    // thin-plate spline at its least degree and no smoothing.
    let knn = KnnCfg::default();
    assert_eq!(knn.n_features, 1);
    assert_eq!(knn.n_neighbors, 5);
    assert_eq!(knn.weights, KnnWeights::Uniform);
    assert_eq!(knn.metric, KnnMetric::Euclidean);
    assert_eq!(knn.scale, None);
    assert_eq!(knn.min_weight, 0.0);
    assert_eq!(knn.window_rows, Some(50));
    assert_eq!(knn.window_clock, None);
    assert_eq!(knn.closed, WindowClosed::Right);
    assert_eq!(knn.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!(knn.max_state_bytes, None);
    roundtrip_named(&knn, "KnnCfg::default()");
    let knnr = KnnRegressorCfg::default();
    assert_eq!(knnr.knn, knn);
    assert_eq!(knnr.n_targets, 1);
    assert_eq!(knnr.aggregation, KnnAggregation::Mean);
    KnnRegressor::new(knnr.clone()).unwrap();
    roundtrip_named(&knnr, "KnnRegressorCfg::default()");
    let knnc = KnnClassifierCfg::default();
    assert_eq!(knnc.knn, knn);
    assert_eq!(knnc.n_classes, 2);
    KnnClassifier::new(knnc.clone()).unwrap();
    roundtrip_named(&knnc, "KnnClassifierCfg::default()");
    let rbf = RbfCfg::default();
    assert_eq!(rbf.kernel, RbfKernel::ThinPlateSpline);
    assert_eq!((rbf.epsilon, rbf.degree, rbf.smoothing), (None, None, 0.0));
    assert_eq!((rbf.epsilon(), rbf.degree()), (1.0, 1));
    roundtrip_named(&rbf, "RbfCfg::default()");

    // AmRulesCfg
    let amr = AmRulesCfg::default();
    assert_eq!(amr.n_features, 1);
    assert_eq!(amr.n_targets, 1);
    assert_eq!(amr.n_min, 200.0);
    assert_eq!(amr.delta, 1e-7);
    assert_eq!(amr.tau, 0.05);
    assert_eq!(amr.pred_type, RegLeafPrediction::Adaptive);
    assert_eq!(amr.pred_model, LeafLinearCfg::default());
    assert_eq!(amr.min_samples_split, 5.0);
    assert_eq!(amr.radius, None);
    assert_eq!(amr.max_slots, 32);
    assert_eq!(amr.adwin_delta, Some(0.002));
    assert_eq!(amr.adwin_max_width, DEFAULT_AMRULES_ADWIN_MAX_WIDTH);
    // river's -0.75 on the log-odds ln(p / (1 - p)), as a bound on ln p.
    assert_eq!(amr.anomaly_threshold, Some(-libm::log1p(libm::exp(0.75))));
    assert_eq!(
        amr.anomaly_threshold,
        Some(rheon_core::DEFAULT_AMRULES_ANOMALY_THRESHOLD)
    );
    assert_eq!(amr.m_min, 30.0);
    assert!(amr.ordered_rule_set);
    assert_eq!(amr.max_rules, None);
    assert_eq!(amr.min_weight, 0.0);
    assert_eq!(amr.max_state_bytes, None);
    AmRules::new(amr.clone()).unwrap();
    roundtrip_named(&amr, "AmRulesCfg::default()");

    // ArfClassifierCfg
    let arfc = ArfClassifierCfg::default();
    assert_eq!(arfc.n_features, 1);
    assert_eq!(arfc.n_classes, 2);
    assert_eq!(arfc.n_models, 10);
    assert_eq!(arfc.max_features, ArfMaxFeatures::Sqrt);
    assert_eq!(arfc.lambda_value, 6.0);
    assert!(arfc.weighted_vote);
    assert_eq!(arfc.adwin_delta, Some(0.001));
    assert_eq!(arfc.warning_delta, Some(0.01));
    assert_eq!(arfc.adwin_max_width, DEFAULT_ARF_ADWIN_MAX_WIDTH);
    assert_eq!(arfc.grace_period, 50.0);
    assert_eq!(arfc.delta, 0.01);
    assert_eq!(arfc.tau, 0.05);
    assert_eq!(arfc.split_criterion, SplitCriterion::InfoGain);
    assert_eq!(arfc.leaf_prediction, LeafPrediction::NaiveBayesAdaptive);
    assert_eq!(arfc.nb_threshold, 0.0);
    assert_eq!(arfc.n_splits, 10);
    assert_eq!(arfc.min_branch_fraction, 0.01);
    assert_eq!(arfc.max_share_to_split, 0.99);
    assert!(arfc.merit_preprune);
    assert_eq!(arfc.max_depth, None);
    assert_eq!(arfc.min_weight, 0.0);
    assert_eq!(arfc.max_state_bytes, None);
    assert_eq!(arfc.seed, 0);
    assert_eq!(arfc.group_hash, 0);
    assert_eq!(arfc.slot, 0);
    ArfClassifier::new(arfc.clone()).unwrap();
    roundtrip_named(&arfc, "ArfClassifierCfg::default()");

    // ArfRegressorCfg
    let arfr = ArfRegressorCfg::default();
    assert_eq!(arfr.n_features, 1);
    assert_eq!(arfr.n_targets, 1);
    assert_eq!(arfr.n_models, 10);
    assert_eq!(arfr.max_features, ArfMaxFeatures::Sqrt);
    assert_eq!(arfr.lambda_value, 6.0);
    assert_eq!(arfr.aggregation, ArfAggregation::Median);
    assert!(!arfr.weighted_vote);
    assert_eq!(arfr.adwin_delta, Some(0.001));
    assert_eq!(arfr.warning_delta, Some(0.01));
    assert_eq!(arfr.adwin_max_width, DEFAULT_ARF_ADWIN_MAX_WIDTH);
    assert_eq!(arfr.grace_period, 50.0);
    assert_eq!(arfr.delta, 0.01);
    assert_eq!(arfr.tau, 0.05);
    assert_eq!(arfr.min_child_weight, 5.0);
    assert_eq!(arfr.radius, None);
    assert_eq!(arfr.max_slots, 32);
    assert!(arfr.merit_preprune);
    assert_eq!(arfr.leaf_prediction, RegLeafPrediction::Adaptive);
    assert_eq!(arfr.leaf_model, LeafLinearCfg::default());
    assert_eq!(arfr.max_depth, None);
    assert_eq!(arfr.min_weight, 0.0);
    assert_eq!(arfr.max_state_bytes, None);
    assert_eq!(arfr.seed, 0);
    assert_eq!(arfr.group_hash, 0);
    assert_eq!(arfr.slot, 0);
    ArfRegressor::new(arfr.clone()).unwrap();
    roundtrip_named(&arfr, "ArfRegressorCfg::default()");

    // HatClassifierCfg
    let hatc = HatClassifierCfg::default();
    assert_eq!(hatc.n_features, 1);
    assert_eq!(hatc.n_classes, 2);
    assert_eq!(hatc.grace_period, 200.0);
    assert_eq!(hatc.delta, 1e-7);
    assert_eq!(hatc.tau, 0.05);
    assert_eq!(hatc.split_criterion, SplitCriterion::InfoGain);
    assert_eq!(hatc.leaf_prediction, LeafPrediction::NaiveBayesAdaptive);
    assert_eq!(hatc.nb_threshold, 0.0);
    assert_eq!(hatc.n_splits, 10);
    assert_eq!(hatc.min_branch_fraction, 0.01);
    assert_eq!(hatc.max_share_to_split, 0.99);
    assert!(hatc.merit_preprune);
    assert_eq!(hatc.max_depth, None);
    assert!(hatc.bootstrap_sampling);
    assert_eq!(hatc.drift_window_threshold, 300);
    assert_eq!(hatc.adwin_delta, 0.002);
    assert_eq!(hatc.adwin_max_width, DEFAULT_HAT_ADWIN_MAX_WIDTH);
    assert_eq!(hatc.switch_significance, 0.05);
    assert_eq!(hatc.min_weight, 0.0);
    assert_eq!(hatc.max_state_bytes, None);
    assert_eq!(hatc.seed, 0);
    assert_eq!(hatc.group_hash, 0);
    assert_eq!(hatc.slot, 0);
    HatClassifier::new(hatc.clone()).unwrap();
    roundtrip_named(&hatc, "HatClassifierCfg::default()");

    // HatRegressorCfg
    let hatr = HatRegressorCfg::default();
    assert_eq!(hatr.n_features, 1);
    assert_eq!(hatr.n_targets, 1);
    assert_eq!(hatr.grace_period, 200.0);
    assert_eq!(hatr.delta, 1e-7);
    assert_eq!(hatr.tau, 0.05);
    assert_eq!(hatr.min_child_weight, 5.0);
    assert_eq!(hatr.radius, None);
    assert_eq!(hatr.max_slots, 32);
    assert!(hatr.merit_preprune);
    assert_eq!(hatr.leaf_prediction, RegLeafPrediction::Adaptive);
    assert_eq!(hatr.leaf_model, LeafLinearCfg::default());
    assert_eq!(hatr.max_depth, None);
    assert!(hatr.bootstrap_sampling);
    assert_eq!(hatr.drift_window_threshold, 300);
    assert_eq!(hatr.adwin_delta, 0.002);
    assert_eq!(hatr.adwin_max_width, DEFAULT_HAT_ADWIN_MAX_WIDTH);
    assert_eq!(hatr.switch_significance, 0.05);
    assert_eq!(hatr.min_weight, 0.0);
    assert_eq!(hatr.max_state_bytes, None);
    assert_eq!(hatr.seed, 0);
    assert_eq!(hatr.group_hash, 0);
    assert_eq!(hatr.slot, 0);
    HatRegressor::new(hatr.clone()).unwrap();
    roundtrip_named(&hatr, "HatRegressorCfg::default()");

    // SgtClassifierCfg
    let sgtc = SgtClassifierCfg::default();
    assert_eq!(sgtc.n_features, 1);
    assert_eq!(sgtc.n_classes, 2);
    assert_eq!(sgtc.delta, 1e-7);
    assert_eq!(sgtc.grace_period, 200.0);
    assert_eq!(sgtc.init_pred, 0.0);
    assert_eq!(sgtc.max_depth, None);
    assert_eq!(sgtc.lambda_value, 0.1);
    assert_eq!(sgtc.gamma, 1.0);
    assert_eq!(sgtc.radius, None);
    assert_eq!(sgtc.std_prop, 0.25);
    assert_eq!(sgtc.max_bins, 32);
    assert_eq!(sgtc.min_weight, 0.0);
    assert_eq!(sgtc.max_state_bytes, None);
    SgtClassifier::new(sgtc.clone()).unwrap();
    roundtrip_named(&sgtc, "SgtClassifierCfg::default()");

    // SgtRegressorCfg
    let sgtr = SgtRegressorCfg::default();
    assert_eq!(sgtr.n_features, 1);
    assert_eq!(sgtr.n_targets, 1);
    assert_eq!(sgtr.delta, 1e-7);
    assert_eq!(sgtr.grace_period, 200.0);
    assert_eq!(sgtr.init_pred, None);
    assert_eq!(sgtr.max_depth, None);
    assert_eq!(sgtr.lambda_value, 0.1);
    assert_eq!(sgtr.gamma, 1.0);
    assert_eq!(sgtr.radius, None);
    assert_eq!(sgtr.std_prop, 0.25);
    assert_eq!(sgtr.max_bins, 32);
    assert_eq!(sgtr.min_weight, 0.0);
    assert_eq!(sgtr.max_state_bytes, None);
    SgtRegressor::new(sgtr.clone()).unwrap();
    roundtrip_named(&sgtr, "SgtRegressorCfg::default()");

    // MultinomialCfg
    let mn = MultinomialCfg::default();
    assert_eq!((mn.n_features, mn.n_classes), (1, 3));
    assert!(mn.fit_intercept);
    assert_eq!(mn.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!(mn.ridge, 1.0);
    assert_eq!(mn.min_weight, 0.0);
    assert_eq!(mn.max_state_bytes, None);
    Multinomial::new(mn.clone()).unwrap();
    roundtrip_named(&mn, "MultinomialCfg::default()");

    // FmCfg
    let fm = FmCfg::default();
    assert_eq!(fm.n_features, 1);
    assert_eq!(fm.n_targets, 1);
    assert!(fm.fit_intercept);
    assert_eq!(fm.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!(fm.loss, FmLoss::Squared);
    assert_eq!(fm.n_factors, 10);
    assert_eq!(fm.learning_rate, 1.0);
    assert_eq!(fm.schedule, LearningRate::InvScaling { power: 1.0 });
    assert_eq!(fm.latent_rate, 8.0);
    assert_eq!((fm.l2, fm.l2_latent), (0.0, 0.0));
    assert_eq!(fm.init_scale, 0.01);
    assert_eq!((fm.seed, fm.group_hash, fm.slot), (0, 0, 0));
    assert_eq!(fm.fields, None);
    assert_eq!(fm.min_weight, 0.0);
    assert_eq!(fm.max_state_bytes, None);
    Fm::new(fm.clone()).unwrap();
    roundtrip_named(&fm, "FmCfg::default()");

    // TobitCfg: left censored at 0, as R's `AER::tobit` defaults.
    let tobit = TobitCfg::default();
    assert_eq!((tobit.n_features, tobit.n_targets), (1, 1));
    assert!(tobit.fit_intercept);
    assert_eq!(tobit.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!((tobit.left, tobit.right), (Some(0.0), None));
    assert!(!tobit.left_column && !tobit.right_column && !tobit.offset);
    assert_eq!(tobit.min_weight, 0.0);
    assert_eq!(tobit.max_state_bytes, None);
    Tobit::new(tobit.clone()).unwrap();
    roundtrip_named(&tobit, "TobitCfg::default()");

    // OrdinalCfg
    let ord = OrdinalCfg::default();
    assert_eq!((ord.n_features, ord.n_classes), (1, 3));
    assert_eq!(ord.link, OrdinalLink::Logit);
    assert_eq!(ord.decay, Decay::Halflife(f64::INFINITY));
    assert_eq!(ord.ridge, 1.0);
    assert_eq!(ord.min_weight, 0.0);
    assert!(!ord.offset);
    assert_eq!(ord.max_state_bytes, None);
    Ordinal::new(ord.clone()).unwrap();
    roundtrip_named(&ord, "OrdinalCfg::default()");

    // OnlineBaggingClassifierCfg
    let obc = OnlineBaggingClassifierCfg::default();
    assert_eq!(obc.n_classes, 2);
    assert_eq!(obc.n_models, DEFAULT_ENSEMBLE_N_MODELS);
    assert_eq!(obc.method, BaggingMethod::Oza);
    assert_eq!(obc.lambda_value, 1.0);
    assert_eq!(obc.adwin_delta, 0.002);
    assert_eq!(obc.adwin_max_width, DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH);
    assert_eq!(obc.adwin_max_buckets, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS);
    assert_eq!(obc.seed, 0);
    assert_eq!(obc.group_id, 0);
    assert_eq!(obc.slot_id, 0);
    assert_eq!(obc.min_weight, 0.0);
    assert_eq!(obc.max_state_bytes, None);
    assert!(obc.calibration);
    OnlineBaggingClassifier::new(
        obc.clone(),
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg::default()).unwrap(),
    )
    .unwrap();
    roundtrip_named(&obc, "OnlineBaggingClassifierCfg::default()");

    // OnlineBaggingRegressorCfg
    let obr = OnlineBaggingRegressorCfg::default();
    assert_eq!(obr.n_targets, 1);
    assert_eq!(obr.n_models, DEFAULT_ENSEMBLE_N_MODELS);
    assert_eq!(obr.method, BaggingMethod::Oza);
    assert_eq!(obr.lambda_value, 1.0);
    assert_eq!(obr.aggregation, EnsembleAggregation::Mean);
    assert_eq!(obr.adwin_delta, 0.002);
    assert_eq!(obr.adwin_max_width, DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH);
    assert_eq!(obr.adwin_max_buckets, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS);
    assert_eq!(obr.seed, 0);
    assert_eq!(obr.group_id, 0);
    assert_eq!(obr.slot_id, 0);
    assert_eq!(obr.min_weight, 0.0);
    assert_eq!(obr.max_state_bytes, None);
    OnlineBaggingRegressor::new(
        obr.clone(),
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg::default()).unwrap(),
    )
    .unwrap();
    roundtrip_named(&obr, "OnlineBaggingRegressorCfg::default()");

    // OnlineBoostingClassifierCfg
    let boost = OnlineBoostingClassifierCfg::default();
    assert_eq!(boost.n_classes, 2);
    assert_eq!(boost.n_models, DEFAULT_ENSEMBLE_N_MODELS);
    assert_eq!(boost.method, BoostingMethod::Oza);
    assert_eq!(boost.error_bound, 0.5);
    assert_eq!(boost.adwin_delta, Some(0.002));
    assert_eq!(boost.adwin_max_width, DEFAULT_ENSEMBLE_ADWIN_MAX_WIDTH);
    assert_eq!(boost.adwin_max_buckets, DEFAULT_ENSEMBLE_ADWIN_MAX_BUCKETS);
    assert_eq!(boost.seed, 0);
    assert_eq!(boost.group_id, 0);
    assert_eq!(boost.slot_id, 0);
    assert_eq!(boost.min_weight, 0.0);
    assert_eq!(boost.max_state_bytes, None);
    assert!(boost.calibration);
    OnlineBoostingClassifier::new(
        boost.clone(),
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg::default()).unwrap(),
    )
    .unwrap();
    roundtrip_named(&boost, "OnlineBoostingClassifierCfg::default()");

    // HoltCfg
    let holt = HoltCfg::default();
    assert_eq!(holt.n_targets, 1);
    assert_eq!(holt.level_half_life, f64::INFINITY);
    assert_eq!(holt.trend_half_life, f64::INFINITY);
    assert_eq!(holt.min_weight, 0.0);
    assert!(holt.trend);
    assert_eq!(holt.season, HoltSeason::None);
    assert_eq!(holt.season_periods, 0);
    assert_eq!(holt.period, 0.0);
    assert_eq!(holt.seasonal_half_life, f64::INFINITY);
    assert_eq!(holt.damping_half_life, f64::INFINITY);
    assert_eq!(holt.start, HoltStart::Warm);
    assert!(holt.initial_level.is_empty());
    assert!(holt.initial_trend.is_empty());
    assert!(holt.initial_seasonal.is_empty());
    assert_eq!(holt.max_state_bytes, None);
    assert!(holt.horizons.is_empty());
    Holt::new(holt.clone()).unwrap();
    roundtrip_named(&holt, "HoltCfg::default()");
}

#[test]
fn auxiliary_config_extensions_default_to_empty_or_linear_and_roundtrip() {
    let bocpd_ext = BocpdCfgExtras::default();
    assert!(bocpd_ext.is_empty());
    roundtrip_named(&bocpd_ext, "BocpdCfgExtras::default()");

    let ewclass_opts = EwClassOpts::default();
    assert!(ewclass_opts.is_empty());
    roundtrip_named(&ewclass_opts, "EwClassOpts::default()");

    let hmm_ext = HmmCfgExtras::default();
    assert!(hmm_ext.is_empty());
    assert_eq!(hmm_ext.smooth_lag, None);
    assert_eq!(hmm_ext.max_state_bytes, None);
    assert_eq!(hmm_ext.params, None);
    assert_eq!(hmm_ext.means_weight, None);
    assert_eq!(hmm_ext.covariance_prior, None);
    assert_eq!(hmm_ext.covariance_weight, None);
    roundtrip_named(&hmm_ext, "HmmCfgExtras::default()");

    let kalman_obs = KalmanObs::default();
    assert!(matches!(kalman_obs.filter, KalmanFilter::Linear));
    assert!(kalman_obs.is_linear());
    roundtrip_named(&kalman_obs, "KalmanObs::default()");

    let sarima_est = SarimaEstimate::default();
    assert!(sarima_est.enforce_stationarity);
    assert!(sarima_est.enforce_invertibility);
    assert_eq!(sarima_est.max_se, SarimaEstimate::MAX_SE);
    roundtrip_named(&sarima_est, "SarimaEstimate::default()");
}
