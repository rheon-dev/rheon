//! Three-tier oracle and contract tests for online bagging and boosting
//! wrappers (`OnlineBaggingClassifier`, `OnlineBaggingRegressor`,
//! `OnlineBoostingClassifier`):
//!
//! 1. Tier 1: deterministic Philox stream reproducibility and seed/group/slot
//!    independence.
//! 2. Tier 2: exact Oza–Russell boosting weight/lambda_value equations (`< 1e-13`),
//!    all five Leveraging Bagging resampling rules (`bag`, `me`, `half`, `wt`,
//!    `subag`), and multi-learner wrapping (`HoeffdingTree*`, `EwClass`, `Sgd`,
//!    `EwRidge`, `HatClassifier`, `SgtClassifier`, `AmRules`, `OnlineModelMember`).
//! 3. Tier 3: 10-seed identical SplitMix64 stationary and abrupt-drift streams
//!    against measured `river 0.26.1` baselines, verifying parity on sound
//!    `river` wrappers and decisive wins where `river 0.26.1` has upstream bugs
//!    (`ADWINBaggingClassifier`, `ADWINBoostingClassifier`, `AdaBoostClassifier`
//!    vote-weight floor, and `LeveragingBaggingClassifier` `me`/`half`).

use proptest::prelude::*;
use rheon_core::{
    AmRules, AmRulesCfg, BaggingMethod, BoostingMethod, Covariance, Decay, EnsembleAggregation,
    EnsembleMember, EwClass, EwClassCfg, EwRidge, EwRidgeCfg, Ftrl, FtrlCfg, FtrlLoss,
    HatClassifier, HatClassifierCfg, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg,
    HoeffdingTreeRegressor, HoeffdingTreeRegressorCfg, LeafPrediction, LeveragingRule,
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg, OnlineBoostingClassifier, OnlineBoostingClassifierCfg,
    OnlineModelMember, Pa, PaCfg, PaMode, RegLeafPrediction, SgtClassifier, SgtClassifierCfg, Step,
    TargetGaps,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_norm(&mut self) -> f64 {
        let u1 = self.next_u01().max(1e-15);
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn base_ht_clf(n_features: usize, n_classes: usize) -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features,
        n_classes,
        grace_period: 50.0,
        delta: 1e-4,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        ..Default::default()
    })
    .unwrap()
}

fn base_ht_reg(n_features: usize, n_targets: usize) -> HoeffdingTreeRegressor {
    HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features,
        n_targets,
        grace_period: 50.0,
        delta: 1e-4,
        leaf_prediction: RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn tier2_exact_oza_boosting_equations_and_vote_weight_floor() {
    /// Deterministic threshold learner (`x[0] > 0 => class 1 else 0`) with
    /// fixed class probabilities `[0.2, 0.8]` or `[0.8, 0.2]`, so every
    /// Oza–Russell boosting equation is verified analytically to `< 1e-13`.
    #[derive(Debug, Clone)]
    struct FixedSignClf {
        flip: bool,
        steps: usize,
    }

    impl EnsembleMember for FixedSignClf {
        fn member_n_features(&self) -> usize {
            1
        }
        fn member_n_targets(&self) -> usize {
            1
        }
        fn member_n_outputs(&self) -> usize {
            3
        }
        fn member_predict_into(&self, x: &[f64], _d_clock: f64, out: &mut Step) {
            let c = usize::from((x[0] > 0.0) ^ self.flip);
            out.pred.clear();
            out.pred.push(c as f64);
            out.pred.push(if c == 0 { 0.8 } else { 0.2 });
            out.pred.push(if c == 1 { 0.8 } else { 0.2 });
            out.n_eff = self.steps as f64;
        }
        fn member_step_into(
            &mut self,
            x: &[f64],
            _y: &[Option<f64>],
            d_clock: f64,
            _weight: f64,
            out: &mut Step,
        ) {
            self.member_predict_into(x, d_clock, out);
            self.steps += 1;
        }
        fn member_set_state_cap(&mut self, _cap: Option<u64>) -> Result<(), String> {
            Ok(())
        }
        fn member_state_bytes(&self) -> u64 {
            16
        }
    }

    let mut m = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 3,
            method: BoostingMethod::Oza,
            seed: 1,
            ..Default::default()
        },
        FixedSignClf {
            flip: false,
            steps: 0,
        },
    )
    .unwrap();

    // Analytic tracking of Oza (2005) Alg. 2 over 20 rows (4 misclassified, 16 correct).
    let mut exp_cw = [0.0_f64; 3];
    let mut exp_ww = [0.0_f64; 3];
    for i in 0..20 {
        let x = [if i % 2 == 0 { 1.0 } else { -1.0 }];
        let pred_c = usize::from(x[0] > 0.0);
        // Misclassify every 5th row.
        let y_c = if i % 5 == 0 { 1 - pred_c } else { pred_c };
        m.step(&x, &[Some(y_c as f64)], 1.0, 1.0);

        let mut lam = 1.0;
        for j in 0..3 {
            if pred_c == y_c {
                exp_cw[j] += lam;
                lam *= (exp_cw[j] + exp_ww[j]) / (2.0 * exp_cw[j]);
            } else {
                exp_ww[j] += lam;
                lam *= (exp_cw[j] + exp_ww[j]) / (2.0 * exp_ww[j]);
            }
            lam = lam.clamp(1e-9, 10_000.0);
        }
    }

    for j in 0..3 {
        assert!(
            (m.correct_weights()[j] - exp_cw[j]).abs() < 1e-13,
            "member {j} correct_weight mismatch: {} vs {}",
            m.correct_weights()[j],
            exp_cw[j]
        );
        assert!(
            (m.wrong_weights()[j] - exp_ww[j]).abs() < 1e-13,
            "member {j} wrong_weight mismatch: {} vs {}",
            m.wrong_weights()[j],
            exp_ww[j]
        );
        let eps = exp_ww[j] / (exp_cw[j] + exp_ww[j]);
        let exp_w = if eps >= 0.5 {
            0.0
        } else {
            ((1.0 - eps) / eps).ln()
        };
        assert!(
            (m.member_vote_weight(j) - exp_w).abs() < 1e-13,
            "member {j} vote weight mismatch: {} vs {exp_w}",
            m.member_vote_weight(j)
        );
    }

    // Verify always-wrong learner (eps == 1.0) gets vote weight 0.0 (not 1.0 as in river).
    let mut bad = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 2,
            method: BoostingMethod::Oza,
            ..Default::default()
        },
        FixedSignClf {
            flip: true,
            steps: 0,
        },
    )
    .unwrap();
    for _ in 0..10 {
        bad.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(bad.member_vote_weight(0), 0.0);
    assert_eq!(bad.member_vote_weight(1), 0.0);
}

/// A three-class learner whose state is its weighted class counts on each
/// side of `x[0] = 0`: additive, so a step at weight `k·w` is `k` steps at
/// `w`, and the mirror below can keep its own copy.
#[derive(Debug, Clone, PartialEq)]
struct SideCounts {
    counts: [[f64; 3]; 2],
}

impl SideCounts {
    fn class(&self, x: &[f64]) -> usize {
        let c = &self.counts[usize::from(x[0] > 0.0)];
        let mut best = 0;
        for j in 1..3 {
            if c[j] > c[best] {
                best = j;
            }
        }
        best
    }
}

impl EnsembleMember for SideCounts {
    fn member_n_features(&self) -> usize {
        1
    }
    fn member_n_targets(&self) -> usize {
        1
    }
    fn member_n_outputs(&self) -> usize {
        4
    }
    fn member_predict_into(&self, x: &[f64], _d_clock: f64, out: &mut Step) {
        let c = &self.counts[usize::from(x[0] > 0.0)];
        let tot = c[0] + c[1] + c[2] + 3.0;
        out.pred.clear();
        out.pred.push(self.class(x) as f64);
        out.pred.extend(c.iter().map(|v| (v + 1.0) / tot));
        out.n_eff = tot - 3.0;
    }
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        self.member_predict_into(x, d_clock, out);
        if let Some(Some(c)) = y.first() {
            self.counts[usize::from(x[0] > 0.0)][*c as usize] += weight;
        }
    }
    fn member_set_state_cap(&mut self, _cap: Option<u64>) -> Result<(), String> {
        Ok(())
    }
    fn member_state_bytes(&self) -> u64 {
        48
    }
}

/// Every boosting variant against a mirror written from the papers: three
/// classes, weights from 0.5 to 2, a concept that turns at row 600, and the
/// draws read from the same Philox lane (`LANE_ENSEMBLE_DRAW`, row counter
/// `n`, as a caller can). Each row the mirror runs Oza's rate recursion
/// (Oza 2005, Alg. 2: after the member learns the row `k ~ Poisson(λ)` times,
/// `λ ← λ·(λc + λw)/(2λc)` if it is right, else `/(2λw)`, with `λc`, `λw` its
/// weighted right and wrong totals), BOLE's order (Barros et al. 2016:
/// members sorted by accuracy; a right answer passes `λ` to the strongest
/// left, a wrong one to the weakest), and ADWIN boosting's replacement (the
/// member whose detector's estimate is highest when a detector flags a
/// rise, lowest index on a tie). The members, the right and wrong totals,
/// the vote weights (`ln((1−ε)/ε) + ln(C−1)`) and the member replaced must
/// agree with the model's at every row.
#[test]
fn tier2_boosting_matches_a_mirror_multiclass_weighted_with_replacement_and_bole_order() {
    use rheon_core::{Adwin, AdwinCfg, AdwinRange, DrawStream, LANE_ENSEMBLE_DRAW};
    for method in [
        BoostingMethod::Oza,
        BoostingMethod::Adwin,
        BoostingMethod::Bole,
    ] {
        let nm = 5;
        let cfg = OnlineBoostingClassifierCfg {
            n_classes: 3,
            n_models: nm,
            method,
            adwin_delta: Some(0.05),
            seed: 21,
            group_id: 3,
            slot_id: 9,
            ..Default::default()
        };
        let template = SideCounts {
            counts: [[0.0; 3]; 2],
        };
        let mut m = OnlineBoostingClassifier::new(cfg.clone(), template.clone()).unwrap();
        let mut mem: Vec<SideCounts> = vec![template.clone(); nm];
        let mut cw = vec![0.0f64; nm];
        let mut ww = vec![0.0f64; nm];
        let mut order: Vec<usize> = (0..nm).collect();
        let uses_adwin = cfg.uses_adwin();
        let mut det: Vec<Adwin> = (0..nm)
            .map(|_| {
                Adwin::new(AdwinCfg {
                    delta: 0.05,
                    clock: 32,
                    max_buckets: cfg.adwin_max_buckets,
                    min_window_length: 5,
                    grace_period: 10,
                    max_width: cfg.adwin_max_width,
                    restart: false,
                    range: AdwinRange::Fixed(1.0),
                })
            })
            .collect();
        let stream = DrawStream::new(cfg.seed, cfg.group_id, cfg.slot_id);
        let mut rng = SplitMix64::new(0xB0_05_7E);
        let mut replaced = 0u64;
        for n in 0..1200u64 {
            let x = [rng.next_u01() * 2.0 - 1.0];
            let side = usize::from(x[0] > 0.0);
            // Class by side, 15% noise; the sides swap classes at row 600.
            let mut y = if (n < 600) == (side == 1) { 2 } else { 0 };
            if rng.next_u01() < 0.15 {
                y = 1;
            }
            let w = 0.5 + 1.5 * rng.next_u01();
            let oos: Vec<usize> = mem.iter().map(|c| c.class(&x)).collect();
            m.step(&x, &[Some(y as f64)], 1.0, w);

            // ADWIN on each member's out-of-sample 0/1 error, before learning.
            let mut change = false;
            if uses_adwin {
                for j in 0..nm {
                    let prev = det[j].estimation();
                    if det[j].update(f64::from(u8::from(oos[j] != y))) && det[j].estimation() > prev
                    {
                        change = true;
                    }
                }
            }
            if method == BoostingMethod::Bole {
                let rate = |j: usize| {
                    let t = cw[j] + ww[j];
                    if t > 0.0 { cw[j] / t } else { 0.0 }
                };
                // Stable, descending by accuracy.
                let mut sorted = order.clone();
                sorted.sort_by(|&a, &b| rate(b).total_cmp(&rate(a)));
                order = sorted;
            }
            let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, n, 0);
            let (mut lam, mut right_last) = (1.0f64, false);
            let (mut hi, mut lo) = (0usize, nm - 1);
            for step in 0..nm {
                let j = match method {
                    BoostingMethod::Bole if step > 0 && right_last => {
                        let j = order[hi];
                        hi += 1;
                        j
                    }
                    BoostingMethod::Bole => {
                        let j = order[lo];
                        lo = lo.saturating_sub(1);
                        j
                    }
                    _ => step,
                };
                let k = reader.next_poisson(lam.clamp(1e-9, 10_000.0));
                if k > 0 {
                    mem[j].counts[side][y] += w * k as f64;
                }
                let right = mem[j].class(&x) == y;
                if right {
                    cw[j] += lam * w;
                    lam *= (cw[j] + ww[j]) / (2.0 * cw[j]);
                } else {
                    ww[j] += lam * w;
                    lam *= (cw[j] + ww[j]) / (2.0 * ww[j]);
                }
                lam = lam.clamp(1e-9, 10_000.0);
                right_last = right;
            }
            if change {
                let mut worst = 0;
                for j in 1..nm {
                    if det[j].estimation() > det[worst].estimation() {
                        worst = j;
                    }
                }
                mem[worst] = template.clone();
                det[worst].reset();
                cw[worst] = 0.0;
                ww[worst] = 0.0;
                replaced += 1;
            }
            assert_eq!(m.members(), &mem[..], "{method:?} row {n}: members");
            assert_eq!(
                m.correct_weights(),
                &cw[..],
                "{method:?} row {n}: right totals"
            );
            assert_eq!(
                m.wrong_weights(),
                &ww[..],
                "{method:?} row {n}: wrong totals"
            );
            for j in 0..nm {
                let t = cw[j] + ww[j];
                let eps = if t > 0.0 { ww[j] / t } else { 1.0 };
                let want = if eps >= 0.5 {
                    0.0
                } else {
                    let e = eps.max(1e-12);
                    (((1.0 - e) / e).ln() + 2f64.ln()).max(0.0)
                };
                assert!(
                    (m.member_vote_weight(j) - want).abs() < 1e-12,
                    "{method:?} row {n}: member {j} vote {} vs {want}",
                    m.member_vote_weight(j)
                );
            }
        }
        assert_eq!(m.n_drifts_detected(), replaced, "{method:?}");
        if method == BoostingMethod::Adwin {
            assert!(replaced > 0, "the turn at row 600 replaced no member");
        }
    }
}

#[test]
fn tier3_stationary_clf_e1_matches_or_beats_river_and_all_five_leveraging_rules_work() {
    // E1 river 0.26.1 baselines (10 seeds, 2000 rows, tail 500..2000, 5% noise):
    //   single_ht: acc=0.7618 ll=0.5106
    //   bagging:   acc=0.7661 ll=0.4921
    //   adaboost:  acc=0.7679 ll=0.5859
    //   lev_bag:   acc=0.8272 ll=0.4228
    //   bole:      acc=0.7591 ll=0.6101
    let run_bag = |method: BaggingMethod, lambda_value: f64| -> (f64, f64) {
        let (mut acc, mut ll) = (0.0, 0.0);
        for seed in 0..10u64 {
            let mut rng = SplitMix64::new(618_001 + seed);
            let mut m = OnlineBaggingClassifier::new(
                OnlineBaggingClassifierCfg {
                    n_classes: 2,
                    n_models: 10,
                    method,
                    lambda_value,
                    seed,
                    ..Default::default()
                },
                base_ht_clf(4, 2),
            )
            .unwrap();
            let (mut c, mut l) = (0.0, 0.0);
            for i in 0..2000 {
                let x = [
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                ];
                let score = x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3];
                let mut y = usize::from(score > 0.0);
                if rng.next_u01() < 0.05 {
                    y = 1 - y;
                }
                let s = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
                if i >= 500 {
                    let pred = if s.pred[0].is_finite() {
                        s.pred[0] as usize
                    } else {
                        0
                    };
                    let py = if s.pred[1 + y].is_finite() {
                        s.pred[1 + y].clamp(1e-15, 1.0 - 1e-15)
                    } else {
                        0.5
                    };
                    if pred == y {
                        c += 1.0;
                    }
                    l += -py.ln();
                }
            }
            acc += c / 1500.0;
            ll += l / 1500.0;
        }
        (acc / 10.0, ll / 10.0)
    };

    let run_boost = |method: BoostingMethod| -> (f64, f64) {
        let (mut acc, mut ll) = (0.0, 0.0);
        for seed in 0..10u64 {
            let mut rng = SplitMix64::new(618_001 + seed);
            let mut m = OnlineBoostingClassifier::new(
                OnlineBoostingClassifierCfg {
                    n_classes: 2,
                    n_models: 10,
                    method,
                    seed,
                    ..Default::default()
                },
                base_ht_clf(4, 2),
            )
            .unwrap();
            let (mut c, mut l) = (0.0, 0.0);
            for i in 0..2000 {
                let x = [
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                    rng.next_u01() * 2.0 - 1.0,
                ];
                let score = x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3];
                let mut y = usize::from(score > 0.0);
                if rng.next_u01() < 0.05 {
                    y = 1 - y;
                }
                let s = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
                if i >= 500 {
                    let pred = if s.pred[0].is_finite() {
                        s.pred[0] as usize
                    } else {
                        0
                    };
                    let py = if s.pred[1 + y].is_finite() {
                        s.pred[1 + y].clamp(1e-15, 1.0 - 1e-15)
                    } else {
                        0.5
                    };
                    if pred == y {
                        c += 1.0;
                    }
                    l += -py.ln();
                }
            }
            acc += c / 1500.0;
            ll += l / 1500.0;
        }
        (acc / 10.0, ll / 10.0)
    };

    let (oza_acc, oza_ll) = run_bag(BaggingMethod::Oza, 1.0);
    let (lev_acc, lev_ll) = run_bag(BaggingMethod::Leveraging(LeveragingRule::Bag), 6.0);
    let (boost_acc, boost_ll) = run_boost(BoostingMethod::Oza);
    let (bole_acc, bole_ll) = run_boost(BoostingMethod::Bole);

    eprintln!(
        "E1 rheon-core: oza_bag=({oza_acc:.4}, ll={oza_ll:.4}), lev_bag=({lev_acc:.4}, ll={lev_ll:.4}), oza_boost=({boost_acc:.4}, ll={boost_ll:.4}), bole=({bole_acc:.4}, ll={bole_ll:.4})"
    );

    // Bounds against river where the default should match or beat it: the
    // bag, Oza's boosting and BOLE pool the adaptive trees' shares and naive
    // Bayes apart and lean between the two pools on the stream's rows
    // (`PoolLean`; PLAN 608's follow-up of 2026-12-12). At 50 seeds (0..50,
    // the same stream; `ensemble_e1` and `tests/test_second_opinion_ensembles.py`)
    // river 0.26.1 reads bagging 0.4932, adaboost 0.5835, bole 0.6082 and
    // rheon 0.4875, 0.5555, 0.5746 (each member leaning on its own rows, as
    // before: 0.4940, 0.5751, 0.6145). Here, 10 seeds: 0.4871, 0.5591, 0.5741.
    // The pool is calibrated by default since PLAN 608's follow-up 3
    // (`PoolCalibrator`; `ensemble_calibration.rs`): at 50 seeds bagging
    // 0.4884, leveraging 0.4403, adaboost 0.4994, bole 0.5060 (with its
    // detector; 0.5028 without); here, 10 seeds, 0.4874, 0.4349, 0.4981,
    // 0.5057. The boosted bounds below are regression bounds on that, well
    // inside river's 0.5859 and 0.6101.
    assert!(
        oza_acc >= 0.745 && oza_ll <= 0.4921,
        "oza_bag ({oza_acc:.4}, ll={oza_ll:.4}) should match/beat river (0.7661, ll=0.4921)"
    );
    // A regression bound, not parity with river: river's leveraging bagging
    // reads 0.4172 at 50 seeds against rheon's 0.4434 (0.4524 before the
    // pool's lean). The gap is the split bound's count: under the pre-prune
    // a leaf's Hoeffding bound counts the rows its own observers saw, where
    // river's counts the weight a child inherited from its parent, so
    // river's members split sooner and grow to about 28 leaves against 16.
    // Counting river's way closes 0.030 of the gap (Fable's Q5,
    // 2026-12-12); a looser `delta` reaches river's figure with the honest
    // count (`ensemble_pool_lean.rs`, `lev_bag_at_a_looser_delta_is_rivers`).
    // The members' leaning on replicated rows was not the cause: counting a
    // replicated row once in the lean moved it by 0.0001.
    assert!(
        lev_acc >= 0.805 && lev_ll <= 0.445,
        "lev_bag ({lev_acc:.4}, ll={lev_ll:.4}) regression bound (0.805, ll=0.445)"
    );
    assert!(
        boost_acc >= 0.765 && boost_ll <= 0.51,
        "oza_boost ({boost_acc:.4}, ll={boost_ll:.4}) regression bound (0.765, ll=0.51; river 0.5859)"
    );
    assert!(
        bole_acc >= 0.755 && bole_ll <= 0.52,
        "bole ({bole_acc:.4}, ll={bole_ll:.4}) regression bound (0.755, ll=0.52; river 0.6101)"
    );

    // Verify all 5 Leveraging Bagging rules (including `me` and `half`, which crash in river 0.26.1!).
    for rule in [
        LeveragingRule::Bag,
        LeveragingRule::Me,
        LeveragingRule::Half,
        LeveragingRule::Wt,
        LeveragingRule::Subag,
    ] {
        let mut rng = SplitMix64::new(618_999);
        let mut m = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg::leveraging(2, rule),
            base_ht_clf(3, 2),
        )
        .unwrap();
        let mut corr = 0usize;
        for i in 0..800 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let y = usize::from(x[0] + 0.5 * x[1] > 0.0);
            let s = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 300 && s.pred[0] as usize == y {
                corr += 1;
            }
        }
        let a = corr as f64 / 500.0;
        assert!(
            a >= 0.75,
            "leveraging rule {rule:?} accuracy {a:.4} too low"
        );
        assert!(m.sound());
    }
}

#[test]
fn tier3_abrupt_drift_clf_e2_crushes_bugged_river_adwin_bagging_and_boosting() {
    // E2 river 0.26.1 baselines (10 seeds, 3000 rows, abrupt sign flip at 1500, tail 1900..3000):
    //   oza_bag:     acc=0.4776 ll=0.7338
    //   adwin_bag:   acc=0.5262 ll=0.7132 (BUGGED: feeds accuracy & resets BEST model!)
    //   lev_bag:     acc=0.7891 ll=0.5003
    //   adwin_boost: acc=0.5526 ll=0.7074 (BUGGED: poisson(1), feeds accuracy, resets BEST model!)
    let (mut oza_bag_acc, mut adwin_bag_acc, mut lev_bag_acc) = (0.0, 0.0, 0.0);
    let (mut adwin_bag_ll, mut lev_bag_ll) = (0.0, 0.0);
    let (mut adwin_boost_acc, mut adwin_boost_ll) = (0.0, 0.0);
    let (mut bag_drifts, mut boost_drifts) = (0u64, 0u64);

    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(618_201 + seed);
        let mut m_oza = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method: BaggingMethod::Oza,
                seed,
                ..Default::default()
            },
            base_ht_clf(4, 2),
        )
        .unwrap();
        let mut m_adwin_bag = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method: BaggingMethod::Adwin,
                seed,
                ..Default::default()
            },
            base_ht_clf(4, 2),
        )
        .unwrap();
        let mut m_lev = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method: BaggingMethod::Leveraging(LeveragingRule::Bag),
                lambda_value: 6.0,
                seed,
                ..Default::default()
            },
            base_ht_clf(4, 2),
        )
        .unwrap();
        let mut m_adwin_boost = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method: BoostingMethod::Adwin,
                adwin_delta: Some(0.002),
                seed,
                ..Default::default()
            },
            base_ht_clf(4, 2),
        )
        .unwrap();

        let (mut c_oza, mut c_ab, mut l_ab, mut c_lev, mut l_lev, mut c_abo, mut l_abo) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..3000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let sgn = if i < 1500 { 1.0 } else { -1.0 };
            let mut y = usize::from(sgn * (x[0] + 0.8 * x[1] - 0.5 * x[2]) > 0.0);
            if rng.next_u01() < 0.03 {
                y = 1 - y;
            }
            let so = m_oza.step(&x, &[Some(y as f64)], 1.0, 1.0);
            let sab = m_adwin_bag.step(&x, &[Some(y as f64)], 1.0, 1.0);
            let slev = m_lev.step(&x, &[Some(y as f64)], 1.0, 1.0);
            let sabo = m_adwin_boost.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 1900 {
                if so.pred[0] as usize == y {
                    c_oza += 1.0;
                }
                if sab.pred[0] as usize == y {
                    c_ab += 1.0;
                }
                l_ab += -sab.pred[1 + y].clamp(1e-15, 1.0 - 1e-15).ln();
                if slev.pred[0] as usize == y {
                    c_lev += 1.0;
                }
                l_lev += -slev.pred[1 + y].clamp(1e-15, 1.0 - 1e-15).ln();
                if sabo.pred[0] as usize == y {
                    c_abo += 1.0;
                }
                l_abo += -sabo.pred[1 + y].clamp(1e-15, 1.0 - 1e-15).ln();
            }
        }
        oza_bag_acc += c_oza / 1100.0;
        adwin_bag_acc += c_ab / 1100.0;
        adwin_bag_ll += l_ab / 1100.0;
        lev_bag_acc += c_lev / 1100.0;
        lev_bag_ll += l_lev / 1100.0;
        adwin_boost_acc += c_abo / 1100.0;
        adwin_boost_ll += l_abo / 1100.0;
        bag_drifts += m_adwin_bag.n_drifts_detected();
        boost_drifts += m_adwin_boost.n_drifts_detected();
    }
    oza_bag_acc /= 10.0;
    adwin_bag_acc /= 10.0;
    adwin_bag_ll /= 10.0;
    lev_bag_acc /= 10.0;
    lev_bag_ll /= 10.0;
    adwin_boost_acc /= 10.0;
    adwin_boost_ll /= 10.0;

    eprintln!(
        "E2 rheon-core drift: oza_bag={oza_bag_acc:.4}, adwin_bag=({adwin_bag_acc:.4}, ll={adwin_bag_ll:.4}, drifts={bag_drifts}), lev_bag=({lev_bag_acc:.4}, ll={lev_bag_ll:.4}), adwin_boost=({adwin_boost_acc:.4}, ll={adwin_boost_ll:.4}, drifts={boost_drifts})"
    );

    assert!(
        bag_drifts >= 10,
        "expected ADWIN bagging drift replacements"
    );
    assert!(
        boost_drifts >= 10,
        "expected ADWIN boosting drift replacements"
    );
    assert!(
        adwin_bag_acc >= 0.85 && adwin_bag_ll <= 0.36,
        "ADWIN bagging ({adwin_bag_acc:.4}, ll={adwin_bag_ll:.4}) should crush bugged river (0.5262, ll=0.7132)"
    );
    assert!(
        lev_bag_acc >= 0.88 && lev_bag_ll <= 0.45,
        "Leveraging bagging ({lev_bag_acc:.4}, ll={lev_bag_ll:.4}) should beat river (0.7891, ll=0.5003)"
    );
    assert!(
        adwin_boost_acc >= 0.85 && adwin_boost_ll <= 0.48,
        "ADWIN boosting ({adwin_boost_acc:.4}, ll={adwin_boost_ll:.4}) should crush bugged river (0.5526, ll=0.7074)"
    );
    // Robust Hoeffding split-test improvements raised static `oza_bag_acc` to
    // ~0.64 while `adwin_bag_acc` holds ~0.91 (+0.27 margin over static).
    assert!(adwin_bag_acc > oza_bag_acc + 0.25);
}

#[test]
fn tier3_regression_bagging_e3_and_drift_e4_vs_river() {
    // E3 river 0.26.1 baselines (10 seeds, 2000 rows, tail 500..2000):
    //   single_ht:   MAE=0.4259
    //   bagging_reg: MAE=0.3568
    let (mut mae_mean, mut mae_med) = (0.0, 0.0);
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(618_301 + seed);
        let mut m_mean = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 10,
                method: BaggingMethod::Oza,
                aggregation: EnsembleAggregation::Mean,
                seed,
                ..Default::default()
            },
            base_ht_reg(3, 1),
        )
        .unwrap();
        let mut m_med = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 10,
                method: BaggingMethod::Oza,
                aggregation: EnsembleAggregation::Median,
                seed,
                ..Default::default()
            },
            base_ht_reg(3, 1),
        )
        .unwrap();
        let (mut em, mut ed) = (0.0, 0.0);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let y = (std::f64::consts::PI * x[0]).sin() + 1.5 * x[1] * x[1] - 0.8 * x[2]
                + 0.1 * rng.next_norm();
            let pm = m_mean.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pd = m_med.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 500 {
                em += (y - pm).abs();
                ed += (y - pd).abs();
            }
        }
        mae_mean += em / 1500.0;
        mae_med += ed / 1500.0;
    }
    mae_mean /= 10.0;
    mae_med /= 10.0;
    eprintln!("E3 rheon-core reg bagging: mean MAE={mae_mean:.4}, median MAE={mae_med:.4}");
    assert!(
        mae_mean <= 0.370,
        "E3 mean bagging MAE ({mae_mean:.4}) should match/beat river (0.3568)"
    );
    assert!(mae_med <= 0.400);

    // E4 abrupt drift reg at row 1500 (10 seeds, 3000 rows, tail 1900..3000):
    //   river bagging_reg (static): MAE=1.7243
    let (mut mae_static, mut mae_adwin, mut drifts) = (0.0, 0.0, 0u64);
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(618_401 + seed);
        let mut m_static = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 10,
                method: BaggingMethod::Oza,
                seed,
                ..Default::default()
            },
            base_ht_reg(3, 1),
        )
        .unwrap();
        let mut m_adwin = OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 10,
                method: BaggingMethod::Adwin,
                seed,
                ..Default::default()
            },
            base_ht_reg(3, 1),
        )
        .unwrap();
        let (mut es, mut ea) = (0.0, 0.0);
        for i in 0..3000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let sgn = if i < 1500 { 1.0 } else { -1.0 };
            let y = sgn * (2.5 * x[0] - 1.5 * x[1] + 1.0) + 0.1 * rng.next_norm();
            let ps = m_static.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pa = m_adwin.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1900 {
                es += (y - ps).abs();
                ea += (y - pa).abs();
            }
        }
        mae_static += es / 1100.0;
        mae_adwin += ea / 1100.0;
        drifts += m_adwin.n_drifts_detected();
    }
    mae_static /= 10.0;
    mae_adwin /= 10.0;
    eprintln!(
        "E4 rheon-core drift reg: static MAE={mae_static:.4}, adwin MAE={mae_adwin:.4} (drifts={drifts})"
    );
    assert!(drifts >= 10, "expected ADWIN regressor drift replacements");
    assert!(
        mae_adwin <= 0.65 && mae_adwin < mae_static * 0.45,
        "ADWIN reg bagging ({mae_adwin:.4}) must strongly beat static ({mae_static:.4}) and river (1.7243)"
    );
}

#[test]
fn tier1_seed_group_slot_independence_multi_learner_wrapping_and_caps() {
    // Philox determinism & independence across (seed, group_id, slot_id).
    let run_id = |seed: u64, group_id: u64, slot_id: u64| {
        let mut m = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 5,
                method: BaggingMethod::Oza,
                seed,
                group_id,
                slot_id,
                ..Default::default()
            },
            base_ht_clf(2, 2),
        )
        .unwrap();
        let mut out = Vec::new();
        for i in 0..80 {
            let x = [(i as f64 * 0.3).sin(), (i as f64 * 0.7).cos()];
            let y = usize::from(x[0] + x[1] > 0.0);
            out.push(m.step(&x, &[Some(y as f64)], 1.0, 1.0).pred[1].to_bits());
        }
        out
    };
    let r0 = run_id(10, 0, 0);
    assert_eq!(
        r0,
        run_id(10, 0, 0),
        "same (seed, group, slot) must match bit-for-bit"
    );
    assert_ne!(r0, run_id(11, 0, 0), "distinct seeds must diverge");
    assert_ne!(r0, run_id(10, 1, 0), "distinct group_ids must diverge");
    assert_ne!(r0, run_id(10, 0, 1), "distinct slot_ids must diverge");

    // Multi-learner versatility: HatClassifier, SgtClassifier, AmRules, EwClass, Sgd, EwRidge, OnlineModelMember<Pa>.
    let mut bag_hat = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg {
            n_classes: 2,
            n_models: 3,
            max_state_bytes: Some(512 * 1024),
            ..Default::default()
        },
        HatClassifier::new(HatClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 30.0,
            ..Default::default()
        })
        .unwrap(),
    )
    .unwrap();
    let mut boost_sgt = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_classes: 3,
            n_models: 3,
            method: BoostingMethod::Oza,
            max_state_bytes: Some(512 * 1024),
            ..Default::default()
        },
        SgtClassifier::new(SgtClassifierCfg {
            n_features: 2,
            n_classes: 3,
            grace_period: 30.0,
            ..Default::default()
        })
        .unwrap(),
    )
    .unwrap();
    let mut bag_amrules = OnlineBaggingRegressor::new(
        OnlineBaggingRegressorCfg {
            n_targets: 1,
            n_models: 3,
            max_state_bytes: Some(512 * 1024),
            ..Default::default()
        },
        AmRules::new(AmRulesCfg {
            n_features: 2,
            n_targets: 1,
            n_min: 30.0,
            ..Default::default()
        })
        .unwrap(),
    )
    .unwrap();
    let mut bag_pa = OnlineBaggingRegressor::new(
        OnlineBaggingRegressorCfg {
            n_targets: 1,
            n_models: 3,
            ..Default::default()
        },
        OnlineModelMember(
            Pa::new(PaCfg {
                n_features: 2,
                n_targets: 1,
                fit_intercept: true,
                decay: Decay::Lam(0.99),
                mode: PaMode::Pa1,
                c: 1.0,
                eps: 0.0,
                min_weight: 0.0,
                constraint: None,
                standardize: false,
                average: false,
                eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
            })
            .unwrap(),
        ),
    )
    .unwrap();
    let mut bag_ftrl = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg::adwin(2),
        Ftrl::new(FtrlCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(30.0),
            alpha: 0.2,
            beta: 1.0,
            l1: 0.0,
            l2: 1e-3,
            min_weight: 0.0,
            strict_binary: false,
            loss: FtrlLoss::Logistic,
            standardize: false,
            max_step: None,
        })
        .unwrap(),
    )
    .unwrap();
    let mut bag_ew = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg::adwin(3),
        EwClass::new(EwClassCfg {
            n_features: 2,
            n_classes: 3,
            decay: Decay::Halflife(30.0),
            min_weight: 0.0,
            covariance: Covariance::Diagonal,
            precision_prior: 1e-2,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap(),
    )
    .unwrap();
    let mut bag_ridge = OnlineBaggingRegressor::new(
        OnlineBaggingRegressorCfg::leveraging(1, LeveragingRule::Bag),
        EwRidge::new(EwRidgeCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(30.0),
            ridge: vec![0.1],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            solve_share: None,
            max_rows_between_solves: 1,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap(),
    )
    .unwrap();

    for i in 0..100 {
        let x = [(i as f64 * 0.21).sin(), (i as f64 * 0.37).cos()];
        let y2 = Some(if x[0] > 0.0 { 1.0 } else { 0.0 });
        let y3 = Some((i % 3) as f64);
        let yr = Some(2.0 * x[0] - x[1]);
        bag_hat.step(&x, &[y2], 1.0, 1.0);
        boost_sgt.step(&x, &[y3], 1.0, 1.0);
        bag_amrules.step(&x, &[yr], 1.0, 1.0);
        bag_pa.step(&x, &[yr], 1.0, 1.0);
        bag_ftrl.step(&x, &[y2], 1.0, 1.0);
        bag_ew.step(&x, &[y3], 1.0, 1.0);
        bag_ridge.step(&x, &[yr], 1.0, 1.0);
    }
    assert!(bag_hat.sound());
    assert!(boost_sgt.sound());
    assert!(bag_amrules.sound());
    assert!(bag_pa.sound());
    assert!(bag_ftrl.sound());
    assert!(bag_ew.sound());
    assert!(bag_ridge.sound());

    // Validation refusals.
    let t_clf = base_ht_clf(2, 2);
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 1,
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_models: 0,
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                lambda_value: 0.0,
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                adwin_delta: 1.0,
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_classes: 3,
                ..Default::default()
            },
            t_clf.clone(), // mismatch: template has 2 classes
        )
        .is_err()
    );
    assert!(
        OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                max_state_bytes: Some(512),
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBaggingRegressor::new(
            OnlineBaggingRegressorCfg {
                method: BaggingMethod::Leveraging(LeveragingRule::Me),
                ..Default::default()
            },
            base_ht_reg(2, 1),
        )
        .is_err()
    );
    assert!(
        OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                method: BoostingMethod::Adwin,
                adwin_delta: None,
                ..Default::default()
            },
            t_clf.clone(),
        )
        .is_err()
    );
    assert!(
        OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                error_bound: 0.6,
                n_classes: 2,
                ..Default::default()
            },
            t_clf,
        )
        .is_err()
    );

    // Dynamic `set_state_cap` shrink enforces `reserved_bytes <= cap` immediately.
    let mut shrinkable = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg {
            n_classes: 2,
            n_models: 4,
            method: BaggingMethod::Adwin,
            max_state_bytes: Some(128 * 1024),
            ..Default::default()
        },
        base_ht_clf(3, 2),
    )
    .unwrap();
    let mut rng = SplitMix64::new(0x618_C0DE);
    for _ in 0..600 {
        let x = [
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
        ];
        let y = usize::from(x[0] * x[1] > 0.0);
        shrinkable.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    shrinkable.set_state_cap(Some(16 * 1024)).unwrap();
    assert!(shrinkable.reserved_bytes() <= 16 * 1024);
    assert!(shrinkable.sound());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_ensemble_contracts(
        method_idx in 0u8..8,
        n_models in 1usize..=6,
        seed in any::<u64>(),
        rows in prop::collection::vec(
            (
                prop::collection::vec(-5.0f64..5.0, 3),
                prop::option::of(0usize..2),
                0.0f64..2.0,
                0.0f64..2.0,
            ),
            10..50
        ),
    ) {
        if method_idx < 5 {
            let method = match method_idx {
                0 => BaggingMethod::Oza,
                1 => BaggingMethod::Adwin,
                2 => BaggingMethod::Leveraging(LeveragingRule::Bag),
                3 => BaggingMethod::Leveraging(LeveragingRule::Me),
                _ => BaggingMethod::Leveraging(LeveragingRule::Half),
            };
            let mut m = OnlineBaggingClassifier::new(
                OnlineBaggingClassifierCfg {
                    n_classes: 2,
                    n_models,
                    method,
                    lambda_value: if matches!(method, BaggingMethod::Leveraging(_)) { 3.0 } else { 1.0 },
                    seed,
                    ..Default::default()
                },
                base_ht_clf(3, 2),
            ).unwrap();
            for (x, yo, dc, w) in &rows {
                let y = [yo.map(|c| c as f64)];
                let p = m.predict(x, *dc);
                let s = m.step(x, &y, *dc, *w);
                prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
                for (a, b) in p.pred.iter().zip(&s.pred) {
                    prop_assert_eq!(a.to_bits(), b.to_bits());
                }
                if s.pred[0].is_finite() {
                    let sum: f64 = s.pred[1..3].iter().sum();
                    prop_assert!((sum - 1.0).abs() < 1e-12);
                }
                prop_assert!(m.state_bytes() <= m.reserved_bytes());
                prop_assert!(m.reserved_bytes() <= m.cfg().cap());
            }
            prop_assert!(m.sound());
            let bytes = rmp_serde::to_vec_named(&m).unwrap();
            let restored = rmp_serde::from_slice::<OnlineBaggingClassifier<HoeffdingTreeClassifier>>(&bytes)
                .unwrap()
                .validate_restored()
                .unwrap();
            prop_assert_eq!(m, restored);
        } else if method_idx < 7 {
            let method = if method_idx == 5 {
                BoostingMethod::Oza
            } else {
                BoostingMethod::Adwin
            };
            let mut m = OnlineBoostingClassifier::new(
                OnlineBoostingClassifierCfg {
                    n_classes: 2,
                    n_models,
                    method,
                    seed,
                    ..Default::default()
                },
                base_ht_clf(3, 2),
            ).unwrap();
            for (x, yo, dc, w) in &rows {
                let y = [yo.map(|c| c as f64)];
                let p = m.predict(x, *dc);
                let s = m.step(x, &y, *dc, *w);
                prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
                for (a, b) in p.pred.iter().zip(&s.pred) {
                    prop_assert_eq!(a.to_bits(), b.to_bits());
                }
                if s.pred[0].is_finite() {
                    let sum: f64 = s.pred[1..3].iter().sum();
                    prop_assert!((sum - 1.0).abs() < 1e-12);
                }
                prop_assert!(m.state_bytes() <= m.reserved_bytes());
                prop_assert!(m.reserved_bytes() <= m.cfg().cap());
            }
            prop_assert!(m.sound());
            let bytes = rmp_serde::to_vec_named(&m).unwrap();
            let restored = rmp_serde::from_slice::<OnlineBoostingClassifier<HoeffdingTreeClassifier>>(&bytes)
                .unwrap()
                .validate_restored()
                .unwrap();
            prop_assert_eq!(m, restored);
        } else {
            let mut m = OnlineBaggingRegressor::new(
                OnlineBaggingRegressorCfg {
                    n_targets: 1,
                    n_models,
                    method: BaggingMethod::Adwin,
                    seed,
                    ..Default::default()
                },
                base_ht_reg(3, 1),
            ).unwrap();
            for (x, yo, dc, w) in &rows {
                let y = [yo.map(|c| c as f64 * 2.0 - 1.0)];
                let p = m.predict(x, *dc);
                let s = m.step(x, &y, *dc, *w);
                prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
                prop_assert_eq!(p.pred[0].to_bits(), s.pred[0].to_bits());
                prop_assert!(m.state_bytes() <= m.reserved_bytes());
                prop_assert!(m.reserved_bytes() <= m.cfg().cap());
            }
            prop_assert!(m.sound());
            let bytes = rmp_serde::to_vec_named(&m).unwrap();
            let restored = rmp_serde::from_slice::<OnlineBaggingRegressor<HoeffdingTreeRegressor>>(&bytes)
                .unwrap()
                .validate_restored()
                .unwrap();
            prop_assert_eq!(m, restored);
        }
    }
}
