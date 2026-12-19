//! The lean of a tree ensemble's pool (PLAN 608, Fable's Q5 of 2026-12-12).
//!
//! The Hoeffding tree's adaptive leaf reads two forecasts, its class shares
//! and naive Bayes, and mixes them by a lean fitted on its own rows. In an
//! ensemble the stream scores the pool, so the wrapper pools each forecast
//! over its members and fits one lean between the two pools on the stream's
//! rows at their own weights (`PoolLean`). These tests hold what that buys,
//! on the pool as it is (`calibration: false`; its calibration, which acts
//! after the lean, is `ensemble_calibration.rs`'s):
//!
//! - the pool's Brier bound: the emitted forecast is no worse than the
//!   better of the two pooled forecasts, up to the follow-the-leader regret
//!   `4 w_max (1 + ln(B_T / B_1))`, on each stream, for every wrapper (an
//!   inequality, so no statistical tolerance). Before the lean moved to the
//!   pool, each member leaned on its own (Poisson-replicated) rows and the
//!   pool of leaned members was under-confident: on these streams the bound
//!   failed for both boosting wrappers (`bole` on every unit-weight seed, by
//!   up to 51 in summed Brier against a regret term of 37; `oza_boost` on
//!   seed 4, by 8) and held for the bags, whose gap to the naive Bayes pool
//!   (about 15 over 2000 rows) sits inside the regret term (25 to 40);
//! - leveraging bagging's gap to river at the default `delta` is the split
//!   bound's count, not the leaf (`lev_bag_at_a_looser_delta_is_rivers`).

use rheon_core::{
    BaggingMethod, BoostingMethod, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg,
    LeafPrediction, LeveragingRule, OnlineBaggingClassifier, OnlineBaggingClassifierCfg,
    OnlineBoostingClassifier, OnlineBoostingClassifierCfg, Step,
};

struct SplitMix64(u64);

impl SplitMix64 {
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
}

/// E1: `x0 x1 + 0.6 x2 - 0.3 x3 > 0` over four uniform features, 5% of
/// labels flipped. The `x0 x1` term has no marginal signal, so a tree finds
/// it only by a tie-break split.
fn e1_row(rng: &mut SplitMix64) -> ([f64; 4], usize) {
    let x: [f64; 4] = std::array::from_fn(|_| rng.next_u01() * 2.0 - 1.0);
    let mut y = usize::from(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0.0);
    if rng.next_u01() < 0.05 {
        y = 1 - y;
    }
    (x, y)
}

fn tree(delta: f64) -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 50.0,
        delta,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        ..Default::default()
    })
    .unwrap()
}

enum Wrapper {
    Bag(OnlineBaggingClassifier<HoeffdingTreeClassifier>),
    Boost(OnlineBoostingClassifier<HoeffdingTreeClassifier>),
}

impl Wrapper {
    fn new(name: &str, seed: u64, delta: f64) -> Self {
        let bag = |method, lambda_value| {
            let cfg = OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method,
                lambda_value,
                seed,
                calibration: false,
                ..Default::default()
            };
            Self::Bag(OnlineBaggingClassifier::new(cfg, tree(delta)).unwrap())
        };
        let boost = |method| {
            let cfg = OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method,
                seed,
                calibration: false,
                ..Default::default()
            };
            Self::Boost(OnlineBoostingClassifier::new(cfg, tree(delta)).unwrap())
        };
        match name {
            "oza_bag" => bag(BaggingMethod::Oza, 1.0),
            "lev_bag" => bag(BaggingMethod::Leveraging(LeveragingRule::Bag), 6.0),
            "oza_boost" => boost(BoostingMethod::Oza),
            "bole" => boost(BoostingMethod::Bole),
            _ => unreachable!(),
        }
    }

    fn pools(&self, x: &[f64], s: &mut Vec<f64>, b: &mut Vec<f64>) -> bool {
        match self {
            Self::Bag(m) => m.pooled_forecasts_into(x, 1.0, s, b),
            Self::Boost(m) => m.pooled_forecasts_into(x, 1.0, s, b),
        }
    }

    fn step(&mut self, x: &[f64], y: usize, w: f64) -> Step {
        let yy = [Some(y as f64)];
        match self {
            Self::Bag(m) => m.step(x, &yy, 1.0, w),
            Self::Boost(m) => m.step(x, &yy, 1.0, w),
        }
    }
}

/// `sum_c (p_c - [c == y])^2`.
fn brier(p: &[f64], y: usize) -> f64 {
    p.iter()
        .enumerate()
        .map(|(c, &pc)| (pc - f64::from(u8::from(c == y))).powi(2))
        .sum()
}

/// Over a stream, the summed Brier scores (weighted) of the emitted
/// forecast and of the two pools, and the regret term of following the
/// leader between them, all read before each row is learned.
struct Account {
    emitted: f64,
    shares: f64,
    nb: f64,
    regret: f64,
}

fn account(name: &str, seed: u64, weighted: bool) -> Account {
    let mut rng = SplitMix64(618_001 + seed);
    let mut wrng = SplitMix64(9_608 + seed);
    let mut m = Wrapper::new(name, seed, 1e-4);
    let (mut s, mut b) = (Vec::new(), Vec::new());
    let (mut emitted, mut shares, mut nb) = (0.0, 0.0, 0.0);
    let (mut a_sum, mut b_sum, mut b_first, mut w_max) = (0.0f64, 0.0f64, 0.0, 0.0f64);
    for _ in 0..2000 {
        let (x, y) = e1_row(&mut rng);
        let w = if weighted {
            0.25 + 1.75 * wrng.next_u01()
        } else {
            1.0
        };
        let pooled = m.pools(&x, &mut s, &mut b);
        let got = m.step(&x, y, w);
        if !pooled {
            continue;
        }
        // The emitted forecast is the lean read from the sums before the
        // row (hard rule 2), recomputed here from the pools alone.
        let a = if b_sum > 0.0 && a_sum / b_sum > 0.0 {
            (a_sum / b_sum).min(1.0)
        } else {
            0.0
        };
        for c in 0..2 {
            let want = s[c] + a * (b[c] - s[c]);
            assert_eq!(
                got.pred[1 + c].to_bits(),
                want.to_bits(),
                "{name} seed {seed}"
            );
        }
        let cov: f64 = (0..2)
            .map(|c| (b[c] - s[c]) * (f64::from(u8::from(c == y)) - s[c]))
            .sum();
        a_sum += w * cov;
        emitted += w * brier(&got.pred[1..], y);
        shares += w * brier(&s, y);
        nb += w * brier(&b, y);
        w_max = w_max.max(w);
        let term: f64 = s.iter().zip(&b).map(|(sc, bc)| (bc - sc).powi(2)).sum();
        if b_first == 0.0 && term > 0.0 {
            b_first = w * term;
        }
        b_sum += w * term;
    }
    assert!(b_first > 0.0 && b_sum >= b_first, "{name} seed {seed}");
    let lean = match &m {
        Wrapper::Bag(m) => m.pool_lean(),
        Wrapper::Boost(m) => m.pool_lean(),
    };
    let want = if a_sum / b_sum > 0.0 {
        (a_sum / b_sum).min(1.0)
    } else {
        0.0
    };
    assert_eq!(lean.to_bits(), want.to_bits(), "{name} seed {seed}");
    Account {
        emitted,
        shares,
        nb,
        regret: 4.0 * w_max * (1.0 + (b_sum / b_first).ln()),
    }
}

/// The pool's Brier bound. With `f_t(a) = w_t |e_y - s_t - a d_t|^2`
/// (`d = b_bar - s_bar`), the lean `a_t` the minimiser over `[0, 1]` of
/// `f_1 + .. + f_{t-1}` (curvature `2 B`), the be-the-leader lemma gives a
/// regret against the best fixed lean of at most `4 w_max (1 + ln(B_T /
/// B_1))`, and the two pools are the leans 0 and 1. Every wrapper, at unit
/// weights and at unequal ones (`w_max` the stream's largest weight, which
/// a resampling count never enters).
#[test]
fn the_pool_is_no_worse_than_its_better_pooled_forecast_up_to_the_regret() {
    // Seed 4 is one where Oza's boosting breached it before the lean moved
    // to the pool; BOLE breached it on every seed.
    pool_bound_holds(&[0, 4]);
}

/// The same bound on twenty streams.
#[test]
#[ignore = "extended: twenty streams of each wrapper, twice"]
fn the_pool_bound_holds_on_twenty_streams() {
    pool_bound_holds(&(0..20).collect::<Vec<u64>>());
}

fn pool_bound_holds(seeds: &[u64]) {
    let mut breaches = Vec::new();
    for name in ["oza_bag", "lev_bag", "oza_boost", "bole"] {
        for &seed in seeds {
            for weighted in [false, true] {
                let a = account(name, seed, weighted);
                let better = a.shares.min(a.nb);
                let line = format!(
                    "{name} seed {seed} weighted {weighted}: emitted {:.3} against shares {:.3}, \
                     naive Bayes {:.3}, regret {:.3}, slack {:.3}",
                    a.emitted,
                    a.shares,
                    a.nb,
                    a.regret,
                    better + a.regret - a.emitted
                );
                eprintln!("{line}");
                if a.emitted > better + a.regret {
                    breaches.push(line);
                }
            }
        }
    }
    assert!(breaches.is_empty(), "{breaches:#?}");
}

/// Leveraging bagging's gap to river 0.26.1 on E1 is the split bound's
/// count, not the leaf. Under the pre-prune a leaf's Hoeffding bound counts
/// the rows its own observers saw, so a new leaf starts at 0; river's counts
/// the weight a child inherited from its parent, which its observers never
/// saw, so river's children pass the bound and the tie threshold sooner, and
/// on E1, whose `x0 x1` term a tree finds only by a tie-break split, river's
/// members grow to about 28 leaves where these grow to about 16. The honest
/// count at a looser `delta` reaches the same place: at `delta = 0.01`
/// leveraging bagging is river's at `delta = 1e-4` (0.4172 over the same 50
/// streams, paired se of the difference 0.0032) within 3 paired se, so at
/// most 0.427. A single tree goes the other way at a looser `delta`, which is
/// the usual reason bagged trees are grown deeper than a lone one.
#[test]
#[ignore = "extended: 50 streams of leveraging bagging"]
fn lev_bag_at_a_looser_delta_is_rivers() {
    let mut ll = 0.0;
    for seed in 0..50u64 {
        let mut rng = SplitMix64(618_001 + seed);
        let mut m = Wrapper::new("lev_bag", seed, 0.01);
        let mut l = 0.0;
        for i in 0..2000 {
            let (x, y) = e1_row(&mut rng);
            let s = m.step(&x, y, 1.0);
            if i >= 500 {
                let p = s.pred[1 + y];
                let p = if p.is_finite() {
                    p.clamp(1e-15, 1.0 - 1e-15)
                } else {
                    0.5
                };
                l -= p.ln();
            }
        }
        ll += l / 1500.0;
    }
    ll /= 50.0;
    eprintln!("lev_bag at delta = 0.01: log loss {ll:.4}");
    assert!(
        ll <= 0.427,
        "lev_bag at delta = 0.01: log loss {ll:.4} above 0.427"
    );
}

/// A row of weight 0 is read and teaches the pool's lean nothing (hard rule
/// 9); a step's read is the read `predict` gives; and a state saved without
/// the lean's sums (before they existed) loads with no evidence, so it reads
/// the pooled shares (`a = 0`) until the stream leans it.
#[test]
fn a_zero_weight_row_teaches_the_lean_nothing_and_an_old_state_starts_at_the_shares() {
    for name in ["oza_bag", "bole"] {
        let mut rng = SplitMix64(618_001);
        let mut m = Wrapper::new(name, 0, 1e-4);
        for _ in 0..600 {
            let (x, y) = e1_row(&mut rng);
            m.step(&x, y, 1.0);
        }
        let (x, y) = e1_row(&mut rng);
        let (read, before, lean) = match &m {
            Wrapper::Bag(b) => (
                b.predict(&x, 1.0),
                rmp_serde::to_vec_named(b).unwrap(),
                b.pool_lean(),
            ),
            Wrapper::Boost(b) => (
                b.predict(&x, 1.0),
                rmp_serde::to_vec_named(b).unwrap(),
                b.pool_lean(),
            ),
        };
        assert!(lean > 0.0, "{name}: lean {lean}");
        let got = m.step(&x, y, 0.0);
        assert_eq!(got.pred, read.pred, "{name}");
        let after = match &m {
            Wrapper::Bag(b) => rmp_serde::to_vec_named(b).unwrap(),
            Wrapper::Boost(b) => rmp_serde::to_vec_named(b).unwrap(),
        };
        let entry = |bytes: &[u8]| {
            let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
            let rmpv::Value::Map(entries) = v else {
                panic!("{name}: a named state is a map");
            };
            entries
                .into_iter()
                .find(|(k, _)| k.as_str() == Some("pool_lean"))
                .map(|(_, v)| v)
                .unwrap()
        };
        assert_eq!(
            entry(&before),
            entry(&after),
            "{name}: a zero-weight row moved the lean"
        );

        // The same state without its `pool_lean` entry.
        let mut v = rmpv::decode::read_value(&mut &before[..]).unwrap();
        let rmpv::Value::Map(entries) = &mut v else {
            panic!("{name}: a named state is a map");
        };
        let n = entries.len();
        entries.retain(|(k, _)| k.as_str() != Some("pool_lean"));
        assert_eq!(entries.len(), n - 1, "{name}");
        let mut old = Vec::new();
        rmpv::encode::write_value(&mut old, &v).unwrap();
        let (mut s, mut b) = (Vec::new(), Vec::new());
        match &m {
            Wrapper::Bag(_) => {
                let r: OnlineBaggingClassifier<HoeffdingTreeClassifier> =
                    rmp_serde::from_slice(&old).unwrap();
                let r = r.validate_restored().unwrap();
                assert_eq!(r.pool_lean(), 0.0);
                assert!(r.pooled_forecasts_into(&x, 1.0, &mut s, &mut b));
                assert_eq!(r.predict(&x, 1.0).pred[1..], s[..], "{name}");
            }
            Wrapper::Boost(_) => {
                let r: OnlineBoostingClassifier<HoeffdingTreeClassifier> =
                    rmp_serde::from_slice(&old).unwrap();
                let r = r.validate_restored().unwrap();
                assert_eq!(r.pool_lean(), 0.0);
                assert!(r.pooled_forecasts_into(&x, 1.0, &mut s, &mut b));
                assert_eq!(r.predict(&x, 1.0).pred[1..], s[..], "{name}");
            }
        }
    }
}

/// Members whose read is not a mix of two forecasts (river's rule, or a
/// naive Bayes leaf) hand the wrapper no pair: it pools their reads as
/// before and keeps no lean.
#[test]
fn members_without_two_forecasts_are_pooled_as_they_read() {
    let mut cfg = HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 50.0,
        ..Default::default()
    };
    for (leaf, preprune) in [
        (LeafPrediction::NaiveBayesAdaptive, false),
        (LeafPrediction::NaiveBayes, true),
    ] {
        cfg.leaf_prediction = leaf;
        cfg.merit_preprune = preprune;
        let mut m = OnlineBaggingClassifier::new(
            OnlineBaggingClassifierCfg {
                n_models: 3,
                calibration: false,
                ..Default::default()
            },
            HoeffdingTreeClassifier::new(cfg.clone()).unwrap(),
        )
        .unwrap();
        let mut rng = SplitMix64(7);
        let (mut s, mut b) = (Vec::new(), Vec::new());
        for _ in 0..400 {
            let (x, y) = e1_row(&mut rng);
            assert!(!m.pooled_forecasts_into(&x, 1.0, &mut s, &mut b));
            let (mut mean, mut k) = ([0.0; 2], 0.0);
            for t in m.members() {
                let r = rheon_core::OnlineModel::predict(t, &x, 1.0);
                if r.pred[1].is_finite() {
                    mean[0] += r.pred[1];
                    mean[1] += r.pred[2];
                    k += 1.0;
                }
            }
            let got = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if k > 0.0 {
                for (c, mc) in mean.iter().enumerate() {
                    assert!((got.pred[1 + c] - mc / k).abs() < 1e-12, "{leaf:?}");
                }
            }
        }
        assert_eq!(m.pool_lean(), 0.0);
    }
}
