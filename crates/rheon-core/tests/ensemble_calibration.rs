//! The calibration of a classification ensemble's pooled forecast (PLAN 608,
//! follow-up 3; Fable's design of 2026-12-12, `PoolCalibrator`).
//!
//! The wrapper reads its pool `p` (after the lean between its two pools),
//! maps it through a Bayes mixture over 105 power-and-ceiling maps, and
//! emits the mixture's forecast; a labelled row of weight above 0 then
//! teaches the mixture. These tests hold:
//!
//! - the wrapper's calibrated read is the standalone calibrator's read of
//!   its uncalibrated pool, row by row and to the bit, with the class the
//!   pool's and the members untouched; so a resampling count never enters
//!   the calibration (`the_calibration_is_a_function_of_the_pool_alone`);
//! - with the share off, the posterior is Bayes' closed form and the
//!   mixture's loss is `-ln(sum_m exp(-L_m) / 105)` (an identity), with
//!   each map's loss `L_m` computed by `powf`, which shares no arithmetic
//!   with the square-root chains;
//! - the regret bound `loss <= min_m L_m + ln 105 + ln T` at unit weights,
//!   on every stream tried, adversarial ones included (a theorem, so no
//!   statistical tolerance);
//! - weights: free of their scale, and a row at the stream's typical weight
//!   counts as one; a zero-weight, unlabelled or unread row teaches nothing;
//! - save and load continue to the bit, a state saved without the
//!   calibration loads with the uniform prior, a configuration saved
//!   without `calibration` calibrates;
//! - the same bits on every platform at unit weights (a frozen digest);
//! - extended: the acceptance on E1's 50 streams.
//!
//! The library oracles (scipy's softmax, scikit-learn's log loss, a forward
//! filter in the log domain, statsmodels' conditional logit for the
//! hindsight temperature) are `tests/test_second_opinion_pool_calibration.py`.

use rheon_core::{
    BaggingMethod, BoostingMethod, CALIBRATION_CEILINGS, CALIBRATION_TEMPERATURES,
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, LeafPrediction, LeveragingRule,
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBoostingClassifier,
    OnlineBoostingClassifierCfg, OnlineModel, PoolCalibrator, Step,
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
/// labels flipped.
fn e1_row(rng: &mut SplitMix64) -> ([f64; 4], usize) {
    let x: [f64; 4] = std::array::from_fn(|_| rng.next_u01() * 2.0 - 1.0);
    let mut y = usize::from(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0.0);
    if rng.next_u01() < 0.05 {
        y = 1 - y;
    }
    (x, y)
}

fn tree() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 50.0,
        delta: 1e-4,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        ..Default::default()
    })
    .unwrap()
}

const WRAPPERS: [&str; 6] = [
    "oza_bag",
    "lev_bag",
    "oza_boost",
    "adwin_boost",
    "bole",
    "bole_adwin",
];

#[derive(Clone, PartialEq, Debug)]
enum Wrapper {
    Bag(OnlineBaggingClassifier<HoeffdingTreeClassifier>),
    Boost(OnlineBoostingClassifier<HoeffdingTreeClassifier>),
}

impl Wrapper {
    fn new(name: &str, seed: u64, calibration: bool) -> Self {
        let bag = |method, lambda_value| {
            let cfg = OnlineBaggingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method,
                lambda_value,
                seed,
                calibration,
                ..Default::default()
            };
            Self::Bag(OnlineBaggingClassifier::new(cfg, tree()).unwrap())
        };
        let boost = |method, adwin_delta| {
            let cfg = OnlineBoostingClassifierCfg {
                n_classes: 2,
                n_models: 10,
                method,
                seed,
                adwin_delta,
                calibration,
                ..Default::default()
            };
            Self::Boost(OnlineBoostingClassifier::new(cfg, tree()).unwrap())
        };
        match name {
            "oza_bag" => bag(BaggingMethod::Oza, 1.0),
            "lev_bag" => bag(BaggingMethod::Leveraging(LeveragingRule::Bag), 6.0),
            "oza_boost" => boost(BoostingMethod::Oza, Some(0.002)),
            "adwin_boost" => boost(BoostingMethod::Adwin, Some(0.002)),
            "bole" => boost(BoostingMethod::Bole, None),
            "bole_adwin" => boost(BoostingMethod::Bole, Some(0.002)),
            _ => unreachable!(),
        }
    }

    fn step(&mut self, x: &[f64], y: Option<usize>, w: f64) -> Step {
        let yy = [y.map(|c| c as f64)];
        match self {
            Self::Bag(m) => m.step(x, &yy, 1.0, w),
            Self::Boost(m) => m.step(x, &yy, 1.0, w),
        }
    }

    fn predict(&self, x: &[f64]) -> Step {
        match self {
            Self::Bag(m) => m.predict(x, 1.0),
            Self::Boost(m) => m.predict(x, 1.0),
        }
    }

    fn calibrator(&self) -> &PoolCalibrator {
        match self {
            Self::Bag(m) => m.pool_calibrator(),
            Self::Boost(m) => m.pool_calibrator(),
        }
    }

    fn first_member(&self, x: &[f64]) -> Step {
        match self {
            Self::Bag(m) => OnlineModel::predict(&m.members()[0], x, 1.0),
            Self::Boost(m) => OnlineModel::predict(&m.members()[0], x, 1.0),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Bag(m) => rmp_serde::to_vec_named(m).unwrap(),
            Self::Boost(m) => rmp_serde::to_vec_named(m).unwrap(),
        }
    }

    fn load(&self, bytes: &[u8]) -> Self {
        match self {
            Self::Bag(_) => Self::Bag(
                rmp_serde::from_slice::<OnlineBaggingClassifier<HoeffdingTreeClassifier>>(bytes)
                    .unwrap()
                    .validate_restored()
                    .unwrap(),
            ),
            Self::Boost(_) => Self::Boost(
                rmp_serde::from_slice::<OnlineBoostingClassifier<HoeffdingTreeClassifier>>(bytes)
                    .unwrap()
                    .validate_restored()
                    .unwrap(),
            ),
        }
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Row `i`'s weight on the mixed streams: unit, unequal, 0, and no label.
fn mixed_row(i: usize, wrng: &mut SplitMix64) -> (f64, bool) {
    match i % 10 {
        3 => (0.0, true),
        7 => (1.0, false),
        _ if i.is_multiple_of(2) => (0.25 + 3.75 * wrng.next_u01(), true),
        _ => (1.0, true),
    }
}

/// The wrapper's calibrated read is the standalone calibrator's read of the
/// uncalibrated pool, to the bit, on every row; the class is the pool's; the
/// calibration changes no member; the uncalibrated wrapper never moves its
/// calibrator. The standalone calibrator learns only the stream's own rows
/// at their own weights, so a member's resampling count cannot be in the
/// wrapper's.
#[test]
fn the_calibration_is_a_function_of_the_pool_alone() {
    for name in WRAPPERS {
        let mut rng = SplitMix64(618_001);
        let mut wrng = SplitMix64(9_608);
        let mut on = Wrapper::new(name, 0, true);
        let mut off = Wrapper::new(name, 0, false);
        let mut replay = PoolCalibrator::default();
        let (mut s, mut q) = (Vec::new(), [0.0; 2]);
        let mut moved = 0;
        for i in 0..700 {
            let (x, y) = e1_row(&mut rng);
            let (w, labelled) = mixed_row(i, &mut wrng);
            let y = labelled.then_some(y);
            let a = on.step(&x, y, w);
            let b = off.step(&x, y, w);
            assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "{name} row {i}");
            if b.pred[1].is_nan() {
                assert!(a.pred[1..].iter().all(|v| v.is_nan()), "{name} row {i}");
                continue;
            }
            assert!(PoolCalibrator::tempered_into(&b.pred[1..], &mut s));
            replay.read_into(&s, &mut q);
            assert_eq!(bits(&a.pred[1..]), bits(&q), "{name} row {i}");
            if a.pred[1..] != b.pred[1..] {
                moved += 1;
            }
            if let Some(c) = y
                && w > 0.0
            {
                replay.learn(&s, 2, c, w);
            }
        }
        assert!(moved > 600, "{name}: the calibration moved {moved} rows");
        assert_eq!(on.calibrator(), &replay, "{name}");
        assert_eq!(off.calibrator(), &PoolCalibrator::default(), "{name}");
        match (&on, &off) {
            (Wrapper::Bag(a), Wrapper::Bag(b)) => assert_eq!(a.members(), b.members()),
            (Wrapper::Boost(a), Wrapper::Boost(b)) => assert_eq!(a.members(), b.members()),
            _ => unreachable!(),
        }
    }
}

/// `min_weight` withholds the read and not the learning: the calibration
/// learns from every labelled row the pool reads, as the lean does.
#[test]
fn min_weight_withholds_the_read_and_not_the_learning() {
    let cfg = |min_weight| OnlineBoostingClassifierCfg {
        n_classes: 2,
        n_models: 5,
        min_weight,
        ..Default::default()
    };
    let mut gated = OnlineBoostingClassifier::new(cfg(300.0), tree()).unwrap();
    let mut open = OnlineBoostingClassifier::new(cfg(0.0), tree()).unwrap();
    let mut rng = SplitMix64(5);
    for i in 0..400 {
        let (x, y) = e1_row(&mut rng);
        let a = gated.step(&x, &[Some(y as f64)], 1.0, 1.0);
        let b = open.step(&x, &[Some(y as f64)], 1.0, 1.0);
        if i < 300 {
            assert!(a.pred.iter().all(|v| v.is_nan()), "row {i}");
        } else {
            assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
        }
    }
    assert_eq!(gated.pool_calibrator(), open.pool_calibrator());
    assert_ne!(gated.pool_calibrator(), &PoolCalibrator::default());
}

/// A zero-weight row, first or mid-stream, is read through the posterior
/// as it stands and leaves the calibration's bytes as they were (hard rule
/// 9); so do a row with no label and a row the pool does not read.
#[test]
fn a_zero_weight_row_leaves_the_calibration_untouched() {
    for name in ["oza_bag", "bole"] {
        let mut rng = SplitMix64(618_002);
        let mut m = Wrapper::new(name, 2, true);
        let (x, y) = e1_row(&mut rng);
        let before = m.calibrator().clone();
        m.step(&x, Some(y), 0.0);
        assert_eq!(m.calibrator(), &before, "{name}: a zero-weight first row");
        for _ in 0..500 {
            let (x, y) = e1_row(&mut rng);
            m.step(&x, Some(y), 1.0);
        }
        let (x, y) = e1_row(&mut rng);
        let before = rmp_serde::to_vec(m.calibrator()).unwrap();
        let read = m.predict(&x);
        let got = m.step(&x, Some(y), 0.0);
        assert_eq!(bits(&got.pred), bits(&read.pred), "{name}");
        m.step(&x, None, 1.0);
        m.step(&[f64::NAN, 0.0, 0.0, 0.0], Some(y), 1.0);
        assert_eq!(
            rmp_serde::to_vec(m.calibrator()).unwrap(),
            before,
            "{name}: a row that teaches nothing moved the calibration"
        );
        assert_ne!(m.calibrator(), &PoolCalibrator::default(), "{name}");
    }
}

/// Feeding a stream at once and in 350 pieces, saved and loaded between
/// each, gives the same outputs to the bit; a state saved without the
/// calibration loads with the uniform prior; a configuration saved without
/// `calibration` calibrates.
#[test]
fn save_load_continues_to_the_bit_and_an_old_state_starts_at_the_prior() {
    for name in ["lev_bag", "adwin_boost"] {
        let mut rng = SplitMix64(618_003);
        let mut wrng = SplitMix64(77);
        let mut whole = Wrapper::new(name, 3, true);
        let mut pieces = whole.clone();
        for i in 0..700 {
            let (x, y) = e1_row(&mut rng);
            let (w, labelled) = mixed_row(i, &mut wrng);
            let y = labelled.then_some(y);
            let a = whole.step(&x, y, w);
            let b = pieces.step(&x, y, w);
            assert_eq!(bits(&a.pred), bits(&b.pred), "{name} row {i}");
            if i % 2 == 1 {
                pieces = pieces.load(&pieces.bytes());
            }
        }
        assert_eq!(whole, pieces, "{name}");

        // The same state without its calibration, and its configuration
        // without the switch.
        let bytes = whole.bytes();
        let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let rmpv::Value::Map(entries) = &mut v else {
            panic!("{name}: a named state is a map");
        };
        let n = entries.len();
        entries.retain(|(k, _)| k.as_str() != Some("pool_calibrator"));
        assert_eq!(entries.len(), n - 1, "{name}");
        let cfg = entries
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("cfg"))
            .map(|(_, v)| v)
            .unwrap();
        let rmpv::Value::Map(cfg) = cfg else {
            panic!("{name}: a named configuration is a map");
        };
        let n = cfg.len();
        cfg.retain(|(k, _)| k.as_str() != Some("calibration"));
        assert_eq!(cfg.len(), n - 1, "{name}");
        let mut old = Vec::new();
        rmpv::encode::write_value(&mut old, &v).unwrap();
        let mut r = whole.load(&old);
        assert_eq!(r.calibrator(), &PoolCalibrator::default(), "{name}");
        let (x, y) = e1_row(&mut rng);
        let got = r.step(&x, Some(y), 1.0);
        let mut raw = Wrapper::new(name, 3, false).load(&{
            let mut v = rmpv::decode::read_value(&mut &old[..]).unwrap();
            let rmpv::Value::Map(entries) = &mut v else {
                unreachable!()
            };
            for (k, c) in entries.iter_mut() {
                if k.as_str() == Some("cfg")
                    && let rmpv::Value::Map(c) = c
                {
                    c.push(("calibration".into(), false.into()));
                }
            }
            let mut out = Vec::new();
            rmpv::encode::write_value(&mut out, &v).unwrap();
            out
        });
        let p = raw.step(&x, Some(y), 1.0);
        let (mut s, mut q) = (Vec::new(), [0.0; 2]);
        assert!(PoolCalibrator::tempered_into(&p.pred[1..], &mut s));
        PoolCalibrator::default().read_into(&s, &mut q);
        assert_eq!(bits(&got.pred[1..]), bits(&q), "{name}");
        assert_ne!(r.calibrator(), &PoolCalibrator::default(), "{name}");
    }
}

/// Map `m = (j, i)`'s probability of class `y` given the pool `p`, by
/// `powf` on the ratios to the top class (no square roots, no shared code).
fn map_prob(p: &[f64], j: usize, i: usize, y: usize) -> f64 {
    let (b, g) = (CALIBRATION_TEMPERATURES[j], CALIBRATION_CEILINGS[i]);
    let top = p.iter().copied().fold(0.0, f64::max);
    let z: f64 = p.iter().map(|v| (v / top).powf(b)).sum();
    (1.0 - g) * (p[y] / top).powf(b) / z + g / p.len() as f64
}

/// The streams of pools the bounds are held on: E1 behind two wrappers,
/// and adversarial pools (always confidently wrong, exact zeros, constant,
/// a three-class pool unrelated to its labels).
/// A stream of pools and their labels.
type Pools = Vec<(Vec<f64>, usize)>;

fn pool_streams() -> Vec<(String, Pools)> {
    let mut out = Vec::new();
    for name in ["lev_bag", "bole"] {
        let mut rng = SplitMix64(618_004);
        let mut m = Wrapper::new(name, 4, false);
        let mut rows = Vec::new();
        for _ in 0..1500 {
            let (x, y) = e1_row(&mut rng);
            let s = m.step(&x, Some(y), 1.0);
            if s.pred[1].is_finite() {
                rows.push((s.pred[1..].to_vec(), y));
            }
        }
        out.push((format!("E1 {name}"), rows));
    }
    let mut rng = SplitMix64(11);
    let wrong = (0..800)
        .map(|_| {
            let y = usize::from(rng.next_u01() < 0.5);
            let mut p = vec![0.01; 2];
            p[1 - y] = 0.99;
            (p, y)
        })
        .collect();
    out.push(("confidently wrong".into(), wrong));
    let zeros = (0..800)
        .map(|_| {
            let y = usize::from(rng.next_u01() < 0.5);
            let c = usize::from(rng.next_u01() < 0.5);
            let mut p = vec![0.0; 2];
            p[c] = 1.0;
            (p, y)
        })
        .collect();
    out.push(("exact zeros".into(), zeros));
    let constant = (0..800)
        .map(|_| (vec![0.5, 0.5], usize::from(rng.next_u01() < 0.3)))
        .collect();
    out.push(("constant".into(), constant));
    let three = (0..800)
        .map(|_| {
            let a: [f64; 3] = std::array::from_fn(|_| rng.next_u01());
            let t: f64 = a.iter().sum();
            (
                a.iter().map(|v| v / t).collect(),
                (rng.next_u64() % 3) as usize,
            )
        })
        .collect();
    out.push(("three classes, no signal".into(), three));
    out
}

/// The mixture's log loss over the stream at unit weights, and each map's.
fn losses(rows: &Pools, share: bool) -> (f64, Vec<f64>, PoolCalibrator) {
    let mut cal = PoolCalibrator::default();
    let (mut s, mut q) = (Vec::new(), Vec::new());
    let mut emitted = 0.0;
    let mut maps = vec![0.0; 105];
    for (p, y) in rows {
        assert!(PoolCalibrator::tempered_into(p, &mut s));
        q.resize(p.len(), 0.0);
        cal.read_into(&s, &mut q);
        emitted -= q[*y].ln();
        for (m, l) in maps.iter_mut().enumerate() {
            *l -= map_prob(p, m / 7, m % 7, *y).ln();
        }
        if share {
            cal.learn(&s, p.len(), *y, 1.0);
        } else {
            cal.learn_without_share(&s, p.len(), *y, 1.0);
        }
    }
    (emitted, maps, cal)
}

/// With the share off the posterior is Bayes' closed form, `pi_m =
/// exp(-L_m) / sum exp(-L)`, and the mixture's loss telescopes to
/// `-ln(sum_m exp(-L_m) / 105)`: two identities, held to rounding.
#[test]
fn without_the_share_the_posterior_is_bayes_closed_form() {
    for (name, rows) in pool_streams() {
        let (emitted, maps, cal) = losses(&rows, false);
        let lo = maps.iter().copied().fold(f64::INFINITY, f64::min);
        let z: f64 = maps.iter().map(|l| (lo - l).exp()).sum();
        let want = lo - (z / 105.0).ln();
        assert!(
            (emitted - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{name}: mixture {emitted} against {want}"
        );
        for (m, &p) in cal.posterior().iter().flatten().enumerate() {
            let w = (lo - maps[m]).exp() / z;
            assert!(
                (p - w).abs() <= 1e-9 * w.max(1e-12) + 1e-300,
                "{name}: map {m} {p} against {w}"
            );
        }
    }
}

/// The regret bound at unit weights: the emitted forecast's log loss is at
/// most the best map's plus `ln 105 + ln T`, on every stream. The identity
/// is a map, so this is also the most the calibration costs a pool that
/// needed none.
#[test]
fn the_mixture_is_within_ln_105_plus_ln_t_of_the_best_map() {
    for (name, rows) in pool_streams() {
        let (emitted, maps, cal) = losses(&rows, true);
        let best = maps.iter().copied().fold(f64::INFINITY, f64::min);
        let t = rows.len() as f64;
        let bound = best + 105f64.ln() + t.ln();
        let identity = maps[4 * 7];
        eprintln!(
            "{name}: T {t}, emitted {emitted:.3}, best map {best:.3}, identity {identity:.3}, \
             bound {bound:.3}, means {:?}",
            cal.means()
        );
        assert!(emitted.is_finite() && emitted <= bound, "{name}");
        assert!(cal.posterior().iter().flatten().all(|p| *p > 0.0));
    }
}

/// The weight exponent `eta = min(1, w W1 / W2)` is free of the weights'
/// scale (multiplying every weight by 4 or 1/4 moves no bit of the
/// posterior), counts a row at the stream's typical weight as one (a stream
/// of constant weight 3 has unit weights' posterior), and reduces a light
/// row to its fraction (`eta = 1/2` for a row at half the typical weight).
#[test]
fn the_row_exponent_is_free_of_scale_and_counts_a_typical_row_as_one() {
    let rows = &pool_streams()[1].1;
    let mut wrng = SplitMix64(3);
    let ws: Vec<f64> = rows.iter().map(|_| 0.1 + wrng.next_u01()).collect();
    let run = |scale: f64| {
        let mut cal = PoolCalibrator::default();
        let mut s = Vec::new();
        for ((p, y), w) in rows.iter().zip(&ws) {
            PoolCalibrator::tempered_into(p, &mut s);
            cal.learn(&s, 2, *y, w * scale);
        }
        cal
    };
    let base = run(1.0);
    for scale in [4.0, 0.25] {
        assert_eq!(base.posterior(), run(scale).posterior(), "scale {scale}");
    }
    let flat = |w: f64| {
        let mut cal = PoolCalibrator::default();
        let mut s = Vec::new();
        for (p, y) in rows {
            PoolCalibrator::tempered_into(p, &mut s);
            cal.learn(&s, 2, *y, w);
        }
        cal
    };
    assert_eq!(flat(1.0).posterior(), flat(3.0).posterior());

    // After three rows of weight 2, one of weight 1: `eta = 1 * 7 / 13`.
    let mut cal = PoolCalibrator::default();
    let mut s = Vec::new();
    PoolCalibrator::tempered_into(&[0.3, 0.7], &mut s);
    for _ in 0..3 {
        cal.learn(&s, 2, 1, 2.0);
    }
    let prior = cal.posterior().to_owned();
    cal.learn(&s, 2, 0, 1.0);
    let eta: f64 = 7.0 / 13.0;
    let alpha = eta / (1.0 + 3.0 + eta);
    let want: Vec<f64> = (0..105)
        .map(|m| prior[m / 7][m % 7] * map_prob(&[0.3, 0.7], m / 7, m % 7, 0).powf(eta))
        .collect();
    let z: f64 = want.iter().sum();
    for (m, got) in cal.posterior().iter().flatten().enumerate() {
        let w = (1.0 - alpha) * want[m] / z + alpha / 105.0;
        assert!((got - w).abs() <= 1e-12 * w, "map {m}: {got} against {w}");
    }
}

/// FNV-1a over the bits of a sequence of doubles.
fn digest(v: impl IntoIterator<Item = f64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// At unit weights the calibration calls no math library: square roots,
/// products, sums and divisions, each correctly rounded, so its state and
/// its forecasts are the same bits on every platform. The pools here are
/// drawn by integer arithmetic and a division (no `ln`, no `exp`), and the
/// digest is frozen: a platform that differs fails here.
#[test]
fn at_unit_weights_the_calibration_is_the_same_bits_everywhere() {
    let mut rng = SplitMix64(608);
    let mut cal = PoolCalibrator::default();
    let (mut s, mut q) = (Vec::new(), [0.0; 3]);
    let mut out = Vec::new();
    for _ in 0..3000 {
        let a: [f64; 3] = std::array::from_fn(|_| rng.next_u01());
        let a = [a[0] * a[0], a[1], a[2] * 0.5];
        let t: f64 = a.iter().sum();
        let p: Vec<f64> = a.iter().map(|v| v / t).collect();
        // The label drawn from the pool squared: a pool a temperature of
        // 2 calibrates.
        let sq: Vec<f64> = p.iter().map(|v| v * v).collect();
        let u = rng.next_u01() * sq.iter().sum::<f64>();
        let y = if u < sq[0] {
            0
        } else if u < sq[0] + sq[1] {
            1
        } else {
            2
        };
        PoolCalibrator::tempered_into(&p, &mut s);
        cal.read_into(&s, &mut q);
        out.extend_from_slice(&q);
        cal.learn(&s, 3, y, 1.0);
    }
    let state = digest(cal.posterior().iter().flatten().copied());
    let reads = digest(out);
    eprintln!(
        "state {state:#018x}, reads {reads:#018x}, means {:?}",
        cal.means()
    );
    assert_eq!(state, STATE_DIGEST);
    assert_eq!(reads, READS_DIGEST);
}

const STATE_DIGEST: u64 = 0x551a_f9fa_b7b9_2fe7;
const READS_DIGEST: u64 = 0x324b_16d4_a5eb_4d18;

/// One E1 stream's account: log loss calibrated, as built, and of the first
/// member, and the calibrated forecast's `z = sum(hit - conf) /
/// sqrt(sum conf (1 - conf))`, the confidence's distance from the accuracy
/// in its own standard errors (exact under calibration), over rows 500 to
/// 1999.
struct E1Seed {
    calibrated: f64,
    raw: f64,
    first: f64,
    conf: f64,
    acc: f64,
    z: f64,
}

fn e1_seed(name: &str, seed: u64) -> E1Seed {
    let mut rng = SplitMix64(618_001 + seed);
    let mut on = Wrapper::new(name, seed, true);
    let mut off = Wrapper::new(name, seed, false);
    let ll = |p: f64| -(if p.is_finite() { p } else { 0.5 }).clamp(1e-15, 1.0).ln();
    let mut r = E1Seed {
        calibrated: 0.0,
        raw: 0.0,
        first: 0.0,
        conf: 0.0,
        acc: 0.0,
        z: 0.0,
    };
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..2000 {
        let (x, y) = e1_row(&mut rng);
        let first = off.first_member(&x);
        let a = on.step(&x, Some(y), 1.0);
        let b = off.step(&x, Some(y), 1.0);
        if i < 500 {
            continue;
        }
        r.calibrated += ll(a.pred[1 + y]);
        r.raw += ll(b.pred[1 + y]);
        r.first += ll(first.pred.get(1 + y).copied().unwrap_or(f64::NAN));
        let (conf, hit) = if a.pred[1].is_finite() {
            (
                a.pred[1].max(a.pred[2]),
                f64::from(u8::from(a.pred[0] as usize == y)),
            )
        } else {
            (0.5, 0.0)
        };
        r.conf += conf;
        r.acc += hit;
        num += hit - conf;
        den += conf * (1.0 - conf);
    }
    for v in [
        &mut r.calibrated,
        &mut r.raw,
        &mut r.first,
        &mut r.conf,
        &mut r.acc,
    ] {
        *v /= 1500.0;
    }
    r.z = num / den.sqrt();
    r
}

/// The acceptance on E1's 50 streams (rows 500 to 1999, ten adaptive
/// trees): the calibrated confidence within 3 standard errors of the
/// accuracy on every stream, for every wrapper; the mean log loss no worse
/// than the pool as built for the boosted wrappers and leveraging bagging
/// (whose pools are under-confident), and for Oza's bagging (already near
/// calibrated) within the regret bound's `(ln 105 + ln 2000) / 1500` a row.
/// The first member is reported, not held: no calibration of a pool can
/// promise to beat it.
#[test]
#[ignore = "extended: 50 streams of six wrappers, calibrated and not"]
fn e1_acceptance_on_fifty_streams() {
    let mut fails = Vec::new();
    for name in WRAPPERS {
        let seeds: Vec<E1Seed> = (0..50).map(|s| e1_seed(name, s)).collect();
        let n = seeds.len() as f64;
        let mean = |f: &dyn Fn(&E1Seed) -> f64| seeds.iter().map(f).sum::<f64>() / n;
        let se = |f: &dyn Fn(&E1Seed) -> f64| {
            let m = mean(f);
            (seeds.iter().map(|s| (f(s) - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt()
        };
        let over = seeds.iter().filter(|s| s.z.abs() > 3.0).count();
        let zmax = seeds.iter().map(|s| s.z.abs()).fold(0.0, f64::max);
        let (cal, raw, first) = (
            mean(&|s| s.calibrated),
            mean(&|s| s.raw),
            mean(&|s| s.first),
        );
        let d_raw = se(&|s| s.calibrated - s.raw);
        let d_first = se(&|s| s.calibrated - s.first);
        eprintln!(
            "{name:11} log loss {raw:.4} -> {cal:.4} (paired se {d_raw:.4}); conf/acc {:.4}/{:.4}; \
             seeds over 3 se {over}/50 (largest |z| {zmax:.2}); first member {first:.4} \
             (calibrated - first {:+.4}, se {d_first:.4})",
            mean(&|s| s.conf),
            mean(&|s| s.acc),
            cal - first
        );
        if over > 0 {
            fails.push(format!("{name}: {over} streams over 3 se"));
        }
        let slack = if name == "oza_bag" {
            (105f64.ln() + 2000f64.ln()) / 1500.0
        } else {
            0.0
        };
        if cal > raw + slack {
            fails.push(format!("{name}: log loss {cal:.4} above {raw:.4}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
