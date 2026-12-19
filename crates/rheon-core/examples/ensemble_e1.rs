//! The tree ensembles on the E1 stream, one seed a stream, for
//! `tests/test_second_opinion_ensembles.py` to pair with river's on the same
//! rows.
//!
//! E1: four features uniform on `[-1, 1]`, the class whether
//! `x0 x1 + 0.6 x2 - 0.3 x3 > 0`, with 5% of labels flipped, 2000 rows
//! drawn by SplitMix64 from `618_001 + seed`; each row is predicted before
//! it is learned, and rows 500 to 1999 are scored. The same generator, in Python, draws the same rows.
//!
//! Each stdin line is `wrapper leaf preprune delta drift seeds [calibration]`: `wrapper` one
//! of `single`, `oza_bag`, `lev_bag`, `oza_boost`, `bole`; `leaf` one of `mc`,
//! `nb`, `nba`; `preprune` `0` or `1`; `delta` the trees' split confidence;
//! `drift` `0` or `1`, whether a boosting wrapper runs its drift detector;
//! `seeds` the count of streams (seeds `0..seeds`); `calibration` `0` (the
//! default: river does not calibrate, so parity reads the members' pool as
//! it is) or `1`, whether a wrapper calibrates its pool. Each output line is the
//! input line, a tab, then each seed's mean log loss over the scored rows
//! (the class's probability clipped to `[1e-15, 1 - 1e-15]`, a withheld
//! row read as 1/2), in Rust's shortest form that reads back to the same
//! double.

use std::io::{BufRead, Write};

use rheon_core::{
    BaggingMethod, BoostingMethod, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg,
    LeafPrediction, LeveragingRule, OnlineBaggingClassifier, OnlineBaggingClassifierCfg,
    OnlineBoostingClassifier, OnlineBoostingClassifierCfg, OnlineModel, Step,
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

enum Model {
    Single(HoeffdingTreeClassifier),
    Bag(OnlineBaggingClassifier<HoeffdingTreeClassifier>),
    Boost(OnlineBoostingClassifier<HoeffdingTreeClassifier>),
}

impl Model {
    fn step(&mut self, x: &[f64], y: usize, out: &mut Step) {
        let yy = [Some(y as f64)];
        match self {
            Self::Single(m) => m.step_into(x, &yy, 1.0, 1.0, out),
            Self::Bag(m) => m.step_into(x, &yy, 1.0, 1.0, out),
            Self::Boost(m) => m.step_into(x, &yy, 1.0, 1.0, out),
        }
    }
}

fn build(
    wrapper: &str,
    leaf: LeafPrediction,
    preprune: bool,
    delta: f64,
    drift: bool,
    calibration: bool,
    seed: u64,
) -> Model {
    let tree = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 50.0,
        delta,
        leaf_prediction: leaf,
        merit_preprune: preprune,
        ..Default::default()
    })
    .expect("a valid tree");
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
        Model::Bag(OnlineBaggingClassifier::new(cfg, tree.clone()).expect("a valid bag"))
    };
    let boost = |method| {
        let cfg = OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 10,
            method,
            seed,
            adwin_delta: drift.then_some(0.002),
            calibration,
            ..Default::default()
        };
        Model::Boost(OnlineBoostingClassifier::new(cfg, tree.clone()).expect("a valid boost"))
    };
    match wrapper {
        "single" => Model::Single(tree.clone()),
        "oza_bag" => bag(BaggingMethod::Oza, 1.0),
        "lev_bag" => bag(BaggingMethod::Leveraging(LeveragingRule::Bag), 6.0),
        "oza_boost" => boost(BoostingMethod::Oza),
        "bole" => boost(BoostingMethod::Bole),
        other => panic!("unknown wrapper {other:?}"),
    }
}

fn log_loss(mut m: Model, seed: u64) -> f64 {
    let mut rng = SplitMix64(618_001 + seed);
    let mut out = Step::default();
    let mut l = 0.0;
    for i in 0..2000 {
        let x: [f64; 4] = std::array::from_fn(|_| rng.next_u01() * 2.0 - 1.0);
        let mut y = usize::from(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0.0);
        if rng.next_u01() < 0.05 {
            y = 1 - y;
        }
        m.step(&x, y, &mut out);
        if i >= 500 {
            let p = out.pred[1 + y];
            let p = if p.is_finite() {
                p.clamp(1e-15, 1.0 - 1e-15)
            } else {
                0.5
            };
            l -= p.ln();
        }
    }
    l / 1500.0
}

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin is readable");
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        assert!(
            f.len() == 6 || f.len() == 7,
            "a line is `wrapper leaf preprune delta drift seeds [calibration]`: {line:?}"
        );
        let calibration = f.get(6).is_some_and(|c| *c == "1");
        let leaf = match f[1] {
            "mc" => LeafPrediction::MajorityClass,
            "nb" => LeafPrediction::NaiveBayes,
            "nba" => LeafPrediction::NaiveBayesAdaptive,
            other => panic!("unknown leaf {other:?}"),
        };
        let delta: f64 = f[3].parse().expect("delta is a number");
        let seeds: u64 = f[5].parse().expect("seeds is a count");
        let lls: Vec<String> = (0..seeds)
            .map(|s| {
                let m = build(f[0], leaf, f[2] == "1", delta, f[4] == "1", calibration, s);
                format!("{}", log_loss(m, s))
            })
            .collect();
        writeln!(out, "{}\t{}", f.join(" "), lls.join(" ")).expect("stdout is writable");
        out.flush().expect("stdout is writable");
    }
}
