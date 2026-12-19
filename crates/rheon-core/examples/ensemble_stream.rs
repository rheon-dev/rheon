//! A tree ensemble over a stream read from stdin, its pool calibrated and as
//! it is, for `tests/test_second_opinion_pool_calibration.py` to score on a
//! real stream.
//!
//! The first stdin line is `wrapper n_features n_classes seed`: `wrapper` one
//! of `oza_bag`, `lev_bag`, `oza_boost`, `adwin_boost`, `bole`; the members
//! are ten Hoeffding trees with the adaptive leaf, a grace period of 50 and
//! a split confidence of `1e-4`. Each later line is `y x_0 .. x_{F-1}`, the
//! class then the features, a row at unit weight. Two wrappers of the same
//! seed run side by side, one calibrating its pool and one not (their
//! members learn the same rows the same way, so their classes agree); each
//! row is predicted before it is learned. Each output line is the
//! uncalibrated pool's probabilities, then the calibrated ones, then the
//! first member's own read (`NaN` where a read is withheld), space
//! separated, in Rust's shortest form that reads back to the same double.

use std::io::{BufRead, Write};

use rheon_core::{
    BaggingMethod, BoostingMethod, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg,
    LeafPrediction, LeveragingRule, OnlineBaggingClassifier, OnlineBaggingClassifierCfg,
    OnlineBoostingClassifier, OnlineBoostingClassifierCfg, OnlineModel, Step,
};

enum Wrapper {
    Bag(OnlineBaggingClassifier<HoeffdingTreeClassifier>),
    Boost(OnlineBoostingClassifier<HoeffdingTreeClassifier>),
}

impl Wrapper {
    fn new(name: &str, nf: usize, nc: usize, seed: u64, calibration: bool) -> Self {
        let tree = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: nf,
            n_classes: nc,
            grace_period: 50.0,
            delta: 1e-4,
            leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
            ..Default::default()
        })
        .expect("a valid tree");
        let bag = |method, lambda_value| {
            let cfg = OnlineBaggingClassifierCfg {
                n_classes: nc,
                n_models: 10,
                method,
                lambda_value,
                seed,
                calibration,
                ..Default::default()
            };
            Self::Bag(OnlineBaggingClassifier::new(cfg, tree.clone()).expect("a valid bag"))
        };
        let boost = |method, adwin_delta| {
            let cfg = OnlineBoostingClassifierCfg {
                n_classes: nc,
                n_models: 10,
                method,
                seed,
                adwin_delta,
                calibration,
                ..Default::default()
            };
            Self::Boost(OnlineBoostingClassifier::new(cfg, tree.clone()).expect("a valid boost"))
        };
        match name {
            "oza_bag" => bag(BaggingMethod::Oza, 1.0),
            "lev_bag" => bag(BaggingMethod::Leveraging(LeveragingRule::Bag), 6.0),
            "oza_boost" => boost(BoostingMethod::Oza, Some(0.002)),
            "adwin_boost" => boost(BoostingMethod::Adwin, Some(0.002)),
            "bole" => boost(BoostingMethod::Bole, None),
            other => panic!("unknown wrapper {other:?}"),
        }
    }

    fn first(&self, x: &[f64]) -> Step {
        match self {
            Self::Bag(m) => OnlineModel::predict(&m.members()[0], x, 1.0),
            Self::Boost(m) => OnlineModel::predict(&m.members()[0], x, 1.0),
        }
    }

    fn step(&mut self, x: &[f64], y: usize, out: &mut Step) {
        let yy = [Some(y as f64)];
        match self {
            Self::Bag(m) => m.step_into(x, &yy, 1.0, 1.0, out),
            Self::Boost(m) => m.step_into(x, &yy, 1.0, 1.0, out),
        }
    }
}

fn main() {
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let head = lines
        .next()
        .expect("a header line")
        .expect("stdin is readable");
    let h: Vec<&str> = head.split_whitespace().collect();
    assert_eq!(
        h.len(),
        4,
        "the header is `wrapper n_features n_classes seed`"
    );
    let nf: usize = h[1].parse().expect("n_features is a count");
    let nc: usize = h[2].parse().expect("n_classes is a count");
    let seed: u64 = h[3].parse().expect("seed is a count");
    let mut raw = Wrapper::new(h[0], nf, nc, seed, false);
    let mut cal = Wrapper::new(h[0], nf, nc, seed, true);
    let (mut a, mut b) = (Step::default(), Step::default());
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in lines {
        let line = line.expect("stdin is readable");
        let f: Vec<f64> = line
            .split_whitespace()
            .map(|v| v.parse().expect("a number"))
            .collect();
        if f.is_empty() {
            continue;
        }
        let (y, x) = (f[0] as usize, &f[1..]);
        let first = raw.first(x);
        raw.step(x, y, &mut a);
        cal.step(x, y, &mut b);
        let mut v: Vec<String> = Vec::with_capacity(3 * nc);
        for p in [&a.pred[1..], &b.pred[1..]] {
            v.extend(p.iter().map(|x| format!("{x}")));
        }
        for c in 0..nc {
            v.push(format!(
                "{}",
                first.pred.get(1 + c).copied().unwrap_or(f64::NAN)
            ));
        }
        writeln!(out, "{}", v.join(" ")).expect("stdout is writable");
    }
}
