//! `sgt_regressor` and `sgt_classifier` have no unit of their own: a constant
//! factor on the weights changes nothing, a factor on the target or a shift of
//! it carries to the predictions, and none of them changes a split. Beside
//! them, what the units are made of: the schedule and the tests count Kish's
//! `n = W^2 / W2`, a split pays `gamma` in the leaf's gradient variance, the
//! root predicts its rows' mean, and a stream with nothing to find is not
//! split.

use rheon_core::{
    GradHessStats, OnlineModel, SgtClassifier, SgtClassifierCfg, SgtRegressor, SgtRegressorCfg,
};

const K: usize = 4;

/// Factors either side of 1, the powers of two among them exact in binary.
const FACTORS: [f64; 11] = [
    1.0 / 1_048_576.0,
    1e-6,
    1e-3,
    0.1,
    1.0 / 3.0,
    0.25,
    3.0,
    10.0,
    1e3,
    1e6,
    1_048_576.0,
];

struct Rng(u64);

impl Rng {
    fn u01(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut t = self.0;
        t = (t ^ (t >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        t = (t ^ (t >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t ^= t >> 31;
        ((t >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let r = (-2.0 * self.u01().ln()).sqrt();
        r * (2.0 * std::f64::consts::PI * self.u01()).cos()
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Weights {
    Unit,
    /// Fractional, some near 0.
    Exponential,
    /// `exp(1.5 Z)`: a tenth of the rows carries most of the weight.
    HeavyTailed,
}

const WEIGHTS: [Weights; 3] = [Weights::Unit, Weights::Exponential, Weights::HeavyTailed];

struct Row {
    x: [f64; K],
    /// Three regions of a constant level and a slope, with noise of sd 0.5.
    y: f64,
    /// The labels of two and of three classes the same regions make likely.
    c2: f64,
    c3: f64,
    w: f64,
}

fn rows(seed: u64, n: usize, weights: Weights) -> Vec<Row> {
    let mut r = Rng(seed);
    (0..n)
        .map(|i| {
            let x = [r.normal(), r.normal(), r.normal(), r.normal()];
            let level = if x[0] < -0.5 {
                2.0
            } else if x[1] > 0.3 {
                -1.5
            } else {
                0.5
            };
            let f = level + 0.5 * x[2];
            let y = f + 0.5 * r.normal();
            let c2 = f64::from(r.u01() < 1.0 / (1.0 + (-2.0 * f).exp()));
            let c3 = if r.u01() < 0.1 {
                (r.u01() * 3.0).floor()
            } else if level > 1.0 {
                0.0
            } else if level < 0.0 {
                1.0
            } else {
                2.0
            };
            // The stream's first row teaches nothing.
            let w = if i == 0 {
                0.0
            } else {
                match weights {
                    Weights::Unit => 1.0,
                    Weights::Exponential => -r.u01().ln(),
                    Weights::HeavyTailed => (1.5 * r.normal()).exp(),
                }
            };
            Row { x, y, c2, c3, w }
        })
        .collect()
}

fn reg_cfg() -> SgtRegressorCfg {
    SgtRegressorCfg {
        n_features: K,
        ..Default::default()
    }
}

/// Every served prediction, and the splits and steps taken.
fn fit_reg(
    cfg: SgtRegressorCfg,
    rows: &[Row],
    c: f64,
    y: impl Fn(f64) -> f64,
) -> (Vec<f64>, u64, u64) {
    let mut m = SgtRegressor::new(cfg).unwrap();
    let p = rows
        .iter()
        .map(|r| m.step(&r.x, &[Some(y(r.y))], 1.0, r.w * c).pred[0])
        .collect();
    assert!(m.sound());
    (p, m.n_splits(), m.n_node_updates())
}

fn fit_clf(cfg: SgtClassifierCfg, rows: &[Row], c: f64) -> (Vec<f64>, u64, u64) {
    let mut m = SgtClassifier::new(cfg).unwrap();
    let mut p = Vec::new();
    for r in rows {
        let label = if m.cfg().n_classes == 2 { r.c2 } else { r.c3 };
        p.extend_from_slice(&m.step(&r.x, &[Some(label)], 1.0, r.w * c).pred);
    }
    assert!(m.sound());
    (p, m.n_splits(), m.n_node_updates())
}

/// `got` is `want`: to the bit where the factor is a power of two, within
/// `tol` where it rounds.
fn same(want: &[f64], got: &[f64], exact: bool, tol: f64, what: &str) {
    assert_eq!(want.len(), got.len());
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        if a.is_nan() || b.is_nan() {
            assert_eq!(a.is_nan(), b.is_nan(), "{what}, value {i}: {a} against {b}");
        } else if exact {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}, value {i}: {a} against {b}"
            );
        } else {
            assert!((a - b).abs() <= tol, "{what}, value {i}: {a} against {b}");
        }
    }
}

fn is_pow2(c: f64) -> bool {
    c.log2().fract() == 0.0
}

#[test]
fn a_constant_factor_on_the_weights_changes_nothing() {
    for weights in WEIGHTS {
        let rows = rows(903, 4_000, weights);
        for radius in [None, Some(0.25)] {
            let cfg = || SgtRegressorCfg {
                radius,
                ..reg_cfg()
            };
            let one = fit_reg(cfg(), &rows, 1.0, |y| y);
            assert!(one.1 > 0, "{weights:?}: the tree never split");
            for c in FACTORS {
                let what = format!("regressor, {weights:?}, radius {radius:?}, weights times {c}");
                let got = fit_reg(cfg(), &rows, c, |y| y);
                assert_eq!((got.1, got.2), (one.1, one.2), "{what}");
                same(&one.0, &got.0, is_pow2(c), 1e-14, &what);
            }
        }
        for n_classes in [2, 3] {
            let cfg = || SgtClassifierCfg {
                n_features: K,
                n_classes,
                ..Default::default()
            };
            let one = fit_clf(cfg(), &rows, 1.0);
            assert!(one.1 > 0, "{weights:?}: no tree split");
            for c in FACTORS {
                let what = format!("{n_classes} classes, {weights:?}, weights times {c}");
                let got = fit_clf(cfg(), &rows, c);
                assert_eq!((got.1, got.2), (one.1, one.2), "{what}");
                same(&one.0, &got.0, is_pow2(c), 1e-14, &what);
            }
        }
    }
}

#[test]
fn a_factor_on_the_target_carries_to_the_predictions() {
    let rows = rows(904, 4_000, Weights::Exponential);
    for (gamma, lambda_value) in [(1.0, 0.1), (0.0, 0.1), (20.0, 0.1), (1.0, 2.0)] {
        for init_pred in [None, Some(0.7)] {
            let cfg = |c: f64| SgtRegressorCfg {
                gamma,
                lambda_value,
                init_pred: init_pred.map(|v| v * c),
                ..reg_cfg()
            };
            let one = fit_reg(cfg(1.0), &rows, 1.0, |y| y);
            assert!(one.1 > 0, "gamma {gamma}: the tree never split");
            for c in FACTORS {
                let what = format!("gamma {gamma}, init {init_pred:?}, target times {c}");
                let got = fit_reg(cfg(c), &rows, 1.0, |y| y * c);
                assert_eq!((got.1, got.2), (one.1, one.2), "{what}");
                let back: Vec<f64> = got.0.iter().map(|p| p / c).collect();
                same(&one.0, &back, is_pow2(c), 1e-14, &what);
            }
        }
    }
}

#[test]
fn a_shift_of_the_target_shifts_the_predictions() {
    for weights in WEIGHTS {
        let rows = rows(905, 4_000, weights);
        let one = fit_reg(reg_cfg(), &rows, 1.0, |y| y);
        assert!(one.1 > 0, "{weights:?}: the tree never split");
        for a in [1.0, -3.7, 1024.0, -1e4, 1e6] {
            let what = format!("{weights:?}, target plus {a}");
            let got = fit_reg(reg_cfg(), &rows, 1.0, |y| y + a);
            assert_eq!((got.1, got.2), (one.1, one.2), "{what}");
            let back: Vec<f64> = got.0.iter().map(|p| p - a).collect();
            // `y + a` is itself rounded, to half an ulp of `a`; the largest
            // error measured is about 2 ulps of it.
            let tol = 1e-14 + 8.0 * f64::EPSILON * a.abs();
            same(&one.0, &back, false, tol, &what);
        }
    }
}

#[test]
fn the_root_predicts_its_rows_weighted_mean_until_it_splits() {
    let rows = rows(906, 600, Weights::Exponential);
    // A grace period the stream never reaches: the root is never split.
    let cfg = SgtRegressorCfg {
        grace_period: 1e9,
        ..reg_cfg()
    };
    let (served, splits, _) = fit_reg(cfg.clone(), &rows, 1.0, |y| 50.0 + y);
    assert_eq!(splits, 0);
    let (mut w, mut wy) = (0.0, 0.0);
    for (i, (r, p)) in rows.iter().zip(&served).enumerate() {
        if w > 0.0 {
            assert!(
                (p - wy / w).abs() < 1e-12,
                "row {i}: {p} against {}",
                wy / w
            );
        } else {
            assert!(
                p.is_nan(),
                "row {i}: nothing is learned yet, but it served {p}"
            );
        }
        w += r.w;
        wy += r.w * (50.0 + r.y);
    }
    // A start that is given is served as it is.
    let given = SgtRegressorCfg {
        init_pred: Some(2.5),
        ..cfg
    };
    let (served, ..) = fit_reg(given, &rows, 1.0, |y| 50.0 + y);
    assert!(served.iter().skip(2).all(|&p| p == 2.5));
}

/// Rows of a noiseless step at 0 with weights 1 and 3 in turn, which count
/// `n = W^2 / W2 = 0.8` of a row each.
fn weighted_step(n: usize, c: f64) -> u64 {
    let mut m = SgtRegressor::new(SgtRegressorCfg {
        n_features: 1,
        grace_period: 40.0,
        delta: 0.01,
        ..Default::default()
    })
    .unwrap();
    for i in 0..n {
        // Each side takes both weights equally often.
        let x = if (i / 2) % 2 == 0 { -1.0 } else { 1.0 };
        let x = x * (1.0 + (i % 7) as f64);
        let w = if i % 2 == 0 { 1.0 } else { 3.0 };
        m.step(&[x], &[Some(x.signum())], 1.0, w * c);
    }
    m.n_splits()
}

#[test]
fn the_grace_period_counts_kishs_rows() {
    // 40 effective rows are 50 rows: their weights sum to 100, and to 1e-4 or
    // 1e8 under a factor.
    for c in [1e-6, 0.1, 1.0, 1e6] {
        assert_eq!(weighted_step(49, c), 0, "weights times {c}");
        assert_eq!(weighted_step(50, c), 1, "weights times {c}");
    }
}

/// A feature of two values and a target whose mean differs by `2 a` between
/// them, with noise of +-1 about each: `n` rows, all four pairs equally often.
fn two_cells(n: usize, a: f64, c: f64, cfg: &SgtRegressorCfg) -> u64 {
    let mut m = SgtRegressor::new(SgtRegressorCfg {
        grace_period: n as f64,
        ..cfg.clone()
    })
    .unwrap();
    for i in 0..n {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let noise = if (i / 2) % 2 == 0 { -1.0 } else { 1.0 };
        m.step(&[side], &[Some(c * (3.0 + a * side + noise))], 1.0, 1.0);
    }
    m.n_splits()
}

#[test]
fn a_split_pays_gamma_in_the_leafs_variance() {
    // With lambda 0 the sides' steps are +-a, so a row's loss falls by
    // a^2 / 2, and the leaf's variance is (1 + a^2) n / (n - 1): the split
    // pays its way where a^2 / 2 > (2 gamma / n) (1 + a^2) n / (n - 1).
    let (n, a) = (400usize, 0.8);
    let at = a * a * (n as f64 - 1.0) / (4.0 * (1.0 + a * a));
    for c in [1e-3, 1.0, 1e3] {
        for (gamma, splits) in [(at * (1.0 - 1e-9), 1), (at * (1.0 + 1e-9), 0)] {
            let cfg = SgtRegressorCfg {
                n_features: 1,
                lambda_value: 0.0,
                gamma,
                delta: 0.5,
                ..Default::default()
            };
            assert_eq!(
                two_cells(n, a, c, &cfg),
                splits,
                "gamma {gamma}, target times {c}"
            );
        }
    }
}

#[test]
fn a_split_is_tested_at_delta_over_the_cuts_scored() {
    // One feature of two values has one cut, its sides alike in number and in
    // noise. Its slope's mean is -a^2 and its variance over the rows a^2
    // (noise), so F = (n - 1) a^2 on n - 1; as two samples of one law,
    // F = (n - 2) a^2 on n - 2, whose p is the larger by a little.
    let (n, a) = (400usize, 0.2);
    let of = |df: f64| rheon_core::special::f_sf(df * a * a, 1.0, df);
    let p = of(n as f64 - 2.0);
    assert!(p > of(n as f64 - 1.0));
    assert!(p > 1e-6 && p < 1e-3, "{p}");
    let cfg = |n_features: usize, delta: f64| SgtRegressorCfg {
        n_features,
        lambda_value: 0.0,
        gamma: 0.0,
        delta,
        ..Default::default()
    };
    assert_eq!(two_cells(n, a, 1.0, &cfg(1, p * (1.0 - 1e-9))), 0);
    assert_eq!(two_cells(n, a, 1.0, &cfg(1, p * (1.0 + 1e-9))), 1);
    // A second feature of two values adds a second cut.
    let with_two = |delta: f64| {
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            grace_period: n as f64,
            ..cfg(2, delta)
        })
        .unwrap();
        for i in 0..n {
            let side = if i % 2 == 0 { -1.0 } else { 1.0 };
            let noise = if (i / 2) % 2 == 0 { -1.0 } else { 1.0 };
            let other = if (i / 4) % 2 == 0 { -1.0 } else { 1.0 };
            m.step(&[other, side], &[Some(a * side + noise)], 1.0, 1.0);
        }
        m.n_splits()
    };
    assert_eq!(with_two(2.0 * p * (1.0 - 1e-9)), 0);
    assert_eq!(with_two(2.0 * p * (1.0 + 1e-9)), 1);
}

#[test]
fn a_stream_with_nothing_to_find_is_not_split() {
    // At the default level and at 1%. The mean 0.2, 5 or 30% is there to be
    // found by the leaf's own step, and no cut is any better.
    for delta in [1e-7, 0.01] {
        for (what, weigh) in [
            ("unit", None),
            // Heavier rows on one side of a cut: its mean counts fewer rows
            // than its weight's share of the leaf's.
            ("heavy above 2", Some((2.0, 10.0))),
            ("heavy above 2.5", Some((2.5, 10.0))),
        ] {
            let (mut reg, mut clf) = (0, 0);
            for seed in 0..10 {
                let mut r = Rng(7_000 + seed);
                let mut mr = SgtRegressor::new(SgtRegressorCfg {
                    n_targets: 2,
                    delta,
                    ..reg_cfg()
                })
                .unwrap();
                let mut mc = SgtClassifier::new(SgtClassifierCfg {
                    n_features: K,
                    delta,
                    ..Default::default()
                })
                .unwrap();
                for _ in 0..6_000 {
                    let x = [r.normal(), r.normal(), r.normal(), r.normal()];
                    let w = match weigh {
                        Some((above, w)) if x[0] > above => w,
                        _ => 1.0,
                    };
                    let y = [Some(0.2 + r.normal()), Some(5.0 + r.normal())];
                    mr.step(&x, &y, 1.0, w);
                    mc.step(&x, &[Some(f64::from(r.u01() < 0.3))], 1.0, w);
                }
                reg += mr.n_splits();
                clf += mc.n_splits();
            }
            // 20 targets and 10 labels, 30 attempts each, on rows that
            // accumulate: at 1% a split or two is chance.
            let most = if delta < 1e-3 { 0 } else { 2 };
            assert!(
                reg <= most,
                "regressor, {what}, delta {delta}: {reg} splits"
            );
            assert!(
                clf <= most,
                "classifier, {what}, delta {delta}: {clf} splits"
            );
        }
    }
}

/// Splits of ten runs of 20,000 rows of `K` features that tell nothing of
/// the target, at `delta` 1e-5: a chance split in about 100 such sets.
fn splits_on_nothing(classes: Option<usize>, target: impl Fn(&mut Rng, &[f64; K]) -> f64) -> u64 {
    let mut splits = 0;
    for seed in 0..10 {
        let mut r = Rng(9_000 + seed);
        let mut reg = SgtRegressor::new(SgtRegressorCfg {
            delta: 1e-5,
            ..reg_cfg()
        })
        .unwrap();
        let mut clf = SgtClassifier::new(SgtClassifierCfg {
            n_features: K,
            n_classes: classes.unwrap_or(2),
            delta: 1e-5,
            ..Default::default()
        })
        .unwrap();
        for _ in 0..20_000 {
            let x = [r.normal(), r.normal(), r.normal(), r.normal()];
            let y = [Some(target(&mut r, &x))];
            if classes.is_some() {
                clf.step(&x, &y, 1.0, 1.0);
            } else {
                reg.step(&x, &y, 1.0, 1.0);
            }
        }
        splits += clf.n_splits() + reg.n_splits();
    }
    splits
}

// Few rows on a side of a cut are often all of the common value. By their own
// scatter they are certain; by the other side's they are chance.
#[test]
fn a_rare_value_alone_does_not_split() {
    let rare = |r: &mut Rng, _: &[f64; K]| f64::from(r.u01() < 0.1);
    assert_eq!(splits_on_nothing(None, rare), 0, "a 0/1 target");
    assert_eq!(splits_on_nothing(Some(2), rare), 0, "two classes");
}

#[test]
fn a_rare_class_alone_does_not_split_a_softmax() {
    let three = |r: &mut Rng, _: &[f64; K]| {
        let u = r.u01();
        f64::from(u < 0.2) + f64::from(u < 0.1)
    };
    assert_eq!(splits_on_nothing(Some(3), three), 0);
}

#[test]
fn a_noisier_side_alone_does_not_split() {
    // The scatter of all the rows understates that of the 7% above 1.5.
    let noisier = |r: &mut Rng, x: &[f64; K]| r.normal() * if x[0] > 1.5 { 3.0 } else { 1.0 };
    assert_eq!(splits_on_nothing(None, noisier), 0);
}

#[test]
fn a_tie_between_features_does_not_turn_on_the_weights_unit() {
    // Two features cut the first rows alike, their sides swapped, and part
    // later, so which of them the root split on shows in the predictions. The
    // two cuts' losses are the same sums in another order: some seeds' round
    // apart, one way at one factor and the other way at another.
    let fit = |seed: u64, c: f64| {
        let mut r = Rng(seed);
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            n_features: 2,
            ..Default::default()
        })
        .unwrap();
        let mut p = Vec::new();
        for i in 0..1_000 {
            let a = f64::from(r.u01() < 0.5);
            let b = if i < 400 { 1.0 - a } else { a };
            let y = 2.0 * a + 0.3 * r.normal();
            p.push(m.step(&[b, a], &[Some(y)], 1.0, c * (0.5 + r.u01())).pred[0]);
        }
        assert!(m.n_splits() > 0);
        p
    };
    for seed in 0..20 {
        let one = fit(seed, 1.0);
        for c in FACTORS {
            same(
                &one,
                &fit(seed, c),
                is_pow2(c),
                1e-14,
                &format!("seed {seed}, weights times {c}"),
            );
        }
    }
}

#[test]
fn degenerate_streams_are_served_finite_values() {
    let n = 3_000;
    let mut r = Rng(11);
    let x: Vec<[f64; K]> = (0..n)
        .map(|_| [r.normal(), r.normal(), r.normal(), 1.0])
        .collect();
    let noise: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    type Stream<'a> = Box<dyn Fn(usize) -> (f64, f64) + 'a>;
    let streams: Vec<(&str, Stream)> = vec![
        ("constant target", Box::new(|i| (0.1, 0.1 + noise[i].abs()))),
        ("constant target 0", Box::new(|_| (0.0, 1.0))),
        ("tiny weights", Box::new(|i| (noise[i], 1e-100))),
        ("largest weights", Box::new(|i| (noise[i], 1e100))),
        // Every row outweighs all before it: never two effective rows.
        (
            "weights that double",
            Box::new(|i| (noise[i], 2f64.powi((i % 600) as i32 - 300))),
        ),
        (
            "largest targets",
            Box::new(|i| (1e100 * noise[i].clamp(-1.0, 1.0), 1.0)),
        ),
        ("least targets", Box::new(|i| (1e-150 * noise[i], 1.0))),
        (
            "a scale that grows",
            Box::new(|i| (noise[i] * 10f64.powi((i / 300) as i32), 1.0)),
        ),
        (
            "a scale that falls",
            Box::new(|i| (noise[i] * 10f64.powi(-((i / 300) as i32)), 1.0)),
        ),
    ];
    for (what, row) in streams {
        for (gamma, init_pred) in [(1.0, None), (0.0, None), (0.0, Some(1.0))] {
            let mut m = SgtRegressor::new(SgtRegressorCfg {
                gamma,
                init_pred,
                grace_period: 20.0,
                ..reg_cfg()
            })
            .unwrap();
            m.step(&x[0], &[Some(5.0)], 1.0, 0.0);
            for (i, x) in x.iter().enumerate() {
                let (y, w) = row(i);
                let p = m.step(x, &[Some(y)], 1.0, w).pred[0];
                assert!(p.is_finite() || i == 0, "{what}, row {i}: {p}");
            }
            assert!(m.sound(), "{what}");
            if what.starts_with("constant") {
                assert_eq!(m.n_splits(), 0, "{what}, gamma {gamma}");
                let (y, _) = row(0);
                let p = m.predict(&x[0], 1.0).pred[0];
                assert!((p - y).abs() < 1e-12, "{what}, init {init_pred:?}: {p}");
            }
        }
    }
}

#[test]
fn one_effective_row_is_no_test() {
    let of = |rows: &[(f64, f64)]| {
        let mut s = GradHessStats::default();
        for &(g, w) in rows {
            s.update(g, 1.0, w);
        }
        s
    };
    // One row, whatever its weight, leaves a mean no variance to be held to.
    for w in [1e-6, 1.0, 1e6] {
        assert!(GradHessStats::slope_f(&[(of(&[(2.0, w)]), -1.0)], 0.0).is_none());
        let two = of(&[(2.0, w), (3.0, w)]);
        let (mean, f) = GradHessStats::slope_f(&[(two, -2.5)], 0.0).unwrap();
        // Means 2.5, variance 0.5: t = 2.5 / sqrt(0.5 / 2) = 5.
        assert!(
            (mean + 6.25).abs() < 1e-12 && (f - 25.0).abs() < 1e-10,
            "{mean} {f}"
        );
    }
    // Two rows alike: the slope does not vary, and F says so.
    let alike = of(&[(2.0, 0.3), (2.0, 0.3)]);
    let (_, f) = GradHessStats::slope_f(&[(alike, -2.0)], 0.0).unwrap();
    assert!(f.is_infinite());
}

#[test]
fn a_cut_keeps_its_rows_through_the_leafs_own_step() {
    // Two values of a feature with rates 10% and 35%, in the same pattern every
    // 40 rows. At 200 rows the rate of the whole is far from the start's 1/2
    // and the leaf steps; the cut, short of its level there, passes at 400 on
    // all 400 rows. On the last 200 alone it would not.
    let mut m = SgtClassifier::new(SgtClassifierCfg {
        n_features: 1,
        grace_period: 200.0,
        ..Default::default()
    })
    .unwrap();
    for i in 0..400 {
        assert_eq!(m.n_splits(), 0, "row {i}");
        assert_eq!(m.n_node_updates(), u64::from(i >= 200), "row {i}");
        let (side, k) = (i % 2, (i / 2) % 20);
        let ones = if side == 0 { k % 10 == 3 } else { k % 20 < 7 };
        let x = [f64::from(side)];
        m.step(&x, &[Some(f64::from(u8::from(ones)))], 1.0, 1.0);
    }
    assert_eq!((m.n_splits(), m.n_node_updates()), (1, 1));
    // The leaf stepped from a logit of 0 on the first 200 rows' rate, 45 ones in
    // 200; each side steps from there, on its own rate read at the new value.
    let p = |f: f64| 1.0 / (1.0 + (-f).exp());
    let v = -(0.5 - 0.225) / (0.25 + 0.1);
    for (x, rate) in [(0.0, 0.1), (1.0, 0.35)] {
        let want = p(v - (p(v) - rate) / (p(v) * (1.0 - p(v)) + 0.1));
        let got = m.predict(&[x], 1.0).pred[2];
        assert!((got - want).abs() < 1e-12, "{x}: {got} {want}");
    }
}

/// Root mean squared distance to the truth over the second half, whose first
/// row the law changes at.
fn after_a_change(truth: impl Fn(&[f64; K], bool) -> f64) -> f64 {
    let n = 20_000;
    let mut total = 0.0;
    for seed in 0..4 {
        let mut r = Rng(40 + seed);
        let mut m = SgtRegressor::new(reg_cfg()).unwrap();
        let mut s = 0.0;
        for i in 0..n {
            let x = [r.normal(), r.normal(), r.normal(), r.normal()];
            let f = truth(&x, i >= n / 2);
            let p = m.step(&x, &[Some(f + 0.5 * r.normal())], 1.0, 1.0).pred[0];
            if i >= n / 2 {
                s += (p - f).powi(2);
            }
        }
        total += (s / (n / 2) as f64).sqrt() / 4.0;
    }
    total
}

fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else { -1.0 }
}

#[test]
fn a_leaf_that_steps_starts_its_own_statistics_again() {
    // The one split's sides swap and the level rises by 2: each leaf must
    // follow by steps. A leaf that kept its old rows, moved to its new value,
    // would hold ten thousand of them against the change, at 2.0.
    let e = after_a_change(|x, late| if late { 2.0 - sign(x[0]) } else { sign(x[0]) });
    assert!(e < 1.0, "{e}");
}

#[test]
fn a_leaf_whose_rows_changed_starts_its_bins_again() {
    // The structure moves to another feature. Bins that kept the old law's
    // rows would weigh them against every cut of the new one, at 0.91.
    let e = after_a_change(|x, late| if late { 2.0 + sign(x[1]) } else { sign(x[0]) });
    assert!(e < 0.8, "{e}");
}

#[test]
fn the_test_holds_its_level_whatever_a_weight_says_of_the_noise() {
    // 400 rows with nothing to find, tested as one leaf and as two sides of a
    // cut. A row's noise has variance `w^e`: heavier rows noisier (1), apart
    // (0), or a weight that is a precision (-1).
    let runs = 4_000;
    for (what, e) in [("noisier", 1.0), ("apart", 0.0), ("a precision", -1.0)] {
        for (law, heavy) in [("exp(Z)", false), ("1 or 10", true)] {
            let mut r = Rng(77);
            let mut rejected = [0usize; 2];
            for _ in 0..runs {
                let mut side = [GradHessStats::default(); 2];
                for i in 0..400 {
                    let w = match heavy {
                        true => [1.0, 10.0][usize::from(r.u01() < 0.1)],
                        false => r.normal().exp(),
                    };
                    side[usize::from(i % 4 == 0)].update(r.normal() * w.powf(e / 2.0), 1.0, w);
                }
                let all = side[0].merge(side[1]);
                let n = all.kish_n();
                for (k, sides) in [
                    vec![(all, 1.0)],
                    // Along one direction on both sides, a mean of 0 in truth.
                    vec![(side[0], 1.0), (side[1], 1.0)],
                ]
                .iter()
                .enumerate()
                {
                    let (_, f) = GradHessStats::slope_f(sides, 0.0).unwrap();
                    rejected[k] += usize::from(rheon_core::special::f_sf(f, 1.0, n - 1.0) < 0.05);
                }
            }
            for (k, r) in rejected.iter().enumerate() {
                let rate = *r as f64 / runs as f64;
                assert!(
                    (0.035..0.068).contains(&rate),
                    "{what}, {law}, {} sides: {rate}",
                    k + 1
                );
            }
        }
    }
}
