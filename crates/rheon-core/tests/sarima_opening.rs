//! When `sarima` first predicts with features, and that it goes on doing so
//! (PLAN 1133): it holds what a one-step prediction reads of the level its
//! features carry, and of each coefficient, to `max_se` (0.1). At an
//! autoregression of 0.8 a prediction reads a fifth of the level; holding
//! the level itself took a column of ones to row 2,775, and at 0.95 past
//! any row the default memory holds. `sarima_split.rs` holds what must stay
//! withheld.

use rheon_core::{Decay, OnlineModel, Sarima, SarimaCfg, SarimaEstimate, Step};

const NONE: f64 = f64::INFINITY;

/// Standard normals from a linear congruential stream.
#[derive(Clone)]
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A model's orders, `(p, d, q)` and `(P, D, Q, s)`.
type Orders = ([usize; 3], [usize; 4]);

const AR: Orders = ([1, 0, 0], [0; 4]);

fn model((order, seasonal_order): Orders, targets: usize, k: usize, h: f64, max_se: f64) -> Sarima {
    Sarima::new(SarimaCfg {
        n_targets: targets,
        n_features: k,
        order,
        seasonal_order,
        params: vec![],
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: None,
        estimate: Some(SarimaEstimate {
            max_se,
            ..SarimaEstimate::default()
        }),
        decay: Decay::Halflife(h),
    })
    .expect("a valid configuration")
}

/// The rows of a case: its features, row by row.
type Rows = Vec<Vec<f64>>;

fn made(n: usize, seed: u64, mut row: impl FnMut(usize, &mut Normals) -> Vec<f64>) -> Rows {
    let mut r = Normals(seed);
    (0..n).map(|t| row(t, &mut r)).collect()
}

/// An AR(1) of `phi`, `n` values.
fn errors(n: usize, phi: f64, seed: u64) -> Vec<f64> {
    let (mut r, mut u) = (Normals(1_000 + seed), 0.0);
    (0..n)
        .map(|_| {
            u = phi * u + r.next();
            u
        })
        .collect()
}

/// `errors` about half the features' sum.
fn about(x: &Rows, phi: f64, seed: u64) -> Vec<f64> {
    let u = errors(x.len(), phi, seed);
    let half = |r: &Vec<f64>| 0.5 * r.iter().sum::<f64>();
    x.iter().zip(u).map(|(r, u)| half(r) + u).collect()
}

/// Which rows are predicted.
fn served(m: &mut Sarima, ys: &[f64], x: &Rows) -> Vec<bool> {
    let mut out = Step::default();
    ys.iter()
        .zip(x)
        .map(|(y, x)| {
            m.step_into(x, &[Some(*y)], 1.0, 1.0, &mut out);
            out.pred[0].is_finite()
        })
        .collect()
}

fn opens(orders: Orders, ys: &[f64], x: &Rows) -> Option<usize> {
    let mut m = model(orders, 1, x[0].len(), NONE, 0.1);
    served(&mut m, ys, x).iter().position(|s| *s)
}

/// An AR(1) of 0.99 of variance 1.
fn slow(n: usize, seed: u64) -> Rows {
    let mut v = 0.0;
    made(n, seed, |_, r| {
        v = 0.99 * v + (1.0 - 0.99f64 * 0.99).sqrt() * r.next();
        vec![v]
    })
}

/// A start with a level opens a try or two past 100 rows, the tries each
/// half as many rows again: a column of ones, alone and beside a feature
/// (2,775 rows and 2,397 when the level itself was held), indicators that
/// sum to 1 (710), a feature with a mean. A feature of mean 0 opens by row
/// 108, as it did.
#[test]
fn a_start_opens_once_a_prediction_is_known_to_max_se() {
    for seed in 1..=4 {
        let n = 800;
        let two = made(n, seed, |_, r| {
            let on = f64::from(u8::from(r.uniform() < 0.5));
            vec![on, 1.0 - on]
        });
        for (what, x, most) in [
            ("ones", made(n, seed, |_, _| vec![1.0]), 163),
            ("ones and v", made(n, seed, |_, r| vec![1.0, r.next()]), 316),
            ("two indicators", two, 316),
            (
                "1 + 0.1 v",
                made(n, seed, |_, r| vec![1.0 + 0.1 * r.next()]),
                163,
            ),
            ("a slow feature", slow(n, seed), 163),
            ("v", made(n, seed, |_, r| vec![r.next()]), 109),
        ] {
            let at = opens(AR, &about(&x, 0.8, seed), &x);
            assert!(at.is_some_and(|at| at <= most), "{what}, {seed}: {at:?}");
        }
        let ones = made(n, seed, |_, _| vec![1.0]);
        let at = opens(AR, &about(&ones, 0.95, seed), &ones);
        assert!(at.is_some_and(|at| at < 400), "0.95, {seed}: {at:?}");
    }
}

/// The level's reading does not turn on a feature's spread: from nothing to
/// one part in 1,000 a constant and what jitters about one open on one row.
#[test]
fn a_constant_and_a_jittered_one_open_on_one_row() {
    for seed in 1..=3 {
        let at = |by: f64| {
            let x = made(500, seed, |_, r| vec![0.1 * (1.0 + by * r.next())]);
            opens(AR, &about(&x, 0.8, seed), &x)
        };
        let one = at(0.0);
        assert!(one.is_some());
        for by in [1e-15, 1e-9, 1e-7, 1e-5, 1e-3] {
            assert_eq!(at(by), one, "seed {seed}, a spread of {by}");
        }
    }
}

/// A trend under `d = 1` steps by a constant, but for the rounding of its
/// values: however large they are, alone and beside a feature, with and
/// without a decay, the rows predicted are those of `t`.
#[test]
fn a_trends_step_is_read_alike_at_any_values() {
    let orders = ([1, 1, 0], [0; 4]);
    let n = 3_000;
    let mut sum = 0.0;
    let ys: Vec<f64> = errors(n, 0.5, 7)
        .iter()
        .map(|u| {
            sum += 0.2 + u;
            sum
        })
        .collect();
    for beside in [false, true] {
        for h in [NONE, 60.0, 1_500.0] {
            let at = |by: f64, from: f64| {
                let mut walk = 0.0;
                let x = made(n, 9, |t, r| {
                    walk += 0.5 + r.next();
                    let trend = by * (from + t as f64);
                    if beside {
                        vec![trend, walk]
                    } else {
                        vec![trend]
                    }
                });
                served(&mut model(orders, 1, x[0].len(), h, 0.1), &ys, &x)
            };
            let one = at(1.0, 0.0);
            assert!(one[n - 1], "beside {beside}, half-life {h}");
            for (by, from) in [(0.1, 5e4), (0.1, 1e9), (1.0 / 86_400.0, 1.7e9)] {
                assert!(at(by, from) == one, "beside {beside}, {h}, from {from}");
            }
        }
    }
}

/// Under half-lives of 60 to 3,000 rows a start opens, and past ten
/// half-lives of the shortest its predictions do not turn off again: the
/// level's reading holds today's parameters against older gradients, and
/// without its bound a constant at 60 turned 69 times in 12,000 rows.
#[test]
fn predictions_stay_on_under_a_half_life() {
    let n = 4_000;
    for h in [60.0, 100.0, 300.0, 3_000.0] {
        for (what, x) in [
            ("ones", made(n, 3, |_, _| vec![1.0])),
            ("1 + 0.5 v", made(n, 3, |_, r| vec![1.0 + 0.5 * r.next()])),
            ("v", made(n, 3, |_, r| vec![r.next()])),
            (
                "two indicators",
                made(n, 3, |_, r| {
                    let on = f64::from(u8::from(r.uniform() < 0.5));
                    vec![on, 1.0 - on]
                }),
            ),
        ] {
            let on = served(
                &mut model(AR, 1, x[0].len(), h, 0.1),
                &about(&x, 0.8, 3),
                &x,
            );
            let off = on[600..].iter().filter(|s| !**s).count();
            assert_eq!(off, 0, "{what}, a half-life of {h}");
        }
    }
}

/// A slow feature of mean 0 under short half-lives: read at its whole error
/// it was served on 48% of rows at 60 and 61% at 300, on and off.
#[test]
fn a_slow_feature_is_served_under_a_half_life() {
    for h in [60.0, 300.0] {
        for seed in 1..=3 {
            let x = slow(6_000, seed);
            let on = served(&mut model(AR, 1, 1, h, 0.1), &about(&x, 0.8, seed), &x);
            let share = on[600..].iter().filter(|s| **s).count() as f64 / 5_400.0;
            assert!(share > 0.99, "half-life {h}, seed {seed}: {share}");
        }
    }
}

/// Kish's count tends to about 2.9 half-lives, 87 rows at 30: a constant's
/// part of a prediction is then known to 0.107 innovations, never to 0.1,
/// and at a `max_se` of 0.12 it is served.
#[test]
fn the_shortest_half_life_is_the_one_max_se_allows() {
    let x = made(3_000, 5, |_, _| vec![1.0]);
    let ys = about(&x, 0.5, 5);
    let on = |max_se: f64| served(&mut model(AR, 1, 1, 30.0, max_se), &ys, &x);
    assert!(on(0.1).iter().all(|s| !s));
    let served = on(0.12)[300..].iter().filter(|s| **s).count();
    assert!(served > 2_500, "{served}");
}

/// Each target opens and predicts as it does alone.
#[test]
fn each_target_is_held_on_its_own() {
    let n = 600;
    let x = made(n, 4, |_, r| vec![1.0 + 0.1 * r.next()]);
    let ys = [about(&x, 0.8, 1), about(&x, -0.3, 2)];
    let run = |of: &[usize]| {
        let mut m = model(AR, of.len(), 1, NONE, 0.1);
        let mut out = Step::default();
        let mut preds = vec![Vec::new(); of.len()];
        for (t, x) in x.iter().enumerate() {
            let y: Vec<_> = of.iter().map(|&j| Some(ys[j][t])).collect();
            m.step_into(x, &y, 1.0, 1.0, &mut out);
            for (p, v) in preds.iter_mut().zip(&out.pred) {
                p.push(v.to_bits());
            }
        }
        preds
    };
    let both = run(&[0, 1]);
    assert_eq!(both[0], run(&[0])[0]);
    assert_eq!(both[1], run(&[1])[0]);
    assert!(both.iter().all(|p| f64::from_bits(p[n - 1]).is_finite()));
}

/// `y` whose differences `(1 - B)^d (1 - B^4)^D` are `w`.
fn summed(mut w: Vec<f64>, d: usize, seasonal_d: usize) -> Vec<f64> {
    for _ in 0..d {
        for t in 1..w.len() {
            w[t] += w[t - 1];
        }
    }
    for _ in 0..seasonal_d {
        for t in 4..w.len() {
            w[t] += w[t - 4];
        }
    }
    w
}

/// Moving averages to a `C(1)` of 0.1, where the prediction reads ten times
/// the level, seasonal orders and differencing: a constant step opens, its
/// predictions within 15% of the innovations over the next 300 rows, and a
/// near-equal pair of features opens nowhere.
#[test]
fn every_order_opens_on_a_level_and_not_on_a_split() {
    let cases: [(&str, Orders, f64, f64); 7] = [
        ("an MA(1) of 0.5", ([0, 0, 1], [0; 4]), 0.5, 0.0),
        ("an MA(1) of -0.9", ([0, 0, 1], [0; 4]), -0.9, 0.0),
        ("a seasonal MA", ([0, 0, 1], [0, 0, 1, 4]), -0.5, -0.6),
        ("one difference", ([0, 1, 1], [0; 4]), -0.6, 0.0),
        ("two differences", ([0, 2, 1], [0; 4]), -0.5, 0.0),
        ("both differences", ([0, 1, 1], [0, 1, 1, 4]), -0.4, -0.6),
        ("no polynomial", ([0, 0, 0], [0; 4]), 0.0, 0.0),
    ];
    let n = 1_500;
    for (what, orders, theta, seasonal) in cases {
        let (d, seasonal_d) = (orders.0[1], orders.1[1]);
        let mut r = Normals(31);
        let e: Vec<f64> = (0..n).map(|_| r.next()).collect();
        let back = |t: usize, lag: usize| if t >= lag { e[t - lag] } else { 0.0 };
        let u: Vec<f64> = (0..n)
            .map(|t| {
                e[t] + theta * back(t, 1) + seasonal * back(t, 4) + theta * seasonal * back(t, 5)
            })
            .collect();
        for split in [false, true] {
            let steps = made(n, 32, |_, r| {
                if split {
                    vec![1.0 + 1e-4 * r.next(), 1.0 + 1e-4 * r.next()]
                } else {
                    vec![1.0]
                }
            });
            let k = steps[0].len();
            let w = steps.iter().zip(&u);
            let w = w.map(|(x, u)| 0.5 * x.iter().sum::<f64>() + u).collect();
            let y = summed(w, d, seasonal_d);
            let columns: Vec<Vec<f64>> = (0..k)
                .map(|i| summed(steps.iter().map(|r| r[i]).collect(), d, seasonal_d))
                .collect();
            let x: Rows = (0..n)
                .map(|t| columns.iter().map(|c| c[t]).collect())
                .collect();
            let mut m = model(orders, 1, k, NONE, 0.1);
            let mut out = Step::default();
            let mut errors = Vec::new();
            for t in 0..n {
                m.step_into(&x[t], &[Some(y[t])], 1.0, 1.0, &mut out);
                if out.pred[0].is_finite() {
                    errors.push((y[t] - out.pred[0], e[t]));
                }
            }
            if split {
                assert!(errors.is_empty(), "{what}: {} rows", errors.len());
                continue;
            }
            assert!(errors.len() > n - 500, "{what}: {} rows", errors.len());
            let first = &errors[..300];
            let of = |f: fn(&(f64, f64)) -> f64| first.iter().map(|p| f(p).powi(2)).sum::<f64>();
            let ratio = of(|p| p.0) / of(|p| p.1);
            assert!(ratio < 1.15, "{what}: {ratio}");
        }
    }
}
