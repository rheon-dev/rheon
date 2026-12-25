//! `ew_class`'s first rows. A class of few rows is scored by a density as
//! wide as those rows leave it, and a declared class not yet seen keeps a
//! share, so the probabilities served are better than the running class
//! shares, which read no feature, from the first row served; and no class
//! that then occurs was given next to nothing.
//!
//! The streams are Gaussian classes of known shares, means and covariance,
//! so the true probability of each class at each row is known too.

use rheon_core::{Covariance, Decay, EwClass, EwClassCfg, EwClassOpts, OnlineModel};

const SHARES: [f64; 3] = [0.5, 0.3, 0.2];
const SHAPES: [Covariance; 3] = [Covariance::Full, Covariance::Shared, Covariance::Diagonal];

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (1.0 - lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

struct Row {
    x: Vec<f64>,
    class: usize,
    truth: [f64; 3],
}

/// `n` rows of `k` features of variance 1, each pair correlated by `rho`; the
/// classes' means 0.8 apart in every feature. `present` says which classes a
/// row may be of.
fn stream(
    seed: u64,
    (k, rho): (usize, f64),
    n: usize,
    present: impl Fn(usize, usize) -> bool,
) -> Vec<Row> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 908;
    (0..n)
        .map(|i| {
            let share = |c: usize| if present(i, c) { SHARES[c] } else { 0.0 };
            let total: f64 = (0..3).map(share).sum();
            let mut u = lcg(&mut s) * total;
            let class = (0..3)
                .find(|&c| {
                    u -= share(c);
                    u < 0.0
                })
                .unwrap_or(0);
            let common = rho.sqrt() * normal(&mut s);
            let x: Vec<f64> = (0..k)
                .map(|_| 0.8 * class as f64 + common + (1.0 - rho).sqrt() * normal(&mut s))
                .collect();
            // The inverse of `(1 - rho) I + rho 11'` in closed form.
            let quad = |c: usize| {
                let d = x.iter().map(|v| v - 0.8 * c as f64);
                let (sum, squares) = d.fold((0.0, 0.0), |(a, b), v| (a + v, b + v * v));
                (squares - rho * sum * sum / (1.0 - rho + rho * k as f64)) / (1.0 - rho)
            };
            let w = [0, 1, 2].map(|c| share(c) * (-0.5 * (quad(c) - quad(class))).exp());
            let z: f64 = w.iter().sum();
            Row {
                x,
                class,
                truth: w.map(|v| v / z),
            }
        })
        .collect()
}

fn model(k: usize, covariance: Covariance, half_life: f64) -> EwClass {
    EwClass::new(EwClassCfg {
        n_features: k,
        n_classes: 3,
        decay: Decay::Halflife(half_life),
        min_weight: k as f64 + 1.0,
        covariance,
        precision_prior: 0.1,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap()
}

/// Each row served over `rows`: the row's place, the probabilities given and
/// the running shares `(count + 1) / (rows + 3)`.
fn served(m: &mut EwClass, rows: &[Row]) -> Vec<(usize, [f64; 3], [f64; 3])> {
    let mut counts = [0.0; 3];
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let p = m.step(&r.x, &[Some(r.class as f64)], 1.0, 1.0).pred;
        if p[0].is_finite() {
            let shares = counts.map(|n: f64| (n + 1.0) / (i as f64 + 3.0));
            out.push((i, [p[1], p[2], p[3]], shares));
        }
        counts[r.class] += 1.0;
    }
    out
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The divergence of `p` from the truth, `sum t ln(t / p)`, of one row.
fn divergence(truth: &[f64; 3], p: &[f64; 3]) -> f64 {
    let terms = truth.iter().zip(p).filter(|(t, _)| **t > 0.0);
    terms.map(|(t, p)| t * (t / p).ln()).sum()
}

/// On independent features, every shape; and on features that share a factor,
/// along which the classes' means also lie, the ones it leaves able to: `diag`
/// takes the features as independent, and `full` at 6 features and more has
/// about 17 rows a class there for classes that overlap.
#[test]
fn the_first_rows_are_better_than_the_running_shares() {
    let mut worse = Vec::new();
    for shape in SHAPES {
        for half_life in [f64::INFINITY, 20.0] {
            for (k, rho) in [(3, 0.0), (6, 0.0), (12, 0.0), (3, 0.3), (6, 0.3), (12, 0.3)] {
                let able = match shape {
                    Covariance::Full => k == 3,
                    Covariance::Shared => true,
                    Covariance::Diagonal => false,
                };
                if rho > 0.0 && !able {
                    continue;
                }
                let (mut loss, mut base) = (Vec::new(), Vec::new());
                let (mut from_truth, mut base_from_truth) = (Vec::new(), Vec::new());
                let mut least = 1.0_f64;
                for seed in 0..20 {
                    let rows = stream(seed, (k, rho), 50, |_, _| true);
                    for (i, p, shares) in served(&mut model(k, shape, half_life), &rows) {
                        let r = &rows[i];
                        loss.push(-p[r.class].ln());
                        base.push(-shares[r.class].ln());
                        from_truth.push(divergence(&r.truth, &p));
                        base_from_truth.push(divergence(&r.truth, &shares));
                        least = least.min(p[r.class]);
                    }
                }
                let ok = mean(&loss) < mean(&base)
                    && mean(&from_truth) < mean(&base_from_truth)
                    && least > 1e-6;
                if !ok {
                    worse.push(format!(
                        "{} k={k} rho={rho} half_life={half_life}: log loss {:.3} against {:.3}, from the \
                         truth {:.3} against {:.3}, least {least:e}",
                        shape.name(),
                        mean(&loss),
                        mean(&base),
                        mean(&from_truth),
                        mean(&base_from_truth),
                    ));
                }
            }
        }
    }
    assert!(worse.is_empty(), "{}", worse.join("\n"));
}

/// The third class first comes at row 60: until it has, it is given its share
/// of one row's weight spread over the classes, whatever the features, and its
/// next rows are not scored by a density narrower than they show.
#[test]
fn a_declared_class_not_yet_seen_keeps_a_share() {
    for shape in SHAPES {
        for seed in 0..10 {
            let rows = stream(seed, (3, 0.0), 120, |i, c| c < 2 || i >= 60);
            let out = served(&mut model(3, shape, f64::INFINITY), &rows);
            let first = rows.iter().position(|r| r.class == 2).unwrap();
            for (i, p, _) in &out {
                let at = format!("{} seed {seed} row {i}: {p:?}", shape.name());
                assert!(p.iter().all(|v| *v > 0.0), "{at}");
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{at}");
                if rows[*i].class == 2 {
                    assert!(p[2] > 1e-6, "{at}");
                }
            }
            for (i, p, _) in out.iter().filter(|(i, ..)| *i <= first) {
                let share = 1.0 / 3.0 / (*i as f64 + 1.0);
                let at = format!("{} seed {seed} row {i}", shape.name());
                assert!((p[2] / share - 1.0).abs() < 1e-12, "{at}: {} {share}", p[2]);
            }
        }
    }
}

/// Classes whose variances are 0.1, 1 and 10 at a half-life of 20: a class's
/// size stays small for ever, and a prior at the pool's own size, or one on the
/// size and not on its log, would swamp the tight one for ever. Once settled
/// the class called is right more often than under the plug-in Gaussians at the
/// same matrices, and the log loss is lower.
#[test]
fn a_tight_class_is_not_swamped_by_the_others() {
    for shape in [Covariance::Full, Covariance::Diagonal] {
        for k in [2, 3, 6] {
            let mut models = [model(k, shape, 20.0), {
                let cfg = model(k, shape, 20.0).cfg().clone();
                let plug_in = EwClassOpts {
                    reg_param: Some(0.0),
                    ..Default::default()
                };
                EwClass::with_opts(cfg, plug_in).unwrap()
            }];
            let mut s = 908 + k as u64;
            let (mut loss, mut right) = ([0.0; 2], [0.0; 2]);
            for i in 0..12_000 {
                let class = (3.0 * lcg(&mut s)) as usize;
                let spread = [0.1_f64, 1.0, 10.0][class].sqrt();
                let x: Vec<f64> = (0..k)
                    .map(|_| 0.8 * class as f64 + spread * normal(&mut s))
                    .collect();
                for (j, m) in models.iter_mut().enumerate() {
                    let p = m.step(&x, &[Some(class as f64)], 1.0, 1.0).pred;
                    if i >= 200 {
                        loss[j] -= p[1 + class].max(1e-300).ln();
                        right[j] += f64::from(u8::from(p[0] == class as f64));
                    }
                }
            }
            let at = format!("{} k={k}: loss {loss:?} right {right:?}", shape.name());
            assert!(loss[0] < loss[1], "{at}");
            assert!(right[0] > right[1], "{at}");
        }
    }
}

/// A class in units some 160 decades under a value learned in another: its
/// share of the pooled variance is among the smallest doubles. Every step
/// returns, and the row at that class's own point is called it.
#[test]
fn a_class_in_tiny_units_beside_a_wild_value_is_scored() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for tenth in 0..60 {
            let unit = 10f64.powf(-104.0 + 0.1 * f64::from(tenth));
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let mut m = EwClass::new(EwClassCfg {
                    n_features: 1,
                    n_classes: 2,
                    decay: Decay::Halflife(f64::INFINITY),
                    min_weight: 0.0,
                    covariance,
                    precision_prior: 0.1,
                    window: None,
                    window_every: None,
                    max_rows_between_snapshots: None,
                    shrinkage: None,
                })
                .unwrap();
                for x in [0.3, -0.7, 0.5, -0.1, 0.9, -0.4] {
                    m.step(&[unit * x], &[Some(0.0)], 1.0, 1.0);
                }
                for x in [2.0, 2.5, 1e60] {
                    m.step(&[x], &[Some(1.0)], 1.0, 1.0);
                }
                tx.send(m.step(&[0.0], &[None], 1.0, 1.0).pred)
            });
            let at = format!("{covariance:?} unit={unit:e}");
            let out = rx
                .recv_timeout(std::time::Duration::from_secs(20))
                .unwrap_or_else(|_| panic!("{at}: no return in 20 seconds"));
            assert!(out.iter().all(|v| v.is_finite()), "{at}: {out:?}");
            assert_eq!(out[0], 0.0, "{at}: {out:?}");
        }
    }
}
