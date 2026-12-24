//! `ew_class`'s first rows. A class of few rows is scored by a density as
//! wide as those rows leave it, and a declared class not yet seen keeps a
//! share, so the probabilities served are better than the running class
//! shares, which read no feature, from the first row served; and no class
//! that then occurs was given next to nothing.
//!
//! The streams are Gaussian classes of known shares, means and covariance,
//! so the true probability of each class at each row is known too.

use rheon_core::{Covariance, Decay, EwClass, EwClassCfg, OnlineModel};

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

fn mean_of(class: usize, j: usize) -> f64 {
    0.8 * class as f64 * if j % 2 == 0 { 1.0 } else { -1.0 }
}

struct Row {
    x: Vec<f64>,
    class: usize,
    truth: [f64; 3],
}

/// `n` rows of `k` features of variance 1, each pair correlated by 0.3, or
/// by nothing for the shape that takes them as independent; the classes'
/// means 0.8 apart in every feature, up in one and down in the next.
/// `present` says which classes a row may
/// be of.
fn stream(
    seed: u64,
    (k, shape): (usize, Covariance),
    n: usize,
    present: impl Fn(usize, usize) -> bool,
) -> Vec<Row> {
    let rho = match shape {
        Covariance::Diagonal => 0.0_f64,
        _ => 0.3,
    };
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
                .map(|j| mean_of(class, j) + common + (1.0 - rho).sqrt() * normal(&mut s))
                .collect();
            // The inverse of `(1 - rho) I + rho 11'` in closed form.
            let quad = |c: usize| {
                let d = x.iter().enumerate().map(|(j, v)| v - mean_of(c, j));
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

#[test]
fn the_first_rows_are_better_than_the_running_shares() {
    let mut worse = Vec::new();
    for shape in SHAPES {
        for half_life in [f64::INFINITY, 20.0] {
            for k in [3, 6, 12] {
                let (mut loss, mut base) = (Vec::new(), Vec::new());
                let (mut from_truth, mut base_from_truth) = (Vec::new(), Vec::new());
                let mut least = 1.0_f64;
                for seed in 0..20 {
                    let rows = stream(seed, (k, shape), 50, |_, _| true);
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
                        "{} k={k} half_life={half_life}: log loss {:.3} against {:.3}, from the \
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

/// The third class first comes at row 60: before it does, it is given a
/// share, about the one a row's weight spread over the classes leaves it,
/// and its first rows are not scored by a density narrower than they show.
#[test]
fn a_declared_class_not_yet_seen_keeps_a_share() {
    for shape in SHAPES {
        for seed in 0..10 {
            let rows = stream(seed, (3, shape), 120, |i, c| c < 2 || i >= 60);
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
            let before: Vec<f64> = (out.iter().filter(|(i, ..)| *i < first && *i >= 20))
                .map(|(_, p, _)| p[2])
                .collect();
            assert!(mean(&before) < 0.1, "{}: {before:?}", shape.name());
        }
    }
}
