//! What the rows a classifier's gate serves cost at fixed rows, by simulation:
//! the gate's promise is of the row, and an average over a stream's own rows
//! hides a kind of row that is rare in it.

use crate::OnlineModel;

/// The predictions read at one row over every stream.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Read {
    /// The share of reads served.
    pub share: f64,
    /// The served reads' mean excess log loss against the truth, in nats, and
    /// its standard error, the streams independent.
    pub cost: f64,
    pub se: f64,
}

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (a, b) = (uniform(s), uniform(s));
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

/// `Σ p ln(p/p̂)`, `None` where the row is withheld.
fn excess(truth: &[f64], pred: &[f64]) -> Option<f64> {
    pred[0].is_finite().then(|| {
        truth
            .iter()
            .zip(&pred[1..])
            .filter(|(p, _)| **p > 0.0)
            .map(|(p, q)| p * (p / q.max(1e-300)).ln())
            .sum()
    })
}

/// `streams` streams of `rows` rows, features `N(0, I)` and classes drawn
/// from `truth`; from row `from` on, each of `at` is read every 25 rows. The
/// last read returned is of the streams' own rows.
pub(crate) fn probe<M: OnlineModel>(
    new: impl Fn() -> M,
    truth: impl Fn(&[f64]) -> Vec<f64>,
    k: usize,
    streams: u64,
    (from, rows): (usize, usize),
    at: &[Vec<f64>],
) -> Vec<Read> {
    let at_truth: Vec<Vec<f64>> = at.iter().map(|x| truth(x)).collect();
    // A stream's reads, served reads and their summed cost, at each row.
    let mut sums = vec![Vec::new(); at.len() + 1];
    for seed in 0..streams {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(77);
        let mut m = new();
        let mut one = vec![(0.0, 0.0, 0.0); at.len() + 1];
        let mut take = |slot: usize, cost: Option<f64>| {
            one[slot].0 += 1.0;
            if let Some(c) = cost {
                one[slot].1 += 1.0;
                one[slot].2 += c;
            }
        };
        for i in 0..rows {
            if i >= from && i % 25 == 0 {
                for (j, x) in at.iter().enumerate() {
                    take(j, excess(&at_truth[j], &m.predict(x, 1.0).pred));
                }
            }
            let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
            let p = truth(&x);
            let u = uniform(&mut s);
            let mut below = 0.0;
            let y = p[..p.len() - 1]
                .iter()
                .take_while(|v| {
                    below += **v;
                    u >= below
                })
                .count();
            let step = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= from {
                take(at.len(), excess(&p, &step.pred));
            }
        }
        for (all, own) in sums.iter_mut().zip(one) {
            all.push(own);
        }
    }
    sums.iter()
        .map(|per| {
            let total = |f: fn(&(f64, f64, f64)) -> f64| per.iter().map(f).sum::<f64>();
            let (reads, served, cost) = (total(|v| v.0), total(|v| v.1), total(|v| v.2));
            let mean = cost / served.max(1.0);
            let off: f64 = per.iter().map(|v| (v.2 - mean * v.1).powi(2)).sum();
            Read {
                share: served / reads,
                cost: mean,
                se: off.sqrt() / served.max(1.0),
            }
        })
        .collect()
}

/// A row the statistic is known to read low at: at most `share` of its reads
/// are served, at a mean of at most `cost` nats.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Low {
    pub at: usize,
    pub share: f64,
    pub cost: f64,
}

/// Holds each row's served reads to a mean of at most `limit`, within three
/// of the simulation's standard errors, but at the rows of `low`, which are
/// held to their own bounds; and the streams' own rows (the last read) to the
/// limit whole and to a share served of at least `own`.
pub(crate) fn hold(name: &str, got: &[Read], limit: f64, low: &[Low], own: f64) {
    println!("{name}: {}", line(got));
    let (stream, at) = got.split_last().unwrap();
    for (j, r) in at.iter().enumerate() {
        match low.iter().find(|l| l.at == j) {
            Some(l) => assert!(
                r.share <= l.share && r.cost <= l.cost,
                "{name}, row {j}: {r:?} past {l:?}"
            ),
            None => assert!(r.cost <= limit + 3.0 * r.se, "{name}, row {j}: {r:?}"),
        }
    }
    assert!(stream.cost <= limit, "{name}: {stream:?}");
    assert!(stream.share >= own, "{name}: {stream:?}");
}

/// Each read as `share served at mean nats ± its standard error`.
pub(crate) fn line(got: &[Read]) -> String {
    got.iter()
        .map(|r| format!("{:.1}% at {:.3} ± {:.3}", 100.0 * r.share, r.cost, r.se))
        .collect::<Vec<_>>()
        .join(", ")
}
