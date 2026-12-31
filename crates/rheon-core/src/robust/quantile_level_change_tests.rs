//! What the store does with rows that are not independent, and with a level
//! that changes for good (PLAN 1230): errors that come in runs and are learned
//! together leave it its rows, and a lasting shift moves its level long before
//! the rows from before it are forgotten.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

const TAUS: [(f64, f64); 3] = [
    (0.1, -1.281_551_565_544_600_4),
    (0.5, 0.0),
    (0.9, 1.281_551_565_544_600_4),
];

/// `n` standard normal errors in runs of twelve, each run's shared shock 0.95
/// of its variance and `next` of the last run's: what a store is given where
/// twelve predictions wait for one outcome and are learned together. Every
/// row's own law is N(0, 1), so the level that is right is the normal's.
fn in_runs(n: usize, next: f64, s: &mut u64) -> Vec<f64> {
    let mut shock = normal(s);
    (0..n)
        .map(|i| {
            if i % 12 == 0 {
                shock = next * shock + (1.0 - next * next).sqrt() * normal(s);
            }
            0.95_f64.sqrt() * shock + 0.05_f64.sqrt() * normal(s)
        })
        .collect()
}

/// A store told of `rows` as a fit that stands at 0 tells it, `at` called with
/// the row, the store and its level before the row is learned. `together` of
/// them are predicted before the first is known, and learned at once.
fn learn(
    rows: &[f64],
    together: Option<usize>,
    tau: f64,
    lam: f64,
    mut at: impl FnMut(usize, &LevelStore, f64),
) {
    let mut store = LevelStore::new(0);
    let (mut w, mut squares) = (0.0, 0.0);
    for (i, &r) in rows.iter().enumerate() {
        let places = together.map(|n| {
            let run = (i / n) as i128;
            (Stamp::Ns(run), Stamp::Ns(run + 1))
        });
        let level = store.level(tau);
        at(i, &store, level);
        store.age(lam);
        (w, squares) = (lam * w, lam * lam * squares);
        if squares > 0.0 {
            store.score((r - level, 1.0), places, level, tau, w * w / squares);
        }
        store.add(r, 1.0);
        (w, squares) = (w + 1.0, squares + 1.0);
    }
}

/// The quantile of `rows` at their decayed weights, each at the midpoint of its
/// own.
fn decayed_quantile(rows: &[f64], tau: f64, lam: f64) -> f64 {
    let n = rows.len();
    let mut e: Vec<(f64, f64)> = (rows.iter().enumerate())
        .map(|(i, &r)| (r, lam.powi((n - 1 - i) as i32)))
        .collect();
    e.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = e.iter().map(|r| r.1).sum();
    let mut cum = 0.0;
    for (r, w) in e {
        cum += w;
        if cum - 0.5 * w >= tau * total {
            return r;
        }
    }
    f64::NAN
}

/// The mean of `v` and twice its standard error over the seeds.
fn mean_and_two_errors(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let squares: f64 = v.iter().map(|v| (v - mean).powi(2)).sum();
    (mean, 2.0 * (squares / (n - 1.0) / n).sqrt())
}

/// Over eight streams [`in_runs`] of 12,000 rows, `next` of each shock the last
/// one's: the level's mean distance from the right one, that of the quantile of
/// all the rows so far at their decayed weights with two standard errors, and
/// the share of the weight learned that the store holds.
fn held_in_runs(next: f64, tau: f64, z: f64) -> (f64, (f64, f64), f64) {
    let lam = 0.5_f64.powf(1.0 / 2_700.0);
    let (mut own, mut all, mut held) = (Vec::new(), Vec::new(), Vec::new());
    for seed in 1..=8 {
        let rows = in_runs(12_000, next, &mut (seed * 7919));
        let mut sum = [0.0; 3];
        let mut reads = 0.0;
        learn(&rows, Some(12), tau, lam, |i, store, level| {
            if i >= 4_000 && i % 100 == 0 {
                let learned = (1.0 - lam.powi(i as i32)) / (1.0 - lam);
                sum[0] += (level - z).abs();
                sum[1] += (decayed_quantile(&rows[..i], tau, lam) - z).abs();
                sum[2] += store.held() / learned;
                reads += 1.0;
            }
        });
        own.push(sum[0] / reads);
        all.push(sum[1] / reads);
        held.push(sum[2] / reads);
    }
    let own = mean_and_two_errors(&own).0;
    (own, mean_and_two_errors(&all), mean_and_two_errors(&held).0)
}

/// Errors that come in runs learned together, each run's shock its own, leave
/// the store its rows, nine tenths of their weight on average as independent
/// ones do (`a_settled_fit_keeps_its_rows`), and its level as near the right
/// one as the quantile of all the rows is, to two standard errors. A bet that
/// takes each row's side as independent of the last one's holds 3 to 4% of the
/// weight, and is 7 to 8 times as far.
#[test]
fn errors_in_runs_do_not_empty_the_store() {
    for (tau, z) in TAUS {
        let (own, (all, error), held) = held_in_runs(0.0, tau, z);
        assert!(held > 0.9, "errors in runs at {tau}: holds {held}");
        assert!(
            own < all + error,
            "errors in runs at {tau}: {own} off, all the rows {all} and {error}"
        );
    }
}

/// Where a run's shock is 0.72 of the last run's, the rows are alike for longer
/// than they wait, and the design effect counts what they share within a block
/// alone. Such rows are let go now and then at a level that is right: the store
/// holds 55 to 69% of the weight and its level is 1.5 to 2 times as far as the
/// quantile of all the rows, where rows taken as independent leave 2 to 3% and
/// 6 to 7 times.
#[test]
fn errors_alike_for_longer_than_they_wait_cost_some_of_the_rows() {
    for (tau, z) in TAUS {
        let (own, (all, _), held) = held_in_runs(0.72, tau, z);
        assert!(held > 0.4, "{tau}: holds {held}");
        assert!(own < 2.5 * all, "{tau}: {own} off, all the rows {all}");
    }
}

/// A shift of independent errors by 20 deviations for good is followed to
/// within one deviation, and stays so, in a fifth of the rows that forgetting
/// alone takes at a half-life of 1,000, with that half-life and with none.
///
/// Forgetting takes `-1000 log2(1 - s)` rows, `s` the share of the weight the
/// new rows need for the quantile of all of them to be within a deviation of
/// their own. With the old rows out of reach on one side the quantile at `tau`
/// is the new rows' at `tau/s` where the old ones are over them, and at
/// `1 - (1 - tau)/s` where they are under. So `s` is `0.5/F(1)` at the median,
/// `0.9/F(z + 1)` on the far side of a tail and `0.1/(1 - F(z - 1))` on its
/// near side, `F` the normal's distribution and `z` its 0.9 quantile: 0.594,
/// 0.910 and 0.257, or 1,301, 3,478 and 429 rows.
#[test]
fn a_lasting_shift_moves_the_level_before_the_rows_are_forgotten() {
    for half_life in [1_000.0, f64::INFINITY] {
        let lam = 0.5_f64.powf(1.0 / half_life);
        for (tau, z) in TAUS {
            for shift in [20.0, -20.0] {
                let share: f64 = match (tau - 0.5) * shift {
                    0.0 => 0.594,
                    s if s > 0.0 => 0.257,
                    _ => 0.910,
                };
                let most = -1_000.0 * (1.0 - share).log2() / 5.0;
                for seed in 1..=4 {
                    let mut s = seed * 104_729;
                    let rows: Vec<f64> = (0..7_000)
                        .map(|i| normal(&mut s) + if i < 4_000 { 0.0 } else { shift })
                        .collect();
                    let mut within = 0;
                    learn(&rows, None, tau, lam, |i, _, level| {
                        if i >= 4_000 && (level - z - shift).abs() > 1.0 {
                            within = i + 1 - 4_000;
                        }
                    });
                    let what = format!("{half_life} {tau} {shift} {seed}");
                    assert!((within as f64) < most, "{what}: {within} of {most}");
                }
            }
        }
    }
}

/// A level at a value that six in ten targets repeat, the residuals there no
/// further from each other than a fit that has found it leaves them, and the
/// rest of order 1: the store's buckets reach from the many to 64 times their
/// spread, and hold the others at that end. Read there, the mirrored quantile
/// of 1.28 was a thousandth of a millionth, 36% of the rows fell past it for
/// the 10% it says, and a bet on three cells was won over and over.
#[test]
fn values_past_the_buckets_do_not_win_the_bet() {
    let lam = 0.5_f64.powf(1.0 / 1_000.0);
    for seed in 1..=6 {
        for side in [1.0, -1.0] {
            let mut s = seed * 7919;
            let rows: Vec<f64> = (0..6_000)
                .map(|_| {
                    let (at, far) = (lcg(&mut s) < 0.6, -lcg(&mut s).ln());
                    let under = if lcg(&mut s) < 0.1 { -1.0 } else { 1.0 };
                    let near = 1e-7 * (lcg(&mut s) - 0.5);
                    side * if at { near } else { far * under }
                })
                .collect();
            let tau = if side > 0.0 { 0.1 } else { 0.9 };
            learn(&rows, None, tau, lam, |i, store, _| {
                let learned = (1.0 - lam.powi(i as i32)) / (1.0 - lam);
                assert!(store.held() >= 0.999 * learned, "{seed} {side} {i}");
            });
        }
    }
}
