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
/// of its variance and 0.72 of the last run's: what a store is given where
/// twelve predictions wait for one outcome and are learned together. Every
/// row's own law is N(0, 1), so the level that is right is the normal's.
fn in_runs(n: usize, s: &mut u64) -> Vec<f64> {
    let mut shock = normal(s);
    (0..n)
        .map(|i| {
            if i % 12 == 0 {
                shock = 0.72 * shock + (1.0 - 0.72_f64.powi(2)).sqrt() * normal(s);
            }
            0.95_f64.sqrt() * shock + 0.05_f64.sqrt() * normal(s)
        })
        .collect()
}

/// A store told of `rows` as a fit that stands at 0 tells it, `at` called with
/// the row, the store and its level before the row is learned.
fn learn(rows: &[f64], tau: f64, lam: f64, mut at: impl FnMut(usize, &LevelStore, f64)) {
    let mut store = LevelStore::new(0);
    let (mut w, mut squares) = (0.0, 0.0);
    for (i, &r) in rows.iter().enumerate() {
        let level = store.level(tau);
        at(i, &store, level);
        store.age(lam);
        (w, squares) = (lam * w, lam * lam * squares);
        if squares > 0.0 {
            store.score((r - level, 1.0), level, tau, w * w / squares);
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

/// Errors in runs leave the store its rows, nine tenths of their weight on
/// average as independent ones do (`a_settled_fit_keeps_its_rows`), and its
/// level as near the right one as the quantile of all the rows so far at their
/// decayed weights is: to two standard errors of that one's distance over the
/// seeds. A bet that takes each row's side as independent of the last one's is
/// won over and over, holds 2 to 6% of the weight, and is 4 to 8 times as far.
// PLAN 1230's fix takes the `should_panic` off.
#[test]
#[should_panic(expected = "errors in runs")]
fn errors_in_runs_do_not_empty_the_store() {
    let lam = 0.5_f64.powf(1.0 / 2_700.0);
    for (tau, z) in TAUS {
        let (mut own, mut all, mut held) = (Vec::new(), Vec::new(), Vec::new());
        for seed in 1..=8 {
            let rows = in_runs(12_000, &mut (seed * 7919));
            let mut sum = [0.0; 3];
            let mut reads = 0.0;
            learn(&rows, tau, lam, |i, store, level| {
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
        let (own, held) = (mean_and_two_errors(&own).0, mean_and_two_errors(&held).0);
        let (all, error) = mean_and_two_errors(&all);
        assert!(held > 0.9, "errors in runs at {tau}: holds {held}");
        assert!(
            own < all + error,
            "errors in runs at {tau}: {own} off, all the rows {all} and {error}"
        );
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
                    learn(&rows, tau, lam, |i, _, level| {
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
