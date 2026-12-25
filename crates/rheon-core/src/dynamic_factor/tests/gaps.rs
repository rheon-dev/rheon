//! `dynamic_factor` where the rows a fit holds are few or one row is wild:
//! after a gap of many half-lives, on a clock of bursts, past a run of rows
//! of weight 0, and after a value a million times the others'. Scored, as in
//! [`super::streams`], against the textbook filter at the true parameters.

use super::super::em::Stats;
use super::streams::{Panel, bits, panel, score_in};
use super::*;

const HALF_LIFE: f64 = 50.0;

fn short_memory(p: &Panel) -> DynamicFactorCfg {
    DynamicFactorCfg {
        decay: Decay::Halflife(HALF_LIFE),
        ..p.cfg()
    }
}

/// Each row's predictions under a clock step a row, and the model after.
fn run_on(
    c: DynamicFactorCfg,
    ys: &[Vec<f64>],
    step: impl Fn(usize) -> f64,
) -> (Vec<Vec<f64>>, DynamicFactor) {
    let n = c.n_targets;
    let mut m = DynamicFactor::new(c).unwrap();
    let pred = ys
        .iter()
        .enumerate()
        .map(|(t, y)| m.step(&[], &as_opt(y), step(t), 1.0).pred[..n].to_vec())
        .collect();
    (pred, m)
}

fn size(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
}

/// A gap of `g` half-lives before row 1,500: the median over ten streams of
/// the score on each window of rows after it.
fn after_a_gap(g: f64) -> [f64; 3] {
    let windows = [(1501, 1550), (1550, 1800), (1800, 2500)];
    let mut got = [vec![], vec![], vec![]];
    for seed in 9100..9110 {
        let panel = panel(8, 1, &[0.9], 2500, seed);
        let truth = panel.truth();
        let (pred, _) = run_on(short_memory(&panel), &panel.ys, |t| {
            if t == 1500 { 1.0 + g * HALF_LIFE } else { 1.0 }
        });
        assert!(
            pred[1500..].iter().flatten().all(|v| v.is_finite()),
            "gap {g}, seed {seed}: a row withheld"
        );
        for (into, (lo, hi)) in got.iter_mut().zip(windows) {
            into.push(score_in(&panel.ys, &pred, &truth, lo..hi, |_| true));
        }
    }
    got.map(median)
}

#[test]
#[ignore = "extended: a simulation, 2,500 rows on ten streams at each of seven gaps"]
fn a_long_gap_costs_the_rows_that_fit_it_again_and_no_more() {
    for g in [0.0, 5.0, 10.0, 30.0, 60.0, 200.0, 900.0] {
        let got = after_a_gap(g);
        eprintln!("gap {g}: {got:.4?}");
        assert!(got[0] <= 1.15, "gap {g}: {got:?}");
        assert!(got[1] <= 1.04, "gap {g}: {got:?}");
        assert!(got[2] <= 1.025, "gap {g}: {got:?}");
    }
}

/// A short form for the essentials, at a gap that decays the sums to 0.
#[test]
fn a_gap_that_forgets_every_row_keeps_the_loadings() {
    let panel = panel(8, 1, &[0.9], 700, 9100);
    let (_, mut m) = run_on(short_memory(&panel), &panel.ys[..400], |_| 1.0);
    let before = size(&m.prm.lam);
    for (t, y) in panel.ys[400..].iter().enumerate() {
        let gap = if t == 0 { 2000.0 * HALF_LIFE } else { 1.0 };
        let out = m.step(&[], &as_opt(y), gap, 1.0);
        assert!(out.pred[0].is_finite(), "row {t} after the gap");
        let now = size(&m.prm.lam) / before;
        assert!((0.4..2.5).contains(&now), "row {t} after the gap: {now}");
    }
}

#[test]
#[ignore = "extended: a simulation, 2,600 rows on six streams at two lengths of burst"]
fn bursts_ten_half_lives_apart_are_followed() {
    for (burst, bound) in [(8, 1.25), (40, 1.15)] {
        let got = median(
            (9600..9606)
                .map(|seed| {
                    let panel = panel(8, 1, &[0.9], 2600, seed);
                    let (pred, _) = run_on(short_memory(&panel), &panel.ys, |t| {
                        if t >= 1500 && (t - 1500) % burst == 0 {
                            1.0 + 10.0 * HALF_LIFE
                        } else {
                            1.0
                        }
                    });
                    assert!(pred[1500..].iter().flatten().all(|v| v.is_finite()));
                    score_in(&panel.ys, &pred, &panel.truth(), 1500..2600, |_| true)
                })
                .collect(),
        );
        eprintln!("bursts of {burst}: {got:.4}");
        assert!(got <= bound, "bursts of {burst}: {got}");
    }
}

/// Every row ten half-lives after the last: each step meets the floor, from
/// statistics that already stand on it.
#[test]
fn rows_that_are_all_far_apart_keep_the_loadings() {
    let panel = panel(8, 1, &[0.9], 4400, 9102);
    let (_, mut m) = run_on(short_memory(&panel), &panel.ys[..400], |_| 1.0);
    let before = size(&m.prm.lam);
    let mut seen = vec![];
    for y in &panel.ys[400..] {
        m.step(&[], &as_opt(y), 10.0 * HALF_LIFE, 1.0);
        seen.push(size(&m.prm.lam) / before);
    }
    // The memory is a few rows, so they move by the row; they come back each
    // time, and no stretch of rows is lower than the one before it for good.
    for (i, block) in seen.chunks(500).enumerate() {
        let mut block = block.to_vec();
        block.sort_by(f64::total_cmp);
        let middle = block[block.len() / 2];
        assert!((0.3..=3.0).contains(&middle), "block {i}: {middle}");
    }
}

/// One value of 1e6 on series 0 at row 1,500: the others' score on the rows
/// after it, the first hundred aside.
#[test]
#[ignore = "extended: a simulation, 3,000 rows on four streams against the filter at the truth"]
fn one_wild_value_on_a_series_is_forgotten_by_the_others() {
    for seed in [9901, 9902, 9903, 9904] {
        let mut panel = panel(8, 1, &[0.9], 3000, seed);
        panel.ys[1500][0] = 1e6;
        let truth = panel.truth();
        let (pred, _) = run_on(short_memory(&panel), &panel.ys, |_| 1.0);
        let others = |i: usize| i >= 1;
        let early = score_in(&panel.ys, &pred, &truth, 1600..2000, others);
        let late = score_in(&panel.ys, &pred, &truth, 2000..3000, others);
        eprintln!("seed {seed}: {early:.4}, {late:.4}");
        assert!(
            early <= 1.25 && late <= 1.04,
            "seed {seed}: {early}, {late}"
        );
    }
}

/// Statistics of `weights`, oldest first, a decay of `lam` before each.
fn holding(weights: &[f64], lam: f64) -> Stats {
    let s = Shape::new(2, 1, 1, true);
    let mut st = Stats::new(&s);
    let prm = Params {
        lam: vec![1.0; 2],
        mu: vec![0.0; 2],
        s2: vec![1.0; 2],
        tr: vec![0.5],
    };
    for (t, w) in weights.iter().enumerate() {
        st.decay(lam);
        let f = t as f64;
        st.add(&s, *w, &[f, -f], &[f, 0.5], &[1.0, 0.0, 0.0, 1.0], &prm);
    }
    st
}

/// Kish's count of the rows held at `f` with one of weight `w` after them,
/// from the weights themselves.
fn kish_after(weights: &[f64], lam: f64, f: f64, w: f64) -> f64 {
    let n = weights.len() as i32;
    let held: Vec<f64> = weights
        .iter()
        .zip(1..)
        .map(|(v, t)| v * lam.powi(n - t) * f)
        .chain([w])
        .collect();
    oracle::sum(held.iter().copied()).powi(2) / oracle::sum(held.iter().map(|v| v * v))
}

#[test]
fn a_step_stops_where_the_rows_held_would_count_fewer_than_the_floor() {
    let weights: Vec<f64> = (0..60).map(|t| 1.0 + f64::from(t % 5)).collect();
    let lam = 0.95;
    let st = holding(&weights, lam);
    for floor in [3.0, 5.0, 7.0] {
        for w in [0.5, 1.0, 4.0] {
            let f = st.step_decay(0.0, w, floor);
            assert!(f > 0.0 && f < 1.0, "{f}");
            close(
                kish_after(&weights, lam, f, w),
                floor,
                1e-12,
                "the count kept",
            );
            // A step that keeps more is taken whole, and one that keeps less
            // is not, on both sides of the root.
            let over = f * (1.0 + 1e-9);
            assert_eq!(st.step_decay(over, w, floor).to_bits(), over.to_bits());
            close(st.step_decay(f * (1.0 - 1e-9), w, floor), f, 1e-12, "under");
        }
    }
    // Weights in other units give the same step.
    for c in [1e-90, 1e90] {
        let scaled: Vec<f64> = weights.iter().map(|w| w * c).collect();
        let got = holding(&scaled, lam).step_decay(0.0, 2.0 * c, 3.0);
        close(
            got,
            st.step_decay(0.0, 2.0, 3.0),
            1e-12,
            "the step in other units",
        );
    }
    // A row far heavier than those held: no step grows them.
    assert_eq!(st.step_decay(0.5, 1e6, 3.0), 1.0);
    assert_eq!(st.step_decay(1.0, 1e6, 3.0), 1.0);
    // Nothing held.
    let none = Stats::new(&Shape::new(2, 1, 1, true));
    assert_eq!(none.step_decay(0.25, 1.0, 3.0), 0.25);
}

#[test]
fn a_step_stops_at_the_floor_where_its_square_underflows() {
    // Four rows of 1e100 with one of 1e-70 after them count 3 where it is
    // 2 + √6 of one of them, the root of (4 + x)² = 3 (4 + x²): a step near
    // 1e-171, whose square is 0.
    let st = holding(&[1e100; 4], 1.0);
    let f = st.step_decay(0.0, 1e-70, 3.0);
    close(f * 1e170, 1.0 / (2.0 + 6f64.sqrt()), 1e-12, "the root");
    for under in [1.875e-171, f * (1.0 - 1e-9)] {
        assert_eq!(st.step_decay(under, 1e-70, 3.0).to_bits(), f.to_bits());
    }
    let over = f * (1.0 + 1e-9);
    assert_eq!(st.step_decay(over, 1e-70, 3.0).to_bits(), over.to_bits());
}

#[test]
fn a_memory_shorter_than_the_floor_keeps_itself_and_no_more() {
    // A decay of 0.3 a row settles at (1 + λ) / (1 − λ) = 1.857 rows.
    let weights = vec![1.0; 80];
    let st = holding(&weights, 0.3);
    close(
        st.step_decay(0.3, 1.0, 3.0),
        0.3,
        1e-12,
        "an even clock's step",
    );
    let f = st.step_decay(0.0, 1.0, 3.0);
    close(f, 0.3, 1e-12, "a long step's");
    close(
        kish_after(&weights, 0.3, f, 1.0),
        1.3 / 0.7,
        1e-12,
        "the count kept",
    );
}

#[test]
fn a_gap_of_five_half_lives_is_taken_whole() {
    let panel = panel(8, 1, &[0.9], 400, 9101);
    let (_, m) = run_on(short_memory(&panel), &panel.ys, |_| 1.0);
    for g in [0.0, 1.0, 5.0] {
        let lam = 0.5f64.powf(g + 1.0 / HALF_LIFE);
        assert_eq!(m.step_decay(lam, 1.0).to_bits(), lam.to_bits(), "gap {g}");
    }
    let lam = 0.5f64.powf(7.0);
    assert!(m.step_decay(lam, 1.0) > lam);
}

/// Rows of weight 0 along a gap leave the fit the gap alone leaves, and the
/// weights read what the rows held weigh.
#[test]
fn a_gap_in_rows_of_weight_zero_is_the_gap_in_one_step() {
    let panel = panel(8, 1, &[0.9], 460, 9103);
    let (_, whole) = run_on(short_memory(&panel), &panel.ys[..400], |_| 1.0);
    // Whole half-lives, so that a product of decays is the decay of the sum.
    for steps in [[1.0, 2.0, 3.0], [40.0, 900.0, 60.0], [3000.0, 3000.0, 4.0]] {
        let (mut a, mut b) = (whole.clone(), whole.clone());
        for g in &steps[..2] {
            let read = a.step(&[], &as_opt(&panel.ys[0]), g * HALF_LIFE, 0.0);
            assert!(read.pred[0].is_finite());
        }
        let held = a.n_eff();
        if steps[1] > 100.0 {
            // Many old rows weigh √3 − 1 of the row to come, here one of
            // their mean weight.
            let mean = whole.stats.sq / whole.stats.aa[0];
            close(held / mean, 3f64.sqrt() - 1.0, 0.02, "the weight held");
        }
        let mut each = Vec::new();
        a.target_n_eff_into(&mut each);
        assert!(each.iter().all(|w| w.to_bits() == held.to_bits()));
        let total: f64 = steps.iter().sum();
        a.step(&[], &as_opt(&panel.ys[400]), steps[2] * HALF_LIFE, 1.0);
        b.step(&[], &as_opt(&panel.ys[400]), total * HALF_LIFE, 1.0);
        assert_eq!(bits(&a), bits(&b), "{steps:?}");
    }
}

/// The weight a row reports is the statistics' own through a floored step.
#[test]
fn the_weight_reported_takes_the_step_the_statistics_take() {
    let panel = panel(8, 1, &[0.9], 420, 9104);
    let (_, mut m) = run_on(short_memory(&panel), &panel.ys[..400], |_| 1.0);
    close(m.n_eff(), m.stats.aa[0], 1e-12, "the weight before the gap");
    m.step(&[], &as_opt(&panel.ys[400]), 500.0 * HALF_LIFE, 1.0);
    close(m.n_eff(), m.stats.aa[0], 1e-12, "the weight after the gap");
    let count = m.stats.aa[0].powi(2) / m.stats.sq;
    close(count, 3.0, 1e-9, "Kish's count after the gap");
}

/// `R_i` is held to `M_i` where a step is taken, and the variance reads it.
#[test]
fn a_residual_sum_past_the_total_is_held_to_it() {
    let panel = panel(8, 1, &[0.9], 400, 9105);
    let (_, m) = run_on(short_memory(&panel), &panel.ys, |_| 1.0);
    let s = panel.s;
    assert!(m.stats.rss.iter().zip(&m.stats.myy).all(|(r, t)| r < t));
    let row = m.stats.sqi[0] / m.stats.vi[0];
    assert!(m.stats.lev[0] > 2.0 * row);
    let held = |factor: f64, lev: f64| {
        let mut m = m.clone();
        m.stats.rss[0] = factor * m.stats.myy[0];
        m.stats.lev[0] = lev;
        let mut k = Row::default();
        assert!(m.maximize(&s, &mut k.em, &mut k.power));
        let share = m.stats.rss[0] / m.stats.myy[0];
        (share, m.prm.s2[0], m.stats.clone())
    };
    let step = |factor: f64| held(factor, m.stats.lev[0]);
    let (under, s2_under, _) = step(0.75);
    close(under, 0.75, 1e-14, "a residual sum under the total");
    let (at, s2, st) = step(1.0);
    close(at, 1.0, 1e-14, "at the total");
    close(s2_under, 0.75 * s2, 1e-12, "the variance under it");
    let (over, s2_over, _) = step(40.0);
    close(over, 1.0, 1e-14, "past the total");
    close(s2_over, s2, 1e-14, "the variance past it");
    close(
        s2,
        st.myy[0] / (st.vi[0] - st.lev[0]),
        1e-12,
        "the total over what the leverage leaves",
    );
    // Read only where the spread has as many degrees of freedom: the leverage
    // on either side of one of its rows.
    close(held(40.0, row * (1.0 + 1e-9)).0, 1.0, 1e-14, "just as many");
    close(held(40.0, row * (1.0 - 1e-9)).0, 40.0, 1e-12, "just fewer");
}

/// Series 0 back after 1,200 null rows, 24 half-lives: its spread is near 0
/// on its first rows, and its variance must not follow it.
#[test]
fn a_series_back_after_a_long_absence_is_not_taken_for_exact() {
    for seed in [9901, 9902, 9903] {
        let mut panel = panel(8, 1, &[0.9], 1600, seed);
        for y in &mut panel.ys[300..1500] {
            y[0] = f64::NAN;
        }
        let truth = panel.truth();
        let (mut pred, mut m) = run_on(short_memory(&panel), &panel.ys[..1500], |_| 1.0);
        for (t, y) in panel.ys[1500..].iter().enumerate() {
            pred.push(m.step(&[], &as_opt(y), 1.0, 1.0).pred[..8].to_vec());
            assert!(m.prm.s2[0] > 1e-3, "row {t} back: {}", m.prm.s2[0]);
        }
        let got = score_in(&panel.ys, &pred, &truth, 1501..1511, |i| i > 0);
        eprintln!("back, seed {seed}: {got:.4}");
        assert!(got <= 1.25, "seed {seed}: {got}");
    }
}

/// A short memory on clean rows: the factor is still followed after 12,000
/// rows, 400 half-lives. With the factors' level estimated, and not set at
/// their weighted mean, the loadings went to 0 within that on every seed, and
/// the predictions to the series' means.
#[test]
#[ignore = "extended: a simulation, 12,000 rows on six streams against the filter at the truth"]
fn a_short_memory_does_not_lose_the_factor_on_clean_rows() {
    for half_life in [20.0, 30.0] {
        for seed in 980..983 {
            let panel = panel(5, 1, &[0.9], 12_000, seed);
            let c = DynamicFactorCfg {
                decay: Decay::Halflife(half_life),
                ..panel.cfg()
            };
            let (pred, m) = run_on(c, &panel.ys, |_| 1.0);
            let truth = panel.truth();
            let got: Vec<f64> = (1..4)
                .map(|k| 3_000 * k..3_000 * (k + 1))
                .map(|rows| score_in(&panel.ys, &pred, &truth, rows, |_| true))
                .collect();
            let of = size(&m.prm.lam) / size(&panel.prm.loadings);
            eprintln!(
                "half-life {half_life}, seed {seed}: {got:.4?}, loadings {of:.3} of the truth"
            );
            assert!(
                got.iter().all(|x| *x <= 1.05),
                "{half_life}, {seed}: {got:?}"
            );
        }
    }
}
