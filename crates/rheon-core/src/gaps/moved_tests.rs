//! A target that a far value once left without a variance its window can
//! resolve (docs/PLAN.md task 981): the fit is still the window's rows',
//! against `crate::oracle`'s LU of their normal equations, and a target that
//! did hold one value over the window still fits no slope.

use super::TargetGaps;
use crate::{Decay, EwRidge, EwRidgeCfg, Lasso, LassoCfg, OnlineModel};

/// A uniform draw on (-1, 1) from a 64-bit congruential step.
fn draw(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn ridge(window: f64, decay: Decay, gaps: TargetGaps) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay,
        ridge: vec![1e-12],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: gaps,
        window: Some(window),
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    })
    .unwrap()
}

fn lasso(window: f64, decay: Decay, gaps: TargetGaps) -> Lasso {
    Lasso::new(LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay,
        lasso_path: vec![1e-10],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 3.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: Some(window),
        window_every: None,
        max_rows_between_snapshots: None,
        target_gaps: gaps,
        max_iter: 1000,
        tol: 1e-13,
        positive: false,
    })
    .unwrap()
}

struct Row {
    d: f64,
    w: f64,
    x: [f64; 2],
    y: [Option<f64>; 2],
}

/// `n` rows at uneven steps and weights, the second target absent on one
/// row in four; the first target of row `at` is `far` off.
fn rows(n: usize, at: usize, far: f64) -> Vec<Row> {
    let mut s = 981u64;
    (0..n)
        .map(|i| {
            let x = [draw(&mut s), 3.0 + draw(&mut s)];
            let y = 40.0 + 0.8 * x[0] - 0.5 * x[1] + 0.3 * draw(&mut s);
            let z = 1.0 - 0.4 * x[0] + 0.2 * draw(&mut s);
            Row {
                d: if i == 0 {
                    0.0
                } else {
                    1.0 + 0.5 * draw(&mut s)
                },
                w: 1.0 + 0.5 * draw(&mut s),
                x,
                y: [
                    Some(if i == at { y + far } else { y }),
                    (i % 4 != 3).then_some(z),
                ],
            }
        })
        .collect()
}

/// The fit the last of `rows` was served: least squares with an intercept on
/// target `j`'s rows before it, inside the window at its clock, each at
/// `w·0.5^(age/half_life)`. That is the fit a model holds after the row's
/// step, whose solve waits for the next read.
fn least_squares(rows: &[Row], j: usize, window: f64, half_life: f64) -> Vec<f64> {
    let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
    let (last, before) = rows.split_last().unwrap();
    let mut age = last.d;
    for r in before.iter().rev() {
        if age >= window {
            break;
        }
        if let Some(y) = r.y[j] {
            let w = r.w * 0.5f64.powf(age / half_life);
            // Centred near the target's level, which the intercept takes back.
            let z = [1.0, r.x[0], r.x[1]];
            for p in 0..3 {
                for q in 0..3 {
                    a[p * 3 + q] += w * z[p] * z[q];
                }
                b[p] += w * z[p] * (y - 40.0);
            }
        }
        age += r.d;
    }
    let mut x = crate::oracle::solve(&a, &b);
    x[0] += 40.0;
    x
}

fn feed(m: &mut impl OnlineModel, rows: &[Row]) {
    for r in rows {
        m.step(&r.x, &r.y, r.d, r.w);
    }
}

fn assert_fit(got: &[f64], want: &[f64], far: f64, case: &str) {
    for (g, w) in got.iter().zip(want) {
        // The covariance's own rounding, `ε·far` of a unit spread, over the
        // rows; the penalty and the descent's tolerance are below 1e-7.
        assert!(
            (g - w).abs() <= 1e-7 + 1e-15 * far,
            "{case}: {got:?} against {want:?}"
        );
    }
}

/// The task's case. The far row has left; the target's variance is lost to
/// it and the covariances are not. Read as a target with no spread, every
/// slope was 0 from there on without a half-life, and for tens of half-lives
/// with one.
#[test]
fn a_far_target_that_has_left_the_window_leaves_the_fit_of_its_rows() {
    let window = 60.0;
    for far in [1e7, 1e9, 1e11] {
        for half_life in [f64::INFINITY, 60.0, 15.0] {
            for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
                let rows = rows(900, 200, far);
                let decay = Decay::Halflife(half_life);
                let (mut r, mut l) = (ridge(window, decay, gaps), lasso(window, decay, gaps));
                let mut lost = 0;
                for (i, row) in rows.iter().enumerate() {
                    r.step(&row.x, &row.y, row.d, row.w);
                    l.step(&row.x, &row.y, row.d, row.w);
                    if i < 265 || i % 45 != 0 {
                        continue;
                    }
                    let case = format!("{far:e}, half-life {half_life}, {gaps:?}, row {i}");
                    lost += usize::from(r.gram_parts().1.unwrap().vars()[0] == 0.0);
                    let (cr, cl) = (r.coefficients().unwrap(), l.coefficients().unwrap());
                    // Under "pairwise" the second target's Gram holds rows it
                    // is absent on, which is not least squares.
                    for j in 0..if gaps == TargetGaps::OwnRows { 2 } else { 1 } {
                        let want = least_squares(&rows[..=i], j, window, half_life);
                        assert_fit(&cr[j], &want, far, &format!("ewridge {j}, {case}"));
                        assert_fit(&cl[j][0], &want, far, &format!("lasso {j}, {case}"));
                    }
                }
                if far >= 1e9 && half_life.is_infinite() {
                    assert_eq!(lost, 14, "the target's variance is lost throughout");
                }
            }
        }
    }
}

/// The other side: past the same far value, a target that holds one value
/// over the whole window has no slope, exactly, whatever its level.
#[test]
fn a_target_held_since_a_far_value_fits_no_slope() {
    for level in [0.37, 1e3, -1e8] {
        for half_life in [f64::INFINITY, 60.0, 15.0] {
            let mut rows = rows(700, 200, 1e9);
            for r in &mut rows[300..] {
                r.y[0] = Some(level);
            }
            let decay = Decay::Halflife(half_life);
            let mut r = ridge(60.0, decay, TargetGaps::OwnRows);
            let mut l = lasso(60.0, decay, TargetGaps::OwnRows);
            feed(&mut r, &rows);
            feed(&mut l, &rows);
            let case = format!("level {level}, half-life {half_life}");
            assert_eq!(r.coefficients().unwrap()[0][1..], [0.0; 2], "{case}");
            assert_eq!(l.coefficients().unwrap()[0][0][1..], [0.0; 2], "{case}");
        }
    }
}

/// A state saved while the far row is inside the window, and one after it
/// has left, continue to the bit; a row of weight 0 on the way changes
/// nothing after it.
#[test]
fn a_fit_past_a_far_target_continues_across_a_save() {
    let rows = rows(420, 200, 1e9);
    let new = || ridge(60.0, Decay::Halflife(f64::INFINITY), TargetGaps::OwnRows);
    let mut whole = new();
    feed(&mut whole, &rows);
    for at in [201, 230, 300] {
        let mut first = new();
        feed(&mut first, &rows[..at]);
        let bytes = rmp_serde::to_vec_named(&first.state()).unwrap();
        let mut back = EwRidge::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        back.step(&[5.0, 5.0], &[Some(1e9), None], 0.0, 0.0);
        feed(&mut back, &rows[at..]);
        assert_eq!(back.coefficients(), whole.coefficients(), "saved at {at}");
    }
}
