//! A window holds a row learned late, behind newer ones, by the row's own
//! time: its moments, its squared errors and the mean errors it chooses a
//! penalty by are those of the rows inside the window, each at its own age.

use super::*;
use crate::Stamp;

const WINDOW: f64 = 12.5;
const PATH: [f64; 3] = [0.3, 0.05, 0.001];
const M: usize = 2;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn cfg(window: Option<f64>, select_half_life: Option<f64>) -> LassoCfg {
    LassoCfg {
        min_weight_holds_learning: false,
        n_features: 2,
        n_targets: M,
        fit_intercept: true,
        decay: Decay::Halflife(10.0),
        lasso_path: PATH.to_vec(),
        l1_ratio: 1.0,
        select_half_life,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        target_gaps: TargetGaps::OwnRows,
        max_iter: 10_000,
        tol: 1e-14,
        positive: false,
    }
}

/// A row as it was learned: its time, weight, features, targets and the
/// predictions it was served.
struct Learned {
    at: f64,
    w: f64,
    x: [f64; 2],
    y: [Option<f64>; M],
    pred: Vec<f64>,
}

/// Every fifth row is held back and learned after the four behind it, under a
/// window the rows pass out of. After each row the read one unit past the
/// newest has: each penalty's mean squared error over the rows inside, at
/// their weight discounted by the selection's decay over their age; the
/// penalty of the least of them; and the coefficients of a model that learned
/// the rows inside alone, in their own order.
#[test]
fn a_row_learned_late_is_in_the_window_by_its_own_time() {
    for select_half_life in [Some(4.0), None] {
        let c = cfg(Some(WINDOW), select_half_life);
        let select = select_half_life.map_or(c.decay, Decay::Halflife);
        let mut m = Lasso::new(c.clone()).unwrap();
        let mut s = 23;
        let mut order = Vec::new();
        for block in 0..30 {
            let at = 5 * block;
            order.extend([at + 1, at + 2, at + 3, at + 4, at]);
        }
        let mut newest = f64::NEG_INFINITY;
        let mut learned: Vec<Learned> = Vec::new();
        let mut chosen = [0; PATH.len()];
        for (n, &r) in order.iter().enumerate() {
            let at = f64::from(r);
            let w = 0.5 + 2.0 * (lcg(&mut s) + 0.5);
            let x = [2.0 * lcg(&mut s), 2.0 * lcg(&mut s)];
            let slope = (at / 9.0).sin();
            let y = [
                (r % 7 != 3).then(|| slope * x[0] + 0.3 * x[1] + 0.8 * lcg(&mut s)),
                (r % 11 != 4).then(|| 0.1 * x[0] - slope * x[1] + 0.8 * lcg(&mut s)),
            ];
            m.stamp_next(Stamp::from(at));
            let out = if at < newest {
                let age = c.decay.factor(newest - at);
                m.hold_row_age(age, newest - at);
                m.step(&x, &y, 0.0, w * age)
            } else {
                let d = if newest.is_finite() { at - newest } else { 0.0 };
                newest = at;
                m.step(&x, &y, d, w)
            };
            learned.push(Learned {
                at,
                w,
                x,
                y,
                pred: out.pred.clone(),
            });
            let read = newest + 1.0;
            m.settle(Stamp::from(read));
            if n < 20 {
                continue;
            }
            let inside: Vec<&Learned> = learned
                .iter()
                .filter(|row| read - row.at < WINDOW)
                .collect();
            for j in 0..M {
                let mut sum = [0.0; PATH.len()];
                let mut weight = 0.0;
                for row in &inside {
                    let Some(yj) = row.y[j] else { continue };
                    let pred = &row.pred[j * PATH.len()..(j + 1) * PATH.len()];
                    if pred.iter().any(|p| p.is_nan()) {
                        continue;
                    }
                    let share = row.w * select.factor(newest - row.at);
                    weight += share;
                    for (s, p) in sum.iter_mut().zip(pred) {
                        *s += share * (yj - p) * (yj - p);
                    }
                }
                let want: Vec<f64> = sum.iter().map(|s| s / weight).collect();
                let got = m.window_sel_err(j, false).unwrap();
                for (li, (&got, &want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-9 * want,
                        "row {n} (at {at}) target {j} penalty {li}: {got} against {want}"
                    );
                }
                let mut best = 0;
                for li in 1..PATH.len() {
                    if want[li] < want[best] {
                        best = li;
                    }
                }
                chosen[best] += 1;
                assert_eq!(m.lam_selected()[j], PATH[best], "row {n} target {j}");
            }
            let mut alone = Lasso::new(cfg(None, select_half_life)).unwrap();
            let mut in_order = inside.clone();
            in_order.sort_by(|a, b| a.at.total_cmp(&b.at));
            let mut before = in_order[0].at;
            for row in &in_order {
                alone.step(&row.x, &row.y, row.at - before, row.w);
                before = row.at;
            }
            let got = m.coefficients().unwrap();
            let want = alone.coefficients().unwrap();
            for (got, want) in got.iter().flatten().zip(want.iter().flatten()) {
                for (got, want) in got.iter().zip(want) {
                    assert!(
                        (got - want).abs() <= 1e-7,
                        "row {n} (at {at}): {got} against {want}"
                    );
                }
            }
        }
        assert!(chosen.iter().filter(|c| **c > 0).count() > 1, "{chosen:?}");
    }
}

/// Where the selection has no decay of its own, a late row weighs in the choice
/// what the step is handed, to the bit: its weight is not taken apart into the
/// row's own and the decay's and put together again, which does not always
/// give it back. At a half-life of 4 the decay over 1 unit is `2^-1/4`, and 1
/// over that, times it, is the double below 1.
#[test]
fn a_late_row_weighs_what_it_is_handed_where_the_selection_decays_as_the_model() {
    const AGE: f64 = 0.8408964152537145;
    let mut c = cfg(None, None);
    c.decay = Decay::Halflife(4.0);
    let mut m = Lasso::new(c).unwrap();
    let mut s = 7;
    for t in 0..8 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(x[0] + 0.1 * lcg(&mut s)), Some(x[1])];
        let mut in_place = m.clone();
        in_place.step(&x, &y, 0.0, 1.0);
        let mut late = m.clone();
        late.hold_row_age(AGE, 1.0);
        late.step(&x, &y, 0.0, 1.0);
        for (late, in_place) in late.sel_w.iter().zip(&in_place.sel_w) {
            assert_eq!(late.to_bits(), in_place.to_bits(), "row {t}");
        }
        m.step(&x, &y, 1.0, 1.0);
    }
    assert!(m.sel_w.iter().all(|&w| w > 0.0), "{:?}", m.sel_w);
}
