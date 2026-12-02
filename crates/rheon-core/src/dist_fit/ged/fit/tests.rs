#![allow(clippy::needless_range_loop)] // matrix checks read by row and column index

use super::super::ppf;
use super::*;
use crate::EwDiag;

/// The standardized GED's quantiles on a fixed grid, shuffled by a stride
/// coprime with `n`: a deterministic sample of `loc + scale z`.
fn grid_sample(n: usize, loc: f64, scale: f64, nu: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let k = (i * 7919) % n;
            loc + scale * ppf((k as f64 + 0.5) / n as f64, nu)
        })
        .collect()
}

/// Learn each row as `dist_fit` does, with no decay and unit weights.
fn fit_rows(rows: &[f64], floc: Option<f64>) -> GedFit {
    let mut f = EwDiag::new(1);
    let mut g = GedFit::new();
    let shift = floc.unwrap_or(0.0);
    for &v in rows {
        let x = v - shift;
        let w_before = f.n_eff();
        g.count(w_before, 1.0);
        f.update_one(x, 1.0, 1.0);
        if g.started() {
            g.learn(v, 1.0, w_before, floc.is_some());
        } else {
            g.try_start(v, 1.0, usize::MAX, floc);
        }
    }
    g
}

#[test]
fn inverse_and_solve_agree_with_the_matrix() {
    let m: Mat = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]];
    let inv = inv3(&m).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let s: f64 = (0..3).map(|k| m[i][k] * inv[k][j]).sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((s - want).abs() < 1e-12, "{i} {j}: {s}");
        }
    }
    let b = [1.0, -2.0, 0.5];
    let x = solve(&m, &b, [true; 3]).unwrap();
    let back = mat_vec(&m, &x);
    for k in 0..3 {
        assert!((back[k] - b[k]).abs() < 1e-12, "{k}");
    }
}

#[test]
fn the_score_is_the_gradient_of_the_log_likelihood() {
    let h = 1e-6;
    for &(y, theta) in &[
        (0.7, [0.1, 0.3, 1.4]),
        (-2.1, [0.0, -0.2, 0.8]),
        (3.3, [1.0, 0.5, 2.6]),
    ] {
        let (_, sc) = eval(y, &theta).unwrap();
        for k in 0..3 {
            let mut up = theta;
            let mut dn = theta;
            up[k] += h;
            dn[k] -= h;
            let num = (eval(y, &up).unwrap().0 - eval(y, &dn).unwrap().0) / (2.0 * h);
            assert!(
                (sc[k] - num).abs() < 1e-6 * num.abs().max(1.0),
                "θ {theta:?} y {y} coord {k}: {} vs {num}",
                sc[k]
            );
        }
    }
}

#[test]
fn the_observed_information_has_the_expected_mean_at_the_normal() {
    // At ν = 2 the observed information's entries (other than the location's,
    // which the surrogate takes expected) have the normal's expectation.
    let theta = [0.0, 0.3, 2.0];
    let rows = grid_sample(20_000, 0.0, libm::exp(0.3), 2.0);
    let mut acc = [0.0f64; 6];
    for &y in &rows {
        let o = obs_at(y, &theta).unwrap();
        for k in 0..6 {
            acc[k] += o[k] / rows.len() as f64;
        }
    }
    let e = info_at(1.0, &theta);
    for k in [0, 3, 4, 5] {
        assert!(
            (acc[k] - e[k]).abs() < 2e-3 * e[k].abs().max(1.0),
            "{k}: {} vs {}",
            acc[k],
            e[k]
        );
    }
}

#[test]
fn the_expected_information_is_positive_on_the_search() {
    for nu in [NU_MIN, 0.8, 1.0, 2.0, 4.0, 30.0, NU_MAX] {
        let i = info_at(1.0, &[0.0, 0.0, nu]);
        assert!(i[0] > 0.0 && i[3] > 0.0 && i[5] > 0.0, "ν {nu}: {i:?}");
        assert!(inv3(&full(&i)).is_some(), "ν {nu}");
    }
}

#[test]
fn a_grid_sample_of_a_gaussian_is_recovered() {
    let rows = grid_sample(2_000, 1.0, 2.0, 2.0);
    let g = fit_rows(&rows, None);
    let (loc, scale, nu) = g.params().unwrap();
    assert!((loc - 1.0).abs() < 0.05, "loc {loc}");
    assert!((scale - 2.0).abs() < 0.1, "scale {scale}");
    assert!((nu - 2.0).abs() < 0.1, "ν {nu}");
    assert_eq!(
        g.status(rows.len() as f64, false),
        GedStatus::ShapeUnidentified
    );
}

#[test]
fn a_grid_sample_of_a_heavy_ged_is_recovered() {
    let rows = grid_sample(4_000, 1.0, 2.0, 1.2);
    let g = fit_rows(&rows, None);
    let (loc, scale, nu) = g.params().unwrap();
    assert!((loc - 1.0).abs() < 0.05, "loc {loc}");
    assert!((scale - 2.0).abs() < 0.1, "scale {scale}");
    assert!((nu - 1.2).abs() < 0.1, "ν {nu}");
    assert_eq!(g.status(rows.len() as f64, false), GedStatus::Identified);
}

#[test]
fn the_start_is_the_maximum_at_the_row_its_scale_is_pinned() {
    // The start waits on the scale's standard error at the buffer's maximum,
    // a precision: on a few rows it does not fire, and when it does it is a
    // stationary point of every row learned, its shape free.
    let rows = grid_sample(2_000, 1.0, 2.0, 1.2);
    let mut g = GedFit::new();
    let mut started_at = None;
    for (i, &v) in rows.iter().enumerate() {
        g.count(i as f64, 1.0);
        if !g.started() && g.try_start(v, 1.0, usize::MAX, None) {
            started_at = Some(i + 1);
            break;
        }
    }
    let row = started_at.expect("the start fires on this sample");
    assert!(row > 2, "the start fired on row {row}");
    let th = g.fit.as_ref().unwrap().theta;
    let mut grad = [0.0; 3];
    for &y in &rows[..row] {
        let (_, sc) = eval(y, &th).unwrap();
        for k in 0..3 {
            grad[k] += sc[k];
        }
    }
    let x = solve(&full(&info_at(row as f64, &th)), &grad, [true; 3]).unwrap();
    assert!(dot(&grad, &x) < 1e-6, "{}", dot(&grad, &x));
    assert_ne!(th[2], NU_START, "the shape is the rows', not the normal's");
}

#[test]
fn the_sound_check_refuses_a_shape_outside_the_search() {
    let mut g = GedFit::new();
    g.fit = Some(GedState {
        theta: [0.0, 0.0, 0.2],
        anchor: [0.0, 0.0, 0.2],
        g_t: [0.0; 3],
        c_t: [1.0; 6],
        w_t: 0.0,
    });
    assert!(!g.sound());
}

#[test]
fn a_zero_weight_row_changes_nothing() {
    let rows = grid_sample(1_000, 1.0, 2.0, 1.2);
    let mut g = fit_rows(&rows, None);
    let before = g.clone();
    g.learn(0.37, 0.0, g.fit.as_ref().unwrap().w_t, false);
    assert_eq!(g, before);
}

#[test]
fn the_trusted_share_must_be_at_least_a_half() {
    let rows = grid_sample(4_000, 1.0, 2.0, 1.2);
    let g = fit_rows(&rows, None);
    let w_sum = rows.len() as f64;
    let mut under = g.clone();
    under.fit.as_mut().unwrap().w_t = 0.49 * w_sum;
    assert_eq!(under.status(w_sum, false), GedStatus::NotConverged);
    let mut over = g.clone();
    over.fit.as_mut().unwrap().w_t = 0.5 * w_sum;
    assert_ne!(over.status(w_sum, false), GedStatus::NotConverged);
}

#[test]
fn a_fit_that_moves_far_from_its_anchor_re_anchors_and_zeroes_the_trusted_sums() {
    let rows = grid_sample(4_000, 1.0, 2.0, 1.2);
    let mut g = fit_rows(&rows, None);
    let before = g.fit.clone().unwrap();
    // The trusted sums have accumulated, and the anchor is the fit as it was.
    assert!(before.w_t > 0.0 || before.anchor != before.theta);
    // A heavy row far in the tail moves the fit beyond the trust radius.
    let w_before = g.fit.as_ref().unwrap().w_t;
    g.count(rows.len() as f64, 1.0);
    g.learn(1.0 + 200.0, 1e3, w_before + 1.0, false);
    let after = g.fit.unwrap();
    assert_eq!(after.anchor, after.theta, "the anchor moved to the fit");
    assert_eq!(after.w_t, 0.0);
    assert_eq!(after.g_t, [0.0; 3]);
    assert_eq!(after.c_t, [0.0; 6]);
}

#[test]
fn without_decay_the_trusted_gradient_tracks_the_exact_one() {
    // With no decay, the trusted sums cover the rows since the anchor, and
    // `G_T` is their score at the fit, transported along the curvature. It
    // must agree with the exact score summed over those rows at the fit, to
    // the sampling noise of that sum, `√(W_T I)`.
    let rows = grid_sample(4_000, 1.0, 2.0, 1.2);
    let g = fit_rows(&rows, None);
    let st = g.fit.as_ref().unwrap();
    let n = rows.len() as f64;
    assert!(st.w_t > 0.0 && st.w_t <= n, "W_T {}", st.w_t);
    // The trusted rows are the last `W_T` learned: one re-anchor at most has
    // reset the sums, so these are the rows fed after it.
    let trusted = (n - st.w_t).round() as usize;
    let mut exact = [0.0f64; 3];
    for &y in &rows[trusted..] {
        let (_, sc) = eval(y, &st.theta).unwrap();
        for k in 0..3 {
            exact[k] += sc[k];
        }
    }
    let info = full(&info_at(st.w_t, &st.theta));
    for k in 0..3 {
        let noise = info[k][k].sqrt();
        assert!(
            (st.g_t[k] - exact[k]).abs() < 3.0 * noise,
            "coordinate {k}: tracked {} vs exact {} (noise {noise})",
            st.g_t[k],
            exact[k]
        );
    }
}

#[test]
fn a_shape_that_moves_from_the_start_is_tracked_within_the_sums_noise() {
    // The start's shape is the normal's, so on a GED of shape 0.8 or 4 the
    // fit moves far from it, and the trusted rows learned early were learned
    // at another shape. Their curvature must move with the fit, or `G_T`'s
    // error grows with every step; and a row whose update ends on the cusp
    // of its own density (ν < 1) must not leave the score of the cusp in
    // the sum. Each coordinate is held to the sum's own noise, `√(W_T I)`.
    for nu in [0.8, 1.2, 4.0] {
        let rows = grid_sample(1_000, 1.0, 2.0, nu);
        let g = fit_rows(&rows, None);
        let st = g.fit.as_ref().unwrap();
        let trusted = (rows.len() as f64 - st.w_t).round() as usize;
        let mut exact = [0.0f64; 3];
        for &y in &rows[trusted..] {
            let (_, sc) = eval(y, &st.theta).unwrap();
            for k in 0..3 {
                exact[k] += sc[k];
            }
        }
        let info = full(&info_at(st.w_t, &st.theta));
        for k in 0..3 {
            let noise = info[k][k].sqrt();
            assert!(
                (st.g_t[k] - exact[k]).abs() < noise,
                "nu {nu}, coordinate {k}: tracked {} vs exact {} (noise {noise})",
                st.g_t[k],
                exact[k]
            );
        }
    }
}

#[test]
fn a_row_learned_onto_its_cusp_adds_the_first_order_conditions_location_score() {
    // Under ν < 1 the location's score `ν|z|^(ν−1)/s` is unbounded at a data
    // point, so a row close to the fit pulls the update onto its own cusp,
    // where no ascent is left but the score is as large as the halving got
    // close. The row then adds the prior's pull, the subgradient the
    // first-order condition picks: within one row's noise, where the cusp's
    // score is a hundred times that.
    let rows = grid_sample(1_000, 1.0, 2.0, 0.8);
    let mut g = fit_rows(&rows, None);
    let before = g.fit.clone().unwrap();
    assert!(before.theta[2] < 1.0, "shape {}", before.theta[2]);
    let s = libm::exp(before.theta[1]);
    let y = before.theta[0] + 1e-3 * s;
    g.count(rows.len() as f64, 1.0);
    g.learn(y, 1.0, rows.len() as f64, false);
    let after = g.fit.clone().unwrap();
    let z = (y - after.theta[0]) / libm::exp(after.theta[1]);
    assert!(z.abs() < 1e-6, "the update ended on the cusp: z {z}");
    let one_row = info_at(1.0, &after.theta)[0].sqrt();
    let jump = after.g_t[0] - before.g_t[0];
    assert!(
        jump.abs() < one_row,
        "location sum moved {jump} (one row's noise {one_row})"
    );

    // Wherever the update is stationary, the first-order condition's score
    // is the row's own: the choice at the cusp is that score's extension.
    let mut g = fit_rows(&rows, None);
    let before = g.fit.clone().unwrap();
    let y = before.theta[0] + 2.0 * s;
    let w_before = rows.len() as f64;
    g.count(w_before, 1.0);
    g.learn(y, 1.0, w_before, false);
    let after = g.fit.clone().unwrap();
    let z = (y - after.theta[0]) / libm::exp(after.theta[1]);
    assert!(z.abs() > 1.0, "the update stayed off the cusp: z {z}");
    let d = [0, 1, 2].map(|k| after.theta[k] - before.theta[k]);
    let pull = mat_vec(&full(&info_at(w_before, &before.theta)), &d)[0];
    let own = eval(y, &after.theta).unwrap().1[0];
    assert!(
        (pull - own).abs() <= 1e-9 * own.abs(),
        "prior's pull {pull} vs the row's score {own}"
    );
}

/// The shape's Wald test of `ν = 2` from each side of its threshold,
/// 3.8415, the statistic `(ν − 2)² / ([I⁻¹]_νν κ)` set by the Kish ratio,
/// `[I⁻¹]_νν` by `crate::oracle`'s LU; the fit converged (no trusted score,
/// all of the weight trusted).
#[test]
fn the_shapes_wald_test_is_judged_from_both_sides() {
    let theta = [0.0, 0.2, 1.4];
    let i = full(&info_at(1.0, &theta));
    let flat: Vec<f64> = i.iter().flatten().copied().collect();
    let inv = crate::oracle::solve(&flat, &[0.0, 0.0, 1.0])[2];
    let mut g = GedFit::new();
    g.fit = Some(GedState {
        theta,
        anchor: theta,
        g_t: [0.0; 3],
        c_t: [0.0; 6],
        w_t: 1.0,
    });
    for (k, want) in [
        (1.0 - 1e-9, GedStatus::Identified),
        (1.0 + 1e-9, GedStatus::ShapeUnidentified),
    ] {
        g.kappa = (theta[2] - 2.0).powi(2) / (inv * WALD_95) * k;
        assert_eq!(g.status(1.0, false), want, "{k}");
    }
}
