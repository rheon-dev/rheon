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
        g.count(1.0);
        f.update_one(x, 1.0, 1.0);
        if g.started() {
            g.learn(v, 1.0, w_before, floc.is_some());
        } else {
            g.try_start(&f, floc);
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
fn the_start_is_the_normal_at_the_row_its_scale_is_pinned() {
    // The start waits on the scale's standard error, a precision: on a few
    // rows it does not fire, and when it does its shape is the normal's.
    let rows = grid_sample(2_000, 1.0, 2.0, 1.2);
    let mut f = EwDiag::new(1);
    let mut g = GedFit::new();
    let mut started_at = None;
    for (i, &v) in rows.iter().enumerate() {
        g.count(1.0);
        f.update_one(v, 1.0, 1.0);
        if !g.started() && g.try_start(&f, None) {
            started_at = Some(i + 1);
            break;
        }
    }
    let row = started_at.expect("the start fires on this sample");
    assert!(row > 2, "the start fired on row {row}");
    assert_eq!(g.params().unwrap().2, NU_START);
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
