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
        g.learn_moments(&f, x, 1.0, 1.0);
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
fn the_kurtosis_inverts_to_the_shape_it_came_from() {
    for nu in [0.7, 1.0, 1.5, 2.0, 3.0, 8.0] {
        let got = shape_for_kappa(kappa(nu));
        assert!((got - nu).abs() < 1e-9 * nu, "ν {nu}: {got}");
    }
    // Past the bounds the start is the bound it lies beyond.
    assert_eq!(shape_for_kappa(kappa(NU_MIN) * 2.0), NU_MIN);
    assert_eq!(shape_for_kappa(1.0), NU_MAX);
}

#[test]
fn a_grid_sample_of_a_gaussian_is_recovered() {
    let rows = grid_sample(2_000, 1.0, 2.0, 2.0);
    let (loc, scale, nu) = fit_rows(&rows, None).params().unwrap();
    assert!((loc - 1.0).abs() < 0.05, "loc {loc}");
    assert!((scale - 2.0).abs() < 0.1, "scale {scale}");
    assert!((nu - 2.0).abs() < 0.1, "ν {nu}");
}

#[test]
fn a_grid_sample_of_a_heavy_ged_is_recovered() {
    let rows = grid_sample(4_000, 1.0, 2.0, 1.2);
    let (loc, scale, nu) = fit_rows(&rows, None).params().unwrap();
    assert!((loc - 1.0).abs() < 0.05, "loc {loc}");
    assert!((scale - 2.0).abs() < 0.1, "scale {scale}");
    assert!((nu - 1.2).abs() < 0.1, "ν {nu}");
}

#[test]
fn the_sound_check_refuses_a_shape_outside_the_search() {
    let mut g = GedFit::new();
    g.fit = Some(GedState {
        theta: [0.0, 0.0, 0.2],
        grad: [0.0; 3],
        curv: [1.0; 6],
    });
    assert!(!g.sound());
}
