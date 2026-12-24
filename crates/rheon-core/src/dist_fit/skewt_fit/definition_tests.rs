//! The skewed t's row terms, its step and its standing against their
//! definitions, in the stepped coordinates `(loc, ln s, η, λ)`.

use super::*;

fn packed(m: &Mat) -> [f64; 10] {
    [
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][1], m[1][2], m[1][3], m[2][2], m[2][3], m[3][3],
    ]
}

/// The score is the log density's derivative and the observed information
/// the score's, negated: by central differences, at rows on both sides of
/// the density's kink.
#[test]
fn a_rows_score_and_observed_information_are_the_log_densitys_derivatives() {
    let theta = [0.3, -0.2, 0.15, 0.35];
    let h = 1e-5;
    for y in [-2.5, -0.4, 0.9, 3.0] {
        let e = eval(y, &theta).unwrap();
        let obs = full(&e.obs);
        for j in 0..4 {
            let (mut up, mut down) = (theta, theta);
            up[j] += h;
            down[j] -= h;
            let (u, d) = (eval(y, &up).unwrap(), eval(y, &down).unwrap());
            let g = (u.ll - d.ll) / (2.0 * h);
            assert!((e.g[j] - g).abs() < 1e-6 * g.abs().max(1.0), "y {y} g {j}");
            for i in 0..4 {
                let want = -(u.g[i] - d.g[i]) / (2.0 * h);
                assert!(
                    (obs[i][j] - want).abs() < 1e-6 * want.abs().max(1.0),
                    "y {y} obs {i}{j}: {} vs {want}",
                    obs[i][j]
                );
            }
        }
    }
}

/// The expected information is the mean of the score's outer product over
/// the density, by a midpoint sum.
#[test]
fn the_expected_information_is_the_scores_mean_outer_product() {
    let theta = [0.3, -0.2, 0.15, 0.35];
    let mut sum = [[0.0; 4]; 4];
    let step = 0.004;
    for k in 0..60_000 {
        let y = 0.3 - 120.0 + (f64::from(k) + 0.5) * step;
        let e = eval(y, &theta).unwrap();
        let p = e.ll.exp() * step;
        for i in 0..4 {
            for j in 0..4 {
                sum[i][j] += p * e.g[i] * e.g[j];
            }
        }
    }
    let e = eval(0.0, &theta).unwrap();
    let at = info_at(1.0, &theta);
    for (i, (want, (got, again))) in packed(&sum).iter().zip(e.exp.iter().zip(&at)).enumerate() {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() < tol, "{i}: {got} vs {want}");
        assert!((again - want).abs() < tol, "{i}: {again} vs {want}");
    }
}

/// A row whose terms are not all finite at the fit has none: a finite log
/// density is not enough.
#[test]
fn a_row_of_unbounded_information_has_no_terms() {
    // At a scale of e^-400 the density at the location is finite and the
    // location's information, 1/s², is not.
    let theta = [0.0, -400.0, 0.1, 0.0];
    let sh = Shape::new(0.1, 0.0);
    assert!(sh.log_density(0.0).is_finite());
    assert!(eval(0.0, &theta).is_none());
}

/// A started fit at `theta`, with no trusted sums.
fn at(theta: [f64; 4]) -> SkewTFit {
    let mut f = SkewTFit::new();
    f.fit = Some(SkewTState {
        theta,
        anchor: theta,
        g_t: [0.0; 4],
        c_t: [0.0; 10],
        w_t: 0.0,
    });
    f
}

/// A row moves the fit to the maximum of its own weighted log density less
/// the quadratic the rows before it make, at their weight and the
/// information at the fit: the gradient there is 0 in every coordinate not
/// held at a bound, and pushes out in each that is.
#[test]
fn a_row_is_stepped_to_the_maximum_of_its_density_and_the_prior() {
    let start = [0.3, -0.2, 0.15, 0.35];
    for theta0 in [start, [0.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.4, -0.9]] {
        for y in [-6.0, -0.7, 0.2, 2.0, 7.0] {
            for (w, before, fixed_loc) in [(1.0, 40.0, false), (2.5, 8.0, true)] {
                let mut f = at(theta0);
                f.learn(y, w, before, fixed_loc);
                let th = f.theta().unwrap();
                assert_ne!(th, theta0, "y {y}");
                if fixed_loc {
                    assert_eq!(th[0], theta0[0]);
                }
                let h = full(&info_at(before, &theta0));
                let d = [0, 1, 2, 3].map(|k| th[k] - theta0[k]);
                let hd = mat_vec(&h, &d);
                let e = eval(y, &th).unwrap();
                let gr = [0, 1, 2, 3].map(|k| w * e.g[k] - hd[k]);
                let free = free_at(&th, &gr, fixed_loc);
                for k in 0..4 {
                    assert!(
                        !free[k] || gr[k] * gr[k] < 1e-10 * w * h[k][k],
                        "from {theta0:?} y {y} w {w}: coordinate {k}, {} at {th:?}",
                        gr[k]
                    );
                }
                assert!(th[2] >= 0.0 && th[2] <= ETA_MAX && th[3].abs() <= LAM_MAX);
            }
        }
    }
}

/// A shape parameter is held where it sits on a bound and the gradient
/// pushes out of the box, or not at all; a fixed location is held.
#[test]
fn a_shape_on_a_bound_is_held_only_against_a_gradient_that_pushes_out() {
    for (eta, lam) in [(0.0, -LAM_MAX), (ETA_MAX, LAM_MAX), (0.2, 0.1)] {
        for g in [-1.0, 0.0, 1.0] {
            let free = free_at(&[0.0, 0.0, eta, lam], &[g; 4], false);
            let out = |v: f64, lo: f64, hi: f64| (v == lo && g <= 0.0) || (v == hi && g >= 0.0);
            assert_eq!(
                free,
                [
                    true,
                    true,
                    !out(eta, 0.0, ETA_MAX),
                    !out(lam, -LAM_MAX, LAM_MAX)
                ],
                "eta {eta} lam {lam} g {g}"
            );
        }
    }
    assert!(!free_at(&[0.0; 4], &[1.0; 4], true)[0]);
}
