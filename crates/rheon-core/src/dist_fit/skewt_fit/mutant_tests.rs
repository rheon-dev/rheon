//! The box's linear solve, the lattice's score, a row's maximum and the
//! shape's Wald test, against their definitions.

use super::*;

/// The solve refuses a block that is not finite and positive definite,
/// rather than answering from it.
#[test]
fn a_block_that_is_not_finite_and_positive_definite_is_refused() {
    let free = [true; 4];
    let b = [4.0, 8.0, 12.0, 16.0];
    for bad in [f64::INFINITY, -1.0, 0.0, f64::NAN] {
        let mut m = [[0.0; 4]; 4];
        for (i, row) in m.iter_mut().enumerate() {
            row[i] = 4.0;
        }
        m[2][2] = bad;
        assert_eq!(chol_solve(&m, &b, free), None, "{bad}");
        // Left out of the free set, the bad coordinate is not read.
        assert_eq!(
            chol_solve(&m, &b, [true, true, false, true]),
            Some([1.0, 2.0, 0.0, 4.0]),
            "{bad}"
        );
    }
}

/// The lattice row's score is the derivative of its log probability in the
/// stepped coordinates, by central differences.
#[test]
fn the_lattice_score_is_the_derivative_of_the_log_probability() {
    let (theta, width) = ([0.2, 0.1, 0.2, 0.3], 0.5);
    for y in [-3.0, -0.5, 0.0, 0.5, 2.0, 7.5] {
        let score = eval_lattice(y, &theta, width).unwrap().1;
        for k in 0..4 {
            let d = 1e-5;
            let (mut up, mut down) = (theta, theta);
            up[k] += d;
            down[k] -= d;
            let want = (eval_lattice(y, &up, width).unwrap().0
                - eval_lattice(y, &down, width).unwrap().0)
                / (2.0 * d);
            assert!(
                (score[k] - want).abs() < 1e-6 * want.abs().max(1.0),
                "{y} slot {k}: {} {want}",
                score[k]
            );
        }
    }
}

/// A fit held at the normal's scale with nothing left to converge, at the
/// Kish ratio `kappa`.
fn held(theta: [f64; 4], kappa: f64) -> SkewTFit {
    let mut f = SkewTFit::new();
    f.kappa = kappa;
    f.fit = Some(SkewTState {
        theta,
        anchor: theta,
        g_t: [0.0; 4],
        c_t: [0.0; 10],
        w_t: 1.0,
    });
    f
}

/// The shape's statistic per unit Kish ratio, `x' V⁻¹ x` with `x = (η, λ)`
/// and `V` the `(η, λ)` block of `I⁻¹` over the fitted coordinates, by
/// `crate::oracle`.
fn wald_per_unit_kappa(theta: &[f64; 4], fixed_loc: bool) -> f64 {
    let m = full(&info_at(1.0, theta));
    let first = usize::from(fixed_loc);
    let n = 4 - first;
    let block: Vec<f64> = (first..4)
        .flat_map(|i| (first..4).map(move |j| m[i][j]))
        .collect();
    let inv = crate::oracle::inverse(&block);
    let (e, l) = (n - 2, n - 1);
    let v = [
        inv[e * n + e],
        inv[e * n + l],
        inv[l * n + e],
        inv[l * n + l],
    ];
    let x = [theta[2], theta[3]];
    crate::oracle::quad_form(&v, &x)
}

/// The shape is identified where its joint Wald statistic, `x' (κV)⁻¹ x`,
/// passes 5.138, the 0.95 quantile of `½χ²₁ + ½χ²₂`: at a Kish ratio just under the one where it is
/// equal, and not just over, with the location fitted or fixed.
#[test]
fn the_shape_is_identified_where_its_joint_statistic_passes() {
    for theta in [[0.0, 0.0, 0.2, 0.4], [1.0, -0.5, 0.1, -0.6]] {
        for fixed in [false, true] {
            let edge = wald_per_unit_kappa(&theta, fixed) / 5.138_380_785_321_452;
            assert!(edge > 0.0);
            let under = held(theta, edge * (1.0 - 1e-6));
            assert_eq!(under.shape_status(&theta, fixed), TStatus::Identified);
            let over = held(theta, edge * (1.0 + 1e-6));
            assert_eq!(over.shape_status(&theta, fixed), TStatus::ShapeUnidentified);
        }
    }
}

/// A Kish ratio so small that `det V` underflows to 0 is no evidence of a
/// shape.
#[test]
fn a_variance_that_underflows_identifies_nothing() {
    let theta = [0.0, 0.0, 0.2, 0.4];
    let f = held(theta, 1e-170);
    assert_eq!(f.shape_status(&theta, false), TStatus::ShapeUnidentified);
}

/// A row moves the fit to the maximum of its objective, `w log f(y; θ) − ½
/// (θ − θ₀)' λW I(θ₀) (θ − θ₀)`: after a row far in the tail, which no
/// single full step reaches, the gradient is at the solve's tolerance, or the
/// coordinate stands at a bound the gradient pushes on.
#[test]
fn a_far_row_moves_the_fit_to_its_objectives_maximum() {
    for (y, lw) in [(25.0, 3.0), (-40.0, 30.0), (12.0, 1.0)] {
        let theta = [0.0, 0.0, 0.1, 0.2];
        let mut f = held(theta, 1.0);
        f.learn(y, 1.0, lw, false);
        let got = f.fit.as_ref().unwrap().theta;
        let h = full(&info_at(lw, &theta));
        let gradient = |c: &[f64; 4]| {
            let d = [0, 1, 2, 3].map(|k| c[k] - theta[k]);
            let pull = mat_vec(&h, &d);
            let g = eval(y, c).unwrap().g;
            [0, 1, 2, 3].map(|k| g[k] - pull[k])
        };
        let (at_start, at_end) = (gradient(&theta), gradient(&got));
        let size = at_start.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let free = free_at(&got, &at_end, false);
        for k in (0..4).filter(|&k| free[k]) {
            assert!(
                at_end[k].abs() < 1e-5 * size,
                "{y} {lw} slot {k}: {at_end:?} from {at_start:?} at {got:?}"
            );
        }
    }
}

/// The lattice row's probability is the distribution function's difference
/// over the cell, also where the cell holds the density's piece boundary
/// `b z + a = 0`, which the quadrature splits at, and on cells many scales
/// wide, where not splitting there costs digits.
#[test]
fn a_cells_probability_is_the_difference_of_the_distribution_function() {
    for theta in [
        [0.0, 0.0, 0.2, 0.3],
        [0.3, 0.0, 0.05, -0.8],
        [0.0, 0.0, 0.3, 0.9],
    ] {
        let sh = Shape::new(theta[2], theta[3]);
        let s = libm::exp(ln_sd(&theta));
        let kink = theta[0] - s * sh.a / sh.b;
        for width in [0.5, 1.0, 3.0] {
            for y in [kink, kink + 0.3 * width, kink - 0.4 * width] {
                let z = |x: f64| (x - theta[0]) / s;
                let want = sh.cdf_sf(z(y + 0.5 * width)).0 - sh.cdf_sf(z(y - 0.5 * width)).0;
                let got = libm::exp(eval_lattice(y, &theta, width).unwrap().0);
                assert!(
                    (got / want - 1.0).abs() < 1e-8,
                    "{theta:?} width {width} at {y}: {got} {want}"
                );
            }
        }
    }
}

/// The lattice information sums its far tails in coarse bins read at the
/// continuous density's score, `eval`'s, in the stepped coordinates. This
/// checks that choice alone: the expected sum is the same walk as the code's,
/// with that score named for its tails.
#[test]
fn the_lattice_informations_tails_read_the_densitys_score() {
    let (theta, width) = ([0.0, 0.0, 0.3, 0.9], 1.0);
    let sh = Shape::new(theta[2], theta[3]);
    let s = libm::exp(ln_sd(&theta));
    let want = lattice::phase_avg_info(
        theta[0],
        s,
        width,
        info_at(1.0, &theta),
        |y| eval_lattice(y, &theta, width),
        |x| sh.cdf_sf((x - theta[0]) / s),
        |x| eval(x, &theta).map(|e| e.g),
    )
    .unwrap();
    let got = info_lattice(&theta, width).unwrap();
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-9 * w.abs().max(1.0), "slot {k}: {g} {w}");
    }
}
