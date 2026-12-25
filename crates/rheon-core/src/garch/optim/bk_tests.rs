//! The optimizer's parts against their definitions: the observed curvature
//! against the matrix a linear gradient has, the metric and face steps
//! against the optimality conditions solved by `crate::oracle`, and the list
//! of directions against what each entry is.

use super::*;
use crate::oracle;

/// `g(x) = −A x`, so the observed curvature is `(A + Aᵀ)/2` wherever `x`
/// is. `A` is not symmetric, and its off-diagonal entries differ from each
/// other, so a mistake in where an entry is written shows.
const A: [f64; 9] = [6.0, 1.0, 0.5, 2.0, 5.0, 1.5, 0.25, 0.75, 4.0];

fn linear(x: &[f64], _grad: bool) -> Eval {
    let g = (0..3)
        .map(|i| -(0..3).map(|j| A[i * 3 + j] * x[j]).sum::<f64>())
        .collect();
    Eval {
        f: 0.0,
        g,
        h: vec![0.0; 9],
    }
}

/// The curvature is minus the Jacobian of the gradient, symmetrized: on a
/// linear gradient `−A x`, `(A + Aᵀ)/2`, at any point and in any units.
#[test]
fn the_curvature_is_minus_the_gradients_jacobian_symmetrized() {
    let want: Vec<f64> = (0..9)
        .map(|k| 0.5 * (A[k] + A[(k % 3) * 3 + k / 3]))
        .collect();
    for (theta, units) in [
        ([0.3, -0.2, 0.7], [1.0, 1.0, 1.0]),
        ([0.0, 0.0, 0.0], [10.0, 1.0, 0.1]),
    ] {
        let got = curvature(&linear, &theta, &units).unwrap();
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-6, "{k}: {got:?} against {want:?}");
        }
    }
}

/// A probe at which `f` is not finite gives no curvature, on either side of
/// the point, though the gradients there would give a definite matrix.
#[test]
fn a_probe_without_a_finite_value_gives_no_curvature() {
    for side in [1.0, -1.0] {
        let obj = move |x: &[f64], g: bool| {
            let mut e = linear(x, g);
            if side * (x[0] - 0.3) > 0.0 {
                e.f = f64::NEG_INFINITY;
            }
            e
        };
        assert!(curvature(&obj, &[0.3, -0.2, 0.7], &[1.0; 3]).is_none());
    }
    assert!(curvature(&linear, &[0.3, -0.2, 0.7], &[1.0; 3]).is_some());
}

/// `α + β ≤ 1`, `α, β ≥ 0`.
fn simplex() -> HalfSpaces {
    HalfSpaces {
        a: vec![-1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        b: vec![-1.0, 0.0, 0.0],
        n: 2,
    }
}

/// The metric step is `P_M(θ + d) − θ`, the maximum over the set of the
/// quadratic model: its optimality conditions, solved by `oracle`, give the
/// same, on the face, off it, and where the step stays inside.
#[test]
fn the_metric_step_is_the_projection_in_the_metric_less_the_point() {
    let set = simplex();
    let m = [4.0, 1.0, 1.0, 2.0];
    for (theta, d) in [
        ([0.6, 0.4], [0.2, 0.3]),
        ([0.6, 0.4], [-0.1, 0.05]),
        ([0.3, 0.2], [0.05, 0.1]),
        ([0.5, 0.2], [-2.0, 0.4]),
    ] {
        let prop = [theta[0] + d[0], theta[1] + d[1]];
        let y = oracle::project_qp(&m, &prop, &set.a, &set.b, 1e-12).unwrap();
        let got = metric_newton(&set, &theta, &m, &d).unwrap();
        for j in 0..2 {
            assert!(
                (got[j] - (y[j] - theta[j])).abs() < 1e-9,
                "{theta:?} {d:?}: {got:?} against {y:?}"
            );
        }
    }
}

/// A step that projects back onto the point itself is no step.
#[test]
fn a_metric_step_that_does_not_move_is_none() {
    let set = HalfSpaces {
        a: vec![-1.0, 0.0],
        b: vec![-1.0],
        n: 2,
    };
    let m = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(metric_newton(&set, &[1.0, 0.5], &m, &[0.5, 0.0]), None);
}

/// The projection in an ill-conditioned metric can leave a hair outside the
/// set; the step is pushed back, so it ends inside. Here the metric's own
/// projection of `θ + d` passes `α + β ≤ 1` by about `5·10⁻¹⁰`.
#[test]
fn a_metric_step_ends_inside_the_set() {
    let set = simplex();
    let m = [
        256.812_514_879,
        -3.487_785_054,
        -3.487_785_054,
        0.048_287_619,
    ];
    let theta = [0.428_425_599_421, 0.571_574_400_579];
    let d = [-601.136_609_258, 110.244_894_848];
    let prop = [theta[0] + d[0], theta[1] + d[1]];
    let metric = set.project_metric(&prop, &m).unwrap();
    assert!(!set.holds(&metric, 1e-12), "the case: {metric:?}");
    let got = metric_newton(&set, &theta, &m, &d).unwrap();
    let end = [theta[0] + got[0], theta[1] + got[1]];
    assert!(set.holds(&end, 1e-12), "{end:?}");
    // The exact projection is the corner (0, 1).
    assert!(
        end[0].abs() < 1e-9 && (end[1] - 1.0).abs() < 1e-9,
        "{end:?}"
    );
}

/// `x₀ + x₁ ≤ 1` and `x ≥ 0` in three coordinates.
fn capped() -> HalfSpaces {
    HalfSpaces {
        a: vec![
            -1.0, -1.0, 0.0, //
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0,
        ],
        b: vec![-1.0, 0.0, 0.0, 0.0],
        n: 3,
    }
}

/// On a face, the step is the maximum of `gᵀd − ½ dᵀ M d` over the face's
/// directions (`a·d = 0` for the active row): its optimality conditions
/// `[M a; aᵀ 0][d; λ] = [g; 0]`, solved by `oracle`. The face has two
/// directions, so the basis's matrix is read in full.
#[test]
fn the_face_step_is_the_newton_step_within_the_face() {
    let set = capped();
    let m = [5.0, 1.0, 0.5, 1.0, 3.0, 0.8, 0.5, 0.8, 2.0];
    let g = [1.0, 2.0, -0.5];
    let theta = [0.6, 0.4, 0.5];
    // the face's normal, a = (1, 1, 0)
    let k = [
        m[0], m[1], m[2], 1.0, //
        m[3], m[4], m[5], 1.0, //
        m[6], m[7], m[8], 0.0, //
        1.0, 1.0, 0.0, 0.0,
    ];
    let want = oracle::solve(&k, &[g[0], g[1], g[2], 0.0]);
    for units in [[1.0, 1.0, 1.0], [1.0, 1.0, 10.0]] {
        let got = face_newton(&set, &theta, &units, &m, &g).unwrap();
        assert_eq!(got.len(), 3);
        for j in 0..3 {
            assert!(
                (got[j] - want[j]).abs() < 1e-8,
                "{units:?}: {got:?} against {want:?}"
            );
        }
    }
}

/// Off every face there is no face step, and none at a vertex, where the
/// active constraints leave no direction.
#[test]
fn there_is_no_face_step_off_a_face_or_at_a_vertex() {
    let set = simplex();
    let m = [4.0, 1.0, 1.0, 2.0];
    let g = [1.0, 2.0];
    assert_eq!(face_newton(&set, &[0.3, 0.2], &[1.0; 2], &m, &g), None);
    assert_eq!(face_newton(&set, &[1.0, 0.0], &[1.0; 2], &m, &g), None);
    // on one face alone, one direction
    assert!(face_newton(&set, &[0.6, 0.4], &[1.0; 2], &m, &g).is_some());
}

/// `M` and `g` of the direction tests, with every entry its own.
const M: [f64; 9] = [6.0, 1.0, 0.5, 1.0, 5.0, 1.5, 0.5, 1.5, 4.0];
const G: [f64; 3] = [0.7, -0.4, 1.1];

/// The scaled gradient `gⱼ / Mⱼⱼ`, the last direction tried.
fn scaled_gradient() -> Vec<f64> {
    (0..3).map(|j| G[j] / M[j * 3 + j]).collect()
}

fn assert_close(got: &[Vec<f64>], want: &[Vec<f64>]) {
    assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len(), "{got:?} against {want:?}");
        for (g, w) in g.iter().zip(w) {
            assert!((g - w).abs() < 1e-8, "{got:?} against {want:?}");
        }
    }
}

/// The directions: the step, Newton on the coordinates the projection does
/// not cut by more than half, the face step when given, and the scaled
/// gradient. With `x₀ ≤ 1` and the point on it, coordinate 0 is cut to
/// nothing by a step out of the bound, so Newton runs on coordinates 1 and 2.
#[test]
fn the_reduced_direction_is_newton_on_the_coordinates_left_free() {
    let project = |x: &[f64]| vec![x[0].min(1.0), x[1], x[2]];
    let theta = [1.0, 0.5, -0.3];
    let d = vec![0.2, 0.3, 0.4];
    let sub = [M[4], M[5], M[7], M[8]];
    let x = oracle::solve(&sub, &[G[1], G[2]]);
    let face = vec![9.0, 9.0, 9.0];
    let got = directions(d.clone(), &G, &M, &theta, &project, Some(face.clone()));
    let want = [d, vec![0.0, x[0], x[1]], face, scaled_gradient()];
    assert_close(&got, &want);
}

/// A coordinate the step does not move is not free; a coordinate the
/// projection cuts to exactly half is.
#[test]
fn a_coordinate_is_free_where_the_projection_keeps_half_its_move() {
    // coordinate 0 does not move: Newton on 1 and 2
    let free = |x: &[f64]| x.to_vec();
    let d = vec![0.0, 0.3, 0.4];
    let sub = [M[4], M[5], M[7], M[8]];
    let x = oracle::solve(&sub, &[G[1], G[2]]);
    let got = directions(d.clone(), &G, &M, &[0.1, 0.2, 0.3], &free, None);
    assert_close(&got, &[d, vec![0.0, x[0], x[1]], scaled_gradient()]);
    // coordinate 0 cut to half of its move, exactly, at 0: still free, so
    // every coordinate is, and there is no reduced direction
    let half = |x: &[f64]| vec![0.5 * x[0], x[1], x[2]];
    let d = vec![0.2, 0.3, 0.4];
    let got = directions(d.clone(), &G, &M, &[0.0, 0.2, 0.3], &half, None);
    assert_close(&got, &[d, scaled_gradient()]);
}

/// With every coordinate free the reduced direction would repeat the step,
/// and with none it would be nothing: neither is listed.
#[test]
fn no_reduced_direction_with_every_coordinate_free_or_none() {
    let d = vec![0.2, 0.3, 0.4];
    let free = |x: &[f64]| x.to_vec();
    let got = directions(d.clone(), &G, &M, &[0.1, 0.2, 0.3], &free, None);
    assert_close(&got, &[d.clone(), scaled_gradient()]);
    let pinned = |_: &[f64]| vec![0.1, 0.2, 0.3];
    let got = directions(d.clone(), &G, &M, &[0.1, 0.2, 0.3], &pinned, None);
    assert_close(&got, &[d, scaled_gradient()]);
}

/// From a point on a face the fit reaches the face's optimum, the maximum of
/// a quadratic over the set (`oracle` solves it) with its own maximum past a
/// coupled bound. The Newton step projected in the Euclidean metric lands on
/// another point of the face and stops there.
#[test]
fn a_fit_from_a_face_reaches_the_faces_optimum() {
    let set = simplex();
    let m = [4.0, 1.0, 1.0, 2.0];
    let c = [0.9, 0.6];
    let obj = move |x: &[f64], _grad: bool| {
        let d = [x[0] - c[0], x[1] - c[1]];
        let md = [m[0] * d[0] + m[1] * d[1], m[2] * d[0] + m[3] * d[1]];
        Eval {
            f: -0.5 * (d[0] * md[0] + d[1] * md[1]),
            g: vec![-md[0], -md[1]],
            h: m.to_vec(),
        }
    };
    let want = oracle::project_qp(&m, &c, &set.a, &set.b, 1e-12).unwrap();
    let project = |x: &[f64]| set.project(x);
    let fit = maximize(&obj, &project, &[vec![0.5, 0.5]], &[1.0, 1.0], Some(&set)).unwrap();
    for j in 0..2 {
        assert!(
            (fit.theta[j] - want[j]).abs() < 1e-9,
            "{:?} {want:?}",
            fit.theta
        );
    }
}

/// Armijo's rule asks a rise of `10⁻⁴` of the step's slope, so ten times the
/// slope asks ten times the rise. From 0 with slope 10 the full step, to 1,
/// rose by `5·10⁻⁴`, short of the `10⁻³` asked, and the half step is taken.
#[test]
fn the_rise_armijo_asks_grows_with_the_slope() {
    // (x, f, g, h): every probe of the curvature is elsewhere, so `h` is read
    let at = [
        (0.0, 0.0, 10.0, 10.0),
        (1.0, 5e-4, 0.0, 10.0),
        (0.5, 2.5, 0.0, 10.0),
    ];
    let obj = |x: &[f64], _grad: bool| {
        let (f, g, h) = at
            .iter()
            .find(|p| (p.0 - x[0]).abs() < 1e-8)
            .map_or((f64::NAN, 0.0, 0.0), |p| (p.1, p.2, p.3));
        Eval {
            f,
            g: vec![g],
            h: vec![h],
        }
    };
    let free = |x: &[f64]| x.to_vec();
    let fit = maximize(&obj, &free, &[vec![0.0]], &[1.0], None).unwrap();
    assert!((fit.theta[0] - 0.5).abs() < 1e-8, "{:?}", fit.theta);
    assert_eq!(fit.f, 2.5);
}
