//! The constraint settings' refusals, the row-rank test and the projection's
//! shape guards, each on both sides of its bound.

use super::*;
use crate::oracle;
use crate::solve::SpdFactor;

fn lc(matrix: &[&[f64]], rhs: &[f64]) -> LinearConstraints {
    LinearConstraints {
        matrix: matrix.iter().map(|r| r.to_vec()).collect(),
        rhs: rhs.to_vec(),
    }
}

/// As many rows as features is a legal set of constraints, one more is not.
#[test]
fn as_many_constraints_as_features_are_taken_and_one_more_is_not() {
    lc(&[&[1.0, 0.0], &[0.0, 1.0]], &[0.0, 0.0])
        .validate("ewridge", 2)
        .unwrap();
    let e = lc(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]], &[0.0, 0.0, 0.0])
        .validate("ewridge", 2)
        .unwrap_err();
    assert!(e.contains("at most 2"), "{e}");
    // Too many rows is refused for that alone, not also for their rank.
    assert!(!e.contains("linearly dependent"), "{e}");
}

/// A shape that does not fit is refused for itself, and the rank of its rows
/// is judged only once every row is sound.
#[test]
fn an_unsound_row_is_not_also_reported_as_dependent() {
    let e = lc(&[&[1.0, 0.0], &[0.0, 0.0]], &[0.0, 0.0])
        .validate("ewridge", 2)
        .unwrap_err();
    assert!(e.contains("all zeros"), "{e}");
    assert!(!e.contains("linearly dependent"), "{e}");
}

/// Rows in one plane are dependent however near each other: the second
/// pivot's residual is small, and the pivot row is scaled to unit length
/// before the third is read against it.
#[test]
fn rows_near_each_other_in_one_plane_are_counted_dependent() {
    let (a, b) = (0.1f64, 0.2f64);
    let e = lc(
        &[
            &[1.0, 0.0, 0.0],
            &[a.cos(), a.sin(), 0.0],
            &[b.cos(), b.sin(), 0.0],
        ],
        &[0.0, 0.0, 0.0],
    )
    .validate("ewridge", 3)
    .unwrap_err();
    assert!(e.contains("rank 2 for 3 rows"), "{e}");
    // The same three with the third out of the plane are independent.
    lc(
        &[
            &[1.0, 0.0, 0.0],
            &[a.cos(), a.sin(), 0.0],
            &[b.cos(), b.sin(), 0.5],
        ],
        &[0.0, 0.0, 0.0],
    )
    .validate("ewridge", 3)
    .unwrap();
}

/// The projection is built only from shapes that fit, `q` from 1 to `d`,
/// `C` of `q d` numbers and `r` of `q`: where they fix everything (`q = d`)
/// it moves any solution to the constrained point.
#[test]
fn a_projection_is_built_from_shapes_that_fit_and_no_other() {
    let h = [2.0, 0.0, 0.0, 3.0];
    let f = SpdFactor::of(&h, 2).unwrap();
    let id = vec![1.0, 0.0, 0.0, 1.0];
    let p = ConstraintProj::from_spd_factor(&f, id.clone(), vec![5.0, -7.0], 2, 2).unwrap();
    let mut x = vec![100.0, 100.0];
    p.project_solution(&mut x);
    assert!(
        (x[0] - 5.0).abs() < 1e-12 && (x[1] + 7.0).abs() < 1e-12,
        "{x:?}"
    );
    let none = |c: Vec<f64>, r: Vec<f64>, d: usize, q: usize| {
        ConstraintProj::from_spd_factor(&f, c, r, d, q).is_none()
    };
    assert!(none(vec![], vec![], 2, 0), "no constraint");
    assert!(none(vec![1.0, 0.0], vec![0.0], 2, 2), "C short");
    assert!(none(vec![1.0, 0.0, 0.0], vec![0.0], 2, 1), "C long");
    assert!(none(id.clone(), vec![0.0], 2, 2), "r short");
    assert!(none(vec![1.0, 0.0], vec![0.0, 0.0], 2, 1), "r long");
}

/// `a b`, row-major, `m x n` by `n x k`.
fn mul(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    (0..m * k)
        .map(|at| {
            let (i, j) = (at / k, at % k);
            (0..n).map(|t| a[i * n + t] * b[t * k + j]).sum()
        })
        .collect()
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..n * m).map(|at| a[(at % m) * n + at / m]).collect()
}

/// A system of order 4 with three constraints: `H = RᵀR` from an upper
/// triangle written first, so that no factorisation of ours is in the
/// data, and the closed form of the constrained fit by faer's inverse.
struct Case {
    h: Vec<f64>,
    packed: Vec<f64>,
    c: Vec<f64>,
    r: Vec<f64>,
    /// `H⁻¹ − H⁻¹ Cᵀ (C H⁻¹ Cᵀ)⁻¹ C H⁻¹`.
    hc: Vec<f64>,
    /// `H⁻¹ Cᵀ (C H⁻¹ Cᵀ)⁻¹`, `4 x 3`.
    gain: Vec<f64>,
    /// `diag(Cᵀ M⁻¹ C H⁻¹)`.
    oblique: Vec<f64>,
}

fn case() -> Case {
    let upper = [
        [2.0, 0.3, -0.5, 0.1],
        [0.0, 1.5, 0.4, -0.2],
        [0.0, 0.0, 1.2, 0.6],
        [0.0, 0.0, 0.0, 0.9],
    ];
    let rm: Vec<f64> = upper.concat();
    let h = mul(&transpose(&rm, 4, 4), &rm, 4, 4, 4);
    let packed: Vec<f64> = (0..4).flat_map(|i| upper[i][i..].to_vec()).collect();
    let c = vec![
        1.0, 1.0, 0.0, 0.0, //
        0.0, 1.0, -1.0, 0.5, //
        0.2, 0.0, 1.0, 1.0,
    ];
    let r = vec![1.0, -0.5, 2.0];
    let hi = oracle::inverse(&h);
    let ct = transpose(&c, 3, 4);
    let m = mul(&mul(&c, &hi, 3, 4, 4), &ct, 3, 4, 3);
    let gain = mul(&mul(&hi, &ct, 4, 4, 3), &oracle::inverse(&m), 4, 3, 3);
    let back = mul(&gain, &mul(&c, &hi, 3, 4, 4), 4, 3, 4);
    let hc = hi.iter().zip(&back).map(|(a, b)| a - b).collect();
    let q = mul(
        &mul(&ct, &oracle::inverse(&m), 4, 3, 3),
        &mul(&c, &hi, 3, 4, 4),
        4,
        3,
        4,
    );
    let oblique = (0..4).map(|i| q[i * 5]).collect();
    Case {
        h,
        packed,
        c,
        r,
        hc,
        gain,
        oblique,
    }
}

fn near(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{what}: {got:?} {want:?}"
        );
    }
}

/// Both forms of the projection, from the factor and from the packed upper
/// triangle, give the constrained least-squares closed form: the solution,
/// the quadratic form, the solve, the diagonal and the oblique shares.
#[test]
fn the_projection_is_the_constrained_closed_form_from_either_factor() {
    let k = case();
    let f = SpdFactor::of(&k.h, 4).unwrap();
    let spd = ConstraintProj::from_spd_factor(&f, k.c.clone(), k.r.clone(), 4, 3).unwrap();
    let upper =
        ConstraintProj::from_upper_packed(&k.packed, 4, k.c.clone(), k.r.clone(), 3).unwrap();
    assert_eq!((spd.n_constraints(), upper.n_constraints()), (3, 3));
    let x = [0.7, -1.2, 0.4, 2.0];
    let miss: Vec<f64> = mul(&k.c, &x, 3, 4, 1)
        .iter()
        .zip(&k.r)
        .map(|(a, b)| a - b)
        .collect();
    let want: Vec<f64> = x
        .iter()
        .zip(mul(&k.gain, &miss, 4, 3, 1))
        .map(|(a, b)| a - b)
        .collect();
    let v = [1.0, 0.5, -2.0, 3.0];
    let solve = mul(&k.hc, &v, 4, 4, 1);
    let quad: f64 = v.iter().zip(&solve).map(|(a, b)| a * b).sum();
    let diag: Vec<f64> = (0..4).map(|i| k.hc[i * 5]).collect();
    for p in [&spd, &upper] {
        let mut got = x.to_vec();
        p.project_solution(&mut got);
        near(&got, &want, "solution");
        near(&p.oblique_proj_diag(), &k.oblique, "oblique");
    }
    near(&[spd.projected_quad_spd(&f, &v)], &[quad], "quad");
    near(&spd.projected_solve_spd(&f, &v), &solve, "solve");
    near(&spd.projected_inverse_diagonal_spd(&f), &diag, "diagonal");
    near(
        &upper.projected_inverse_diagonal_upper(&k.packed),
        &diag,
        "diagonal, upper",
    );
    let mut sc = ProjScratch::default();
    let mut u = Vec::new();
    let q = upper
        .projected_solve_upper_in(&k.packed, &v, &mut sc, &mut u)
        .unwrap();
    near(&[q], &[quad], "quad, upper");
    near(&u, &solve, "solve, upper");
}

/// The packed-factor form is built only from shapes that fit, as the
/// factor's is.
#[test]
fn a_projection_from_a_packed_factor_is_built_from_shapes_that_fit() {
    // R = diag(2, 3), packed as (2, 0, 3).
    let r = [2.0, 0.0, 3.0];
    let id = vec![1.0, 0.0, 0.0, 1.0];
    let p = ConstraintProj::from_upper_packed(&r, 2, id.clone(), vec![5.0, -7.0], 2).unwrap();
    let mut x = vec![100.0, 100.0];
    p.project_solution(&mut x);
    near(&x, &[5.0, -7.0], "q = d");
    let none = |c: Vec<f64>, rhs: Vec<f64>, d: usize, q: usize| {
        ConstraintProj::from_upper_packed(&r, d, c, rhs, q).is_none()
    };
    assert!(none(vec![], vec![], 2, 0), "no constraint");
    assert!(none(vec![1.0, 0.0], vec![0.0], 2, 2), "C short");
    assert!(none(vec![1.0, 0.0, 0.0], vec![0.0], 2, 1), "C long");
    assert!(none(id.clone(), vec![0.0], 2, 2), "r short");
    assert!(none(vec![1.0, 0.0], vec![0.0, 0.0], 2, 1), "r long");
}

/// A zero pivot the right-hand side does not lean on leaves that unknown at
/// 0 and solves the rest; one it leans on is refused. In both directions of
/// the substitution.
#[test]
fn a_zero_pivot_is_solved_only_where_nothing_leans_on_it() {
    // R = [[0, 0], [0, 2]], packed (0, 0, 2).
    let r = [0.0, 0.0, 2.0];
    let mut x = [9.0, 9.0];
    assert!(solve_upper_t_packed(&r, 2, &[0.0, 4.0], &mut x));
    assert_eq!(x, [0.0, 2.0]);
    let mut x = [9.0, 9.0];
    assert!(solve_upper_packed(&r, 2, &[0.0, 4.0], &mut x));
    assert_eq!(x, [0.0, 2.0]);
    assert!(!solve_upper_t_packed(&r, 2, &[1.0, 4.0], &mut x));
    assert!(!solve_upper_packed(&r, 2, &[1.0, 4.0], &mut x));
}

/// A column scale that is not a positive number refuses the constraint
/// matrix of the system; a sound one divides each weight.
#[test]
fn a_scale_that_is_not_positive_and_finite_refuses_the_systems_constraints() {
    let c = lc(&[&[3.0, 4.0]], &[1.0]);
    let build = |s: &[f64]| system_constraint_matrix(&c, &[0, 1], s, 0);
    assert_eq!(build(&[1.5, 2.0]), Some(vec![2.0, 2.0]));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(build(&[1.0, bad]), None, "scale {bad}");
    }
}
