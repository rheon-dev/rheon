//! The constraint settings' refusals, the row-rank test and the projection's
//! shape guards, each on both sides of its bound.

use super::*;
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
