//! The LU solve and its refinement against their definitions: faer's LU, the
//! pivot rule, and each equation met to the rounding of its own terms.

use super::*;
use crate::oracle;

/// The componentwise backward error `max_i |b - A x|_i / (|A| |x| + |b|)_i`,
/// each equation's terms summed exactly; 0 where one is met.
fn backward_error(a: &[f64], b: &[f64], x: &[f64]) -> f64 {
    let n = b.len();
    (0..n)
        .map(|i| {
            let t: Vec<f64> = (0..n).map(|j| a[i * n + j] * x[j]).collect();
            let size = b[i].abs() + t.iter().map(|t| t.abs()).sum::<f64>();
            let r = (b[i] - oracle::sum(t)).abs();
            if r == 0.0 { 0.0 } else { r / size }
        })
        .fold(0.0, f64::max)
}

/// A random square system of order `n`.
fn system(g: &mut crate::SplitMix64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let a = (0..n * n).map(|_| 2.0 * g.uniform() - 1.0).collect();
    let b = (0..n).map(|_| 2.0 * g.uniform() - 1.0).collect();
    (a, b)
}

/// The solve is faer's, rows exchanged where the leading entry is small or 0.
#[test]
fn the_elimination_is_the_oracles_solve() {
    let mut g = crate::SplitMix64::new(71);
    for n in 1..=6 {
        for case in 0..40 {
            let (mut a, b) = system(&mut g, n);
            // A 1 x 1 system of a zero entry has no solution.
            if case % 3 == 0 && n > 1 {
                a[0] = 0.0;
            }
            let want = oracle::solve(&a, &b);
            // The oracle's own error, from its residual, a few times over for
            // the elimination's, which runs the same algorithm.
            let err = oracle::solve_error(&a, &b, &want);
            let got = lu_solve(&a, n, &b).unwrap();
            for ((g, w), e) in got.iter().zip(&want).zip(&err) {
                assert!(
                    (g - w).abs() <= 8.0 * e + 16.0 * oracle::U * w.abs(),
                    "{n} {case}: {g} {w} {e:e}"
                );
            }
        }
    }
    // The largest entry of each column is the pivot: without it the answer to
    // this system has no digit right.
    let got = lu_solve(&[1e-20, 1.0, 1.0, 1.0], 2, &[1.0, 2.0]).unwrap();
    assert!(
        (got[0] - 1.0).abs() < 1e-12 && (got[1] - 1.0).abs() < 1e-12,
        "{got:?}"
    );
}

/// A column with no pivot, or no finite one, and an answer past the doubles
/// give `None`.
#[test]
fn a_system_with_no_solution_in_the_doubles_is_refused() {
    let inf = f64::INFINITY;
    for (a, b) in [
        ([0.0, 1.0, 0.0, 1.0], [1.0, 1.0]),
        ([1.0, 2.0, 2.0, 4.0], [1.0, 1.0]),
        ([inf, 0.0, 0.0, 1.0], [1.0, 1.0]),
        ([1.0, 0.0, 0.0, f64::NAN], [1.0, 1.0]),
        ([1e-300, 0.0, 0.0, 1.0], [1e300, 1.0]),
    ] {
        assert_eq!(lu_solve(&a, 2, &b), None, "{a:?}");
        assert_eq!(lu_solve_refined(&a, 2, &b), None, "{a:?}");
    }
}

/// A step that exactly halves the worst residual is taken: here the first
/// equation is missed whole, then by half of its terms, then met.
#[test]
fn a_step_that_exactly_halves_the_residual_is_taken() {
    let (a, b) = ([1.0, 0.0, 3.0, 7.0], [1.0, 2f64.powi(106)]);
    let alone = lu_solve(&a, 2, &b).unwrap();
    assert_eq!(backward_error(&a, &b, &alone), 1.0);
    let x = lu_solve_refined(&a, 2, &b).unwrap();
    assert_eq!(x[0], 1.0);
    assert_eq!(backward_error(&a, &b, &x), 0.0);
}

/// Systems whose elimination leaves one equation far from its own terms,
/// found by searching sparse matrices of entries spread over 20 decades.
fn short_of_their_terms() -> [([f64; 16], [f64; 4]); 3] {
    [
        (
            [
                0.0,
                0.0,
                0.00030000000000000003,
                -3.0,
                -0.0002,
                0.0,
                -30000.0,
                3e-12,
                -2.0,
                2.0,
                2.0,
                -100000000.0,
                0.0,
                -0.0001,
                2.0,
                0.0,
            ],
            [3.0, -1.0, 100000000.0, 1e-08],
        ),
        (
            [
                -1e-08,
                -300000000.0,
                0.0,
                0.0,
                -1.0,
                3.0,
                -10000.0,
                2e-08,
                -1.0,
                -1.0,
                0.0,
                0.0,
                1e-08,
                -100000000.0,
                -20000.0,
                2.0,
            ],
            [3.0, 1e-08, 0.0, 100000000.0],
        ),
        (
            [
                0.0, 0.0, -1e-08, 1.0, 0.0, 1e-08, 0.0, 30000.0, -0.0001, 1e-12, 2e-12, 0.0, 1.0,
                -2.0, 3.0, -3e-12,
            ],
            [1.0, 1.0, 1e-08, -1.0],
        ),
    ]
}

/// The refined solve meets each equation to the rounding of its own terms
/// where the elimination alone does not, and eliminates the matrix once.
#[test]
fn the_refined_solve_meets_every_equation_to_its_own_rounding() {
    for (case, (a, b)) in short_of_their_terms().iter().enumerate() {
        let plain = lu_solve(a, 4, b).unwrap();
        let before = backward_error(a, b, &plain);
        assert!(before > 1e-10, "{case}: {before:e}");
        FACTORED.set(0);
        let x = lu_solve_refined(a, 4, b).unwrap();
        assert_eq!(FACTORED.get(), 1, "{case}");
        let after = backward_error(a, b, &x);
        assert!(after <= 1e-15, "{case}: {after:e} after {before:e}");
    }
    // A system solved exactly is its own refinement.
    let exact = lu_solve_refined(&[2.0, 0.0, 0.0, 4.0], 2, &[2.0, 4.0]).unwrap();
    assert_eq!(exact, [1.0, 1.0]);
}

/// The walk gives no answer where another set may pass as well: a set with a
/// multiplier of 0, or one whose point meets a constraint beside its own.
#[test]
fn the_walk_defers_where_a_multiplier_is_zero() {
    // x1 >= 0, x2 >= 0; the point nearest (-1, 0) is (0, 0), on both, with
    // the second's multiplier 0.
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.0, 0.0],
        n: 2,
    };
    let unit = [1.0, 0.0, 0.0, 1.0];
    for start in [vec![0, 1], vec![0]] {
        assert_eq!(
            set.walk_from(start.clone(), &[-1.0, 0.0], &unit),
            None,
            "{start:?}"
        );
    }
    // Both multipliers above 0, the point is the walk's.
    assert_eq!(
        set.walk_from(vec![0, 1], &[-1.0, -1.0], &unit),
        Some(vec![0.0, 0.0])
    );
}

/// The next set holds the constraints a point breaks and those of its own with
/// a multiplier above 0, so one of multiplier 0 is dropped and costs no solve.
#[test]
fn the_walk_drops_a_constraint_of_multiplier_zero() {
    // x1 >= 0, x2 >= 0 in the metric [[1, -1/2], [-1/2, 1]], from (-1, 0) on
    // the plane x2 = 0, where its multiplier is 0 and x1 >= 0 is broken. The
    // point on x1 = 0 alone is (0, 1/2), inside x2 >= 0: two solves.
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.0, 0.0],
        n: 2,
    };
    let metric = [1.0, -0.5, -0.5, 1.0];
    FACTORED.set(0);
    let got = set.walk_from(vec![1], &[-1.0, 0.0], &metric).unwrap();
    assert_eq!(FACTORED.get(), 2);
    assert!(
        got[0].abs() < 1e-15 && (got[1] - 0.5).abs() < 1e-15,
        "{got:?}"
    );
}
