//! The LU solve and its refinement against their definitions: faer's LU, the
//! pivot rule, and each equation met to the rounding of its own terms.

use super::*;
use crate::oracle;

/// The componentwise backward error `max_i |b - A x|_i / (|A| |x| + |b|)_i`,
/// 0 where an equation is met exactly.
fn backward_error(a: &[f64], b: &[f64], x: &[f64]) -> f64 {
    let n = b.len();
    (0..n)
        .map(|i| {
            let row = &a[i * n..(i + 1) * n];
            let (mut r, mut size) = (b[i], b[i].abs());
            for (a, x) in row.iter().zip(x) {
                r -= a * x;
                size += (a * x).abs();
            }
            if r == 0.0 { 0.0 } else { r.abs() / size }
        })
        .fold(0.0, f64::max)
}

/// A random square system of order `n`, its rows scaled by powers of ten
/// spread over `spread` decades.
fn system(g: &mut crate::SplitMix64, n: usize, spread: f64) -> (Vec<f64>, Vec<f64>) {
    let mut a = Vec::with_capacity(n * n);
    let mut b = Vec::with_capacity(n);
    for _ in 0..n {
        let s = 10f64.powf(spread * (g.uniform() - 0.5));
        a.extend((0..n).map(|_| s * (2.0 * g.uniform() - 1.0)));
        b.push(s * (2.0 * g.uniform() - 1.0));
    }
    (a, b)
}

/// The solve is faer's, rows exchanged where the leading entry is small or 0.
#[test]
fn the_elimination_is_the_oracles_solve() {
    let mut g = crate::SplitMix64::new(71);
    for n in 1..=6 {
        for case in 0..40 {
            let (mut a, b) = system(&mut g, n, 0.0);
            if case % 3 == 0 {
                a[0] = 0.0;
            }
            if n == 1 && a[0] == 0.0 {
                continue;
            }
            let want = oracle::solve(&a, &b);
            let size = want.iter().fold(1.0, |m: f64, v| m.max(v.abs()));
            let got = lu_solve(&a, n, &b).unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-9 * size, "{n} {case}: {g} {w}");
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
