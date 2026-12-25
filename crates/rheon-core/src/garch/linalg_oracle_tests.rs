//! `garch::linalg` against `crate::oracle`: faer's LU for every solve and
//! its brute-force KKT projection for every projection, neither of which
//! shares arithmetic with the Cholesky, the LU or the sweeps under test.

use super::linalg::{
    HalfSpaces, KKT_SOLVES, active, backward, chol_solve, chol_solve_in, cholesky, face_basis,
    forward, lu_solve, pivots_clear, ridged, unpack,
};
use crate::oracle;

/// A seeded stream of numbers in `(-1, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// A symmetric positive definite `n × n` matrix, `B Bᵀ + D`.
fn spd(r: &mut Rng, n: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..n * n).map(|_| r.next()).collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (0..n).map(|k| b[i * n + k] * b[j * n + k]).sum();
        }
        a[i * n + i] += 0.2 + i as f64 * 0.1;
    }
    a
}

fn all_near(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{what}: {got:?} against {want:?}"
        );
    }
}

/// The factor is lower triangular with `L Lᵀ = A`; a matrix with a pivot
/// that is 0, negative, infinite or not a number has none. Each solve is
/// faer's: `L z = b`, `Lᵀ x = z`, `A x = b`, and `chol_solve_in` leaves its
/// vector as it was where the matrix is not positive definite.
#[test]
fn a_cholesky_factor_and_its_solves_are_the_definitions() {
    let mut r = Rng(7);
    for n in 1..=5 {
        let a = spd(&mut r, n);
        let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
        let l = cholesky(&a, n).unwrap();
        for i in 0..n {
            for j in 0..n {
                if j > i {
                    assert_eq!(l[i * n + j], 0.0, "{n} {i} {j}");
                }
                let v: f64 = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
                assert!((v - a[i * n + j]).abs() < 1e-13, "{n} {i} {j}");
            }
        }
        let lt: Vec<f64> = (0..n * n).map(|ij| l[(ij % n) * n + ij / n]).collect();
        all_near(
            &forward(&l, n, &b),
            &oracle::solve(&l, &b),
            1e-12,
            "forward",
        );
        all_near(
            &backward(&l, n, &b),
            &oracle::solve(&lt, &b),
            1e-12,
            "backward",
        );
        let want = oracle::solve(&a, &b);
        all_near(&chol_solve(&a, n, &b).unwrap(), &want, 1e-11, "chol");
        let mut x = b.clone();
        let mut scratch = vec![9.0; 3];
        assert!(chol_solve_in(&a, n, &mut x, &mut scratch));
        all_near(&x, &want, 1e-11, "chol in place");
    }
    for (a, n) in [
        (vec![0.0], 1),
        (vec![-1.0], 1),
        (vec![f64::INFINITY], 1),
        (vec![f64::NAN], 1),
        (vec![1.0, 1.0, 1.0, 1.0], 2),
        (vec![1.0, 2.0, 2.0, 1.0], 2),
    ] {
        assert!(cholesky(&a, n).is_none(), "{a:?}");
        assert!(chol_solve(&a, n, &vec![1.0; n]).is_none(), "{a:?}");
        let mut x = vec![0.5; n];
        assert!(!chol_solve_in(&a, n, &mut x, &mut Vec::new()));
        assert_eq!(x, vec![0.5; n], "{a:?}");
    }
}

/// The LU solve pivots on the largest entry of a column, so a zero or tiny
/// leading entry costs nothing, and its answer is faer's; a matrix with no
/// solution, or with a pivot that is not finite, has none.
#[test]
fn an_lu_solve_is_faers_and_pivots_where_it_must() {
    let mut r = Rng(11);
    for n in 1..=6 {
        for _ in 0..6 {
            let mut a: Vec<f64> = (0..n * n).map(|_| r.next()).collect();
            let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
            // a zero where the first pivot would be
            if n > 1 {
                a[0] = 0.0;
            }
            let want = oracle::solve(&a, &b);
            let got = lu_solve(&a, n, &b).unwrap();
            let bound = 1e-9 * want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= bound, "{n}: {got:?} {want:?}");
            }
        }
    }
    all_near(
        &lu_solve(&[1e-20, 1.0, 1.0, 1.0], 2, &[1.0, 2.0]).unwrap(),
        &[1.0, 1.0],
        1e-12,
        "a tiny leading entry",
    );
    for (a, b) in [
        (vec![1.0, 2.0, 2.0, 4.0], vec![1.0, 1.0]),
        (vec![0.0, 0.0, 0.0, 1.0], vec![1.0, 1.0]),
        (vec![f64::INFINITY, 0.0, 0.0, 1.0], vec![1.0, 1.0]),
        (vec![f64::NAN, 0.0, 0.0, 1.0], vec![1.0, 1.0]),
        (vec![1.0, 0.0, 0.0, 1.0], vec![f64::INFINITY, 1.0]),
    ] {
        assert!(lu_solve(&a, 2, &b).is_none(), "{a:?}");
    }
}

/// A packed lower triangle unpacks to its symmetric matrix, and the ridge
/// raises each diagonal entry by a share of its own size.
#[test]
fn a_packed_matrix_unpacks_and_a_ridge_raises_the_diagonal() {
    assert_eq!(
        unpack(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3),
        [1.0, 2.0, 4.0, 2.0, 3.0, 5.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        ridged(&[2.0, 7.0, 7.0, -4.0], 2, 0.5),
        [3.0, 7.0, 7.0, -2.0]
    );
}

/// `pivots_clear` reads each Cholesky pivot `L_ii²`, which is `1 /
/// (A_i⁻¹)_ii` of the leading `i × i` block (faer's inverse), against
/// `floor` times the largest diagonal entry: true just under the smallest
/// pivot's share, false just over it.
#[test]
fn the_pivot_rule_reads_the_smallest_leading_pivot_against_the_largest_entry() {
    let mut r = Rng(23);
    for n in 1..=5 {
        for _ in 0..8 {
            let mut a = spd(&mut r, n);
            // the largest diagonal entry is not the first
            let at = n / 2;
            for k in 0..n {
                a[at * n + k] *= 3.0;
                a[k * n + at] *= 3.0;
            }
            let top = (0..n).map(|i| a[i * n + i]).fold(0.0, f64::max);
            let least = (1..=n)
                .map(|i| {
                    let block: Vec<f64> = (0..i * i).map(|ij| a[(ij / i) * n + ij % i]).collect();
                    1.0 / oracle::inverse(&block)[i * i - 1]
                })
                .fold(f64::INFINITY, f64::min);
            assert!(least > 0.0, "{least}");
            assert!(
                pivots_clear(&a, n, least / top * (1.0 - 1e-6)),
                "{n}: {least} {top}"
            );
            assert!(
                !pivots_clear(&a, n, least / top * (1.0 + 1e-6)),
                "{n}: {least} {top}"
            );
        }
    }
    // a pivot at the floor's share is not above it
    assert!(!pivots_clear(&[1.0, 0.0, 0.0, 0.25], 2, 0.25));
    assert!(pivots_clear(&[1.0, 0.0, 0.0, 0.2500001], 2, 0.25));
    // no positive finite diagonal entry, or an infinite one below another
    for a in [
        vec![0.0, 0.0, 0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -2.0],
        vec![f64::INFINITY, 0.0, 0.0, 1.0],
        vec![1.0, 0.0, 0.0, f64::INFINITY],
    ] {
        assert!(!pivots_clear(&a, 2, 1e-10), "{a:?}");
    }
}

fn set(n: usize, rows: &[&[f64]], b: &[f64]) -> HalfSpaces {
    HalfSpaces {
        a: rows.concat(),
        b: b.to_vec(),
        n,
    }
}

/// A constraint is active at `x` where its slack is at most `10⁻⁹` of its
/// size in the coordinates' units, `Σ |a_j| u_j + |b|`.
#[test]
fn a_constraint_is_active_at_a_slack_of_a_billionth_of_its_size() {
    // x0 >= 3 and -2 x1 >= -5, in units (10, 4): sizes 13 and 13
    let s = set(2, &[&[1.0, 0.0], &[0.0, -2.0]], &[3.0, -5.0]);
    let u = [10.0, 4.0];
    let at = |a: f64, b: f64| active(&s, &[3.0 + a, 2.5 - b / 2.0], &u);
    assert_eq!(at(0.0, 0.0), [0, 1]);
    assert_eq!(at(1.2e-8, 1.2e-8), [0, 1]);
    assert_eq!(at(1.4e-8, 1.2e-8), [1]);
    assert_eq!(at(1.2e-8, 1.4e-8), [0]);
    assert!(at(1.4e-8, 1.4e-8).is_empty());
    // a broken constraint is active too
    assert_eq!(at(-1.0, 1.0), [0]);
}

/// The face's basis spans the directions the active rows leave free: each
/// meets every active row at 0, the count is the coordinates less the rank
/// of the active rows, and the basis is orthonormal in the coordinates
/// divided by their units (a unit that is not a positive number read as 1).
#[test]
fn a_face_basis_is_orthonormal_in_units_and_lies_on_the_active_face() {
    // omega >= 0.1, alpha >= 0, beta >= 0, alpha + beta <= 0.9999, and
    // the redundant -2 (alpha + beta) >= -1.9998
    let s = set(
        3,
        &[
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, -1.0],
            &[0.0, -2.0, -2.0],
        ],
        &[0.1, 0.0, 0.0, -0.9999, -1.9998],
    );
    let cases: [(&[f64], [f64; 3], usize); 6] = [
        // nothing active: the three unit vectors in units
        (&[2.0, 0.3, 0.5], [5.0, 2.0, 0.5], 3),
        // alpha at 0
        (&[2.0, 0.0, 0.5], [5.0, 2.0, 0.5], 2),
        // alpha + beta at its cap, the row twice: one direction lost
        (&[2.0, 0.4, 0.5999], [5.0, 2.0, 0.5], 2),
        // omega, alpha and the cap: a corner with two rows that are one
        (&[0.1, 0.0, 0.9999], [5.0, 2.0, 0.5], 0),
        // alpha and the cap, units unreadable
        (&[2.0, 0.0, 0.9999], [0.0, -1.0, f64::INFINITY], 1),
        (&[2.0, 0.4, 0.5999], [-3.0, 1.0, 1.0], 2),
    ];
    for (x, units, free) in cases {
        let z = face_basis(&s, x, &units);
        let u: Vec<f64> = units
            .iter()
            .map(|&v| if v > 0.0 && v.is_finite() { v } else { 1.0 })
            .collect();
        assert_eq!(z.len(), free, "{x:?} {units:?}: {z:?}");
        for v in &z {
            for i in active(&s, x, &units) {
                let row = &s.a[3 * i..3 * i + 3];
                let dot: f64 = row.iter().zip(v).map(|(a, b)| a * b).sum();
                assert!(dot.abs() < 1e-12, "{x:?}: {v:?} off row {i}");
            }
        }
        for (i, v) in z.iter().enumerate() {
            for (j, w) in z.iter().enumerate() {
                let dot: f64 = (0..3).map(|k| v[k] / u[k] * (w[k] / u[k])).sum();
                let want = f64::from(u8::from(i == j));
                assert!((dot - want).abs() < 1e-12, "{x:?} {units:?}: {z:?}");
            }
        }
    }
    // no active row: the basis is the unit vectors, each scaled to its unit
    let z = face_basis(&s, &[2.0, 0.3, 0.5], &[5.0, 2.0, 0.5]);
    assert_eq!(
        z,
        vec![
            vec![5.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 0.5]
        ]
    );
}

/// Two rows a rounding apart are one: the second is dropped, as a row the
/// first reproduces; rows apart by more than that are two. The size is read
/// in the units, so a row's share of it is what counts, and a row of zeros
/// binds no direction.
#[test]
fn a_face_drops_a_row_the_others_reproduce_and_keeps_one_apart() {
    for (eps, units, free) in [
        (1e-12, 1.0, 1),
        (1e-6, 1.0, 0),
        (1e-12, 1e6, 1),
        (1e-6, 1e6, 0),
    ] {
        let s = set(2, &[&[1.0, 0.0], &[1.0, eps]], &[0.0, 0.0]);
        let z = face_basis(&s, &[0.0, 0.0], &[units, units]);
        assert_eq!(z.len(), free, "{eps} {units}");
    }
    let s = set(2, &[&[0.0, 0.0], &[1.0, 0.0]], &[0.0, 0.0]);
    assert_eq!(
        face_basis(&s, &[0.0, 0.3], &[1.0, 1.0]),
        vec![vec![0.0, 1.0]]
    );
}

/// In six coordinates with two bounds at their faces, four directions are
/// free: every unit vector the faces leave.
#[test]
fn a_face_of_two_bounds_in_six_coordinates_leaves_four_directions() {
    let rows: Vec<Vec<f64>> = (0..6)
        .map(|i| (0..6).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let s = HalfSpaces {
        a: rows.concat(),
        b: vec![0.0; 6],
        n: 6,
    };
    let units = [1.0; 6];
    for active_rows in [2, 3] {
        let x: Vec<f64> = (0..6)
            .map(|i| if i < active_rows { 0.0 } else { 0.5 })
            .collect();
        let z = face_basis(&s, &x, &units);
        let want: Vec<Vec<f64>> = rows[active_rows..].to_vec();
        assert_eq!(z, want, "{active_rows}");
    }
}

/// `holds` reads each constraint to `tol` of its own size at the point,
/// `Σ |a_j x_j| + |b|`.
#[test]
fn a_set_holds_a_point_to_its_tolerance_of_each_constraints_size() {
    // x0 - 2 x1 >= 3: size |x0| + 2 |x1| + 3 = 3 + 4 + 3 at (7, 2)
    let s = set(2, &[&[1.0, -2.0]], &[3.0]);
    assert!(s.holds(&[7.0, 2.0], 0.0));
    assert!(!s.holds(&[7.0 - 1.4e-6, 2.0], 1e-7));
    assert!(s.holds(&[7.0 - 1.3e-6, 2.0], 1e-7));
    assert!(!s.holds(&[7.0, 2.0 + 1.0], 1e-7));
}

/// The sets the projections are tried on: three coordinates of which one is
/// in other units (`ω`'s), five constraints, some of them opposed.
fn sets(r: &mut Rng) -> Vec<HalfSpaces> {
    let scale = 1e3;
    let mut out = vec![set(
        3,
        &[
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[0.0, -1.0, -1.0],
            &[-1.0, 0.0, 0.0],
        ],
        &[0.001 * scale, 0.0, 0.0, -0.9999, -scale],
    )];
    for _ in 0..3 {
        // random half-spaces around a point they all hold at
        let inside = [r.next(), r.next(), r.next()];
        let rows: Vec<Vec<f64>> = (0..5).map(|_| (0..3).map(|_| r.next()).collect()).collect();
        let b: Vec<f64> = rows
            .iter()
            .map(|row| {
                row.iter().zip(&inside).map(|(a, x)| a * x).sum::<f64>() - 0.05 - r.next().abs()
            })
            .collect();
        out.push(HalfSpaces {
            a: rows.concat(),
            b,
            n: 3,
        });
    }
    out
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|ij| f64::from(u8::from(ij / n == ij % n)))
        .collect()
}

/// The Euclidean projection, the projection in a metric and the exact
/// solve of its conditions are each the one minimizer `oracle::project_qp`
/// finds by trying every set of active constraints.
#[test]
fn every_projection_is_the_minimizer_faers_kkt_solves_find() {
    let mut r = Rng(5);
    let mut outside = 0;
    for (k, s) in sets(&mut r).iter().enumerate() {
        for t in 0..24 {
            let x: Vec<f64> = (0..3)
                .map(|j| 2.5 * r.next() * if k == 0 && j == 0 { 1e3 } else { 1.0 })
                .collect();
            if s.holds(&x, 1e-15) {
                assert_eq!(s.project(&x), x);
                continue;
            }
            outside += 1;
            let what = format!("set {k} point {t} {x:?}");
            let eye = identity(3);
            let want = oracle::project_qp(&eye, &x, &s.a, &s.b, 1e-12).expect(&what);
            all_near(&s.project(&x), &want, 1e-9, &format!("euclidean {what}"));
            all_near(
                &s.project_exact(&x, &eye).expect(&what),
                &want,
                1e-9,
                &format!("exact {what}"),
            );
            // in a metric, against the oracle on the first set (`garch`'s own
            // shape) at points of its size, and the exact solve on each set
            let x: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(j, &v)| if k == 0 && j == 0 { v / 1e3 } else { v })
                .collect();
            if s.holds(&x, 1e-15) {
                continue;
            }
            let m = spd(&mut r, 3);
            let want = oracle::project_qp(&m, &x, &s.a, &s.b, 1e-12).expect(&what);
            if k == 0 {
                let got = s.project_metric(&x, &m).expect(&what);
                all_near(&got, &want, 1e-8, &format!("metric {what}"));
            }
            let got = s.project_exact(&x, &m).expect(&what);
            all_near(&got, &want, 1e-8, &format!("exact in metric {what}"));
        }
    }
    assert!(outside > 40, "{outside}");
}

/// A set with no point in it has no projection, and a metric that is not
/// positive definite gives none either.
#[test]
fn an_empty_set_or_an_indefinite_metric_gives_no_projection() {
    // x0 >= 1 and -x0 >= 1
    let s = set(2, &[&[1.0, 0.0], &[-1.0, 0.0]], &[1.0, 1.0]);
    let eye = identity(2);
    assert_eq!(s.project_exact(&[0.0, 0.0], &eye), None);
    let t = set(2, &[&[1.0, 0.0]], &[1.0]);
    assert_eq!(t.project_metric(&[0.0, 0.0], &[1.0, 2.0, 2.0, 1.0]), None);
    assert_eq!(t.project_metric(&[0.0, 0.0], &eye), Some(vec![1.0, 0.0]));
}

/// Constraints bounding one combination from both sides, `x0 ∈ [2, 3]`: one
/// of the pair active alone, the other never with it, and the skipped pair
/// does not hide the minimizer.
#[test]
fn an_exact_projection_passes_over_the_pair_that_cannot_both_be_active() {
    let s = set(
        2,
        &[&[1.0, 0.0], &[-1.0, 0.0], &[0.0, 1.0]],
        &[2.0, -3.0, 0.0],
    );
    let eye = identity(2);
    for (x, want) in [
        ([1.0, -1.0], [2.0, 0.0]),
        ([5.0, -1.0], [3.0, 0.0]),
        ([5.0, 4.0], [3.0, 4.0]),
        ([1.0, 4.0], [2.0, 4.0]),
    ] {
        let got = s.project_exact(&x, &eye).unwrap();
        all_near(&got, &want, 1e-12, "box");
    }
    // a pair bounding x0 at one value: both rows may be active, and the
    // point is that value
    let point = set(2, &[&[1.0, 0.0], &[-1.0, 0.0]], &[2.0, -2.0]);
    let got = point.project_exact(&[0.0, 0.5], &eye).unwrap();
    all_near(&got, &[2.0, 0.5], 1e-12, "a point");
}

/// A row of zeros with `b = 0` holds everywhere and binds no point: the
/// projection is the one without it.
#[test]
fn a_row_of_zeros_moves_no_projection() {
    let s = set(
        2,
        &[&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0]],
        &[0.0, 1.0, 2.0],
    );
    assert_eq!(s.project(&[0.0, 0.0]), vec![1.0, 2.0]);
    let eye = identity(2);
    assert_eq!(s.project_metric(&[0.0, 0.0], &eye), Some(vec![1.0, 2.0]));
}

/// Over an empty set the exact solve tries every set of at most `n`
/// constraints once, but those holding a pair that bounds one combination
/// from both sides with a gap or a range between: here, of five rows in three
/// coordinates, `x0 ≥ 1` with `−x0 ≥ 0`, and `−1 ≤ x1 ≤ 1`, so `1 + 5 +
/// (10 − 2) + (10 − 6)` of the sets of 0 to 3 rows.
#[test]
fn an_exact_projection_solves_each_set_of_rows_once() {
    let rows: [&[f64]; 5] = [
        &[1.0, 0.0, 0.0],
        &[-1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        &[0.0, -1.0, 0.0],
        &[0.0, 0.0, 1.0],
    ];
    let s = set(3, &rows, &[1.0, 0.0, -1.0, -1.0, 0.5]);
    KKT_SOLVES.set(0);
    assert_eq!(s.project_exact(&[0.0, 0.0, 0.0], &identity(3)), None);
    assert_eq!(KKT_SOLVES.get(), 1 + 5 + 8 + 4);
}

/// The exact solve reads each constraint's slack against the sum of its
/// terms' sizes: a point `5·10⁻⁸` past a bound of 1,000 is outside it, and
/// its projection is the bound.
#[test]
fn an_exact_projection_reads_a_large_bound_to_its_own_size() {
    let s = set(1, &[&[-1.0]], &[-1000.0]);
    let got = s.project_exact(&[1000.0 + 5e-8], &identity(1)).unwrap();
    assert!((got[0] - 1000.0).abs() < 1e-9, "{got:?}");
    // and a point 0.01 past `x0 ≥ x1` at a million, where the terms are large
    let s = set(2, &[&[1.0, -1.0]], &[0.0]);
    let got = s.project_exact(&[1e6, 1e6 + 0.01], &identity(2)).unwrap();
    assert!((got[0] - got[1]).abs() < 1e-8, "{got:?}");
    assert!((got[0] - (1e6 + 0.005)).abs() < 1e-8, "{got:?}");
}

/// A slack is small only against the sizes of its own terms, at the point and
/// at the input: from `x0 = −10⁹`, the corner `(0, 0)` keeps its `5·10⁻⁴` of
/// room under `x0 + x1 ≥ −5·10⁻⁴`; `10⁻¹³` past a bound at 0 is past it,
/// and its multiplier, `10⁻¹³` too, is not below zero; and a coordinate of
/// `10⁹` a row does not read makes no room in it.
#[test]
fn an_exact_projection_reads_a_slack_against_its_own_terms() {
    let s = set(2, &[&[1.0, 0.0], &[1.0, 1.0]], &[0.0, -5e-4]);
    let got = s.project_exact(&[-1e9, 0.0], &identity(2)).unwrap();
    assert!(got[0].abs() < 1e-6 && got[1].abs() < 1e-6, "{got:?}");
    let s = set(1, &[&[1.0]], &[0.0]);
    assert_eq!(s.project_exact(&[-1e-13], &identity(1)), Some(vec![0.0]));
    let s = set(2, &[&[0.0, 1.0]], &[0.0]);
    let got = s.project_exact(&[1e9, -1e-5], &identity(2)).unwrap();
    assert!(got[1].abs() < 1e-12, "{got:?}");
}

/// A row met twice is met at the solve's own point, whose slack in the other
/// copy is a rounding below zero (`49 · (1/49) < 1`).
#[test]
fn an_exact_projection_takes_a_row_met_twice_to_a_rounding() {
    let s = set(1, &[&[49.0], &[49.0]], &[1.0, 1.0]);
    let got = s.project_exact(&[0.0], &identity(1)).unwrap();
    assert!((got[0] - 1.0 / 49.0).abs() < 1e-15, "{got:?}");
}
