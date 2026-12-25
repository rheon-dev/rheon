//! The bounded solver's own factorizations (`cholesky_strict`, `chol_solve`,
//! `jacobi_eigh`, `apply_householder_vec`), each held to what it is for and
//! to `crate::oracle`'s faer, which shares no arithmetic with them.

use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// A symmetric `n × n` matrix with entries in `[-1, 1]`.
fn symmetric(s: &mut u64, n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = lcg(s);
            (a[i * n + j], a[j * n + i]) = (v, v);
        }
    }
    a
}

/// `B Bᵀ` for an `n × r` matrix `B`: of rank `r`.
fn of_rank(s: &mut u64, n: usize, r: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..n * r).map(|_| lcg(s)).collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (0..r).map(|k| b[i * r + k] * b[j * r + k]).sum();
        }
    }
    a
}

/// `jacobi_eigh` of `a`: unit eigenvectors, mutually orthogonal, each with
/// `A v = λ v`, and faer's eigenvalues, all to the matrix's own size.
fn check_eigen(a: &[f64], n: usize, what: &str) {
    let (values, v) = jacobi_eigh(a, n);
    assert_eq!((values.len(), v.len()), (n, n * n), "{what}");
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for j in 0..n {
        for k in 0..n {
            let dot: f64 = (0..n).map(|r| v[r * n + j] * v[r * n + k]).sum();
            let want = f64::from(j == k);
            assert!((dot - want).abs() < 1e-13, "{what}: v{j}·v{k} = {dot}");
        }
        for r in 0..n {
            let av: f64 = (0..n).map(|c| a[r * n + c] * v[c * n + j]).sum();
            let off = av - values[j] * v[r * n + j];
            assert!(off.abs() <= 1e-12 * scale, "{what}: column {j}: {off}");
        }
    }
    if scale == 0.0 || n == 0 {
        return;
    }
    let mut got = values.clone();
    let mut want = oracle::sym_eigen(a).0;
    got.sort_by(f64::total_cmp);
    want.sort_by(f64::total_cmp);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-12 * scale, "{what}: {g} vs {w}");
    }
}

#[test]
fn jacobi_eigh_of_nothing_and_of_one_number() {
    assert_eq!(jacobi_eigh(&[], 0), (Vec::new(), Vec::new()));
    for x in [3.5, -2.0, 0.0] {
        assert_eq!(jacobi_eigh(&[x], 1), (vec![x], vec![1.0]));
    }
}

/// Matrices of every shape the singular path meets, at sizes of the input
/// from `1e-200` to `1e200`: the stop and the rotation threshold are
/// relative to the matrix, so its units change nothing.
#[test]
fn jacobi_eigh_decomposes_at_every_size() {
    let mut s = 3u64;
    for &scale in &[1.0, 1e-200, 1e-20, 1e20, 1e200] {
        for n in [2, 3, 4, 6, 9] {
            let dense = symmetric(&mut s, n);
            let low = of_rank(&mut s, n, n / 2);
            // Repeated eigenvalues, `B` of one column: all but one are 0.
            let one = of_rank(&mut s, n, 1);
            for (kind, m) in [("dense", dense), ("rank n/2", low), ("rank 1", one)] {
                let a: Vec<f64> = m.iter().map(|x| x * scale).collect();
                check_eigen(&a, n, &format!("{kind}, n {n}, scale {scale}"));
            }
        }
    }
}

/// Matrices a rotation is chosen by: diagonal ones, equal diagonals (the
/// angle is 45°), a larger entry first and second, and entries small beside
/// the matrix but not beside their own two diagonals.
#[test]
fn jacobi_eigh_rotates_each_shape_of_pair() {
    let zero = [0.0; 9];
    check_eigen(&zero, 3, "zero");
    let diagonal = [2.0, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 1.0];
    check_eigen(&diagonal, 3, "diagonal");
    for a in [
        [1.0, 0.5, 0.5, 1.0],
        [1.0, -0.5, -0.5, 1.0],
        [3.0, 1.0, 1.0, -2.0],
        [-2.0, 1.0, 1.0, 3.0],
        [1.0, 1e-9, 1e-9, 1.0],
        [1e8, 3.0, 3.0, 1.0],
        [1.0, 0.5, 0.5, 0.0],
    ] {
        check_eigen(&a, 2, &format!("{a:?}"));
    }
    // The one entry off the diagonal in the first row, every other place
    // beside it 0.
    check_eigen(
        &[1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        3,
        "one entry",
    );
    // A large first entry, and a pair far smaller, of equal diagonals.
    let graded = [1e8, 0.0, 0.0, 0.0, 1.0, 0.4, 0.0, 0.4, 1.0];
    check_eigen(&graded, 3, "graded");
    let (values, _) = jacobi_eigh(&graded, 3);
    let mut got = values;
    got.sort_by(f64::total_cmp);
    for (g, w) in got.iter().zip([0.6, 1.4, 1e8]) {
        assert!((g - w).abs() < 1e-12 * w, "{g} vs {w}");
    }
}

/// An off-diagonal entry that is only the rounding of the matrix is left:
/// the eigenvalues of a diagonal matrix with one are the diagonal's, to the
/// bit, and no vector turns.
#[test]
fn jacobi_eigh_leaves_an_entry_at_the_matrixs_rounding() {
    let a = [4.0, 1e-17, 1e-17, 1.0];
    let (values, v) = jacobi_eigh(&a, 2);
    assert_eq!(values, [4.0, 1.0]);
    assert_eq!(v, [1.0, 0.0, 0.0, 1.0]);
}

/// The product `L Lᵀ` of a factor.
fn product(l: &[f64], n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
        }
    }
    a
}

/// A positive definite matrix's factor: lower triangular, positive on the
/// diagonal, `L Lᵀ = A`; and `chol_solve` through it is faer's solution.
/// Both start from buffers full of NaN.
#[test]
fn cholesky_strict_factors_and_chol_solve_solves() {
    let mut s = 11u64;
    for n in [1, 2, 3, 5, 8] {
        for _ in 0..5 {
            let mut a = of_rank(&mut s, n, n);
            for i in 0..n {
                a[i * n + i] += 0.5;
            }
            let mut l = vec![f64::NAN; n * n + 3];
            assert!(cholesky_strict(&a, n, &mut l), "n {n}");
            assert_eq!(l.len(), n * n);
            for i in 0..n {
                assert!(l[i * n + i] > 0.0);
                for j in (i + 1)..n {
                    assert_eq!(l[i * n + j], 0.0, "above the diagonal");
                }
            }
            let back = product(&l, n);
            for (g, w) in back.iter().zip(&a) {
                assert!((g - w).abs() < 1e-12 * n as f64, "{g} vs {w}");
            }
            let b: Vec<f64> = (0..n).map(|_| lcg(&mut s)).collect();
            let mut x = vec![f64::NAN; n];
            chol_solve(&l, n, &b, &mut x);
            for (g, w) in x.iter().zip(oracle::solve(&a, &b)) {
                assert!((g - w).abs() < 1e-10 * (1.0 + w.abs()), "{g} vs {w}");
            }
        }
    }
}

/// A pivot must be past `1e-13` of the diagonal entry it started as, or of 1
/// where that is smaller: no jitter is added to pass it.
#[test]
fn cholesky_strict_refuses_a_pivot_at_its_rounding() {
    let mut l = Vec::new();
    // One entry: the floor is 1e-13 itself.
    assert!(!cholesky_strict(&[1e-13], 1, &mut l));
    assert!(cholesky_strict(&[2e-13], 1, &mut l));
    assert!(!cholesky_strict(&[0.0], 1, &mut l));
    assert!(!cholesky_strict(&[-1.0], 1, &mut l));
    assert!(!cholesky_strict(&[f64::NAN], 1, &mut l));
    assert!(!cholesky_strict(&[f64::INFINITY], 1, &mut l));
    // A large diagonal: the second pivot is `d`, and the floor `1e-13·A_11`.
    for (d, definite) in [(1e-6, true), (1e-8, false)] {
        let a = [1.0, 1e3, 1e3, 1e6 + d];
        assert_eq!(cholesky_strict(&a, 2, &mut l), definite, "{d}");
    }
    // Collinear columns, and an indefinite pair.
    assert!(!cholesky_strict(&[1.0, 1.0, 1.0, 1.0], 2, &mut l));
    assert!(!cholesky_strict(&[1.0, 2.0, 2.0, 1.0], 2, &mut l));
    // A diagonal entry under 1 is held to the floor of 1, not of its own
    // size.
    assert!(!cholesky_strict(&[1.0, 0.0, 0.0, 1e-13], 2, &mut l));
}

/// `H = I − β v vᵀ` with `β = 2/vᵀv` is the reflection through the plane
/// orthogonal to `v`: it takes `v` to `−v`, leaves what is orthogonal to it,
/// and is its own inverse.
#[test]
fn apply_householder_vec_reflects() {
    let v = [1.0, 2.0, -2.0];
    let beta = 2.0 / 9.0;
    let close = |got: [f64; 3], want: [f64; 3]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-14, "{got:?} vs {want:?}");
        }
    };
    let reflect = |x: [f64; 3]| {
        let mut y = x;
        apply_householder_vec(&v, beta, &mut y);
        y
    };
    close(reflect(v), [-1.0, -2.0, 2.0]);
    close(reflect([2.0, -1.0, 0.0]), [2.0, -1.0, 0.0]);
    close(reflect([2.0, 0.0, 1.0]), [2.0, 0.0, 1.0]);
    let x = [0.3, -0.7, 0.9];
    close(reflect(reflect(x)), x);
}
