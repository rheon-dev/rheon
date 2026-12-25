//! What `cargo mutants` found untested in `solve.rs`, each held against the
//! definition, the LU and eigensolver of `crate::oracle` among them.

use super::*;
use crate::oracle;

/// A value in (-1, 1) that no two rows repeat.
fn v(i: usize, j: usize) -> f64 {
    ((i * 37 + j * 101 + 13) % 199) as f64 / 99.5 - 1.0
}

/// A `k x k` symmetric positive definite matrix, row-major: `B Bᵀ + I`.
fn spd(k: usize, seed: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..k * k).map(|i| v(i / k + seed, i % k)).collect();
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = (0..k).map(|t| b[i * k + t] * b[j * k + t]).sum::<f64>();
        }
        a[i * k + i] += 1.0;
    }
    a
}

/// A matrix's lower triangle packed row by row.
fn packed(a: &[f64], k: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..k {
        out.extend_from_slice(&a[i * k..i * k + i + 1]);
    }
    out
}

/// `m` right-hand sides of order `k`, column-major.
fn rhs(k: usize, m: usize) -> Vec<f64> {
    (0..k * m).map(|i| v(i, 3) + 0.25).collect()
}

/// `x` (column-major `k x m`) against the oracle's solution of `a x = b`.
fn solves(a: &[f64], b: &[f64], x: &[f64], k: usize, m: usize) {
    assert_eq!(x.len(), k * m);
    for j in 0..m {
        let want = oracle::solve(a, &b[j * k..(j + 1) * k]);
        for i in 0..k {
            let got = x[j * k + i];
            assert!(
                (got - want[i]).abs() <= 1e-9 * (1.0 + want[i].abs()),
                "k {k} column {j} row {i}: {got} against {}",
                want[i]
            );
        }
    }
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 * (1.0 + want.abs()),
        "{what}: {got} against {want}"
    );
}

/// The factor of `m C + a T`, `C` and `T` packed lower triangles, is that
/// matrix's: it solves against it and has its log determinant, at every
/// order, on a spare matrix of another order or of the same.
#[test]
fn a_factor_of_a_sum_of_two_packed_matrices_is_the_sums() {
    let mut work = FactorWork::default();
    for (k, seed) in [(1, 1), (5, 2), (5, 3), (3, 4), (9, 5), (70, 6)] {
        let (c, t) = (spd(k, seed), spd(k, seed + 17));
        let (m, a) = (0.75, 1.6);
        let sum: Vec<f64> = c.iter().zip(&t).map(|(x, y)| m * x + a * y).collect();
        let f = work
            .factor_shrunk_plus(&packed(&c, k), m, a, &packed(&t, k), k)
            .expect("positive definite");
        assert_eq!((f.order(), f.attempts(), f.jitter()), (k, 0, 0.0));
        let b = rhs(k, 2);
        solves(&sum, &b, &f.solve(&b, k, 2), k, 2);
        close(f.log_det(), oracle::log_det(&sum), "log det");
        // Given back, its matrix is written over by the next of its order.
        let held = f.storage();
        work.give(f);
        let again = work
            .factor_shrunk_plus(&packed(&c, k), m, a, &packed(&t, k), k)
            .expect("positive definite");
        assert_eq!(again.storage(), held, "order {k}");
        work.give(again);
    }
}

/// Where the sum needs a jitter it takes the ladder's, `eps` times the mean
/// diagonal, and where no rung does it is refused.
#[test]
fn a_singular_sum_takes_the_first_rungs_jitter() {
    let mut work = FactorWork::default();
    // A rank-one sum: the second pivot is 0 without a jitter.
    let c = packed(&[1.0, 2.0, 2.0, 4.0], 2);
    let t = packed(&[0.0; 4], 2);
    let f = work.factor_shrunk_plus(&c, 3.0, 1.0, &t, 2).unwrap();
    let mean = (3.0 + 12.0) / 2.0;
    assert_eq!((f.attempts(), f.jitter()), (1, 1e-12 * mean));
    let neg = packed(&[-1.0, 0.0, 0.0, -1.0], 2);
    assert!(work.factor_shrunk_plus(&neg, 1.0, 0.0, &t, 2).is_none());
}

/// A diagonal's jitter is the first rung's `eps` times the mean diagonal
/// that leaves every entry above 0: none where each is, `None` where the
/// largest rung is not enough. The mean is read as 1 where the trace is not
/// positive, and by parts where the trace is past the largest double.
#[test]
fn a_diagonals_jitter_is_the_first_rung_that_leaves_it_positive() {
    let j = |d: &[f64]| diagonal_jitter(d.len(), |i| d[i]);
    assert_eq!(j(&[2.0, 5.0]), Some(0.0));
    assert_eq!(j(&[2.0, 0.0]), Some(1e-12));
    assert_eq!(j(&[6.0, 0.0]), Some(3e-12));
    assert_eq!(j(&[0.0, 0.0]), Some(1e-12));
    assert_eq!(j(&[-1e-13, 0.0]), Some(1e-12));
    // `1e-9` times the mean is 2e-9, short of 3e-9; the next rung is not.
    assert_eq!(j(&[4.0, -3e-9]), Some(1e-6 * ((4.0 - 3e-9) / 2.0)));
    assert_eq!(j(&[3.0, -1.0]), None);
    let big = j(&[1.5e308, 1.5e308, 0.0]).unwrap();
    close(big / 1e296, 1.0, "a mean of 1e308 times 1e-12");
}

/// The solution and the log determinant from one factor.
#[test]
fn a_solve_with_the_log_determinant_is_both() {
    for (k, m) in [(1, 1), (3, 2), (6, 3)] {
        let (a, b) = (spd(k, k), rhs(k, m));
        let (x, ld) = solve_spd_with_log_det(&a, &b, k, m).unwrap();
        solves(&a, &b, &x, k, m);
        close(ld, oracle::log_det(&a), "log det");
    }
    assert!(solve_spd_with_log_det(&[-1.0], &[1.0], 1, 1).is_none());
}

/// The least and the largest eigenvalue, from the eigenvalues alone, the
/// kept space serving one order after another.
#[test]
fn the_extreme_eigenvalues_are_the_eigendecompositions() {
    let mut work = EigenvaluesWork::default();
    assert_eq!(work.extremes(0, |_, _| 0.0), None);
    for (k, seed) in [(4, 1), (2, 2), (7, 3), (7, 4), (1, 5)] {
        let a = spd(k, seed);
        let (lo, hi) = work.extremes(k, |i, j| a[i * k + j]).unwrap();
        let (values, _) = oracle::sym_eigen(&a);
        let (min, max) = values
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
                (l.min(x), h.max(x))
            });
        close(lo, min, "least");
        close(hi, max, "largest");
    }
}

/// `solve_definite_in` solves a system it can read exactly, at every order
/// and number of right-hand sides, and leaves the output alone where the
/// matrix needs a jitter or a pivot is too small beside its diagonal.
#[test]
fn a_definite_solve_is_exact_or_not_at_all() {
    let mut solves_kept = Solves::default();
    for (k, m) in [(1, 1), (3, 2), (4, 1), (5, 3), (8, 1), (70, 2), (6, 40)] {
        let (a, b) = (spd(k, k + 1), rhs(k, m));
        let mut out = Vec::new();
        assert!(solve_definite_in(
            &mut solves_kept,
            &a,
            &b,
            k,
            m,
            0.0,
            &mut out
        ));
        solves(&a, &b, &out, k, m);
    }
    let mut out = vec![7.0];
    // A rank-one matrix needs a jitter.
    let a = [1.0, 2.0, 2.0, 4.0];
    assert!(!solve_definite_in(
        &mut solves_kept,
        &a,
        &[1.0, 1.0],
        2,
        1,
        0.0,
        &mut out
    ));
    // The second pivot is `1e-4` of its diagonal: under a floor above that.
    let a = [1.0, 1.0, 1.0, 1.0001];
    assert!(!solve_definite_in(
        &mut solves_kept,
        &a,
        &[1.0, 1.0],
        2,
        1,
        1e-3,
        &mut out
    ));
    assert_eq!(out, [7.0]);
    assert!(solve_definite_in(
        &mut solves_kept,
        &a,
        &[1.0, 1.0],
        2,
        1,
        1e-5,
        &mut out
    ));
}

/// A factor's solves, determinant and forms are its matrix's.
#[test]
fn a_factor_reads_as_its_matrix() {
    let mut scratch = Vec::new();
    let mut quad = QuadWork::default();
    for k in [1, 2, 5, 13, 33] {
        let a = spd(k, 2 * k);
        let f = SpdFactor::of(&a, k).unwrap();
        assert_eq!(f.order(), k);
        let inv = oracle::inverse(&a);
        let trace: f64 = (0..k).map(|i| inv[i * k + i]).sum();
        close(f.inverse_trace(&mut scratch), trace, "trace of the inverse");
        let d = rhs(k, 1);
        close(
            f.forward_norm2(&d, &mut scratch),
            oracle::quad_form(&a, &d),
            "forward norm",
        );
        let diag = f.inverse_diagonal_columns();
        assert_eq!(diag.len(), k);
        for i in 0..k {
            close(diag[i], inv[i * k + i], "inverse diagonal");
        }
        let x = f.solve_one(&mut quad, |i| d[i]).to_vec();
        solves(&a, &d, &x, k, 1);
        // `L X = B` gives `XᵀX = Bᵀ A⁻¹ B`; `Lᵀ X = B` gives `Xᵀ A X = Bᵀ B`.
        let b = rhs(k, 2);
        let low = f.solve_lower_cols(&b, k, 2);
        let up = f.solve_upper_transpose_cols(&b, k, 2);
        assert_eq!((low.len(), up.len()), (2 * k, 2 * k));
        let column = |x: &[f64], j: usize| x[j * k..(j + 1) * k].to_vec();
        for (p, q) in [(0, 0), (0, 1), (1, 1)] {
            let got: f64 = (0..k).map(|i| low[p * k + i] * low[q * k + i]).sum();
            let z = oracle::solve(&a, &column(&b, q));
            let want: f64 = (0..k).map(|i| b[p * k + i] * z[i]).sum();
            close(got, want, "lower");
            let (xp, xq) = (column(&up, p), column(&up, q));
            let got: f64 = (0..k)
                .map(|i| (0..k).map(|j| xp[i] * a[i * k + j] * xq[j]).sum::<f64>())
                .sum();
            let want: f64 = (0..k).map(|i| b[p * k + i] * b[q * k + i]).sum();
            close(got, want, "upper");
        }
    }
    assert!(SpdFactor::of(&[-1.0], 1).is_none());
}

/// A factor moved by `c A + v vᵀ` or `E A E` is the moved matrix's, takes at
/// most `MAX_MOVES` steps, and one that needed a jitter takes none.
#[test]
fn a_moved_factor_is_the_moved_matrixs() {
    let k = 4;
    let a = spd(k, 9);
    let f = SpdFactor::of(&a, k).unwrap();
    assert!(f.can_move());
    let e = [2.0, 0.5, 3.0, 1.5];
    let moved = f.clone().congruent(&e).unwrap();
    assert_eq!(moved.moves(), 1);
    let want: Vec<f64> = (0..k * k).map(|i| e[i / k] * a[i] * e[i % k]).collect();
    let b = rhs(k, 2);
    solves(&want, &b, &moved.solve(&b, k, 2), k, 2);
    let mut x = [0.3, -0.7, 0.2, 0.9];
    let updated = f.clone().updated(0.9, &mut x.clone()).unwrap();
    let want: Vec<f64> = (0..k * k)
        .map(|i| 0.9 * a[i] + x[i / k] * x[i % k])
        .collect();
    solves(&want, &b, &updated.solve(&b, k, 2), k, 2);
    assert!(f.clone().congruent(&[0.0, 1.0, 1.0, 1.0]).is_none());
    assert!(f.clone().congruent(&e[..3]).is_none());
    let mut m = f.clone();
    for step in 0..SpdFactor::MAX_MOVES {
        assert!(m.can_move(), "step {step}");
        x = [0.01, 0.0, 0.0, 0.0];
        m = m.updated(1.0, &mut x).unwrap();
    }
    assert_eq!(m.moves(), SpdFactor::MAX_MOVES);
    assert!(!m.can_move());
    assert!(m.updated(1.0, &mut [0.0; 4]).is_none());
    let singular = SpdFactor::of(&[1.0, 1.0, 1.0, 1.0], 2).unwrap();
    assert_eq!(singular.attempts(), 1);
    assert!(!singular.can_move());
    // A move that overflows leaves no factor.
    let huge = SpdFactor::of(&[1e300], 1).unwrap();
    assert!(huge.congruent(&[1e200]).is_none());
}

/// Factors of one matrix are equal, of different ones not; a saved one loads
/// as it was, and one that no fit could have made is refused.
#[test]
fn a_saved_factor_loads_as_it_was() {
    let a = spd(3, 4);
    let f = SpdFactor::of(&a, 3).unwrap();
    assert_eq!(f, SpdFactor::of(&a, 3).unwrap());
    assert!(f != SpdFactor::of(&spd(3, 5), 3).unwrap());
    let bytes = rmp_serde::to_vec_named(&f).unwrap();
    let back: SpdFactor = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back, f);
    let singular = SpdFactor::of(&[1.0, 1.0, 1.0, 1.0], 2).unwrap();
    let bytes = rmp_serde::to_vec_named(&singular).unwrap();
    let back: SpdFactor = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back, singular);
}

/// `v` cut at 0, a `-0.0` read as `+0.0`.
#[test]
fn a_rounding_below_zero_is_read_as_zero() {
    assert_eq!(clamp_rounding(2.5), 2.5);
    assert_eq!(clamp_rounding(0.5), 0.5);
    assert_eq!(clamp_rounding(-1e-12), 0.0);
    assert!(clamp_rounding(-0.0).is_sign_positive());
}

/// `beta' x` with the intercept first where there is one, over the shorter of
/// the two, at every length. Integer values, so every order of summing is
/// exact.
#[test]
fn a_dot_with_the_intercept_is_the_sum_of_the_products() {
    for n in 0..40usize {
        for extra in [0usize, 3] {
            for icpt in [false, true] {
                let beta: Vec<f64> = (0..n + usize::from(icpt))
                    .map(|i| (i * 7 % 11) as f64 - 4.0)
                    .collect();
                let x: Vec<f64> = (0..n + extra).map(|i| (i * 5 % 13) as f64 - 6.0).collect();
                let slopes = &beta[usize::from(icpt)..];
                let mut want = if icpt { beta[0] } else { 0.0 };
                for (b, x) in slopes.iter().zip(&x) {
                    want += b * x;
                }
                assert_eq!(dot_aug(&beta, &x, icpt), want, "n {n} +{extra} {icpt}");
                assert_eq!(dot_aug_inline(&beta, &x, icpt), want);
            }
        }
    }
}

/// Where `A` needs a jitter, it is the first rung's `eps` times the mean of
/// `A`'s diagonal, not of any other entries.
#[test]
fn a_factors_jitter_is_of_the_mean_diagonal() {
    let f = SpdFactor::of(&[1.0, 2.0, 2.0, 4.0], 2).unwrap();
    assert_eq!((f.attempts(), f.jitter()), (1, 1e-12 * 2.5));
}

/// Several right-hand sides are read column by column.
#[test]
fn a_solve_reads_every_column() {
    let (k, m) = (3, 3);
    let (a, b) = (spd(k, 11), rhs(k, m));
    let (x, attempts) = solve_spd(&a, &b, k, m).unwrap();
    assert_eq!(attempts, 0);
    solves(&a, &b, &x, k, m);
}

/// A factor moved by a diagonal, or by a symmetric matrix, is the sum's, at
/// orders that take the four columns at a time and the rest one at a time.
#[test]
fn a_shifted_factor_is_the_sums() {
    let mut work = FactorWork::default();
    for k in [1, 3, 4, 9, 12] {
        let a = spd(k, 3 * k);
        let b = rhs(k, 2);
        let add: Vec<f64> = (0..k).map(|i| 0.5 + i as f64).collect();
        let mut f = SpdFactor::of(&a, k).unwrap();
        assert!(work.refactor_shifted(&mut f, &add));
        let mut want = a.clone();
        for i in 0..k {
            want[i * k + i] += add[i];
        }
        solves(&want, &b, &f.solve(&b, k, 2), k, 2);
        close(f.log_det(), oracle::log_det(&want), "log det");
        let full = spd(k, 3 * k + 1);
        let mut f = SpdFactor::of(&a, k).unwrap();
        assert!(work.refactor_shifted_full(&mut f, &packed(&full, k)));
        let want: Vec<f64> = a.iter().zip(&full).map(|(x, y)| x + y).collect();
        solves(&want, &b, &f.solve(&b, k, 2), k, 2);
        close(f.log_det(), oracle::log_det(&want), "log det");
    }
}

/// A move is refused for a `c` of 0, a step of the wrong size or one not
/// finite, and a factor left with a pivot of 0 is no factor; a step far
/// larger than the pivots is still taken exactly.
#[test]
fn a_move_that_cannot_be_made_is_refused() {
    let one = SpdFactor::of(&[1.0], 1).unwrap();
    assert!(one.clone().updated(0.0, &mut [2.0]).is_none());
    let k = 4;
    let a = spd(k, 9);
    let f = SpdFactor::of(&a, k).unwrap();
    assert!(f.clone().updated(1.0, &mut [0.0; 5]).is_none());
    assert!(f.clone().updated(1.0, &mut [0.0; 3]).is_none());
    assert!(
        f.clone()
            .updated(1.0, &mut [0.0, f64::NAN, 0.0, 0.0])
            .is_none()
    );
    let x = [300.0, -200.0, 100.0, 50.0];
    let big = f.clone().updated(1.0, &mut x.clone()).unwrap();
    let want: Vec<f64> = (0..k * k).map(|i| a[i] + x[i / k] * x[i % k]).collect();
    let b = rhs(k, 2);
    let got = big.solve(&b, k, 2);
    for j in 0..2 {
        let z = oracle::solve(&want, &b[j * k..(j + 1) * k]);
        for i in 0..k {
            assert!(
                (got[j * k + i] - z[i]).abs() <= 1e-7 * (1.0 + z[i].abs()),
                "{} against {}",
                got[j * k + i],
                z[i]
            );
        }
    }
    close(big.log_det(), oracle::log_det(&want), "log det");
    let tiny = SpdFactor::of(&[1e-300], 1).unwrap();
    assert!(tiny.congruent(&[1e-200]).is_none());
}

/// The quadratic form of the two solves is the oracle's.
#[test]
fn a_quad_form_is_the_solutions_dot() {
    let mut quad = QuadWork::default();
    for k in [1, 4, 7] {
        let a = spd(k, 5 * k);
        let f = SpdFactor::of(&a, k).unwrap();
        let d = rhs(k, 1);
        close(
            f.quad_form(&d, &mut quad),
            oracle::quad_form(&a, &d),
            "form",
        );
    }
}

/// The 1-norm estimate is that of the matrix where its largest column is
/// found by the iteration, and never above it.
#[test]
fn a_norm_estimate_is_the_largest_columns() {
    let estimate = |b: &[f64], k: usize| {
        let mut work = vec![0.0; 2 * k];
        condition::norm1_estimate(k, &mut work, |x| {
            let v = x.to_vec();
            for i in 0..k {
                x[i] = (0..k).map(|j| b[i * k + j] * v[j]).sum();
            }
        })
    };
    let diagonal = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 10.0];
    close(estimate(&diagonal, 3), 10.0, "diagonal");
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    close(estimate(&identity, 3), 1.0, "identity");
}

/// `‖H⁻¹‖₁` of the equilibrated matrix `H = D⁻¹ A D⁻¹`, on the stack and on
/// the heap past 32. The estimate is a lower bound, usually exact; these are
/// matrices where LAPACK's estimator (`dpocon`) finds the norm too.
#[test]
fn the_equilibrated_inverse_norm_is_the_oracles() {
    for (k, seed) in [(2, 1), (4, 7), (7, 5), (12, 2), (50, 4)] {
        let a = spd(k, seed);
        let f = SpdFactor::of(&a, k).unwrap();
        let inv = oracle::inverse(&a);
        let norm = (0..k)
            .map(|j| {
                (0..k)
                    .map(|i| (a[i * k + i].sqrt() * inv[i * k + j] * a[j * k + j].sqrt()).abs())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        close(
            f.equilibrated_inverse_norm(&a),
            norm,
            &format!("order {k} seed {seed}"),
        );
    }
}

/// Where the trace is past the largest double, the mean of the diagonal is
/// summed by parts, from the diagonal alone.
#[test]
fn a_jitter_past_the_largest_trace_is_of_the_diagonals_mean() {
    let d = 1022.0f64.exp2();
    // Two equal columns, so a jitter is needed, and two of their own.
    let mut a = vec![0.0; 16];
    for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (3, 3)] {
        a[i * 4 + j] = d;
    }
    let f = SpdFactor::of(&a, 4).unwrap();
    assert_eq!(f.attempts(), 1);
    close(f.jitter() / d / 1e-12, 1.0, "jitter over 1e-12 of the mean");
}

/// A saved factor whose jitter no factorization could have left is refused:
/// one without an attempt, one of infinity, and an attempt without one.
#[test]
fn a_damaged_jitter_is_refused() {
    #[derive(serde::Serialize)]
    struct Saved {
        order: usize,
        lower: Vec<f64>,
        attempts: u32,
        jitter: f64,
        moves: u32,
    }
    let load = |attempts, jitter| {
        let saved = Saved {
            order: 1,
            lower: vec![1.0],
            attempts,
            jitter,
            moves: 0,
        };
        rmp_serde::from_slice::<SpdFactor>(&rmp_serde::to_vec_named(&saved).unwrap())
    };
    assert_eq!(load(0, 0.0).unwrap().order(), 1);
    assert_eq!(load(1, 1e-12).unwrap().attempts(), 1);
    for (attempts, jitter) in [
        (0, 1.0),
        (1, 0.0),
        (1, -1.0),
        (1, f64::INFINITY),
        (1, f64::NAN),
    ] {
        assert!(load(attempts, jitter).is_err(), "{attempts} {jitter}");
    }
}
