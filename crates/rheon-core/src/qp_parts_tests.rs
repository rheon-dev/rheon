//! Each part of the solver against its own definition: hand-worked values,
//! properties of the optimality conditions, and `faer` (`crate::oracle`)
//! where a linear system or an eigendecomposition is wanted.

use super::*;
use crate::oracle;

const INF: f64 = f64::INFINITY;
const EPS: f64 = f64::EPSILON;

/// A small deterministic stream of numbers on (0, 1).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn sign(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }

    /// A small whole number in `-r..=r`.
    fn whole(&mut self, r: i64) -> f64 {
        (self.below(2 * r as usize + 1) as i64 - r) as f64
    }
}

/// `X'X` of `m` rows of `d` random numbers, over `m`.
fn gram(r: &mut Rng, d: usize, m: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..m * d).map(|_| r.sign()).collect();
    let mut h = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            h[i * d + j] = (0..m).map(|k| x[k * d + i] * x[k * d + j]).sum::<f64>() / m as f64;
        }
    }
    h
}

fn matvec(h: &[f64], x: &[f64]) -> Vec<f64> {
    let d = x.len();
    (0..d)
        .map(|i| (0..d).map(|j| h[i * d + j] * x[j]).sum())
        .collect()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

// ----- at_bounds and the constants -----------------------------------------

/// The slope that says a problem is unbounded is 100 tolerances, and a bound
/// is met to 4 ulps of 1, both as the module states them.
#[test]
fn the_tolerances_are_the_stated_ones() {
    assert_eq!(GRAD_TOL, 4e-11);
    assert!(close(STEEP, 4e-9, 1e-15), "{STEEP:e}");
    assert_eq!(BOUND_ROUNDING, 4.0 * EPS);
}

/// On a bound is within its own rounding of it, or past it; no bound is not
/// one to be on.
#[test]
fn a_coordinate_is_on_a_bound_within_the_bounds_own_rounding() {
    assert_eq!(at_bounds(0.5, 0.0, 1.0), (false, false));
    assert_eq!(at_bounds(0.0, 0.0, 1.0), (true, false));
    assert_eq!(at_bounds(1.0, 0.0, 1.0), (false, true));
    assert_eq!(at_bounds(-0.5, 0.0, 1.0), (true, false));
    assert_eq!(at_bounds(1.5, 0.0, 1.0), (false, true));
    for b in [1.0, 3.0, -3.0, 1e8, -1e8, 1e-8] {
        let step = EPS * f64::abs(b);
        assert_eq!(at_bounds(b + 2.0 * step, b, INF), (true, false), "{b}");
        assert_eq!(at_bounds(b + 16.0 * step, b, INF), (false, false), "{b}");
        assert_eq!(at_bounds(b - 2.0 * step, -INF, b), (false, true), "{b}");
        assert_eq!(at_bounds(b - 16.0 * step, -INF, b), (false, false), "{b}");
    }
    assert_eq!(at_bounds(2.0, 2.0, 2.0), (true, true));
    assert_eq!(at_bounds(0.9, 0.0, 1.0), (false, false));
    assert_eq!(at_bounds(5.0, -INF, INF), (false, false));
    assert_eq!(at_bounds(-INF, -INF, INF), (false, false));
    assert_eq!(at_bounds(INF, -INF, INF), (false, false));
}

/// A reused work keeps the buffers within the cap and drops those past it,
/// each by its own capacity; `tried` goes with `held`.
#[test]
fn trim_drops_the_buffers_grown_past_the_cap() {
    fn grown() -> QpWork {
        let mut w = QpWork::default();
        for v in [
            &mut w.e,
            &mut w.h,
            &mut w.c,
            &mut w.lo,
            &mut w.hi,
            &mut w.a,
            &mut w.y,
            &mut w.g,
            &mut w.g_abs,
            &mut w.p,
            &mut w.y_max,
            &mut w.y_target,
            &mut w.h_ff,
            &mut w.l_ff,
            &mut w.rhs_f,
            &mut w.v_f,
            &mut w.w_f,
            &mut w.a_f,
            &mut w.g_f,
            &mut w.mat,
            &mut w.lin,
            &mut w.scales,
            &mut w.lo_s,
            &mut w.hi_s,
            &mut w.a_s,
            &mut w.init,
        ] {
            v.reserve_exact(10);
        }
        w.state.reserve_exact(10);
        w.free.reserve_exact(10);
        w.held.reserve_exact(10);
        w.tried.reserve_exact(10);
        w
    }
    fn capacities(w: &QpWork) -> Vec<usize> {
        let mut out: Vec<usize> = [
            &w.e,
            &w.h,
            &w.c,
            &w.lo,
            &w.hi,
            &w.a,
            &w.y,
            &w.g,
            &w.g_abs,
            &w.p,
            &w.y_max,
            &w.y_target,
            &w.h_ff,
            &w.l_ff,
            &w.rhs_f,
            &w.v_f,
            &w.w_f,
            &w.a_f,
            &w.g_f,
            &w.mat,
            &w.lin,
            &w.scales,
            &w.lo_s,
            &w.hi_s,
            &w.a_s,
            &w.init,
        ]
        .iter()
        .map(|v| v.capacity())
        .collect();
        out.extend([w.state.capacity(), w.free.capacity()]);
        out.extend([w.held.capacity(), w.tried.capacity()]);
        out
    }
    let full = capacities(&grown());
    assert!(full.iter().all(|&c| c >= 10), "{full:?}");
    let cap = *full.iter().max().unwrap();
    let mut w = grown();
    w.trim(cap);
    assert_eq!(capacities(&w), full);
    let mut w = grown();
    w.trim(9);
    assert!(
        capacities(&w).iter().all(|&c| c == 0),
        "{:?}",
        capacities(&w)
    );
    let mut w = grown();
    w.trim(cap - 1);
    let kept: Vec<usize> = full.iter().map(|&c| if c < cap { c } else { 0 }).collect();
    assert_eq!(capacities(&w), kept);
}

// ----- the residuals --------------------------------------------------------

#[test]
fn the_largest_residual_is_the_largest_of_the_four() {
    for k in 0..4 {
        let mut v = [1.0, 2.0, 3.0, 4.0];
        v.rotate_left(k);
        let r = KktResiduals {
            bound_err: v[0],
            eq_err: v[1],
            stationarity_err: v[2],
            dual_err: v[3],
        };
        assert_eq!(r.max_err(), 4.0, "{v:?}");
    }
}

/// Hand-worked: `H` with only its lower triangle filled, one bound of each
/// kind, and the sum's multiplier by least squares over the free coordinates.
#[test]
fn the_residuals_of_a_hand_worked_point() {
    // H = [[2,1,0],[1,2,0],[0,0,1]], the upper triangle left as rubbish.
    let h = [2.0, 99.0, 99.0, 1.0, 2.0, 99.0, 0.0, 0.0, 1.0];
    let c = [0.5, -0.5, 3.0];
    let x = [0.5, 0.25, 2.0];
    // g = H x - c = [0.75, 1.5, -1.0].
    // Box: x0 inside, x1 on its lower bound, x2 on its upper: g1 >= 0 and
    // g2 <= 0 are right, and x0 is off stationary by 0.75.
    let got = kkt_residuals(&h, &c, 3, &[0.0, 0.25, 0.0], &[1.0, 1.0, 2.0], None, &x);
    assert_eq!(got.bound_err, 0.0);
    assert_eq!(got.eq_err, 0.0);
    assert_eq!(got.stationarity_err, 0.75);
    assert_eq!(got.dual_err, 0.0);
    // x1 on its upper bound and x2 on its lower: each sign is wrong.
    let got = kkt_residuals(&h, &c, 3, &[0.0, -1.0, 2.0], &[1.0, 0.25, 3.0], None, &x);
    assert_eq!(got.dual_err, 1.5);
    // Out of the box, below and above: 0.2 and 0.4.
    let got = kkt_residuals(&h, &c, 3, &[0.7, -INF, -INF], &[INF, INF, INF], None, &x);
    assert!((got.bound_err - 0.2).abs() < 1e-15, "{got:?}");
    let got = kkt_residuals(&h, &c, 3, &[-INF, -INF, -INF], &[INF, INF, 1.6], None, &x);
    assert!((got.bound_err - 0.4).abs() < 1e-15, "{got:?}");
    // Sum a'x = 0.5 + 0.5 - 2 = -1 against rhs -0.25. mu over the free x0
    // and x1: (0.75 + 2 * 1.5) / 5 = 0.75, residuals |0.75 - 0.75| = 0 and
    // |1.5 - 1.5| = 0. x2 is on its upper bound with r = -1 + 0.75 <= 0.
    let a = [1.0, 2.0, -1.0];
    let (lo, hi) = ([0.0, 0.0, 0.0], [1.0, 1.0, 2.0]);
    let got = kkt_residuals(&h, &c, 3, &lo, &hi, Some((&a, -0.25)), &x);
    assert_eq!(got.eq_err, 0.75);
    assert_eq!(got.stationarity_err, 0.0);
    assert_eq!(got.dual_err, 0.0);
    // A free pair that no one multiplier fits: mu = (1 * 0.75 + 1 * 1.5) / 2.
    let a = [1.0, 1.0, 0.0];
    let got = kkt_residuals(&h, &c, 3, &lo, &hi, Some((&a, 0.75)), &x);
    assert_eq!(got.stationarity_err, 0.375);
    // The empty problem has no residuals.
    let got = kkt_residuals(&[], &[], 0, &[], &[], None, &[]);
    assert_eq!(got.max_err(), 0.0);
}

/// All coordinates pinned: the multiplier is the middle of the range where
/// each bound's sign is right, or its one finite end.
#[test]
fn the_multiplier_of_a_pinned_point_is_read_from_its_range() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let (lo, hi) = ([0.0; 2], [1.0; 2]);
    // x = (0, 1) and g = x - c = (1, 7); a = (1, 2) asks mu <= 1 of x0 on its
    // lower bound and mu >= 3.5 of x1 on its upper: an empty range, so its
    // middle 2.25, at which the signs are off by 1.25 and 2.5.
    let c = [-1.0, -6.0];
    let got = kkt_residuals(&h, &c, 2, &lo, &hi, Some((&[1.0, 2.0], 2.0)), &[0.0, 1.0]);
    assert_eq!(got.eq_err, 0.0);
    assert_eq!(got.stationarity_err, 0.0);
    assert_eq!(got.dual_err, 2.5);
}

/// A point built to satisfy the conditions at a known multiplier, from every
/// mix of bounds, free coordinates, fixed ones, signs of `a` and no `a`:
/// each residual is 0. One gradient pushed the wrong way is reported.
#[test]
fn the_residuals_are_zero_exactly_at_a_kkt_point() {
    let mut r = Rng(1);
    let mut pinned_only = 0;
    for case in 0..20_000 {
        let d = 1 + r.below(4);
        let mu = r.whole(3);
        let (mut a, mut x, mut g) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        let (mut lo, mut hi) = (vec![-INF; d], vec![INF; d]);
        let mut kind = vec![0; d];
        for i in 0..d {
            a[i] = [1.0, 1.0, -1.0, 2.0, 0.0][r.below(5)];
            x[i] = r.whole(2);
            kind[i] = r.below(4);
            let slack = r.below(3) as f64;
            match kind[i] {
                0 => g[i] = mu * a[i],
                1 => {
                    lo[i] = x[i];
                    g[i] = mu * a[i] + slack;
                }
                2 => {
                    hi[i] = x[i];
                    g[i] = mu * a[i] - slack;
                }
                _ => {
                    (lo[i], hi[i]) = (x[i], x[i]);
                    g[i] = r.whole(5);
                }
            }
        }
        let h: Vec<f64> = (0..d * d)
            .map(|ij| if ij / d == ij % d { 1.0 } else { 0.0 })
            .collect();
        let c: Vec<f64> = (0..d).map(|i| x[i] - g[i]).collect();
        let rhs: f64 = a.iter().zip(&x).map(|(a, x)| a * x).sum();
        let got = kkt_residuals(&h, &c, d, &lo, &hi, Some((&a, rhs)), &x);
        assert_eq!(
            got.max_err(),
            0.0,
            "case {case}: mu {mu} {a:?} {x:?} {g:?} {kind:?} {got:?}"
        );
        if !(0..d).any(|i| kind[i] == 0 && a[i] != 0.0) {
            pinned_only += 1;
        }
        // Coordinates with no sum must be stationary by themselves.
        let out: Vec<usize> = (0..d).filter(|&i| a[i] == 0.0 && kind[i] == 0).collect();
        if let Some(&i) = out.first() {
            let mut c2 = c.clone();
            c2[i] -= 3.0;
            let got = kkt_residuals(&h, &c2, d, &lo, &hi, Some((&a, rhs)), &x);
            assert!(got.stationarity_err >= 3.0, "case {case}: {got:?}");
        }
    }
    assert!(pinned_only > 500, "{pinned_only}");
}

// ----- definiteness and the Cholesky ----------------------------------------

/// The lower triangle alone is read, and the answer is that of the
/// eigenvalues, over random symmetric matrices of both signs.
#[test]
fn a_matrix_is_definite_when_its_eigenvalues_are_positive() {
    let mut r = Rng(3);
    let mut seen = [0, 0];
    for case in 0..600 {
        let d = 1 + r.below(5);
        let mut h = gram(&mut r, d, d + 2);
        let shift = r.sign() * 0.6;
        for i in 0..d {
            h[i * d + i] += shift;
        }
        let low = oracle::sym_eigen(&h).0[0];
        if low.abs() < 1e-3 {
            continue;
        }
        let mut lower = h.clone();
        for i in 0..d {
            for j in i + 1..d {
                lower[i * d + j] = 99.0 * r.sign();
            }
        }
        let want = low > 0.0;
        assert_eq!(
            lower_is_definite(&lower, d),
            want,
            "case {case}: {low} {h:?}"
        );
        seen[usize::from(want)] += 1;
    }
    assert!(seen[0] > 50 && seen[1] > 50, "{seen:?}");
}

/// A pivot must clear 64 ulps of its own diagonal: a repeated column is its
/// own rounding, of either sign, and not definite.
#[test]
fn a_pivot_within_rounding_of_zero_is_not_definite() {
    for s in [1.0, 1e10, 1e-10] {
        let near = |k: f64| [s, 0.0, s, s * (1.0 + k * EPS)];
        assert!(!lower_is_definite(&near(0.0), 2), "{s}");
        assert!(!lower_is_definite(&near(16.0), 2), "{s}");
        assert!(lower_is_definite(&near(512.0), 2), "{s}");
    }
    assert!(!lower_is_definite(&[INF], 1));
    assert!(!lower_is_definite(&[0.0], 1));
    assert!(!lower_is_definite(&[1.0, 0.0, INF, 1.0], 2));
}

#[test]
fn a_householder_reflection_is_its_matrix() {
    let mut r = Rng(5);
    for _ in 0..50 {
        let n = 1 + r.below(5);
        let v: Vec<f64> = (0..n).map(|_| r.sign()).collect();
        let beta = 2.0 / v.iter().map(|v| v * v).sum::<f64>();
        let x: Vec<f64> = (0..n).map(|_| r.sign()).collect();
        let q: Vec<f64> = (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                f64::from(u8::from(i == j)) - beta * v[i] * v[j]
            })
            .collect();
        let want = matvec(&q, &x);
        let mut got = x.clone();
        apply_householder_vec(&v, beta, &mut got);
        for (g, w) in got.iter().zip(&want) {
            assert!(close(*g, *w, 1e-13), "{got:?} {want:?}");
        }
    }
}

/// The strict Cholesky reads the lower triangle, factors it, and the
/// substitution solves it as `faer`'s LU does.
#[test]
fn a_cholesky_solve_is_the_lu_solve() {
    let mut r = Rng(7);
    let mut l = vec![5.0; 3];
    for case in 0..300 {
        let d = 1 + r.below(7);
        let mut h = gram(&mut r, d, d + 3);
        for i in 0..d {
            h[i * d + i] += 0.1;
        }
        let mut lower = h.clone();
        for i in 0..d {
            for j in i + 1..d {
                lower[i * d + j] = 99.0;
            }
        }
        assert!(cholesky_strict(&lower, d, &mut l), "case {case}");
        assert_eq!(l.len(), d * d);
        for i in 0..d {
            for j in 0..d {
                if j > i {
                    assert_eq!(l[i * d + j], 0.0, "case {case}");
                }
                let p: f64 = (0..d).map(|t| l[i * d + t] * l[j * d + t]).sum();
                assert!(close(p, h[i * d + j], 1e-12), "case {case}: {i} {j}");
            }
        }
        let b: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let mut x = vec![7.0; d];
        chol_solve(&l, d, &b, &mut x);
        let want = oracle::solve(&h, &b);
        for (g, w) in x.iter().zip(&want) {
            assert!(close(*g, *w, 1e-9), "case {case}: {x:?} {want:?}");
        }
    }
}

/// A pivot must exceed `1e-13` of its diagonal, and of 1 at the least.
#[test]
fn a_cholesky_pivot_has_a_floor_of_its_diagonal_and_of_one() {
    let mut l = Vec::new();
    for s in [1.0, 1e6] {
        let near = |part: f64| [s, 0.0, s, s * (1.0 + part)];
        assert!(!cholesky_strict(&near(1e-15), 2, &mut l), "{s}");
        assert!(cholesky_strict(&near(1e-12), 2, &mut l), "{s}");
    }
    assert!(!cholesky_strict(&[1e-20], 1, &mut l));
    assert!(cholesky_strict(&[1e-12], 1, &mut l));
    assert!(!cholesky_strict(&[INF], 1, &mut l));
    assert!(!cholesky_strict(&[-1.0], 1, &mut l));
    assert!(!cholesky_strict(&[0.0], 1, &mut l));
}

// ----- the Jacobi eigendecomposition ----------------------------------------

/// Eigenvalues as `faer`'s, eigenvectors unit, orthogonal and each
/// satisfying `A v = lambda v`, at scales from `1e-200` to `1e200`, for
/// matrices of every rank, diagonal ones and repeated eigenvalues.
#[test]
fn jacobi_gives_the_eigenpairs_of_a_symmetric_matrix() {
    let (v0, v1) = jacobi_eigh(&[], 0);
    assert!(v0.is_empty() && v1.is_empty());
    assert_eq!(jacobi_eigh(&[3.5], 1), (vec![3.5], vec![1.0]));
    let mut r = Rng(9);
    for case in 0..1500 {
        let d = 2 + r.below(6);
        let mut a = match case % 4 {
            0 => {
                let m = 1 + r.below(d);
                gram(&mut r, d, m)
            }
            1 => {
                let mut a = vec![0.0; d * d];
                for i in 0..d {
                    a[i * d + i] = r.whole(2);
                }
                a
            }
            2 => {
                let mut a = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..=i {
                        let v = r.whole(2);
                        a[i * d + j] = v;
                        a[j * d + i] = v;
                    }
                }
                a
            }
            _ => {
                let mut a = gram(&mut r, d, d + 2);
                let base = a.clone();
                for i in 0..d {
                    for j in 0..d {
                        a[i * d + j] = base[i * d + j] - 0.3 * f64::from(u8::from(i == j));
                    }
                }
                a
            }
        };
        let scale = [1.0, 1e-200, 1e200, 1e-8, 1e8][r.below(5)];
        a.iter_mut().for_each(|v| *v *= scale);
        let norm = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let (evals, evecs) = jacobi_eigh(&a, d);
        let mut sorted = evals.clone();
        sorted.sort_by(f64::total_cmp);
        let want = oracle::sym_eigen(&a).0;
        for (g, w) in sorted.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 1e-12 * norm,
                "case {case}: {sorted:?} {want:?}"
            );
        }
        for j in 0..d {
            let v: Vec<f64> = (0..d).map(|r| evecs[r * d + j]).collect();
            for (k, row) in matvec(&a, &v).iter().enumerate() {
                assert!(
                    (row - evals[j] * v[k]).abs() <= 1e-12 * norm,
                    "case {case}: column {j} row {k}: {a:?}"
                );
            }
            for i in 0..d {
                let dot: f64 = (0..d).map(|r| evecs[r * d + i] * evecs[r * d + j]).sum();
                let unit = f64::from(u8::from(i == j));
                assert!((dot - unit).abs() < 1e-13, "case {case}: {i} {j} {dot}");
            }
        }
    }
}

// ----- the sum --------------------------------------------------------------

fn work_of(a: &[f64], y: &[f64], lo: &[f64], hi: &[f64]) -> QpWork {
    QpWork {
        a: a.to_vec(),
        y: y.to_vec(),
        lo: lo.to_vec(),
        hi: hi.to_vec(),
        ..QpWork::default()
    }
}

/// The right-hand side over the norm, or the nearer end of the box's reach
/// where it is past it by no more than the slack of a constraint.
#[test]
fn a_reachable_sum_is_the_one_asked_or_the_end_of_the_box() {
    // a'y ranges over [-3, 5]: a = (1, -1, 0), y0 in [-1, 3], y1 in [-2, 2].
    // The third coordinate is out of the sum and has no bounds.
    let w = work_of(
        &[1.0, -1.0, 0.0],
        &[],
        &[-1.0, -2.0, -INF],
        &[3.0, 2.0, INF],
    );
    let at = |rhs: f64| reachable_sum(&w, rhs, 1.0);
    assert_eq!(at(0.5), 0.5);
    assert_eq!(at(-3.0), -3.0);
    assert_eq!(at(5.0), 5.0);
    // Past an end by less than 1e-12 (1 + |rhs|): the end.
    assert_eq!(at(5.0 + 4e-12), 5.0);
    assert_eq!(at(-3.0 - 2e-12), -3.0);
    // By more: left as asked, which no point meets.
    assert_eq!(at(5.0 + 2e-11), 5.0 + 2e-11);
    assert_eq!(at(-3.0 - 2e-11), -3.0 - 2e-11);
    assert_eq!(at(100.0), 100.0);
    assert_eq!(at(-100.0), -100.0);
    // With a norm: rhs is in the caller's units, the ends in the scaled ones.
    assert_eq!(reachable_sum(&w, 2.0, 2.0), 1.0);
    let w = work_of(&[0.5], &[], &[0.0], &[1.0]);
    assert_eq!(reachable_sum(&w, 1.0 + 1e-13, 2.0), 0.5);
    assert_eq!(reachable_sum(&w, 1.0 + 1e-6, 2.0), (1.0 + 1e-6) / 2.0);
    // A large sum: the slack is relative to it.
    let w = work_of(&[1.0], &[], &[0.0], &[1e9]);
    assert_eq!(reachable_sum(&w, 1e9 + 5e-4, 1.0), 1e9);
    assert_eq!(reachable_sum(&w, 1e9 + 5e-2, 1.0), 1e9 + 5e-2);
    // The end's size counts too, where the sum asked is small beside it.
    let w = work_of(&[1.0, 1.0], &[], &[-1e6, -1e6], &[1e6, -1e6 + 1e-3]);
    assert_eq!(reachable_sum(&w, -2e6 - 5e-7, 1.0), -2e6);
}

#[test]
fn what_is_left_of_the_sum_and_its_rounding() {
    let w = work_of(&[2.0, -1.0, 0.0], &[3.0, 4.0, 5.0], &[0.0; 3], &[9.0; 3]);
    // rhs - a'y = 7 - (6 - 4) = 5, the terms' sizes 7 + 6 + 4 + 0 = 17.
    let (left, rounding) = sum_left(&w, 7.0);
    assert_eq!(left, 5.0);
    assert_eq!(rounding, 4.0 * 5.0 * EPS * 17.0);
    // A negative rhs counts by its size.
    let (left, rounding) = sum_left(&w, -7.0);
    assert_eq!(left, -9.0);
    assert_eq!(rounding, 4.0 * 5.0 * EPS * 17.0);
    assert_eq!(sum_rounding(3, 2.0), 40.0 * EPS);
    assert_eq!(sum_rounding(0, 1.0), 8.0 * EPS);
    // On the sum is within that rounding of it.
    assert!(on_sum(&w, 2.0));
    assert!(on_sum(&w, 2.0 + 8.0 * EPS));
    assert!(!on_sum(&w, 2.0 + 1e-10));
    assert!(!on_sum(&w, 2.0 - 1e-10));
}

/// The bound freed to return to the sum: the one with the most room in the
/// sum's units, among those that move it the way needed.
#[test]
fn the_bound_freed_for_the_sum_is_the_one_with_the_most_room() {
    let mut w = work_of(&[1.0, 2.0, -1.0, 1.0, 1.0], &[0.0; 5], &[0.0; 5], &[0.0; 5]);
    w.lo = vec![0.0; 5];
    w.hi = vec![3.0, 2.0, 9.0, 8.0, 100.0];
    w.state = vec![
        BoundState::Lower,
        BoundState::Lower,
        BoundState::Upper,
        BoundState::Free,
        BoundState::Fixed,
    ];
    w.y = vec![0.0, 0.0, 9.0, 0.0, 0.0];
    // a'y = -9; rhs 0 wants a'y raised: Lower with a > 0 (rooms 3 and 4) or
    // Upper with a < 0 (room 9).
    assert_eq!(room_for_sum(&w, 5, 0.0), Some(2));
    // rhs -20 wants it lowered: nothing of these can.
    assert_eq!(room_for_sum(&w, 5, -20.0), None);
    w.hi[2] = 3.5;
    w.y[2] = 3.5;
    assert_eq!(room_for_sum(&w, 5, 0.0), Some(1));
    // Lowering: a Lower with a < 0 or an Upper with a > 0.
    w.state = vec![
        BoundState::Upper,
        BoundState::Upper,
        BoundState::Lower,
        BoundState::Lower,
        BoundState::Fixed,
    ];
    w.y = vec![3.0, 2.0, 0.0, 0.0, 100.0];
    assert_eq!(room_for_sum(&w, 5, 0.0), Some(1));
    w.hi[1] = 1.0;
    w.y[1] = 1.0;
    assert_eq!(room_for_sum(&w, 5, 0.0), Some(2));
    // A coordinate of no room cannot help.
    w.hi = vec![0.0; 5];
    assert_eq!(room_for_sum(&w, 5, -1.0), None);
    // Room is the width of the box, not the size of its ends.
    w.lo = vec![10.0, 0.0, 0.0, 0.0, 0.0];
    w.hi = vec![11.0, 5.0, 0.0, 0.0, 0.0];
    w.a = vec![1.0, 1.0, 0.0, 0.0, 0.0];
    w.state = vec![BoundState::Lower; 5];
    w.y = w.lo.clone();
    assert_eq!(room_for_sum(&w, 5, 20.0), Some(1));
}

/// Of coordinates asking alike, the first names each end of the range.
#[test]
fn equal_requests_for_the_multiplier_name_the_first() {
    let mut w = work_of(&[1.0, 1.0, 1.0, 1.0], &[0.0; 4], &[0.0; 4], &[0.0; 4]);
    w.g = vec![2.0; 4];
    w.g_abs = vec![1.0; 4];
    w.state = vec![BoundState::Free; 4];
    let got = multipliers(&w, 0..4, 0.0);
    assert_eq!((got.lo, got.hi), (2.0, 2.0));
    assert_eq!((got.lo_at, got.hi_at), (Some(0), Some(0)));
}

// ----- the multipliers and the conditions -----------------------------------

/// A random set of coordinates, small whole numbers, `tol g_abs = 1`.
fn random_state(r: &mut Rng, d: usize) -> QpWork {
    let pick = |r: &mut Rng| match r.below(4) {
        0 => BoundState::Free,
        1 => BoundState::Lower,
        2 => BoundState::Upper,
        _ => BoundState::Fixed,
    };
    let mut w = QpWork::default();
    w.a = (0..d).map(|_| [1.0, -1.0, 2.0, 0.0][r.below(4)]).collect();
    w.g = (0..d).map(|_| r.whole(3)).collect();
    w.g_abs = vec![4.0; d];
    w.state = (0..d).map(|_| pick(r)).collect();
    w
}

/// Whether one coordinate allows the multiplier `mu`, by its definition.
fn allows(w: &QpWork, i: usize, mu: f64, tol: f64) -> bool {
    let r = w.g[i] - mu * w.a[i];
    let t = tol * w.g_abs[i];
    match w.state[i] {
        BoundState::Free => r.abs() <= t,
        BoundState::Lower => r >= -t,
        BoundState::Upper => r <= t,
        BoundState::Fixed => true,
    }
}

/// Multiplier values to try: every eighth from -12 to 12, so every end that
/// the whole numbers make is crossed.
fn mus() -> impl Iterator<Item = f64> {
    (-96..=96).map(|k| f64::from(k) / 8.0)
}

/// The range of multipliers is those every named coordinate in the sum
/// allows, and its ends name the coordinate that set them.
#[test]
fn the_multiplier_range_is_what_every_coordinate_allows() {
    let mut r = Rng(11);
    for case in 0..2000 {
        let d = 1 + r.below(5);
        let w = random_state(&mut r, d);
        let tol = 0.25;
        let got = multipliers(&w, 0..d, tol);
        for mu in mus() {
            let want = (0..d)
                .filter(|&i| w.a[i] != 0.0)
                .all(|i| allows(&w, i, mu, tol));
            assert_eq!(
                got.lo <= mu && mu <= got.hi,
                want,
                "case {case}: mu {mu} in [{}, {}], {:?} {:?} {:?}",
                got.lo,
                got.hi,
                w.a,
                w.g,
                w.state
            );
        }
        // Each end is the end of the range of the coordinate it names.
        if let Some(i) = got.lo_at {
            assert!(w.a[i] != 0.0 && allows(&w, i, got.lo, tol), "case {case}");
            assert!(!allows(&w, i, got.lo - 0.125, tol), "case {case}");
        } else {
            assert_eq!(got.lo, -INF, "case {case}");
        }
        if let Some(i) = got.hi_at {
            assert!(w.a[i] != 0.0 && allows(&w, i, got.hi, tol), "case {case}");
            assert!(!allows(&w, i, got.hi + 0.125, tol), "case {case}");
        } else {
            assert_eq!(got.hi, INF, "case {case}");
        }
    }
    // Only those named are read.
    let w = random_state(&mut r, 4);
    let got = multipliers(&w, std::iter::empty(), 0.25);
    assert!(got.lo == -INF && got.hi == INF);
}

/// The wrong-signed part of `g_i - mu a_i`, by the state of the coordinate.
#[test]
fn a_multipliers_wrong_sign_is_read_by_its_state() {
    let mut w = work_of(&[2.0; 4], &[0.0; 4], &[0.0; 4], &[1.0; 4]);
    w.g = vec![5.0; 4];
    w.state = vec![
        BoundState::Lower,
        BoundState::Upper,
        BoundState::Free,
        BoundState::Fixed,
    ];
    // r = 5 - 4 = 1.
    assert_eq!(wrong_sign(&w, 0, 2.0), -1.0);
    assert_eq!(wrong_sign(&w, 1, 2.0), 1.0);
    assert_eq!(wrong_sign(&w, 2, 2.0), 1.0);
    assert_eq!(wrong_sign(&w, 3, 2.0), 0.0);
    // r = 5 - 8 = -3.
    assert_eq!(wrong_sign(&w, 0, 4.0), 3.0);
    assert_eq!(wrong_sign(&w, 1, 4.0), -3.0);
    assert_eq!(wrong_sign(&w, 2, 4.0), 3.0);
    // With no sum, mu counts for nothing.
    w.a.clear();
    assert_eq!(wrong_sign(&w, 0, 4.0), -5.0);
}

/// Optimal: the coordinates out of the sum are right by themselves, and the
/// rest share a multiplier.
#[test]
fn optimal_is_a_right_sign_everywhere_and_one_multiplier_for_the_sum() {
    let mut r = Rng(13);
    let mut seen = [0, 0];
    for case in 0..4000 {
        let d = 1 + r.below(4);
        let w = random_state(&mut r, d);
        let tol = 0.25;
        for has_eq in [false, true] {
            let outside = (0..d)
                .filter(|&i| !has_eq || w.a[i] == 0.0)
                .all(|i| match w.state[i] {
                    BoundState::Free => w.g[i].abs() <= 1.0,
                    BoundState::Lower => w.g[i] >= -1.0,
                    BoundState::Upper => w.g[i] <= 1.0,
                    BoundState::Fixed => true,
                });
            let inside = !has_eq
                || mus().any(|mu| {
                    (0..d)
                        .filter(|&i| w.a[i] != 0.0)
                        .all(|i| allows(&w, i, mu, tol))
                });
            let want = outside && inside;
            assert_eq!(
                is_optimal(&w, d, has_eq, tol),
                want,
                "case {case} {has_eq}: {:?} {:?} {:?}",
                w.a,
                w.g,
                w.state
            );
            seen[usize::from(want)] += 1;
        }
    }
    assert!(seen[0] > 100 && seen[1] > 100, "{seen:?}");
}

/// Stationary: the free coordinates alone, a multiplier that serves them all
/// within the gradient's tolerance, and on the sum.
#[test]
fn stationary_is_about_the_free_coordinates_and_the_sum() {
    let mut w = work_of(&[1.0, 1.0, 0.0], &[0.25, 0.75, 0.5], &[0.0; 3], &[1.0; 3]);
    w.free = vec![0, 1, 2];
    w.state = vec![BoundState::Free; 3];
    w.g_abs = vec![1.0; 3];
    w.g = vec![0.0; 3];
    assert!(is_stationary(&w, false, 0.0));
    assert!(is_stationary(&w, true, 1.0));
    // The sum is read: off it, not stationary.
    assert!(!is_stationary(&w, true, 1.5));
    // One gradient past the tolerance and within it.
    w.g = vec![3e-11, 0.0, 0.0];
    assert!(is_stationary(&w, false, 0.0));
    w.g = vec![5e-11, 0.0, 0.0];
    assert!(!is_stationary(&w, false, 0.0));
    // The tolerance is a share of the terms the gradient is summed from.
    w.g_abs = vec![1e-3, 1e3, 1.0];
    w.g = vec![1e-12, 1e-8, 0.0];
    assert!(!is_stationary(&w, false, 0.0));
    w.g = vec![3e-14, 3e-8, 0.0];
    assert!(is_stationary(&w, false, 0.0));
    w.g_abs = vec![1.0; 3];
    // With the sum, equal gradients are stationary at a common multiplier.
    w.g = vec![2.0, 2.0, 0.0];
    assert!(is_stationary(&w, true, 1.0));
    assert!(!is_stationary(&w, false, 0.0));
    w.g = vec![2.0, 3.0, 0.0];
    assert!(!is_stationary(&w, true, 1.0));
    // A coordinate out of the sum must be stationary on its own.
    w.g = vec![2.0, 2.0, 1.0];
    assert!(!is_stationary(&w, true, 1.0));
    // Only the free ones count.
    w.free = vec![0, 1];
    assert!(is_stationary(&w, true, 1.0));
}

/// How far from stationary, in tolerances, is the largest of each free
/// coordinate's own and the sum's.
#[test]
fn the_distance_is_the_worst_miss_in_tolerances() {
    let mut w = work_of(&[1.0, 1.0], &[0.5, 0.5], &[0.0; 2], &[1.0; 2]);
    w.free = vec![0, 1];
    w.state = vec![BoundState::Free; 2];
    w.g_abs = vec![1.0, 2.0];
    w.g = vec![8e-11, -4e-11];
    let d = distance(&w, false, 0.0, 0.0);
    assert!(close(d, 2.0, 1e-12), "{d}");
    // With no sum, mu is not read.
    let d = distance(&w, false, 0.0, 9.0);
    assert!(close(d, 2.0, 1e-12), "{d}");
    // With it, mu is taken off each gradient: r = (8e-11 - 1, -4e-11 - 1)
    // less mu = -1, and the sum is met.
    let w1 = {
        let mut w1 = w.clone();
        w1.g = vec![-1.0 + 8e-11, -1.0 - 4e-11];
        w1
    };
    let d = distance(&w1, true, 1.0, -1.0);
    assert!(close(d, 2.0, 1e-5), "{d}");
    // Off the sum: |left| over the sum's rounding dominates.
    let mut w2 = w1.clone();
    w2.y = vec![0.5, 0.25];
    let (left, rounding) = sum_left(&w2, 1.0);
    assert_eq!(distance(&w2, true, 1.0, -1.0), left.abs() / rounding);
    // Exactly on the sum and stationary: 0.
    w.g = vec![0.0; 2];
    assert_eq!(distance(&w, true, 1.0, 0.0), 0.0);
    // A Lower or Upper coordinate of the right sign adds nothing.
    w.state = vec![BoundState::Lower, BoundState::Upper];
    w.g = vec![1.0, -1.0];
    assert_eq!(distance(&w, false, 0.0, 0.0), 0.0);
}

// ----- the steps ------------------------------------------------------------

fn step_work(y: &[f64], p: &[f64], lo: &[f64], hi: &[f64]) -> QpWork {
    let d = y.len();
    let mut w = work_of(&vec![0.0; d], y, lo, hi);
    w.p = p.to_vec();
    w.y_target = y.iter().zip(p).map(|(y, p)| y + p).collect();
    w.y_max = y.iter().map(|v| v.abs()).collect();
    w.free = (0..d).collect();
    w.state = vec![BoundState::Free; d];
    w
}

/// The ratio test: the first bound met along the step, a whole step where
/// none is, and ties to the smaller index under Bland's rule.
#[test]
fn the_ratio_test_stops_at_the_first_bound() {
    let free = [-INF; 2];
    let top = [INF; 2];
    let w = step_work(&[0.0, 0.0], &[1.0, 1.0], &free, &top);
    assert_eq!(line_search(&w, true, false, false), (1.0, None));
    // A ray that nothing ends is infinite.
    assert_eq!(line_search(&w, false, true, false).0, INF);
    // The second coordinate reaches its bound first.
    let w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.75, 0.5]);
    let up = |i| Some((i, BoundState::Upper));
    assert_eq!(line_search(&w, false, false, false), (0.5, up(1)));
    let w = step_work(&[0.0, 0.0], &[-1.0, -1.0], &[-0.25, -0.5], &[1.0; 2]);
    let down = |i| Some((i, BoundState::Lower));
    assert_eq!(line_search(&w, false, false, false), (0.25, down(0)));
    // A ray ends at a bound past a whole step.
    let w = step_work(&[0.0], &[1.0], &[-INF], &[7.0]);
    assert_eq!(line_search(&w, false, true, false), (7.0, up(0)));
    // A step that only just reaches a bound blocks there.
    let w = step_work(&[0.0], &[1.0], &[-INF], &[1.0]);
    assert_eq!(line_search(&w, false, false, false), (1.0, up(0)));
    // Past its bound already: no step back, alpha 0.
    let w = step_work(&[2.0], &[1.0], &[0.0], &[1.0]);
    assert_eq!(line_search(&w, false, false, false), (0.0, up(0)));
    // A tie: the first met, or the smaller index under Bland.
    let mut w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.5, 0.5]);
    w.free = vec![1, 0];
    assert_eq!(line_search(&w, false, false, false), (0.5, up(1)));
    assert_eq!(line_search(&w, false, false, true), (0.5, up(0)));
    w.free = vec![0, 1];
    assert_eq!(line_search(&w, false, false, true), (0.5, up(0)));
    // A tie within a part in 1e15 counts as one; a nearer one does not.
    let w = step_work(
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[-1.0; 2],
        &[0.5, 0.5 * (1.0 - 4e-15)],
    );
    assert_eq!(line_search(&w, false, false, false).1, up(1));
    let w = step_work(
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[-1.0; 2],
        &[0.5, 0.5 * (1.0 - 2e-16)],
    );
    assert_eq!(line_search(&w, false, false, false).1, up(0));
    // Under Bland, a strictly nearer bound still wins over a smaller index.
    let w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.5, 0.25]);
    assert_eq!(line_search(&w, false, false, true), (0.25, up(1)));
    let mut w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.5, 0.25]);
    w.free = vec![1, 0];
    assert_eq!(line_search(&w, false, false, false), (0.25, up(1)));
    assert_eq!(line_search(&w, false, false, true), (0.25, up(1)));
    // A later, farther bound never displaces a nearer one.
    let w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.25, 0.5]);
    assert_eq!(line_search(&w, false, false, true), (0.25, up(0)));
    assert_eq!(line_search(&w, false, false, false), (0.25, up(0)));
}

/// An entry within the step's own rounding does not block, unless the step
/// is a solved target; a target past a bound by its rounding is on it.
#[test]
fn rounding_in_a_step_does_not_block_it() {
    let up = |i| Some((i, BoundState::Upper));
    // p1 is 1e-16 of the largest: noise on a singular block's step.
    let w = step_work(&[0.0, 1.0], &[1.0, 1e-16], &[-INF, 0.0], &[INF, 1.0]);
    assert_eq!(line_search(&w, false, false, false), (1.0, None));
    // A solved target past a bound of 0 by that much is blocked by it: the
    // bound's own rounding is 0.
    let z = step_work(&[0.0, 0.0], &[1.0, 1e-16], &[-INF, -1.0], &[INF, 0.0]);
    assert_eq!(line_search(&z, false, false, false), (1.0, None));
    assert_eq!(line_search(&z, true, false, false), (0.0, up(1)));
    let w = step_work(&[0.0, 1.0], &[1.0, -1e-16], &[-INF, 1.0], &[INF, 2.0]);
    assert_eq!(line_search(&w, false, false, false), (1.0, None));
    // The entry counts once it is past 1e-14 of the largest.
    let w = step_work(&[0.0, 1.0], &[1.0, 1e-12], &[-INF, 0.0], &[INF, 1.0]);
    assert_eq!(line_search(&w, false, false, false), (0.0, up(1)));
    // A target within 4 ulps of the bound is not blocked; further past, it is.
    let w = step_work(&[0.0], &[1.0 + 2.0 * EPS], &[-INF], &[1.0]);
    assert_eq!(line_search(&w, true, false, false), (1.0, None));
    let w = step_work(&[0.0], &[1.0 + 1e-10], &[-INF], &[1.0]);
    let (alpha, blocker) = line_search(&w, true, false, false);
    assert_eq!(blocker, up(0));
    assert!(alpha < 1.0);
    let w = step_work(&[0.0], &[-(1.0 + 2.0 * EPS)], &[-1.0], &[INF]);
    assert_eq!(line_search(&w, true, false, false), (1.0, None));
    // Without a solved target there is no such allowance.
    let w = step_work(&[0.0], &[1.0 + 2.0 * EPS], &[-INF], &[1.0]);
    assert_eq!(line_search(&w, false, false, false).1, up(0));
}

/// A step goes `alpha` of the way, or to the target on a whole solved step,
/// pins the blocker on its bound exactly, and says whether anything moved.
#[test]
fn a_step_moves_the_free_coordinates_and_pins_the_blocker() {
    let mut w = step_work(&[0.0, 1.0], &[2.0, -2.0], &[-5.0; 2], &[5.0; 2]);
    w.y_target = vec![1.25, -0.5];
    let mut s = w.clone();
    assert!(take_step(&mut s, 1.0, None, true));
    assert_eq!(s.y, [1.25, -0.5]);
    assert_eq!(s.y_max, [1.25, 1.0]);
    assert_eq!(s.state, [BoundState::Free; 2]);
    // Not a solved target: alpha along p.
    let mut s = w.clone();
    assert!(take_step(&mut s, 0.25, None, false));
    assert_eq!(s.y, [0.5, 0.5]);
    // A blocked solved step goes along p too, and pins the blocker on its
    // bound exactly, whichever side.
    for (side, bound) in [(BoundState::Lower, -5.0), (BoundState::Upper, 5.0)] {
        let mut s = w.clone();
        assert!(take_step(&mut s, 0.5, Some((1, side)), true));
        assert_eq!(s.y, [1.0, bound]);
        assert_eq!(s.state, [BoundState::Free, side]);
        assert_eq!(s.y_max, [1.0, 5.0]);
    }
    // The others are clamped to their box.
    let mut s = w.clone();
    assert!(take_step(&mut s, 100.0, None, false));
    assert_eq!(s.y, [5.0, -5.0]);
    // A step of no length moves nothing and says so.
    let mut s = w.clone();
    assert!(!take_step(&mut s, 0.0, None, false));
    assert_eq!(s.y, [0.0, 1.0]);
    // One coordinate moving is moving.
    let mut s = step_work(&[0.0, 1.0], &[0.0, 1.0], &[-5.0; 2], &[5.0; 2]);
    assert!(take_step(&mut s, 1.0, None, false));
    // Only the free coordinates move.
    let mut s = w.clone();
    s.free = vec![0];
    assert!(take_step(&mut s, 1.0, None, true));
    assert_eq!(s.y, [1.25, 1.0]);
}

/// What a singular step left of the sum goes into the free coordinate with
/// the largest weight in it.
#[test]
fn what_a_step_left_of_the_sum_is_closed_by_the_steepest_free_coordinate() {
    let base = || {
        let mut w = step_work(&[1.0, 1.0, 1.0], &[0.0; 3], &[-9.0; 3], &[9.0; 3]);
        w.a = vec![1.0, -4.0, 2.0];
        w
    };
    // a'y = -1, rhs 7: the largest |a| is 4, on coordinate 1.
    let mut w = base();
    close_sum(&mut w, 7.0);
    assert_eq!(w.y, [1.0, -1.0, 1.0]);
    // A coordinate that is pinned or out of the free set is passed over.
    let mut w = base();
    w.state[1] = BoundState::Lower;
    close_sum(&mut w, 7.0);
    assert_eq!(w.y, [1.0, 1.0, 5.0]);
    let mut w = base();
    w.free = vec![0, 2];
    close_sum(&mut w, 7.0);
    assert_eq!(w.y, [1.0, 1.0, 5.0]);
    let mut w = base();
    w.a = vec![0.0, 0.0, 0.0];
    close_sum(&mut w, 7.0);
    assert_eq!(w.y, [1.0, 1.0, 1.0]);
    // Clamped to the box.
    let mut w = base();
    w.hi = vec![9.0; 3];
    w.lo = vec![-2.0; 3];
    close_sum(&mut w, 100.0);
    assert_eq!(w.y, [1.0, -2.0, 1.0]);
    // On the sum, nothing moves.
    let mut w = base();
    close_sum(&mut w, -1.0);
    assert_eq!(w.y, [1.0, 1.0, 1.0]);
}

/// The bound dropped is the most wrong-signed multiplier, or the first of
/// them under Bland's rule.
#[test]
fn the_bound_dropped_is_the_worst_or_the_first_under_blands_rule() {
    let mut w = work_of(&[0.0; 5], &[0.0; 5], &[0.0; 5], &[1.0; 5]);
    w.state = vec![
        BoundState::Free,
        BoundState::Lower,
        BoundState::Upper,
        BoundState::Fixed,
        BoundState::Lower,
    ];
    w.g = vec![-9.0, -2.0, 3.0, -9.0, -1.0];
    w.g_abs = vec![1.0; 5];
    w.held = vec![false; 5];
    assert_eq!(pick_drop(&w, 5, Some(0.0), 0.5, false), Some(2));
    assert_eq!(pick_drop(&w, 5, Some(0.0), 0.5, true), Some(1));
    // Nothing past the tolerance.
    assert_eq!(pick_drop(&w, 5, Some(0.0), 3.0, false), None);
    assert_eq!(pick_drop(&w, 5, Some(0.0), 2.5, false), Some(2));
    // A held bound is passed over.
    w.held[2] = true;
    assert_eq!(pick_drop(&w, 5, Some(0.0), 0.5, false), Some(1));
    w.held[1] = true;
    w.held[4] = true;
    assert_eq!(pick_drop(&w, 5, Some(0.0), 0.5, false), None);
    w.held = vec![false; 5];
    // With the sum's multiplier: g - mu a.
    w.a = vec![0.0, 1.0, 1.0, 0.0, 0.0];
    assert_eq!(pick_drop(&w, 5, Some(5.0), 0.5, false), Some(1));
    // With none, those in the sum are not asked.
    assert_eq!(pick_drop(&w, 5, None, 0.5, false), Some(4));
    // With no sum at all, none is in it.
    w.a.clear();
    assert_eq!(pick_drop(&w, 5, None, 0.5, false), Some(2));
    // Equal multipliers: the first of them.
    w.g = vec![0.0, -2.0, 2.0, 0.0, -2.0];
    assert_eq!(pick_drop(&w, 5, Some(0.0), 0.5, false), Some(1));
}

/// `g = H y - c` beside the size of its terms.
#[test]
fn the_gradient_is_h_y_less_c_beside_the_size_of_its_terms() {
    let mut w = QpWork {
        h: vec![2.0, 1.0, 1.0, -3.0],
        c: vec![5.0, -1.0],
        y: vec![1.0, -2.0],
        g: vec![0.0; 2],
        g_abs: vec![0.0; 2],
        ..QpWork::default()
    };
    recompute_grad(&mut w, 2);
    assert_eq!(w.g, [-5.0, 8.0]);
    assert_eq!(w.g_abs, [9.0, 8.0]);
}

// ----- settle ---------------------------------------------------------------

/// A work of the state `settle` reads: the Hessian, the linear term, the
/// point, the box, and each coordinate's largest size.
fn settling(h: &[f64], c: &[f64], y: &[f64], lo: &[f64], hi: &[f64], y_max: &[f64]) -> QpWork {
    let d = c.len();
    let mut w = QpWork {
        h: h.to_vec(),
        c: c.to_vec(),
        y: y.to_vec(),
        lo: lo.to_vec(),
        hi: hi.to_vec(),
        y_max: y_max.to_vec(),
        state: vec![BoundState::Free; d],
        g: vec![0.0; d],
        g_abs: vec![0.0; d],
        ..QpWork::default()
    };
    recompute_grad(&mut w, d);
    w
}

#[test]
fn a_coordinate_a_rounding_from_its_bound_is_put_on_it() {
    // min (y - 1)^2 / 2 on [1, 2]: y came to 1 + 2 ulps.
    let y = 1.0 + 2.0 * EPS;
    let mut w = settling(&[1.0], &[1.0], &[y], &[1.0], &[2.0], &[1.0]);
    assert!(settle(&mut w, 1, false, 0.0, false));
    assert_eq!(w.y, [1.0]);
    assert_eq!(w.state, [BoundState::Lower]);
    let y = 2.0 - 2.0 * EPS;
    let mut w = settling(&[1.0], &[2.0], &[y], &[1.0], &[2.0], &[2.0]);
    assert!(settle(&mut w, 1, false, 0.0, false));
    assert_eq!(w.y, [2.0]);
    assert_eq!(w.state, [BoundState::Upper]);
}

/// A coordinate that came to 0 from 1 is left `1e-16` beside it, where its
/// gradient is all rounding: it is put at 0.
#[test]
fn a_coordinate_a_rounding_from_zero_is_put_at_it() {
    let mut w = settling(&[1.0], &[0.0], &[1e-16], &[-1.0], &[1.0], &[1.0]);
    assert!(settle(&mut w, 1, false, 0.0, false));
    assert_eq!(w.y, [0.0]);
    assert_eq!(w.state, [BoundState::Free]);
    // Its own size reaches no such rounding, the largest does.
    let h = [1.0, 0.0, 0.0, 1.0];
    let (lo, hi) = ([-10.0; 2], [10.0; 2]);
    let mut w = settling(&h, &[0.0, 1.0], &[1e-15, 1.0], &lo, &hi, &[1e-15, 10.0]);
    assert!(settle(&mut w, 2, false, 0.0, false));
    assert_eq!(w.y, [0.0, 1.0]);
}

/// What the snapping would break is left as it was: the conditions judge the
/// point before and after.
#[test]
fn a_snap_that_breaks_the_conditions_is_undone() {
    // y = 1e-5 is the optimum, but its size was once 1e10, whose rounding
    // reaches the bound at 0.
    let y = [1e-5];
    let mut w = settling(&[1.0], &y, &y, &[0.0], &[1.0], &[1e10]);
    assert!(settle(&mut w, 1, false, 0.0, false));
    assert_eq!(w.y, y);
    assert_eq!(w.state, [BoundState::Free]);
    assert_eq!(w.g, [0.0]);
    // A point that is not optimal is not met either way.
    let mut w = settling(&[1.0], &[1.0], &[0.5], &[0.0], &[2.0], &[1.0]);
    assert!(!settle(&mut w, 1, false, 0.0, false));
    assert_eq!(w.y, [0.5]);
    // Told it met already (the sum may be off by rounding), it says so.
    let mut w = settling(&[1.0], &[1.0], &[0.5], &[0.0], &[2.0], &[1.0]);
    assert!(settle(&mut w, 1, false, 0.0, true));
    assert_eq!(w.y, [0.5]);
    // A second rounding is 0 at once even where the point is met.
    let mut w = settling(&[1.0], &[0.0], &[1e-34], &[-1.0], &[1.0], &[1.0]);
    assert!(settle(&mut w, 1, false, 0.0, true));
    assert_eq!(w.y, [0.0]);
}

/// With the sum, a point off it is not met however good its gradient.
#[test]
fn settling_reads_the_sum() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let mk = |rhs_off: f64| {
        let mut w = settling(&h, &[0.5; 2], &[0.5; 2], &[0.0; 2], &[1.0; 2], &[0.5; 2]);
        w.a = vec![1.0; 2];
        (w, 1.0 + rhs_off)
    };
    let (mut w, rhs) = mk(0.0);
    assert!(settle(&mut w, 2, true, rhs, false));
    let (mut w, rhs) = mk(1e-3);
    assert!(!settle(&mut w, 2, true, rhs, false));
}

/// A component of a singular step no larger than its noise, `1e-14` of the
/// largest, is not a move: it blocks nothing, even on its bound.
#[test]
fn a_component_at_the_steps_noise_blocks_nothing() {
    let w = step_work(&[0.0, 0.0], &[1e-14, 1.0], &[-1.0; 2], &[0.0, 0.5]);
    assert_eq!(
        line_search(&w, false, false, false),
        (0.5, Some((1, BoundState::Upper)))
    );
    let w = step_work(&[0.0, 0.0], &[-1e-14, 1.0], &[0.0, -1.0], &[1.0, 0.5]);
    assert_eq!(
        line_search(&w, false, false, false),
        (0.5, Some((1, BoundState::Upper)))
    );
}

/// Of bounds reached at the same step the first scanned blocks, and only
/// under Bland's rule does a lower index take its place; a later, farther
/// bound is no tie however short the steps.
#[test]
fn a_tie_in_the_ratio_test_keeps_the_first_bound() {
    // Both already on their bounds: each blocks at 0.
    let w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[0.0, 0.0]);
    assert_eq!(
        line_search(&w, false, false, false),
        (0.0, Some((0, BoundState::Upper)))
    );
    // Scanned 1 then 0: steps of 1e-8 and 2e-8 are not a tie.
    let mut w = step_work(&[0.0, 0.0], &[1.0, 1.0], &[-1.0; 2], &[2e-8, 1e-8]);
    w.free = vec![1, 0];
    assert_eq!(
        line_search(&w, false, false, true),
        (1e-8, Some((1, BoundState::Upper)))
    );
}
