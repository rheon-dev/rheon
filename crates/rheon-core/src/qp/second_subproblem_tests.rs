//! The equality-constrained subproblem on the free set (`solve_subproblem`
//! and its singular path), each step held to the system it solves,
//!
//! ```text
//! H_FF y − μ a_F = c_F − H_FA y_A,   a_F'y = rhs − a_A'y_A
//! ```
//!
//! solved by `crate::oracle`'s faer (partial-pivot LU, self-adjoint
//! eigensolver), which shares no arithmetic with the solver.

use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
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

/// A positive definite matrix.
fn definite(s: &mut u64, n: usize) -> Vec<f64> {
    let mut h = of_rank(s, n, n);
    for i in 0..n {
        h[i * n + i] += 0.3;
    }
    h
}

/// A problem at a point: `h`, `c`, the sum's `a`, the point `y` and each
/// coordinate's state.
struct At {
    h: Vec<f64>,
    c: Vec<f64>,
    a: Vec<f64>,
    y: Vec<f64>,
    state: Vec<BoundState>,
}

impl At {
    fn work(&self) -> QpWork {
        let d = self.c.len();
        let mut w = QpWork {
            h: self.h.clone(),
            c: self.c.clone(),
            a: self.a.clone(),
            y: self.y.clone(),
            state: self.state.clone(),
            free: (0..d)
                .filter(|&i| self.state[i] == BoundState::Free)
                .collect(),
            g: vec![0.0; d],
            g_abs: vec![0.0; d],
            p: vec![f64::NAN; d],
            y_max: vec![0.0; d],
            y_target: vec![f64::NAN; d],
            ..QpWork::default()
        };
        recompute_grad(&mut w, d);
        w
    }

    fn step(&self, has_eq: bool, rhs: f64, refine: bool, slight: f64) -> (QpWork, Step) {
        let mut w = self.work();
        let got = match solve_subproblem(&mut w, self.c.len(), has_eq, rhs, refine, slight) {
            SubResult::Step {
                mu,
                direct_target,
                ray,
            } => Step::Took {
                mu,
                direct: direct_target,
                ray: ray.map(|r| r.clear),
            },
            SubResult::Failed => Step::Failed,
        };
        (w, got)
    }

    /// `g_i = (H y)_i − c_i`.
    fn gradient(&self) -> Vec<f64> {
        let d = self.c.len();
        (0..d)
            .map(|i| (0..d).map(|j| self.h[i * d + j] * self.y[j]).sum::<f64>() - self.c[i])
            .collect()
    }

    /// The minimizer over the free coordinates and the sum's multiplier, by
    /// faer's LU of the bordered system; 0 for a sum with no free
    /// coordinate in it.
    fn oracle_step(&self, has_eq: bool, rhs: f64) -> (Vec<f64>, f64) {
        let d = self.c.len();
        let free: Vec<usize> = (0..d)
            .filter(|&i| self.state[i] == BoundState::Free)
            .collect();
        let nf = free.len();
        let eq = has_eq && free.iter().any(|&i| self.a[i] != 0.0);
        let n = nf + usize::from(eq);
        let (mut m, mut b) = (vec![0.0; n * n], vec![0.0; n]);
        let g = self.gradient();
        for (r, &i) in free.iter().enumerate() {
            for (c, &j) in free.iter().enumerate() {
                m[r * n + c] = self.h[i * d + j];
            }
            b[r] = -g[i];
            if eq {
                m[r * n + nf] = -self.a[i];
                m[nf * n + r] = self.a[i];
            }
        }
        if eq {
            let dot: f64 = (0..d).map(|j| self.a[j] * self.y[j]).sum();
            b[nf] = rhs - dot;
        }
        let x = oracle::solve(&m, &b);
        let mut p = vec![0.0; d];
        for (r, &i) in free.iter().enumerate() {
            p[i] = x[r];
        }
        (p, if eq { x[nf] } else { 0.0 })
    }
}

#[derive(Debug, PartialEq)]
enum Step {
    Took {
        mu: f64,
        direct: bool,
        ray: Option<bool>,
    },
    Failed,
}

fn near(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} vs {want}"
    );
}

/// Random problems with coordinates held at bounds: `n` of them, the sum
/// with mixed signs and a zero entry, at sizes from `1e-3` to `1e3`.
fn random_at(s: &mut u64, d: usize, h: Vec<f64>) -> At {
    let mut a: Vec<f64> = (0..d).map(|_| lcg(s) + 0.2).collect();
    a[d / 2] = if d > 2 { 0.0 } else { a[d / 2] };
    let state: Vec<BoundState> = (0..d)
        .map(|i| match i % 4 {
            1 if d > 3 => BoundState::Lower,
            3 => BoundState::Upper,
            _ => BoundState::Free,
        })
        .collect();
    At {
        h,
        c: (0..d).map(|_| 3.0 * lcg(s)).collect(),
        a,
        y: (0..d).map(|_| lcg(s)).collect(),
        state,
    }
}

/// Where `H_FF` is positive definite the step is the minimizer itself, from
/// the Cholesky factor where `refine` is not asked, and as a step from the
/// point where it is; with the sum or without.
#[test]
fn a_definite_free_block_steps_to_the_minimizer() {
    let mut s = 5u64;
    for d in [1, 2, 3, 5, 8] {
        for case in 0..6 {
            let h = definite(&mut s, d);
            let at = random_at(&mut s, d, h);
            let rhs = 2.0 * lcg(&mut s);
            for has_eq in [false, true] {
                let what = format!("d {d}, case {case}, eq {has_eq}");
                let (p, mu) = at.oracle_step(has_eq, rhs);
                let (w, got) = at.step(has_eq, rhs, false, 0.0);
                let Step::Took { mu: m, direct, ray } = got else {
                    panic!("{what}: {got:?}")
                };
                assert!(direct && ray.is_none(), "{what}");
                near(m, mu, 1e-9, &what);
                for &i in &w.free {
                    near(w.y_target[i], at.y[i] + p[i], 1e-9, &what);
                    near(w.p[i], p[i], 1e-9, &what);
                }
                for i in 0..d {
                    if !w.free.contains(&i) {
                        assert_eq!(w.p[i], 0.0, "{what}: a held coordinate does not move");
                    }
                }
                // The refinement's path: the same minimizer, as a step.
                let (w, got) = at.step(has_eq, rhs, true, 0.0);
                let Step::Took { mu: m, direct, ray } = got else {
                    panic!("{what}, refined: {got:?}")
                };
                assert!(!direct && ray.is_none(), "{what}, refined");
                near(m, mu, 1e-9, &what);
                for &i in &w.free {
                    near(w.p[i], p[i], 1e-9, &what);
                }
            }
        }
    }
}

/// A constant feature beside the sum leaves `H_FF` singular and the reduced
/// system definite: the step is still the one minimizer.
#[test]
fn a_singular_block_the_sum_makes_definite_steps_to_the_minimizer() {
    let mut s = 8u64;
    for d in [2, 3, 6] {
        for flat in 0..d {
            let mut h = definite(&mut s, d);
            for k in 0..d {
                (h[flat * d + k], h[k * d + flat]) = (0.0, 0.0);
            }
            let mut at = random_at(&mut s, d, h);
            at.state = vec![BoundState::Free; d];
            // The column without spread is in the sum, and nothing else is
            // singular.
            at.a[flat] = 1.0 + lcg(&mut s).abs();
            let rhs = lcg(&mut s);
            let what = format!("d {d}, flat {flat}");
            let (p, mu) = at.oracle_step(true, rhs);
            let (w, got) = at.step(true, rhs, false, 1e-9);
            let Step::Took { mu: m, direct, ray } = got else {
                panic!("{what}: {got:?}")
            };
            assert!(!direct && ray.is_none(), "{what}");
            near(m, mu, 1e-9, &what);
            for (i, (got, want)) in w.p.iter().zip(&p).enumerate() {
                near(*got, *want, 1e-9, &format!("{what}, p{i}"));
            }
        }
    }
}

/// One free coordinate in the sum has no freedom: it takes what the sum
/// leaves, `p = r/a`, and `μ` is its gradient there over `a`.
#[test]
fn one_free_coordinate_in_the_sum_takes_what_the_sum_leaves() {
    for (h00, a0) in [(2.0, 0.5), (0.0, -3.0)] {
        let at = At {
            h: vec![h00, 0.0, 0.0, 1.0],
            c: vec![0.7, 0.0],
            a: vec![a0, 2.0],
            y: vec![0.25, 0.4],
            state: vec![BoundState::Free, BoundState::Upper],
        };
        let rhs = 1.5;
        let (w, got) = at.step(true, rhs, true, 0.0);
        let p = (rhs - a0 * 0.25 - 2.0 * 0.4) / a0;
        near(w.p[0], p, 1e-14, "p");
        assert_eq!(w.p[1], 0.0);
        let mu = (h00 * (0.25 + p) - 0.7) / a0;
        let Step::Took { mu: m, direct, ray } = got else {
            panic!("{got:?}")
        };
        assert!(!direct && ray.is_none());
        near(m, mu, 1e-14, "mu");
    }
}

/// A sum that names no free coordinate leaves the free ones to their own
/// minimum, and `μ` 0: an intercept beside a sum whose coordinates are all
/// held, its own column flat.
#[test]
fn a_sum_over_no_free_coordinate_leaves_the_free_ones_alone() {
    let at = At {
        h: vec![1.0, 0.0, 0.0, 0.0],
        c: vec![0.0, 0.0],
        a: vec![1.0, 0.0],
        y: vec![0.5, 2.0],
        state: vec![BoundState::Lower, BoundState::Free],
    };
    let (w, got) = at.step(true, 0.5, false, 0.0);
    assert_eq!(
        got,
        Step::Took {
            mu: 0.0,
            direct: false,
            ray: None
        }
    );
    assert_eq!(w.p, [0.0, 0.0]);
}

/// `−H⁺g` by faer's eigensolver: the step of least norm to the minimum where
/// `g` has nothing in the null space.
fn least_norm_step(h: &[f64], g: &[f64], tol: f64) -> Vec<f64> {
    let (values, vectors) = oracle::sym_eigen(h);
    let n = g.len();
    let mut p = vec![0.0; n];
    for (l, v) in values.iter().zip(&vectors) {
        if *l > tol {
            let along: f64 = v.iter().zip(g).map(|(a, b)| a * b).sum();
            for r in 0..n {
                p[r] -= along / l * v[r];
            }
        }
    }
    p
}

/// The part of `g` in `H`'s null space.
fn null_part(h: &[f64], g: &[f64], tol: f64) -> Vec<f64> {
    let (values, vectors) = oracle::sym_eigen(h);
    let n = g.len();
    let mut z = vec![0.0; n];
    for (l, v) in values.iter().zip(&vectors) {
        if *l <= tol {
            let along: f64 = v.iter().zip(g).map(|(a, b)| a * b).sum();
            for r in 0..n {
                z[r] += along * v[r];
            }
        }
    }
    z
}

/// A point's problem with every coordinate free and no sum, `c = H x + s·z`
/// for a null vector `z`: at the point 0 the slope along the null space is
/// `−s z`, and the rest of `g` is in the range.
fn flat_along(s: &mut u64, n: usize, rank: usize, slope: f64) -> At {
    let h = of_rank(s, n, rank);
    let x: Vec<f64> = (0..n).map(|_| lcg(s)).collect();
    let z = null_part(&h, &(0..n).map(|_| lcg(s)).collect::<Vec<f64>>(), 1e-9);
    let size = z.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let c = (0..n)
        .map(|i| (0..n).map(|j| h[i * n + j] * x[j]).sum::<f64>() + slope * z[i] / size)
        .collect();
    At {
        h,
        c,
        a: vec![1.0; n],
        y: vec![0.0; n],
        state: vec![BoundState::Free; n],
    }
}

/// A rank-deficient block with no slope along its null space steps to the
/// minimum of least norm.
#[test]
fn a_flat_block_steps_to_the_least_norm_minimum() {
    let mut s = 21u64;
    for (n, rank) in [(2, 1), (3, 1), (4, 2), (6, 4)] {
        let at = flat_along(&mut s, n, rank, 0.0);
        let what = format!("{n} of rank {rank}");
        let g = at.gradient();
        let p = least_norm_step(&at.h, &g, 1e-9);
        let (w, got) = at.step(false, 0.0, false, 1e-9);
        assert_eq!(
            got,
            Step::Took {
                mu: 0.0,
                direct: false,
                ray: None
            },
            "{what}"
        );
        for (&got, &want) in w.p.iter().zip(&p).take(n) {
            near(got, want, 1e-9, &what);
        }
    }
}

/// A slope along the null space is a ray downhill, `−` the gradient's part
/// there, and clear where it is well past the tolerance it was tested at;
/// with no tolerance that small a slope is taken for rounding.
#[test]
fn a_slope_along_the_null_space_is_a_ray_down_it() {
    let mut s = 33u64;
    for (n, rank) in [(2, 1), (4, 2), (5, 3)] {
        let what = format!("{n} of rank {rank}");
        let at = flat_along(&mut s, n, rank, 1.0);
        let down = null_part(&at.h, &at.gradient(), 1e-9);
        let (w, got) = at.step(false, 0.0, false, GRAD_TOL);
        assert_eq!(
            got,
            Step::Took {
                mu: 0.0,
                direct: false,
                ray: Some(true)
            },
            "{what}"
        );
        for (&got, &downhill) in w.p.iter().zip(&down).take(n) {
            near(got, -downhill, 1e-9, &what);
        }
        // With `slight` infinite no slope is one: the least-norm step.
        let (w, got) = at.step(false, 0.0, false, f64::INFINITY);
        assert_eq!(
            got,
            Step::Took {
                mu: 0.0,
                direct: false,
                ray: None
            },
            "{what}"
        );
        let p = least_norm_step(&at.h, &at.gradient(), 1e-9);
        for (&got, &want) in w.p.iter().zip(&p).take(n) {
            near(got, want, 1e-9, &what);
        }
    }
}

/// What a slope is against: the terms its gradient was summed from,
/// `Σ|v_i|(|c_i| + Σ|H_ij y_j|)` along the eigenvector `v`. A slope under
/// `slight` of that is rounding, one over it is a ray, and `100×` `GRAD_TOL`
/// of it a clear one. `H = diag(1, 0)`: the null vector is the second axis,
/// whose size is `|c_2|`, and the slope is `|c_2|` too.
#[test]
fn a_slope_is_measured_against_the_terms_it_sums() {
    let at = At {
        h: vec![1.0, 0.0, 0.0, 0.0],
        c: vec![1.0, 1.0],
        a: vec![1.0, 1.0],
        y: vec![0.0, 0.0],
        state: vec![BoundState::Free, BoundState::Free],
    };
    for (slight, ray) in [(0.5, Some(true)), (1.0, None), (2.0, None)] {
        let (w, got) = at.step(false, 0.0, false, slight);
        let Step::Took { ray: r, .. } = got else {
            panic!("{got:?}")
        };
        assert_eq!(r, ray, "slight {slight}");
        let want = if ray.is_some() {
            [0.0, 1.0]
        } else {
            [1.0, 0.0]
        };
        near(w.p[0], want[0], 1e-15, "p0");
        near(w.p[1], want[1], 1e-15, "p1");
    }
}

/// An eigenvalue under the tolerance relative to the largest is flat: the
/// block's curvature is `1e-12` of its largest, at least `1e-14`.
#[test]
fn an_eigenvalue_at_the_rounding_of_the_largest_is_flat() {
    for (small, top, curved) in [
        (2e-12, 1.0, true),
        (5e-13, 1.0, false),
        (2e-9, 1e3, true),
        (5e-10, 1e3, false),
        (2e-14, 1e-4, true),
        (5e-15, 1e-4, false),
    ] {
        // A duplicate column keeps the block singular, so that it is the
        // eigendecomposition that reads `small`.
        #[rustfmt::skip]
        let h = vec![
            top, 0.0, 0.0,
            0.0, small, small,
            0.0, small, small,
        ];
        let at = At {
            h,
            c: vec![0.0, small, small],
            a: vec![1.0; 3],
            y: vec![0.0; 3],
            state: vec![BoundState::Free; 3],
        };
        let (w, got) = at.step(false, 0.0, false, f64::INFINITY);
        assert!(matches!(got, Step::Took { .. }), "{small} {top}: {got:?}");
        // Along (0, 1, 1)/√2 the eigenvalue is `2·small`: curved, the
        // minimum is at (0, 1/2, 1/2); flat, nothing moves.
        let want = if curved { 0.5 } else { 0.0 };
        near(w.p[1], want, 1e-6, &format!("{small} {top}"));
        near(w.p[2], want, 1e-6, &format!("{small} {top}"));
    }
}

/// An eigenvalue at exactly the flat limit, `1e-12` of the largest, is flat:
/// the slope along it makes a ray, and is not dropped with the direction.
#[test]
fn a_slope_along_an_eigenvalue_at_the_flat_limit_is_a_ray() {
    #[rustfmt::skip]
    let h = vec![
        1.0, 0.0, 0.0,
        0.0, 1e-12, 0.0,
        0.0, 0.0, 0.0,
    ];
    let at = At {
        h,
        c: vec![0.0, 1.0, 0.0],
        a: vec![1.0; 3],
        y: vec![0.0; 3],
        state: vec![BoundState::Free; 3],
    };
    let (w, got) = at.step(false, 0.0, false, GRAD_TOL);
    let want = Step::Took {
        mu: 0.0,
        direct: false,
        ray: Some(true),
    };
    assert_eq!(got, want);
    assert_eq!(w.p, [0.0, 1.0, 0.0]);
}

/// A block with curvature downward past its rounding has no minimum, and
/// one with curvature downward within it is taken for flat.
#[test]
fn a_block_curving_downward_is_refused_past_its_rounding() {
    for (low, refused) in [
        (-0.5, true),
        (-2e-6, true),
        (-1e-6, false),
        (-5e-7, false),
        (-1e-9, false),
    ] {
        for top in [1.0, 4.0] {
            let at = At {
                h: vec![top, 0.0, 0.0, low * top],
                c: vec![0.0, 0.0],
                a: vec![1.0, 1.0],
                y: vec![0.0, 0.0],
                state: vec![BoundState::Free; 2],
            };
            let (_, got) = at.step(false, 0.0, false, f64::INFINITY);
            assert_eq!(got == Step::Failed, refused, "{low} of {top}: {got:?}");
        }
    }
    // Under a top of 1 the tolerance is `1e-6` itself.
    let at = At {
        h: vec![1e-3, 0.0, 0.0, -5e-7],
        c: vec![0.0, 0.0],
        a: vec![1.0, 1.0],
        y: vec![0.0, 0.0],
        state: vec![BoundState::Free; 2],
    };
    let (_, got) = at.step(false, 0.0, false, f64::INFINITY);
    assert!(matches!(got, Step::Took { .. }), "{got:?}");
}

/// Numbers that are not finite have no step.
#[test]
fn a_block_that_is_not_finite_has_no_step() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for has_eq in [false, true] {
            let at = At {
                h: vec![1.0, 1.0, 1.0, 1.0],
                c: vec![bad, 1.0],
                a: vec![1.0, 2.0],
                y: vec![0.0, 0.0],
                state: vec![BoundState::Free; 2],
            };
            let (_, got) = at.step(has_eq, 1.0, false, 0.0);
            assert_eq!(got, Step::Failed, "{bad} {has_eq}");
        }
    }
}

/// Where the unconstrained solution is far larger than the sum's
/// coordinates, what its rounding leaves of the sum is taken out again, and
/// `μ` is still each coordinate's `g_i/a_i` to the rounding of its terms.
#[test]
fn a_big_solution_still_meets_the_sum() {
    for scale in [1.0, 1e3, 1e6] {
        let at = At {
            h: vec![1.0, 0.0, 0.0, 1e-12],
            c: vec![0.0, 1e8 * scale],
            a: vec![1.0, 1.0],
            y: vec![0.0, 0.0],
            state: vec![BoundState::Free; 2],
        };
        let rhs = 1e3 * scale;
        let (w, got) = at.step(true, rhs, false, 0.0);
        let Step::Took { mu, direct, .. } = got else {
            panic!("{got:?}")
        };
        assert!(direct);
        let (y0, y1) = (w.y_target[0], w.y_target[1]);
        let size = y0.abs() + y1.abs() + rhs;
        assert!(
            (y0 + y1 - rhs).abs() <= 1e-14 * size,
            "scale {scale}: {y0} + {y1} − {rhs}"
        );
        near(mu, y0, 1e-12, &format!("mu at scale {scale}"));
    }
}

/// The reflection that takes the sum out is chosen away from cancellation
/// by the sign of its first coefficient: a sum that runs along the first
/// free coordinate, downward or upward, leaves the step the minimizer.
#[test]
fn a_sum_along_the_first_coordinate_either_way_round() {
    for a0 in [-1.0, 1.0, -2.5] {
        let at = At {
            h: vec![2.0, 0.3, 0.3, 1.0],
            c: vec![0.4, -0.7],
            a: vec![a0, 0.0],
            y: vec![0.1, 0.2],
            state: vec![BoundState::Free; 2],
        };
        let rhs = 0.8;
        let (p, mu) = at.oracle_step(true, rhs);
        let (w, got) = at.step(true, rhs, true, 0.0);
        let Step::Took { mu: m, .. } = got else {
            panic!("{a0}: {got:?}")
        };
        near(m, mu, 1e-13, "mu");
        for (i, (&got, &want)) in w.p.iter().zip(&p).enumerate().take(2) {
            near(got, want, 1e-13, &format!("{a0} p{i}"));
        }
    }
}

/// A block that is not finite has no step either: an entry that is NaN, or
/// infinite, whatever the gradient.
#[test]
fn a_hessian_that_is_not_finite_has_no_step() {
    for bad in [f64::NAN, f64::INFINITY] {
        for h in [vec![bad, 0.0, 0.0, bad], vec![bad, 0.0, 0.0, 1.0]] {
            let at = At {
                h,
                c: vec![1.0, 1.0],
                a: vec![1.0, 1.0],
                y: vec![0.0, 0.0],
                state: vec![BoundState::Free; 2],
            };
            let (_, got) = at.step(false, 0.0, false, f64::INFINITY);
            assert_eq!(got, Step::Failed, "{:?}", at.h);
        }
    }
}

/// `H` whose first two columns are one, a third coordinate curved as `third`,
/// and `c = (C + δ, C, p)`: the slope along `(1, −1, 0)/√2` is `δ/√2`, summed
/// from terms of size `√2·C`.
fn two_columns_of_one(third: f64, c: f64, slope: f64, p: f64, a: [f64; 3]) -> At {
    #[rustfmt::skip]
    let h = vec![
        1.0, 1.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 0.0, third,
    ];
    At {
        h,
        c: vec![c + slope * std::f64::consts::SQRT_2, c, p],
        a: a.to_vec(),
        y: vec![0.0; 3],
        state: vec![BoundState::Free; 3],
    }
}

fn ray_of(at: &At, has_eq: bool) -> Option<bool> {
    let (_, got) = at.step(has_eq, 0.0, false, GRAD_TOL);
    let Step::Took { ray, .. } = got else {
        panic!("{got:?}")
    };
    ray
}

/// A ray's slope is clear past `100 × GRAD_TOL` of its terms: `C = 1e9`, so
/// that the two limits are `0.057` and `5.7`.
#[test]
fn a_slope_between_the_two_tolerances_is_a_ray_that_is_not_clear() {
    let at = |slope| two_columns_of_one(1.0, 1e9, slope, 0.0, [1.0; 3]);
    assert_eq!(ray_of(&at(0.01), false), None);
    assert_eq!(ray_of(&at(0.7), false), Some(false));
    assert_eq!(ray_of(&at(7.0), false), Some(true));
}

/// What a curved direction's eigenvector leaks of its slope along a flat one,
/// `ε λ_max/λ_k` of it, is taken off both limits: a third coordinate of
/// curvature `1e-10` with a slope that leaks about 1.
#[test]
fn what_a_curved_direction_leaks_is_not_a_slope() {
    // `4 (3 + 2) ε · λ_max/λ_k` with `λ_max = 2`, `λ_k = 1e-10`.
    let share = 20.0 * f64::EPSILON * 2e10;
    let p = 1.0 / share;
    let at = |slope| two_columns_of_one(1e-10, 1e9, slope, p, [1.0; 3]);
    assert_eq!(ray_of(&at(0.5), false), None, "under 0.057 + 1");
    assert_eq!(ray_of(&at(3.0), false), Some(false));
    assert_eq!(ray_of(&at(6.0), false), Some(false), "under 5.7 + 1");
    assert_eq!(ray_of(&at(7.5), false), Some(true));
}

/// The reflection that takes a sum out mixes no coordinate's gradient into
/// one that is out of the sum: the sum is the third coordinate's alone, whose
/// gradient is `1e9`, and a slope along the other two is held to its own
/// limits, `5.7e-8` and `5.7e-6`. About the first coordinate the reflection
/// would leave it the rounding of `1e9`, `4.4e-6`.
#[test]
fn the_sums_reflection_mixes_nothing_into_a_slope_out_of_the_sum() {
    let at = |slope| two_columns_of_one(1.0, 1e3, slope, 1e9, [0.0, 0.0, 1.0]);
    assert_eq!(ray_of(&at(4e-8), true), None);
    assert_eq!(ray_of(&at(8e-8), true), Some(false));
    assert_eq!(ray_of(&at(4e-6), true), Some(false));
    assert_eq!(ray_of(&at(8e-6), true), Some(true));
}
