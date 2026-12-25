//! The solver's inputs, its scaling and its subproblems against their
//! definitions: refused inputs, the equilibrated system left in the work
//! buffers, KKT systems solved by `faer` (`crate::oracle`) and closed forms.

use super::optimality_tests::holds_to_the_optimum;
use super::*;
use crate::oracle;

const INF: f64 = f64::INFINITY;
const EPS: f64 = f64::EPSILON;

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

fn spd(r: &mut Rng, d: usize) -> Vec<f64> {
    let mut h = gram(r, d, d + 3);
    for i in 0..d {
        h[i * d + i] += 0.2;
    }
    h
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn all_close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| close(*a, *b, tol))
}

/// `h` with the strictly upper triangle, which is never read, made rubbish.
fn lower_only(h: &[f64], d: usize) -> Vec<f64> {
    let mut l = h.to_vec();
    for i in 0..d {
        for j in i + 1..d {
            l[i * d + j] = f64::NAN;
        }
    }
    l
}

struct Solve {
    out: QpOutcome,
    x: Vec<f64>,
    work: QpWork,
}

fn solve(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    x0: &[f64],
) -> Solve {
    let d = c.len();
    let mut work = QpWork::default();
    let mut x = vec![7.0; d];
    let out = solve_qp(h, c, d, lo, hi, eq, x0, &mut work, &mut x);
    Solve { out, x, work }
}

fn refused(s: &Solve) -> bool {
    s.out.status == QpStatus::Failed && s.out.iters == 0 && s.x.iter().all(|v| v.is_nan())
}

// ----- inputs ---------------------------------------------------------------

/// Every input must be a number, bounds may be infinite on their own side,
/// and only the lower triangle of `H` is read.
#[test]
fn an_input_that_is_not_a_number_is_refused() {
    let h = [2.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.25, 0.5, 2.0];
    let c = [1.0, -1.0, 0.5];
    let (lo, hi) = ([-INF; 3], [INF; 3]);
    let x0 = [0.0; 3];
    let good = solve(&lower_only(&h, 3), &c, &lo, &hi, None, &x0);
    assert_eq!(good.out.status, QpStatus::Converged);
    assert!(good.out.iters > 0);
    let mut full = h;
    for i in 0..3 {
        for j in i + 1..3 {
            full[i * 3 + j] = full[j * 3 + i];
        }
    }
    let want = oracle::solve(&full, &c);
    assert!(all_close(&good.x, &want, 1e-12), "{:?} {want:?}", good.x);

    for i in 0..3 {
        for bad in [f64::NAN, INF, -INF] {
            let mut c2 = c;
            c2[i] = bad;
            assert!(refused(&solve(&h, &c2, &lo, &hi, None, &x0)), "c {i} {bad}");
            let mut x2 = x0;
            x2[i] = bad;
            assert!(refused(&solve(&h, &c, &lo, &hi, None, &x2)), "x {i} {bad}");
            for j in 0..=i {
                let mut h2 = h;
                h2[i * 3 + j] = bad;
                assert!(
                    refused(&solve(&h2, &c, &lo, &hi, None, &x0)),
                    "h {i} {j} {bad}"
                );
            }
        }
        let mut lo2 = lo;
        lo2[i] = f64::NAN;
        assert!(refused(&solve(&h, &c, &lo2, &hi, None, &x0)), "lo {i}");
        let mut hi2 = hi;
        hi2[i] = f64::NAN;
        assert!(refused(&solve(&h, &c, &lo, &hi2, None, &x0)), "hi {i}");
    }
}

/// The sum's row must be finite, of the problem's order; a row of zeros is no
/// row where the sum asked is 0 to `1e-12`, and no point meets it past that.
#[test]
fn a_sum_that_is_not_a_number_or_a_row_is_refused() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let c = [1.0, 2.0];
    let (lo, hi, x0) = ([-INF; 2], [INF; 2], [0.0; 2]);
    let free = solve(&h, &c, &lo, &hi, None, &x0);
    assert_eq!(free.out.status, QpStatus::Converged);
    let run = |a: &[f64], rhs: f64| solve(&h, &c, &lo, &hi, Some((a, rhs)), &x0);
    for bad in [f64::NAN, INF, -INF] {
        assert!(refused(&run(&[1.0, 1.0], bad)), "rhs {bad}");
        assert!(refused(&run(&[1.0, bad], 1.0)), "a {bad}");
        assert!(refused(&run(&[bad, 1.0], 1.0)), "a {bad}");
    }
    assert!(refused(&run(&[1.0], 1.0)), "a short row");
    // A row of zeros: ignored where the sum is 0.
    for rhs in [0.0, 1e-13, -1e-13, 1e-12, -1e-12] {
        let got = run(&[0.0, 0.0], rhs);
        assert_eq!(got.out.status, QpStatus::Converged, "rhs {rhs:e}");
        assert_eq!(got.x, free.x, "rhs {rhs:e}");
    }
    for rhs in [2e-12, -2e-12, 1.0, -1.0] {
        assert!(refused(&run(&[0.0, 0.0], rhs)), "rhs {rhs:e}");
    }
}

/// The empty problem is converged, without a step.
#[test]
fn an_empty_problem_is_converged() {
    let got = solve(&[], &[], &[], &[], None, &[]);
    assert_eq!((got.out.status, got.out.iters), (QpStatus::Converged, 0));
}

/// An off-diagonal that overflows the equilibrated entry is refused.
#[test]
fn an_entry_that_overflows_its_scaled_form_is_refused() {
    let h = [1e-300, 0.0, 1e100, 1e-300];
    let got = solve(&h, &[0.0; 2], &[-1.0; 2], &[1.0; 2], None, &[0.0; 2]);
    assert!(refused(&got));
}

// ----- the equilibrated system ----------------------------------------------

/// The working system is `y_i = e_i x_i`, `e_i = sqrt(H_ii)` (1 where
/// `H_ii` is not positive): a unit diagonal, `H_ij / (e_i e_j)`, `c_i / e_i`,
/// bounds times `e_i`, and the sum's row over `e` to unit length.
#[test]
fn the_working_system_is_the_equilibrated_one() {
    let h = [
        4.0, 0.0, 0.0, 0.0, //
        1.5, 9.0, 0.0, 0.0, //
        -0.1, 0.2, 0.25, 0.0, //
        0.0, 0.0, 0.0, 0.0,
    ];
    let e = [2.0, 3.0, 0.5, 1.0];
    let c = [8.0, -3.0, 1.0, 0.5];
    let lo = [-1.0, -INF, -2.0, -3.0];
    let hi = [3.0, 5.0, INF, 4.0];
    let a = [8.0, 3.0, -2.0, 0.0];
    let x0 = [0.5, 0.0, 0.0, 0.0];
    let got = solve(&h, &c, &lo, &hi, Some((&a, 4.0)), &x0);
    assert_eq!(got.work.e, e);
    for i in 0..4 {
        for j in 0..4 {
            let hij = if i >= j { h[i * 4 + j] } else { h[j * 4 + i] };
            let want = if i == j && hij > 0.0 {
                1.0
            } else {
                hij / (e[i] * e[j])
            };
            assert_eq!(got.work.h[i * 4 + j], want, "{i} {j}");
        }
    }
    assert_eq!(got.work.c, [4.0, -1.0, 2.0, 0.5]);
    assert_eq!(got.work.lo, [-2.0, -INF, -1.0, -3.0]);
    assert_eq!(got.work.hi, [6.0, 15.0, INF, 4.0]);
    // a / e = (4, 1, -4, 0), length sqrt(33).
    let norm = 33f64.sqrt();
    for (g, w) in got.work.a.iter().zip(&[4.0, 1.0, -4.0, 0.0]) {
        assert!(close(*g, w / norm, 2.0 * EPS), "{:?}", got.work.a);
    }
    assert_eq!(got.out.status, QpStatus::Converged);
}

/// A positive diagonal is 1 in the working system, not the quotient that
/// rounds beside it, and nothing above the diagonal is read for it.
#[test]
fn a_positive_diagonal_is_scaled_to_exactly_one() {
    let e = 2f64.sqrt();
    assert_ne!(2.0 / (e * e), 1.0);
    let h = lower_only(&[2.0, 0.0, 0.5, 2.0], 2);
    let got = solve(&h, &[1.0, 1.0], &[-INF; 2], &[INF; 2], None, &[0.0; 2]);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!([got.work.h[0], got.work.h[3]], [1.0, 1.0]);
}

/// Where a scaled bound, linear term, start or sum entry would overflow, the
/// system is solved in the caller's units; an absent bound never does.
#[test]
fn scaling_is_dropped_where_it_would_overflow() {
    let tiny = 1e-300;
    let huge = 1e300;
    let ones = |got: &Solve| got.work.e.iter().all(|&e| e == 1.0);
    // c / e.
    let got = solve(&[tiny], &[1e200], &[-INF], &[INF], None, &[0.0]);
    assert!(ones(&got), "c: {:?}", got.work.e);
    // x0 e.
    let got = solve(&[huge], &[0.0], &[-INF], &[INF], None, &[1e200]);
    assert!(ones(&got), "x: {:?}", got.work.e);
    // lo e and hi e.
    let got = solve(&[huge], &[0.0], &[-1e200], &[INF], None, &[0.0]);
    assert!(ones(&got), "lo: {:?}", got.work.e);
    let got = solve(&[huge], &[0.0], &[-INF], &[1e200], None, &[0.0]);
    assert!(ones(&got), "hi: {:?}", got.work.e);
    // a / e.
    let eq = Some((&[1e200][..], 0.0));
    let got = solve(&[tiny], &[0.0], &[-INF], &[INF], eq, &[0.0]);
    assert!(ones(&got), "a: {:?}", got.work.e);
    // Large bounds that do not overflow, and open ones, keep the scaling.
    let eq = Some((&[1e-10][..], 0.0));
    let got = solve(&[huge], &[0.0], &[-1e10], &[1e10], eq, &[0.0]);
    assert_eq!(got.work.e, [1e150]);
    let got = solve(&[4.0], &[1.0], &[-INF], &[INF], None, &[0.0]);
    assert_eq!(got.work.e, [2.0]);
}

/// Without the sum and at a zero diagonal nothing is scaled.
#[test]
fn a_diagonal_that_is_not_positive_is_not_scaled() {
    let got = solve(&[0.0; 4], &[0.0; 2], &[-1.0; 2], &[1.0; 2], None, &[0.5; 2]);
    assert_eq!(got.work.e, [1.0, 1.0]);
    assert_eq!(got.work.h, [0.0; 4]);
    assert_eq!(got.out.status, QpStatus::Converged);
}

// ----- the start ------------------------------------------------------------

/// A start at the answer, with bounds active and coordinates of different
/// scales, takes one step: the bounds it sits on are held from the start.
#[test]
fn a_start_on_the_answers_bounds_ends_in_one_step() {
    let h = [4.0, 1.0, 0.5, 1.0, 9.0, 0.0, 0.5, 0.0, 0.25];
    let c = [20.0, -30.0, 0.1];
    let (lo, hi) = ([-1.0; 3], [2.0; 3]);
    for eq in [None, Some((&[1.0, 1.0, 1.0][..], 1.5))] {
        let cold = solve(&h, &c, &lo, &hi, eq, &[0.0; 3]);
        assert_eq!(cold.out.status, QpStatus::Converged);
        assert!(cold.out.iters > 1, "{}", cold.out.iters);
        let warm = solve(&h, &c, &lo, &hi, eq, &cold.x);
        assert_eq!(warm.out.status, QpStatus::Converged);
        assert_eq!(warm.out.iters, 1, "{eq:?} {:?}", cold.x);
        assert!(all_close(&warm.x, &cold.x, 1e-12));
    }
}

/// A start a few ulps inside a bound the answer is on is put on it; one well
/// inside, for an answer inside, is left where it is.
#[test]
fn a_start_within_rounding_of_a_bound_is_put_on_it() {
    // min (x - 5)^2 / 2 on [1, 2], the answer on the upper bound, and the
    // same against the lower one.
    let run = |c: f64, x0: f64| solve(&[1.0], &[c], &[1.0], &[2.0], None, &[x0]);
    let got = run(5.0, 2.0 - 2.0 * EPS);
    assert_eq!((got.out.iters, got.x[0]), (1, 2.0));
    let got = run(-5.0, 1.0 + 2.0 * EPS);
    assert_eq!((got.out.iters, got.x[0]), (1, 1.0));
    // An answer inside, from a start 1e-10 off a bound.
    let got = run(1.5, 2.0 - 1e-10);
    assert_eq!(got.out.iters, 1, "{:?}", got.x);
    assert_eq!(got.x[0], 1.5);
    let got = run(1.5, 1.0 + 1e-10);
    assert_eq!(got.out.iters, 1);
    assert_eq!(got.x[0], 1.5);
}

/// On a sum, a start is a projection whose terms round with the largest: a
/// coordinate within that of its bound is put on it.
#[test]
fn a_start_within_the_sums_rounding_of_a_bound_is_put_on_it() {
    // min |x - c|^2 / 2 on x0 + x1 = 1000, x >= 0, answer (1000, 0).
    let h = [1.0, 0.0, 0.0, 1.0];
    let c = [2000.0, -2000.0];
    let (lo, hi) = ([0.0; 2], [INF; 2]);
    let eq = Some((&[1.0, 1.0][..], 1000.0));
    let got = solve(&h, &c, &lo, &hi, eq, &[1000.0, 2e-13]);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.out.iters, 1, "{:?}", got.x);
    assert_eq!(got.x, [1000.0, 0.0]);
}

/// The rounding of a start on a sum is that of its terms `a_i y_i`, a
/// coordinate out of the sum has none, and a bound's own is 4 ulps of it.
#[test]
fn a_starts_rounding_is_its_own() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let (lo, hi) = ([0.0; 2], [INF; 2]);
    // x0 + x1 = 1000 with answer (1000, 0): 3e-12 is within the rounding of
    // terms of 1000, and x1 starts on its bound.
    let eq = Some((&[1.0, 1.0][..], 1000.0));
    let got = solve(
        &h,
        &[2000.0, -2000.0],
        &lo,
        &hi,
        eq,
        &[1000.0 - 3e-12, 3e-12],
    );
    assert_eq!((got.out.iters, got.x[1]), (1, 0.0));
    // x0 + x1 = 1e-8 with answer (5e-9, 5e-9): 1e-18 is far past the
    // rounding of terms of 1e-8, and x1 starts free.
    let eq = Some((&[1.0, 1.0][..], 1e-8));
    let got = solve(&h, &[1.0, 1.0], &lo, &hi, eq, &[1e-8 - 1e-18, 1e-18]);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.out.iters, 1, "{:?}", got.x);
    // A coordinate out of the sum is near no bound but by its own rounding.
    let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let eq = Some((&[1.0, 1.0, 0.0][..], 1.0));
    let (c, lo, hi) = ([0.0, 0.0, 0.5], [0.0; 3], [1.0; 3]);
    let got = solve(&h, &c, &lo, &hi, eq, &[0.5, 0.5, 0.25]);
    assert_eq!(got.out.iters, 1, "{:?}", got.x);
    assert_eq!(got.x[2], 0.5);
}

/// Within 4 ulps of the bound's own size, on either bound and at sizes away
/// from 1.
#[test]
fn a_bounds_rounding_is_relative_to_it() {
    let run = |c: f64, lo: f64, hi: f64, x0: f64| {
        let got = solve(&[1.0], &[c], &[lo], &[hi], None, &[x0]);
        assert_eq!(got.out.status, QpStatus::Converged, "{c} {lo} {hi} {x0}");
        (got.out.iters, got.x[0])
    };
    // On the bound of 4: 8 eps is 2 ulps of it.
    assert_eq!(run(0.0, 4.0, 8.0, 4.0 + 8.0 * EPS), (1, 4.0));
    assert_eq!(run(12.0, -8.0, 4.0, 4.0 - 8.0 * EPS), (1, 4.0));
    // An answer inside is left free from anywhere inside.
    assert_eq!(run(6.0, 4.0, 8.0, 4.5), (1, 6.0));
    assert_eq!(run(6.0, 4.0, 8.0, 7.5), (1, 6.0));
    assert_eq!(run(-6.0, -8.0, -4.0, -7.5), (1, -6.0));
    assert_eq!(run(-6.0, -8.0, -4.0, -4.5), (1, -6.0));
    // Past 4 ulps of a small bound is not on it.
    assert_eq!(run(1.0, 0.25, 2.0, 0.25 + 4.0 * EPS), (1, 1.0));
    assert_eq!(run(0.1, -2.0, 0.25, 0.25 - 4.0 * EPS), (1, 0.1));
}

/// A slope the Hessian does not curve, past the tolerance and with no end,
/// is not converged: `MaxIter` holding the point, with and without the sum.
#[test]
fn a_slight_slope_with_no_end_is_served_as_not_converged() {
    // H = [[1,1],[1,1]] does not curve (1,-1); c = (1, 1 + 2e-10) slopes
    // along it by 1e-10 of its terms, between the two thresholds.
    let c = [1.0, 1.0 + 2e-10];
    let got = solve(
        &[1.0, 1.0, 1.0, 1.0],
        &c,
        &[-INF; 2],
        &[INF; 2],
        None,
        &[0.0; 2],
    );
    assert_eq!(got.out.status, QpStatus::MaxIter, "{:?}", got.x);
    assert!((got.x[0] + got.x[1] - 1.0).abs() < 1e-9, "{:?}", got.x);
    let h = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let c = [1.0, 1.0 + 2e-10, 0.2];
    let eq = Some((&[1.0, 1.0, 1.0][..], 1.5));
    let got = solve(&h, &c, &[-INF; 3], &[INF; 3], eq, &[0.5; 3]);
    assert_eq!(got.out.status, QpStatus::MaxIter, "{:?}", got.x);
    assert!(
        (got.x.iter().sum::<f64>() - 1.5).abs() < 1e-9,
        "{:?}",
        got.x
    );
}

/// A sum the box cannot reach is served nothing, however far the steps go.
#[test]
fn a_point_off_the_sum_is_not_served() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let eq = Some((&[1.0, 1.0][..], 1.0));
    let got = solve(&h, &[1.0, 1.0], &[0.0; 2], &[0.2; 2], eq, &[0.0; 2]);
    assert_eq!(got.out.status, QpStatus::Failed);
    assert!(got.x.iter().all(|v| v.is_nan()));
}

/// The working set starts `Fixed` where the box is a point.
#[test]
fn a_box_that_is_a_point_is_fixed() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let got = solve(&h, &[5.0, 5.0], &[1.0, -INF], &[1.0, INF], None, &[0.0; 2]);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.x, [1.0, 5.0]);
    assert_eq!(got.work.state[0], BoundState::Fixed);
}

/// The cap on iterations grows with the order: 120 coordinates that each
/// need a release and a blocked step take about 240.
#[test]
fn a_problem_of_many_bounds_is_solved_within_the_cap() {
    // The cap is `max(10 d, 200)`; this takes 2 d, past 200 and past 10 + d.
    // Not larger: a solver broken into solving every held coordinate would
    // run all 10 d iterations on d of them.
    let d = 120;
    let mut h = vec![0.0; d * d];
    for i in 0..d {
        h[i * d + i] = 1.0;
    }
    let got = solve(
        &h,
        &vec![2.0; d],
        &vec![0.0; d],
        &vec![1.0; d],
        None,
        &vec![0.0; d],
    );
    assert_eq!(got.out.status, QpStatus::Converged);
    assert!(got.out.iters > 230, "{}", got.out.iters);
    assert!(got.x.iter().all(|&v| v == 1.0));
}

// ----- the subproblem -------------------------------------------------------

/// A work set up as the active-set loop leaves it before a subproblem.
fn sub_work(h: &[f64], c: &[f64], y: &[f64], pinned: &[bool], a: &[f64]) -> QpWork {
    let d = c.len();
    let mut w = QpWork {
        h: h.to_vec(),
        c: c.to_vec(),
        y: y.to_vec(),
        a: a.to_vec(),
        lo: vec![-INF; d],
        hi: vec![INF; d],
        y_max: y.iter().map(|v| v.abs()).collect(),
        p: vec![0.0; d],
        y_target: vec![0.0; d],
        g: vec![0.0; d],
        g_abs: vec![0.0; d],
        ..QpWork::default()
    };
    w.state = pinned
        .iter()
        .map(|&p| {
            if p {
                BoundState::Lower
            } else {
                BoundState::Free
            }
        })
        .collect();
    w.free = (0..d).filter(|&i| !pinned[i]).collect();
    w
}

/// The step the subproblem solved: the point, the multiplier, whether it is a
/// solved target, and a ray.
fn step_of(r: SubResult) -> (f64, bool, Option<Ray>) {
    match r {
        SubResult::Step {
            mu,
            direct_target,
            ray,
        } => (mu, direct_target, ray),
        SubResult::Failed => panic!("the subproblem failed"),
    }
}

/// The KKT system of the free coordinates: `(y_F, mu)` with
/// `H_FF y_F - mu a_F = c_F - H_FA y_A` and `a_F' y_F = rhs - a_A' y_A`,
/// solved by `faer`'s LU.
fn kkt(
    h: &[f64],
    c: &[f64],
    y: &[f64],
    pinned: &[bool],
    eq: Option<(&[f64], f64)>,
) -> (Vec<f64>, f64) {
    let d = c.len();
    let free: Vec<usize> = (0..d).filter(|&i| !pinned[i]).collect();
    let n = free.len() + usize::from(eq.is_some());
    let mut m = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for (r, &i) in free.iter().enumerate() {
        for (s, &j) in free.iter().enumerate() {
            m[r * n + s] = h[i * d + j];
        }
        b[r] = c[i]
            - (0..d)
                .filter(|&j| pinned[j])
                .map(|j| h[i * d + j] * y[j])
                .sum::<f64>();
    }
    if let Some((a, rhs)) = eq {
        let k = free.len();
        for (r, &i) in free.iter().enumerate() {
            m[r * n + k] = -a[i];
            m[k * n + r] = a[i];
        }
        b[k] = rhs
            - (0..d)
                .filter(|&j| pinned[j])
                .map(|j| a[j] * y[j])
                .sum::<f64>();
    }
    let sol = oracle::solve(&m, &b);
    let mu = if eq.is_some() { sol[free.len()] } else { 0.0 };
    (sol[..free.len()].to_vec(), mu)
}

/// Definite blocks, with and without the sum, some coordinates pinned: the
/// solved target, its step and its multiplier are those of the KKT system,
/// by the fast path and by the singular block's step alike.
#[test]
fn a_definite_subproblem_is_the_kkt_solution() {
    let mut r = Rng(21);
    for case in 0..600 {
        let d = 2 + r.below(4);
        let h = spd(&mut r, d);
        let c: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let y: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let a: Vec<f64> = (0..d).map(|_| 0.3 + r.unit()).collect();
        let pinned: Vec<bool> = (0..d).map(|i| i > 0 && r.below(3) == 0).collect();
        let rhs = r.sign();
        for has_eq in [false, true] {
            let eq = has_eq.then_some((a.as_slice(), rhs));
            let (want, mu) = kkt(&h, &c, &y, &pinned, eq);
            let free: Vec<usize> = (0..d).filter(|&i| !pinned[i]).collect();
            for refine in [false, true] {
                // One free coordinate in the sum is the refinement's own case.
                let mut w = sub_work(&h, &c, &y, &pinned, &a);
                let (m, direct, ray) =
                    step_of(solve_subproblem(&mut w, d, has_eq, rhs, refine, GRAD_TOL));
                assert_eq!(direct, !refine, "case {case}");
                assert!(ray.is_none(), "case {case}");
                assert!(
                    close(m, mu, 1e-8),
                    "case {case} {has_eq} {refine}: {m} {mu}"
                );
                let full_p: Vec<f64> = (0..d).map(|i| w.p[i]).collect();
                for (k, &i) in free.iter().enumerate() {
                    let p = want[k] - y[i];
                    assert!(
                        close(full_p[i], p, 1e-8),
                        "case {case} {has_eq} {refine}: {full_p:?} {want:?}"
                    );
                    if direct {
                        assert!(close(w.y_target[i], want[k], 1e-8), "case {case}");
                    }
                }
                for i in (0..d).filter(|&i| pinned[i]) {
                    assert_eq!(full_p[i], 0.0, "case {case}");
                }
            }
        }
    }
}

/// The size of the terms the solved target was formed from is kept for the
/// sum's refinement, where the multiplier takes a difference.
#[test]
fn the_unconstrained_solution_s_size_is_remembered() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let mut w = sub_work(&h, &[100.0, 100.0], &[0.0; 2], &[false; 2], &[1.0, 1.0]);
    step_of(solve_subproblem(&mut w, 2, true, 1.0, false, GRAD_TOL));
    assert_eq!(w.y_max, [100.0, 100.0]);
    assert_eq!(w.y_target, [0.5, 0.5]);
}

/// The eigenvalues and eigenvectors of `H_FF` with `a a'` added to it: with
/// `H` semidefinite its null space is the directions the block does not curve
/// and the sum does not fix.
fn null_space(h: &[f64], n: usize, a: Option<&[f64]>) -> Vec<Vec<f64>> {
    let mut m = h.to_vec();
    if let Some(a) = a {
        for i in 0..n {
            for j in 0..n {
                m[i * n + j] += a[i] * a[j];
            }
        }
    }
    let (values, vectors) = oracle::sym_eigen(&m);
    let top = values[n - 1].max(1.0);
    values
        .iter()
        .zip(vectors)
        .filter(|(v, _)| v.abs() < 1e-9 * top)
        .map(|(_, v)| v)
        .collect()
}

/// A rank-deficient block whose linear term is in its range: the step meets
/// `H p + g = mu a`, `a'p = r`, and has no component where the block does
/// not curve (the minimum-norm step).
#[test]
fn a_singular_block_s_step_is_the_minimum_norm_one() {
    let mut r = Rng(31);
    let mut seen = 0;
    for case in 0..1500 {
        let d = 2 + r.below(4);
        let m = 1 + r.below(d - 1);
        let rows: Vec<f64> = (0..m * d).map(|_| r.below(5) as f64 - 2.0).collect();
        let mut h = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                h[i * d + j] = (0..m).map(|k| rows[k * d + i] * rows[k * d + j]).sum();
            }
        }
        let mut a: Vec<f64> = (0..d).map(|_| [1.0, 1.0, 2.0, -1.0][r.below(4)]).collect();
        if case % 2 == 0 {
            let k = r.below(d);
            (0..d).filter(|&i| i != k).for_each(|i| a[i] = 0.0);
        }
        // c in the range of H, plus a multiple of a where there is a sum.
        let z: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let y: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let hz: Vec<f64> = (0..d)
            .map(|i| (0..d).map(|j| h[i * d + j] * z[j]).sum())
            .collect();
        for has_eq in [false, true] {
            let c: Vec<f64> = (0..d)
                .map(|i| hz[i] - if has_eq { 0.7 * a[i] } else { 0.0 })
                .collect();
            let rhs = r.sign();
            let mut w = sub_work(&h, &c, &y, &vec![false; d], &a);
            let (mu, direct, ray) =
                step_of(solve_subproblem(&mut w, d, has_eq, rhs, false, GRAD_TOL));
            if direct {
                continue;
            }
            seen += 1;
            assert!(ray.is_none(), "case {case} {has_eq}: a ray");
            let p = w.p.clone();
            let n = d;
            for i in 0..d {
                let g: f64 = (0..d).map(|j| h[i * d + j] * (y[j] + p[j])).sum::<f64>() - c[i];
                let ma = if has_eq { mu * a[i] } else { 0.0 };
                assert!(
                    (g - ma).abs() < 1e-9,
                    "case {case} {has_eq}: {g} {ma} {p:?}"
                );
            }
            if has_eq {
                let left: f64 = (0..d).map(|i| a[i] * (y[i] + p[i])).sum::<f64>() - rhs;
                assert!(left.abs() < 1e-9, "case {case}: {left}");
            }
            // A reduced block that is singular only in exact arithmetic may
            // pass the Cholesky factor on its own rounding, and then any of
            // its minimizers is the answer. With no sum, or one that names a
            // single coordinate, the reduced block is formed exactly.
            if has_eq && a.iter().filter(|&&v| v != 0.0).count() > 1 {
                continue;
            }
            for v in null_space(&h, n, has_eq.then_some(a.as_slice())) {
                let dot: f64 = v.iter().zip(&p).map(|(v, p)| v * p).sum();
                assert!(dot.abs() < 1e-9, "case {case} {has_eq}: {dot} {p:?}");
            }
        }
    }
    assert!(seen > 1000, "{seen}");
}

/// A block that does not curve along a direction the linear term slopes down:
/// the step is that slope's steepest descent, `-P g` of the null space, and
/// it is clear.
#[test]
fn a_slope_the_block_does_not_curve_is_a_ray() {
    let mut r = Rng(37);
    let mut seen = 0;
    for case in 0..1500 {
        let d = 2 + r.below(4);
        let m = 1 + r.below(d - 1);
        let rows: Vec<f64> = (0..m * d).map(|_| r.below(5) as f64 - 2.0).collect();
        let mut h = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                h[i * d + j] = (0..m).map(|k| rows[k * d + i] * rows[k * d + j]).sum();
            }
        }
        let a: Vec<f64> = (0..d).map(|_| [1.0, 1.0, 2.0, -1.0][r.below(4)]).collect();
        let c: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let y: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        for has_eq in [false, true] {
            let null = null_space(&h, d, has_eq.then_some(a.as_slice()));
            let g: Vec<f64> = (0..d)
                .map(|i| (0..d).map(|j| h[i * d + j] * y[j]).sum::<f64>() - c[i])
                .collect();
            let mut want = vec![0.0; d];
            for v in &null {
                let dot: f64 = v.iter().zip(&g).map(|(v, g)| v * g).sum();
                for i in 0..d {
                    want[i] -= dot * v[i];
                }
            }
            if want.iter().all(|v| v.abs() < 1e-3) {
                continue;
            }
            let mut w = sub_work(&h, &c, &y, &vec![false; d], &a);
            let (_, direct, ray) =
                step_of(solve_subproblem(&mut w, d, has_eq, 0.3, false, GRAD_TOL));
            if direct {
                continue;
            }
            // A singular reduced block that passed the Cholesky factor on
            // its rounding takes a step past any sensible size.
            if w.p.iter().any(|v| v.abs() > 1e8) {
                continue;
            }
            seen += 1;
            let ray = ray.unwrap_or_else(|| panic!("case {case} {has_eq}: no ray"));
            assert!(ray.clear, "case {case}");
            assert!(
                all_close(&w.p, &want, 1e-9),
                "case {case} {has_eq}: {:?} {want:?}",
                w.p
            );
        }
    }
    assert!(seen > 500, "{seen}");
}

/// The thresholds a slope is judged by: below `slight` times the terms it is
/// summed from it is none, past 100 times the tolerance it is clear, and
/// `slight = inf` asks for no ray at all.
#[test]
fn a_slope_is_a_ray_past_the_tolerance_and_clear_past_a_hundred_of_them() {
    // H = [[1,1],[1,1]] does not curve (1,-1); at y = 0 the slope along it
    // is delta / sqrt 2 against terms of about 2 / sqrt 2: a part delta / 2.
    let h = [1.0; 4];
    let ask = |delta: f64, slight: f64| {
        let c = [1.0, 1.0 + delta];
        let mut w = sub_work(&h, &c, &[0.0; 2], &[false; 2], &[1.0, 1.0]);
        step_of(solve_subproblem(&mut w, 2, false, 0.0, false, slight)).2
    };
    let tol = 2.0 * GRAD_TOL;
    assert!(ask(0.5 * tol, GRAD_TOL).is_none());
    let r = ask(2.0 * tol, GRAD_TOL).expect("a ray");
    assert!(!r.clear);
    let r = ask(50.0 * tol, GRAD_TOL).expect("a ray");
    assert!(!r.clear);
    let r = ask(200.0 * tol, GRAD_TOL).expect("a ray");
    assert!(r.clear);
    assert!(ask(200.0 * tol, INF).is_none());
    assert!(ask(50.0 * tol, STEEP).is_none());
}

/// An eigenvalue within `1e-12` of the largest (`1e-14` at the least) is no
/// curvature, one past it is; a negative one past `-1e-6` of the largest (of
/// 1 at the least) is refused.
#[test]
fn which_eigenvalues_curve_and_which_refuse_the_block() {
    // A block with an eigenvalue of 0 beside the one asked about, so that
    // the Cholesky factor fails and the eigenvalues are read.
    let run = |big: f64, small: f64| {
        let h = [big, 0.0, 0.0, 0.0, small, 0.0, 0.0, 0.0, 0.0];
        let c = [1.0, 1.0, 0.0];
        let mut w = sub_work(&h, &c, &[0.0; 3], &[false; 3], &[1.0; 3]);
        let got = solve_subproblem(&mut w, 3, false, 0.0, false, GRAD_TOL);
        match got {
            SubResult::Step { ray, .. } => Some((ray.is_some(), w.p.clone())),
            SubResult::Failed => None,
        }
    };
    // Curved: the second coordinate steps to c / small.
    let (ray, p) = run(1.0, 1e-11).expect("curved");
    assert!(!ray && close(p[1], 1e11, 1e-6), "{p:?}");
    // Not curved: the slope along it is a ray.
    let (ray, p) = run(1.0, 1e-13).expect("flat");
    assert!(ray && p[0] == 0.0, "{p:?}");
    let (ray, p) = run(1e3, 2e-9).expect("curved of a large block");
    assert!(!ray && close(p[1], 5e8, 1e-6), "{p:?}");
    let (ray, _) = run(1e3, 2e-10).expect("flat of a large block");
    assert!(ray);
    // A floor of 1e-14.
    let (ray, _) = run(1e-3, 2e-14).expect("above the floor");
    assert!(!ray);
    let (ray, _) = run(1e-3, 5e-15).expect("under the floor");
    assert!(ray);
    // Negative eigenvalues.
    assert!(run(1.0, -1e-7).is_some());
    assert!(run(1.0, -1e-5).is_none());
    assert!(run(1e3, -1e-4).is_some());
    assert!(run(1e3, -1e-2).is_none());
    assert!(run(1e-3, -1e-7).is_some());
    assert!(run(1e-3, -1e-5).is_none());
}

/// One free coordinate on the sum: its step is what is left over its weight,
/// and `mu` its gradient over its weight.
#[test]
fn one_free_coordinate_on_the_sum_is_set_by_the_sum() {
    let h = [2.0, 0.0, 0.0, 3.0];
    let a = [4.0, 1.0];
    let mut w = sub_work(&h, &[1.0, 1.0], &[0.0, 2.0], &[false, true], &a);
    let (mu, direct, ray) = step_of(solve_subproblem(&mut w, 2, true, 10.0, true, GRAD_TOL));
    assert!(!direct && ray.is_none());
    // a'y = 2 and rhs 10: p0 = 8 / 4 = 2, mu = (2*2 - 1) / 4.
    assert_eq!(w.p, [2.0, 0.0]);
    assert_eq!(mu, 0.75);
    // A step past the doubles, or a multiplier there, is refused.
    let run = |a0: f64, h0: f64, rhs: f64| {
        let h = [h0, 0.0, 0.0, 1.0];
        let mut w = sub_work(&h, &[0.0; 2], &[0.0; 2], &[false, true], &[a0, 1.0]);
        matches!(
            solve_subproblem(&mut w, 2, true, rhs, true, GRAD_TOL),
            SubResult::Failed
        )
    };
    assert!(run(1e-150, 1.0, 1e200));
    assert!(run(1.0, 1e300, 1e10));
    assert!(!run(1.0, 1.0, 1.0));
}

// ----- the ridge wrapper -----------------------------------------------------

struct Ridge {
    out: QpOutcome,
    beta: Vec<f64>,
    work: QpWork,
}

#[allow(clippy::too_many_arguments)]
fn ridge(
    a: &[f64],
    rhs: &[f64],
    lambda: f64,
    standardize: bool,
    prior: Option<&[f64]>,
    con: &Constraint,
    warm: Option<&[f64]>,
) -> Ridge {
    let k = rhs.len();
    let mut work = QpWork::default();
    let mut beta = vec![7.0; k];
    let out = solve_ridge_qp(
        a,
        rhs,
        k,
        lambda,
        standardize,
        None,
        prior,
        con,
        warm,
        &mut work,
        &mut beta,
    );
    Ridge { out, beta, work }
}

fn open(k: usize) -> Constraint {
    Constraint {
        lo: vec![-INF; k],
        hi: vec![INF; k],
        sum: None,
    }
}

/// The penalised system of the ridge: `A + lambda I`, or on the correlations
/// `A + lambda diag(A)`, against `rhs + penalty prior`.
fn penalised(
    a: &[f64],
    rhs: &[f64],
    lambda: f64,
    standardize: bool,
    prior: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let k = rhs.len();
    let (mut h, mut c) = (a.to_vec(), rhs.to_vec());
    for i in 0..k {
        let pen = lambda * if standardize { a[i * k + i] } else { 1.0 };
        h[i * k + i] += pen;
        c[i] += pen * prior.map_or(0.0, |p| p[i]);
    }
    (h, c)
}

/// Unconstrained, under a box, and on a sum, standardized or not, with and
/// without a prior: the answer is that of the penalised system, checked by
/// its residuals and, where no bound binds, by `faer`'s solve.
#[test]
fn a_ridge_solve_is_the_penalised_system_s() {
    let mut r = Rng(41);
    let mut bound = 0;
    for case in 0..800 {
        let k = 1 + r.below(4);
        let mut a = spd(&mut r, k);
        for i in 0..k {
            let s = [1.0, 0.1, 10.0][r.below(3)];
            for j in 0..k {
                a[i * k + j] *= s;
                a[j * k + i] *= s;
            }
        }
        let rhs: Vec<f64> = (0..k).map(|_| r.sign()).collect();
        let prior: Vec<f64> = (0..k).map(|_| r.sign()).collect();
        let prior = (r.below(2) == 0).then_some(prior);
        let lambda = [0.0, 0.3, 2.0][r.below(3)];
        let std = r.below(2) == 0;
        let (h, c) = penalised(&a, &rhs, lambda, std, prior.as_deref());
        let la = lower_only(&a, k);
        // Unconstrained.
        let got = ridge(&la, &rhs, lambda, std, prior.as_deref(), &open(k), None);
        assert_eq!(got.out.status, QpStatus::Converged, "case {case}");
        let want = oracle::solve(&h, &c);
        assert!(
            all_close(&got.beta, &want, 1e-9),
            "case {case} {std}: {:?} {want:?}",
            got.beta
        );
        // A box, and a sum with it.
        let sum = (r.below(2) == 0).then_some(0.5);
        let con = Constraint {
            lo: vec![-0.4; k],
            hi: vec![0.6; k],
            sum: if k > 1 { sum } else { None },
        };
        let got = ridge(&la, &rhs, lambda, std, prior.as_deref(), &con, None);
        assert_eq!(got.out.status, QpStatus::Converged, "case {case}");
        let ones = vec![1.0; k];
        let eq = con.sum.map(|s| (ones.as_slice(), s));
        let res = kkt_residuals(&h, &c, k, &con.lo, &con.hi, eq, &got.beta);
        assert!(res.max_err() < 1e-8, "case {case} {std}: {res:?}");
        if got.beta.iter().any(|&v| v == -0.4 || v == 0.6) {
            bound += 1;
        }
    }
    assert!(bound > 200, "{bound}");
}

/// Whether the last solve met a singular system: no ridge, collinear columns.
#[test]
fn a_singular_system_is_named() {
    let a = [1.0, 1.0, 1.0, 1.0];
    let rhs = [1.0, 1.0];
    let con = open(2);
    assert!(ridge(&a, &rhs, 0.0, false, None, &con, None).work.singular);
    assert!(!ridge(&a, &rhs, 0.1, false, None, &con, None).work.singular);
    let id = [1.0, 0.0, 0.0, 1.0];
    assert!(!ridge(&id, &rhs, 0.0, false, None, &con, None).work.singular);
    // It is named afresh each solve.
    let mut got = ridge(&a, &rhs, 0.0, false, None, &con, None);
    let mut beta = [0.0; 2];
    solve_ridge_qp(
        &id,
        &rhs,
        2,
        0.0,
        false,
        None,
        None,
        &con,
        None,
        &mut got.work,
        &mut beta,
    );
    assert!(!got.work.singular);
}

/// A warm start at the answer, with bounds active, ends in one step; a warm
/// start of another length, or not finite, is not used.
#[test]
fn a_warm_start_is_used_where_it_is_a_point_of_the_problem() {
    let a = [4.0, 1.0, 0.5, 1.0, 9.0, 0.0, 0.5, 0.0, 0.25];
    let rhs = [20.0, -30.0, 0.1];
    let con = Constraint {
        lo: vec![-1.0; 3],
        hi: vec![2.0; 3],
        sum: None,
    };
    for std in [false, true] {
        let cold = ridge(&a, &rhs, 0.1, std, None, &con, None);
        assert!(cold.out.iters > 1, "{}", cold.out.iters);
        let warm = ridge(&a, &rhs, 0.1, std, None, &con, Some(&cold.beta));
        assert_eq!(warm.out.iters, 1, "{std} {:?}", cold.beta);
        for bad in [
            vec![0.0; 2],
            vec![0.0; 4],
            vec![f64::NAN; 3],
            vec![INF, 0.0, 0.0],
        ] {
            let got = ridge(&a, &rhs, 0.1, std, None, &con, Some(&bad));
            assert_eq!(got.out.status, QpStatus::Converged, "{bad:?}");
            assert_eq!(got.beta, cold.beta, "{bad:?}");
            assert_eq!(got.out.iters, cold.out.iters, "{bad:?}");
        }
    }
}

/// A column with no spread is left at its prior, or 0, inside its box, and
/// the rest are solved; the empty problem is converged.
#[test]
fn a_column_with_no_spread_keeps_its_prior() {
    let a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 2.0];
    let rhs = [1.0, 3.0, 2.0];
    let lambda = 0.1;
    for std in [false, true] {
        let got = ridge(&a, &rhs, lambda, std, None, &open(3), None);
        assert_eq!(got.out.status, QpStatus::Converged);
        assert_eq!(got.beta[1], 0.0);
        let sub = [1.0, 0.5, 0.5, 2.0];
        let (h, c) = penalised(&sub, &[1.0, 2.0], lambda, std, None);
        let want = oracle::solve(&h, &c);
        assert!(
            all_close(&[got.beta[0], got.beta[2]], &want, 1e-10),
            "{std}"
        );
        // Its box holds it.
        let mut con = open(3);
        (con.lo[1], con.hi[1]) = (0.25, 0.75);
        let got = ridge(&a, &rhs, lambda, std, None, &con, None);
        assert_eq!(got.beta[1], 0.25);
        let prior = [0.0, 0.5, 0.0];
        let got = ridge(&a, &rhs, lambda, std, Some(&prior), &con, None);
        assert_eq!(got.beta[1], 0.5);
        let prior = [0.0, 5.0, 0.0];
        let got = ridge(&a, &rhs, lambda, std, Some(&prior), &con, None);
        assert_eq!(got.beta[1], 0.75);
    }
    let got = ridge(&[], &[], 0.1, true, None, &open(0), None);
    assert_eq!((got.out.status, got.out.iters), (QpStatus::Converged, 0));
}

/// The sum is met by the columns that move, with the fixed ones' share taken
/// off it; where no column moves it must already be met.
#[test]
fn the_sum_is_met_by_the_columns_that_move() {
    // Columns 0 and 2 vary, column 1 does not.
    let a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let rhs = [0.9, 0.0, 0.1];
    let prior = [0.0, 0.3, 0.0];
    let con = Constraint {
        lo: vec![0.0; 3],
        hi: vec![1.0; 3],
        sum: Some(1.0),
    };
    let got = ridge(&a, &rhs, 0.0, false, Some(&prior), &con, None);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.beta[1], 0.3);
    assert!(
        close(got.beta[0] + got.beta[2], 0.7, 1e-12),
        "{:?}",
        got.beta
    );
    assert!(
        close(got.beta[0] - got.beta[2], 0.7, 1e-12),
        "{:?}",
        got.beta
    );
    // Where the moving ones cannot reach the reduced sum, all move.
    let tight = Constraint {
        lo: vec![0.0; 3],
        hi: vec![0.2, 1.0, 0.2],
        sum: Some(1.0),
    };
    let got = ridge(&a, &rhs, 0.0, false, Some(&prior), &tight, None);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert!(
        close(got.beta.iter().sum::<f64>(), 1.0, 1e-12),
        "{:?}",
        got.beta
    );
    assert!(close(got.beta[1], 0.7, 1e-12), "{:?}", got.beta);
    let low = Constraint {
        lo: vec![0.5, 0.0, 0.5],
        hi: vec![1.0; 3],
        sum: Some(0.5),
    };
    let got = ridge(&a, &rhs, 0.0, false, Some(&prior), &low, None);
    assert_eq!(got.out.status, QpStatus::Failed, "{:?}", got.beta);
}

/// Whether the columns are all held: none moves, and the sum they make must
/// be the one asked, to `1e-12` of it.
#[test]
fn where_no_column_moves_the_sum_must_be_met_already() {
    let a = [0.0; 4];
    let rhs = [0.0; 2];
    let run = |sum: Option<f64>, prior: [f64; 2]| {
        let con = Constraint {
            lo: vec![0.0; 2],
            hi: vec![1.0; 2],
            sum,
        };
        ridge(&a, &rhs, 0.1, true, Some(&prior), &con, None)
    };
    let got = run(None, [0.25, 0.5]);
    assert_eq!((got.out.status, got.out.iters), (QpStatus::Converged, 0));
    assert_eq!(got.beta, [0.25, 0.5]);
    for sum in [0.75, 0.75 + 1e-12, 0.75 - 1e-12] {
        let got = run(Some(sum), [0.25, 0.5]);
        assert_eq!((got.out.status, got.out.iters), (QpStatus::Converged, 0));
        assert_eq!(got.beta, [0.25, 0.5], "{sum}");
    }
    for sum in [0.75 + 1e-11, 0.75 - 1e-11, 1.0, 0.5] {
        let got = run(Some(sum), [0.25, 0.5]);
        assert!(
            got.out.iters > 0 || got.out.status == QpStatus::Failed,
            "{sum}"
        );
        if got.out.status != QpStatus::Failed {
            assert!(close(got.beta.iter().sum::<f64>(), sum, 1e-12), "{sum}");
        }
    }
}

/// The sum the moving columns can reach is held to the slack of a
/// constraint's own check: within it the fixed columns stay, past it they
/// move too.
#[test]
fn the_reduced_sum_is_reachable_to_the_constraints_slack() {
    let a = [1.0, 0.0, 0.0, 0.0];
    let rhs = [1.0, 0.0];
    let run = |lo: f64, hi: f64, sum: f64| {
        let con = Constraint {
            lo: vec![lo, 0.0],
            hi: vec![hi, 1.0],
            sum: Some(sum),
        };
        ridge(&a, &rhs, 0.0, false, Some(&[0.0, 0.5]), &con, None)
    };
    // The moving column takes sum - 0.5, in [0, 1].
    for sum in [1.5 + 1e-13, 0.5 - 1e-13] {
        let got = run(0.0, 1.0, sum);
        assert_eq!(got.beta[1], 0.5, "{sum}: {:?}", got.beta);
    }
    for sum in [1.5 + 1e-10, 0.5 - 1e-10] {
        let got = run(0.0, 1.0, sum);
        assert_ne!(got.beta[1], 0.5, "{sum}: {:?}", got.beta);
    }
    // The slack grows with the sum: 1e-12 of it.
    let got = run(0.0, 1000.0, 1000.5 + 5e-10);
    assert_eq!(got.beta[1], 0.5, "{:?}", got.beta);
}

/// With no column moving, a sum that differs from what they hold by exactly
/// the slack is met.
#[test]
fn a_sum_exactly_the_slack_away_is_met() {
    let mut sum = 0.0;
    for _ in 0..8 {
        sum = 1e-12 * (1.0 + sum);
    }
    assert_eq!(sum, 1e-12 * (1.0 + sum));
    let con = Constraint {
        lo: vec![-1.0],
        hi: vec![1.0],
        sum: Some(sum),
    };
    let got = ridge(&[0.0], &[0.0], 0.0, false, None, &con, None);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!((got.out.iters, got.beta[0]), (0, 0.0));
}

/// A warm start reaches the columns that move, and one of another length does
/// not.
#[test]
fn a_warm_start_reaches_the_columns_that_move() {
    let a = [4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9.0];
    let rhs = [20.0, 0.0, -30.0];
    let con = Constraint {
        lo: vec![-1.0; 3],
        hi: vec![2.0; 3],
        sum: None,
    };
    let cold = ridge(&a, &rhs, 0.1, false, None, &con, None);
    assert!(cold.out.iters > 1);
    let warm = ridge(&a, &rhs, 0.1, false, None, &con, Some(&cold.beta));
    assert_eq!(warm.out.iters, 1, "{:?}", cold.beta);
    let short = ridge(&a, &rhs, 0.1, false, None, &con, Some(&[0.0]));
    assert_eq!(short.beta, cold.beta);
}

/// A start whose scaled form is past the doubles is refused.
#[test]
fn a_start_past_the_doubles_once_scaled_is_refused() {
    let a = [1e20];
    let got = ridge(&a, &[1.0], 0.0, true, None, &open(1), Some(&[1e300]));
    assert_eq!((got.out.status, got.out.iters), (QpStatus::Failed, 0));
    assert!(got.beta[0].is_nan());
    let got = ridge(&a, &[1.0], 0.0, true, None, &open(1), Some(&[1e200]));
    assert_eq!(got.out.status, QpStatus::Converged);
}

/// On correlations, a column whose variance is not finite is one with none:
/// it takes no part, and the others are solved as without it.
#[test]
fn an_infinite_variance_is_a_column_with_none() {
    let got = ridge(
        &[INF, 0.0, 0.0, 2.0],
        &[1.0, 2.0],
        0.5,
        true,
        None,
        &open(2),
        None,
    );
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.beta[0], 0.0);
    assert!(close(got.beta[1], 2.0 / 3.0, 1e-12), "{:?}", got.beta);
}

/// Where the columns with a variance cannot meet the sum, a column with none
/// stays in the solve and takes what is left, on either scale.
#[test]
fn a_column_with_no_spread_meets_the_sum_the_others_cannot() {
    let con = Constraint {
        lo: vec![0.0, 0.0],
        hi: vec![1.0, INF],
        sum: Some(2.0),
    };
    // Unstandardized the ridge is on beta_1 as well: (1 + 2 r) / (4 + 2 r).
    for (std, want) in [(false, 1.0 / 3.0), (true, 0.2)] {
        let got = ridge(
            &[4.0, 0.0, 0.0, 0.0],
            &[1.0, 0.0],
            0.25,
            std,
            None,
            &con,
            None,
        );
        assert_eq!(got.out.status, QpStatus::Converged, "{std}");
        assert!(close(got.beta[0], want, 1e-10), "{std} {:?}", got.beta);
        assert!(
            close(got.beta[0] + got.beta[1], 2.0, 1e-12),
            "{:?}",
            got.beta
        );
    }
}

/// A slight slope beside a far steeper one is followed: read beside the other
/// it was rounding, and the solve ended `Failed` at its start.
#[test]
fn a_slight_slope_beside_a_steep_one_is_followed() {
    // x0 is held at 1 by the sum; x1, out of it and flat, slopes down to its
    // lower bound by 1e-10 beside a gradient of 3e6 on x0.
    let h = [4.0, 0.0, 0.0, 0.0];
    let eq = Some((&[1.0, 0.0][..], 1.0));
    let got = solve(&h, &[3e6, -1e-10], &[-1.0; 2], &[2.0; 2], eq, &[1.0, 1.0]);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.x, [1.0, -1.0]);
}

// ----- the active-set loop --------------------------------------------------

/// Converged at the enumerated optimum, in `iters` iterations.
fn ends_in(
    iters: usize,
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    x0: &[f64],
) {
    let got = solve(h, c, lo, hi, eq, x0);
    assert_eq!(got.out.status, QpStatus::Converged);
    holds_to_the_optimum(h, c, lo, hi, eq, &got.x, "loop");
    assert_eq!(got.out.iters, iters, "{:?}", got.x);
}

/// The bound released is the one whose multiplier is most wrong, until three
/// steps in a row have moved nothing or `4 d` iterations have gone, and then
/// Bland's lowest index. Which it is shows in the iterations taken.
#[test]
fn blands_rule_takes_over_after_zero_steps_or_four_d_iterations() {
    // Three steps that move nothing come well before 4 d = 20 iterations:
    // Bland from there ends in 9, the steepest rule to 20 in 11.
    #[rustfmt::skip]
    let h = [
        6.0, 3.0, -5.0, 4.0, -1.0, //
        3.0, 7.0, -1.0, 0.0, -2.0, //
        -5.0, -1.0, 7.0, -5.0, 0.0, //
        4.0, 0.0, -5.0, 6.0, -1.0, //
        -1.0, -2.0, 0.0, -1.0, 4.0,
    ];
    let c = [2.0, 1.0, -2.0, 0.0, -2.0];
    let eq = Some((&[1.0, 1.0, 0.0, 1.0, -1.0][..], 2.0));
    let x0 = [1.0, 1.0, 0.0, 1.0, 1.0];
    ends_in(9, &h, &c, &[0.0; 5], &[1.0; 5], eq, &x0);
    // Past 8 = 4 + d iterations and under 4 d = 16, with no run of zero
    // steps: the steepest rule to the end.
    #[rustfmt::skip]
    let h = [
        1.0, -1.0, 0.0, 2.0, //
        -1.0, 1.0, 0.0, -2.0, //
        0.0, 0.0, 0.0, 0.0, //
        2.0, -2.0, 0.0, 4.0,
    ];
    let c = [2.0, -1.0, 0.0, 0.0];
    let eq = Some((&[1.0, -1.0, 1.0, -1.0][..], 0.0));
    let (lo, hi) = ([0.0, 0.0, -1.0, -1.0], [1.0, 1.0, 0.0, 0.0]);
    ends_in(11, &h, &c, &lo, &hi, eq, &[0.0, 1.0, 0.0, -1.0]);
    // d = 3: the steepest rule from the first iteration.
    let h = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, -1.0, 5.0];
    let c = [-1.0, -1.0, -1e-10];
    let (lo, hi) = ([0.0, -1.0, 0.0], [INF, 2.0, 1.0]);
    ends_in(4, &h, &c, &lo, &hi, None, &[0.5, -1.0, 1.0]);
}

/// A point already at its minimum on the free set is not stepped again: it
/// releases a bound, or ends, in the same iteration.
#[test]
fn a_free_set_at_its_minimum_takes_no_further_step() {
    // A flat problem with nothing to gain ends at once.
    ends_in(1, &[0.0], &[0.0], &[-1.0], &[1.0], None, &[0.0]);
    // Every coordinate of the sum held, and the rest stationary.
    #[rustfmt::skip]
    let h = [
        2.0, 1.0, 3.0, -1.0, //
        1.0, 5.0, 3.0, -2.0, //
        3.0, 3.0, 5.0, -2.0, //
        -1.0, -2.0, -2.0, 1.0,
    ];
    let c = [0.0, -2.0, -2.0, -2.0];
    let eq = Some((&[0.0, 0.0, 1.0, -1.0][..], -1.0));
    let (lo, hi) = ([0.0, 0.0, -1.0, 0.0], [1.0, 1.0, 1.0, INF]);
    ends_in(4, &h, &c, &lo, &hi, eq, &[0.0, 1.0, -1.0, 0.0]);
}

/// A direction the Hessian does not curve, its slope slight beside the
/// gradient's terms, is followed where a bound ends it.
#[test]
fn a_slight_slope_that_a_bound_ends_is_followed() {
    // Along x0 + x1 = 0.3 the objective gains 1e-10 per unit of x0, which
    // its box ends at 1.
    let c = [1.0 + 1e-10, 1.0];
    let eq = Some((&[1.0, 1.0][..], 0.3));
    let (lo, hi) = ([-INF, -1.0], [1.0, 2.0]);
    let got = solve(&[0.0; 4], &c, &lo, &hi, eq, &[0.0, 0.3]);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    assert!(close(got.x[0], 1.0, 1e-12), "{:?}", got.x);
    assert!(close(got.x[1], -0.7, 1e-12), "{:?}", got.x);
}

/// A singular block's step is refined while each pass halves what is left of
/// the gradient, then asked again at the raised and lowered slope thresholds.
#[test]
fn a_nearly_singular_block_is_refined_to_its_optimum() {
    // Condition near 1e12, with the sum: one pass is not enough.
    let h = [
        245_506_831_427.079_62,
        295_204.570_582_358_9,
        295_204.570_582_358_9,
        0.354_962_581_821_702_9,
    ];
    let c = [32_507_433.102_081_27, -75_520_317.145_688_8];
    let eq = Some((&[0.001, 0.7][..], 0.000_3));
    let (lo, hi) = ([-1.0, 0.0], [1.0, 1.0]);
    let got = solve(&h, &c, &lo, &hi, eq, &[0.3, 0.0]);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    holds_to_the_optimum(&h, &c, &lo, &hi, eq, &got.x, "refined");
    // A flat direction and a slight slope of 2e8 on another coordinate: the
    // threshold is lowered to find the direction, and 9/10 of the way there.
    #[rustfmt::skip]
    let h = [
        4.0, 4.0, -2.0, -2.0, //
        4.0, 4.0, -2.0, -2.0, //
        -2.0, -2.0, 1.0, 1.0, //
        -2.0, -2.0, 1.0, 1.0,
    ];
    let c = [1e-10, 0.0, 1e-10, 2e8];
    let (lo, hi) = ([-INF, 0.0, 0.0, 0.0], [INF, 1.0, 1.0, 1.0]);
    let got = solve(&h, &c, &lo, &hi, None, &[-1.0, 0.0, 0.0, 0.0]);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    holds_to_the_optimum(&h, &c, &lo, &hi, None, &got.x, "lowered");
    // The sum, taken out about its largest coefficient (the second's, 1 beside
    // 1e-5 and 2e-5 where each diagonal is scaled to 1), leaves one refinement
    // to do. About the first it left a gradient of rounding,
    // and took seven iterations, the last a pass that gained less than half:
    // `a_pass_that_gains_less_than_half_is_the_last` holds that rule now.
    let h = [8.0 + 1e-9, 0.0, 4.0, 0.0, 1e-9, 0.0, 4.0, 0.0, 2.0 + 1e-9];
    let eq = Some((&[1.0, -1.0, 1.0][..], -1.0));
    let (lo, hi) = ([-INF; 3], [INF, INF, 0.0]);
    ends_in(3, &h, &[1.0, 1.0, 1e-10], &lo, &hi, eq, &[-1.0; 3]);
}

/// Where every coordinate of the sum is held and their multipliers agree,
/// only the bound that asks to leave is released.
#[test]
fn equal_multiplier_bounds_release_nothing_of_the_sum() {
    #[rustfmt::skip]
    let h = [
        6.0, 3.0, 4.0, //
        3.0, 9.0, -2.0, //
        4.0, -2.0, 5.0,
    ];
    let c = [0.0, 0.0, 9.999_99e-5];
    let eq = Some((&[-1.0, 1.0, 0.0][..], 0.0));
    let (lo, hi) = ([0.0; 3], [2.0, 1.0, 2.0]);
    ends_in(2, &h, &c, &lo, &hi, eq, &[0.0; 3]);
}

/// The answer is judged on the gradient at the point it ends on, not the one
/// the last blocked step left behind. A sum row of `1e5` beside `1e-3` once ran
/// this problem to its last step.
#[test]
fn a_solve_cut_off_is_judged_where_it_stopped() {
    #[rustfmt::skip]
    let h = [
        4.0, 2.0, -2.0, -4.0, -4.0, 0.0, 0.0, //
        2.0, 1.0, -1.0, -2.0, -2.0, 0.0, 0.0, //
        -2.0, -1.0, 1.0, 2.0, 2.0, 0.0, 0.0, //
        -4.0, -2.0, 2.0, 4.0, 4.0, 0.0, 0.0, //
        -4.0, -2.0, 2.0, 4.0, 4.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let c = [1e-4, 0.0, -1e-4, -1e-4, 0.0, 1e-10, 2.000_001e-4];
    let lo = [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let hi = [0.0, 0.0, INF, INF, 0.0, INF, 2.0];
    let eq = Some((&[1.0, 1e5, 1.0, 0.0, 3.0, 0.001, -1.0][..], -2.0));
    let x0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    let got = solve(&h, &c, &lo, &hi, eq, &x0);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    holds_to_the_optimum(&h, &c, &lo, &hi, eq, &got.x, "cut off");
}

/// A sum the box cannot reach is refused however large or small its
/// coefficients, and one out of reach by rounding is met at the box's end.
#[test]
fn a_sum_out_of_reach_is_refused_at_any_size_of_its_coefficients() {
    let refused = |a: f64, rhs: f64, hi: f64, x0: f64| {
        let got = solve(&[1.0], &[0.0], &[0.0], &[hi], Some((&[a], rhs)), &[x0]);
        assert_eq!(got.out.status, QpStatus::Failed, "{a} {rhs}: {:?}", got.x);
    };
    // x >= 0 cannot sum to -0.5.
    refused(1e12, -0.5, INF, 0.0);
    // x <= 1 cannot sum to 1.1e-6.
    refused(1e-6, 1.1e-6, 1.0, 1.0);
}

/// `Converged` promises the sum, on a badly scaled problem as on any. The
/// solve ends `Failed` here, as it should: along `(1, -1.6e7, 0, -0.98, 0, 0,
/// 0)` the objective falls to a point `1e17` out, its curvature 269 of terms
/// of `1e13`, where no double holds the sum. So this asserts nothing about
/// the point and stands as a guard.
#[test]
fn a_converged_answer_is_on_its_sum() {
    let h = [
        232_755_437_828.027_74,
        -33_872.932_740_045_62,
        -0.057_583_985_658_077_54,
        807_627_496_330.516_1,
        -949_893_813_838.707_8,
        121_942_557_864.164_22,
        -952_313.309_034_425_3,
        -33_872.932_740_045_62,
        0.004_929_532_832_191_67,
        8.380_205_813_025_837e-9,
        -117_534.147_075_127_08,
        138_238.184_966_132_1,
        -17_746.318_192_290_01,
        0.138_590_294_454_074_36,
        -0.057_583_985_658_077_54,
        8.380_205_813_025_837e-9,
        1.014_246_349_882_143_9e-12,
        -0.199_808_050_027_716_04,
        0.235_004_914_442_424_58,
        -0.030_168_740_926_893_017,
        2.356_035_005_719_264e-7,
        807_627_496_330.516_1,
        -117_534.147_075_127_08,
        -0.199_808_050_027_716_04,
        2_802_349_878_119.816,
        -3_295_993_295_835.349_6,
        423_122_929_470.457_5,
        -3_304_388.592_055_001_3,
        -949_893_813_838.707_8,
        138_238.184_966_132_1,
        0.235_004_914_442_424_58,
        -3_295_993_295_835.349_6,
        3_876_593_672_693.104_5,
        -497_657_465_878.075_56,
        3_886_467.828_762_114,
        121_942_557_864.164_22,
        -17_746.318_192_290_01,
        -0.030_168_740_926_893_017,
        423_122_929_470.457_5,
        -497_657_465_878.075_56,
        63_886_745_492.244_03,
        -498_925.060_034_667_67,
        -952_313.309_034_425_3,
        0.138_590_294_454_074_36,
        2.356_035_005_719_264e-7,
        -3_304_388.592_055_001_3,
        3_886_467.828_762_114,
        -498_925.060_034_667_67,
        3.896_367_135_509_833_3,
    ];
    let c = [
        849_355_797_819.623_3,
        -1_819_623_389_494.549,
        -195_242_814_667.988_1,
        -749_256_689_791.873,
        -967_294_350_842.418_2,
        1_165_510_406_342.913_8,
        -17_839_444_995.044_598,
    ];
    let lo = [0.0, -INF, -1.0, -INF, 0.0, 0.0, 0.0];
    let hi = [INF, 2.0, 0.0, 0.0, 2.0, 1.0, 2.0];
    let a = [0.7, 1e-9, 1_000_000_000.0, 0.7, 0.001, 3.0, 0.0];
    let rhs = 3.209_999_999_3;
    let x0 = [0.3, -0.7, 0.0, 0.0, 0.0, 1.0, 0.0];
    let got = solve(&h, &c, &lo, &hi, Some((&a, rhs)), &x0);
    if got.out.status == QpStatus::Converged {
        let terms = a.iter().zip(&got.x).map(|(a, x)| a * x);
        let size = rhs.abs() + terms.clone().map(f64::abs).sum::<f64>();
        let left = rhs - terms.sum::<f64>();
        assert!(
            left.abs() <= 1e-9 * size,
            "{left:e} of {size:e}: {:?}",
            got.x
        );
    }
}

/// A coordinate the point already holds is put at 0 only where it is rounding
/// of its own size, not where it is merely small beside the others.
#[test]
fn a_small_coordinate_of_the_answer_is_kept() {
    // The last coordinate is flat, so the start is asked before any step:
    // it meets every condition exactly and is the answer as it stands.
    #[rustfmt::skip]
    let h = [
        1.0, 0.0, 0.5, 0.0, //
        0.0, 1.0, -0.5, 0.0, //
        0.5, -0.5, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0,
    ];
    let c = [1.0, 1.0, 1e-17, 0.0];
    let x0 = [1.0, 1.0, 1e-17, 0.0];
    let got = solve(&h, &c, &[-INF; 4], &[INF; 4], None, &x0);
    assert_eq!(got.out.status, QpStatus::Converged);
    assert_eq!(got.x, x0);
}

/// A coefficient whose square underflows leaves the free set with no sum to
/// solve for: it is solved without one, not refused.
#[test]
fn a_sum_weight_too_small_to_square_is_solved_without_it() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let eq = Some((&[1.0, 1e-170][..], 1.0));
    let got = solve(&h, &[0.0, 0.5], &[1.0, -INF], &[1.0, INF], eq, &[1.0, 0.0]);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    assert_eq!(got.x, [1.0, 0.5]);
}

/// The rounding of the sum in a direct solve is that of its terms, the held
/// ones among them.
#[test]
fn a_sum_met_mostly_by_held_coordinates_is_solved() {
    // x0 is held at 0.3 and counts 3e8 of the sum, so the sum is met to
    // about 1e-7, which is 1e-4 of x1.
    #[rustfmt::skip]
    let h = [
        3_959_980_241_627.591_3, -3.472_966_542_556_455_8,
        -3.472_966_542_556_455_8, 3.045_847_673_411_407_6e-12,
    ];
    let c = [7_879.088_206_144_697, 13_964.321_110_010_012];
    let a = [1e9, 0.001];
    let rhs = 300_000_000.000_3;
    let (lo, hi) = ([0.3, 0.0], [0.3, 1.0]);
    let got = solve(&h, &c, &lo, &hi, Some((&a, rhs)), &[0.3, 0.3]);
    assert_eq!(got.out.status, QpStatus::Converged, "{:?}", got.x);
    assert_eq!(got.x[0], 0.3);
    assert!((got.x[1] - 0.3).abs() < 1e-3, "{:?}", got.x);
}
