//! What [`QpStatus::Converged`] promises, checked in exact arithmetic: the
//! point is in the box, on the sum, and meets the optimality conditions,
//! each to rounding in the scale of its own coordinate.

use super::*;
use dashu_float::round::mode::HalfEven;

type Exact = dashu_float::FBig<HalfEven>;

const INF: f64 = f64::INFINITY;

/// A double as a dyadic rational. Precision 0 is dashu's "unlimited": sums
/// and products of these are exact.
fn exact(x: f64) -> Exact {
    Exact::try_from(x)
        .expect("a finite double")
        .with_precision(0)
        .value()
}

/// The quotient of two exact numbers, to 400 bits.
fn ratio(a: &Exact, b: &Exact) -> f64 {
    let cut = |v: &Exact| v.clone().with_precision(400).value();
    (cut(a) / cut(b)).to_f64().value()
}

fn size(x: &Exact) -> Exact {
    if *x < Exact::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// How far a point is from optimal, each number relative to the terms it
/// was summed from, so that none depends on a coordinate's units.
#[derive(Debug)]
struct Miss {
    /// `max (lo_i - x_i, x_i - hi_i)`, over that bound's size.
    bound: f64,
    /// `|a'x - rhs| / (|rhs| + sum |a_i x_i|)`.
    sum: f64,
    /// The least `t` for which one `mu` meets every condition on the
    /// gradient `g = Hx - c` with `g_i` moved by `t (|c_i| + sum_j |H_ij x_j|)`:
    /// `g_i = mu a_i` inside the box, `>=` on a lower bound, `<=` on an upper.
    gradient: f64,
}

impl Miss {
    fn of(
        h: &[f64],
        c: &[f64],
        lo: &[f64],
        hi: &[f64],
        eq: Option<(&[f64], f64)>,
        x: &[f64],
    ) -> Miss {
        let d = c.len();
        let mut bound = 0.0f64;
        for i in 0..d {
            for (over, at) in [(lo[i] - x[i], lo[i]), (x[i] - hi[i], hi[i])] {
                if over > 0.0 {
                    bound = bound.max(if at == 0.0 { INF } else { over / at.abs() });
                }
            }
        }
        let mut sum = 0.0;
        if let Some((a, rhs)) = eq {
            let mut off = -exact(rhs);
            let mut scale = size(&off);
            for i in 0..d {
                let t = exact(a[i]) * exact(x[i]);
                scale += size(&t);
                off += t;
            }
            if off != Exact::ZERO {
                sum = ratio(&size(&off), &scale);
            }
        }
        // Each condition as a bound on `mu`: `(q, s, below)` is
        // `mu >= q - t s` where `below`, else `mu <= q + t s`. A coordinate
        // out of the sum is held to `mu = 0` by its own pair.
        let mut gradient = 0.0f64;
        let mut limits: Vec<(Exact, Exact, Exact, bool)> = Vec::new();
        for i in 0..d {
            if lo[i] == hi[i] {
                continue;
            }
            let mut g = -exact(c[i]);
            let mut s = size(&g);
            for (j, &xj) in x.iter().enumerate() {
                let (p, q) = if i >= j { (i, j) } else { (j, i) };
                let t = exact(h[p * d + q]) * exact(xj);
                s += size(&t);
                g += t;
            }
            // On a bound to the rounding of taking it through a scale.
            let near = |b: f64| b.is_finite() && (x[i] - b).abs() <= 8.0 * f64::EPSILON * b.abs();
            let (low, high) = (near(lo[i]), near(hi[i]));
            let a = eq.map_or(0.0, |(a, _)| a[i]);
            if a == 0.0 {
                let held = low && g >= Exact::ZERO || high && g <= Exact::ZERO;
                let wrong = if held || g == Exact::ZERO {
                    0.0
                } else {
                    ratio(&size(&g), &s)
                };
                gradient = gradient.max(wrong);
                continue;
            }
            if low && high {
                continue;
            }
            // `g - mu a` is `>= 0` on a lower bound, `<= 0` on an upper and 0
            // inside: `mu` against `g / a`, read here as `(+-g) / |a|`.
            let inside = !low && !high;
            let signed = if a > 0.0 { g } else { -g };
            let a_abs = exact(a.abs());
            if inside || low == (a < 0.0) {
                limits.push((signed.clone(), s.clone(), a_abs.clone(), true));
            }
            if inside || low == (a > 0.0) {
                limits.push((signed, s, a_abs, false));
            }
        }
        for (q, s, a, below) in &limits {
            for (r, u, b, other) in &limits {
                if *below && !*other {
                    // mu >= q/a - t s/a and mu <= r/b + t u/b.
                    let gap = q * b - r * a;
                    if gap > Exact::ZERO {
                        gradient = gradient.max(ratio(&gap, &(s * b + u * a)));
                    }
                }
            }
        }
        Miss {
            bound,
            sum,
            gradient,
        }
    }

    /// Rounding: a sum of `d` products, and the solver's own tolerance on
    /// the gradient.
    fn optimal(&self, d: usize) -> bool {
        self.bound <= 8.0 * f64::EPSILON
            && self.sum <= 8.0 * (d + 2) as f64 * f64::EPSILON
            && self.gradient <= 4e-11
    }
}

/// The checker itself, on points whose answer is known by hand: the
/// optimum of a box and a sum passes, on either sign of `a`, and each kind
/// of departure is named.
#[test]
fn the_checker_accepts_an_optimum_and_names_each_departure() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let (lo, hi) = ([0.0; 2], [1.0; 2]);
    let miss = |c: [f64; 2], a: [f64; 2], rhs: f64, x: [f64; 2]| {
        Miss::of(&h, &c, &lo, &hi, Some((&a, rhs)), &x)
    };
    // Interior: x = (0.6, 0.4) from c = (0.5, 0.3), mu = 0.1.
    assert!(miss([0.75, 0.25], [1.0, 1.0], 1.0, [0.75, 0.25]).optimal(2));
    // A vertex held by the sum, and the wrong one.
    assert!(miss([3.0, 1.0], [1.0, 1.0], 1.0, [1.0, 0.0]).optimal(2));
    assert!(miss([3.0, 1.0], [1.0, 1.0], 1.0, [0.0, 1.0]).gradient > 0.1);
    // x0 - x1 = 0: along (1, 1) the optimum of c = (3, 1) is (1, 1), of
    // c = (-3, 1) is (0, 0), of c = (0.5, 0.5) is inside.
    let a = [1.0, -1.0];
    assert!(miss([3.0, 1.0], a, 0.0, [1.0, 1.0]).optimal(2));
    assert!(miss([3.0, 1.0], a, 0.0, [0.0, 0.0]).gradient > 0.1);
    assert!(miss([-3.0, 1.0], a, 0.0, [0.0, 0.0]).optimal(2));
    assert!(miss([-3.0, 1.0], a, 0.0, [1.0, 1.0]).gradient > 0.1);
    assert!(miss([0.75, 0.25], a, 0.0, [0.5, 0.5]).optimal(2));
    // Off the sum, and out of the box.
    assert_eq!(miss([3.0, 1.0], [1.0, 1.0], 1.0, [0.0, 0.0]).sum, 1.0);
    assert_eq!(miss([3.0, 1.0], [1.0, 1.0], 1.0, [1.5, 0.0]).bound, 0.5);
    // No sum: a bound held by the gradient's sign, and a coordinate inside.
    let free = |x: [f64; 2]| Miss::of(&h, &[-1.0, 0.5], &lo, &hi, None, &x);
    assert!(free([0.0, 0.5]).optimal(2));
    assert!(free([0.25, 0.5]).gradient > 0.1);
    assert!(free([0.0, 0.0]).gradient > 0.1);
    // No bound is not a bound the point is on.
    let open = Miss::of(&h, &[-1.0, 0.5], &[-INF; 2], &[INF; 2], None, &[0.0, 0.5]);
    assert_eq!(open.gradient, 1.0);
}

/// A linear term far larger than the box, on a coordinate whose curvature
/// is tiny: the whole box of that coordinate is `3e-3` wide in the scaled
/// variables, where the linear term is `1e15`. The sum is met and all of it
/// is on the flat coordinate.
#[test]
fn a_box_narrow_beside_the_linear_term_is_not_taken_for_a_point() {
    let h = [1.0, 0.0, 0.0, 1e-17];
    let c = [-3e6; 2];
    let (lo, hi, a) = ([0.0; 2], [1e6; 2], [1.0; 2]);
    let mut x = [0.0; 2];
    let mut work = QpWork::default();
    let got = solve_qp(
        &h,
        &c,
        2,
        &lo,
        &hi,
        Some((&a, 1e6)),
        &[5e5; 2],
        &mut work,
        &mut x,
    );
    assert_eq!(got.status, QpStatus::Converged);
    let miss = Miss::of(&h, &c, &lo, &hi, Some((&a, 1e6)), &x);
    assert!(miss.optimal(2), "{x:?} {miss:?}");
    assert_eq!(x, [0.0, 1e6]);
}

/// Two orthogonal features of spread 1 under `[0, 1]` and a sum of 1, the
/// target's spread from the box's own size to `1e15` times it: the sum is
/// met at every one, and the larger moment takes it all once the target
/// outgrows the box.
#[test]
fn the_sum_holds_at_every_size_of_the_target() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let con = Constraint {
        lo: vec![0.0; 2],
        hi: vec![1.0; 2],
        sum: Some(1.0),
    };
    let mut work = QpWork::default();
    for r in [1.0, 1e3, 1e6, 1e9, 1e11, 3e12, 1e13, 1e15] {
        let rhs = [0.3 * r, 0.2 * r];
        for warm in [None, Some([0.5, 0.5]), Some([0.0, 1.0])] {
            let mut x = [0.0; 2];
            let got = solve_ridge_qp(
                &h,
                &rhs,
                2,
                0.0,
                true,
                None,
                None,
                &con,
                warm.as_ref().map(|w| w.as_slice()),
                &mut work,
                &mut x,
            );
            assert_eq!(got.status, QpStatus::Converged, "r = {r:e}");
            let miss = Miss::of(&h, &rhs, &con.lo, &con.hi, Some((&[1.0; 2], 1.0)), &x);
            assert!(miss.optimal(2), "r = {r:e}, from {warm:?}: {x:?} {miss:?}");
            if r > 10.0 {
                assert!(x[0] > 0.5 && x[1] == 0.0, "r = {r:e}: {x:?}");
            }
        }
    }
}

fn solve(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    start: &[f64],
) -> (QpOutcome, Vec<f64>) {
    let mut x = vec![0.0; c.len()];
    let mut work = QpWork::default();
    let got = solve_qp(h, c, c.len(), lo, hi, eq, start, &mut work, &mut x);
    (got, x)
}

struct Draw(u64);

impl Draw {
    /// Uniform on (0, 1).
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

    /// Log-uniform on `10^-span` to `10^span`.
    fn power(&mut self, span: f64) -> f64 {
        10f64.powf(self.sign() * span)
    }

    /// Bounds and a sum they can meet.
    fn constraint(&mut self, d: usize) -> Constraint {
        let free = f64::INFINITY;
        let (lo, hi, sum) = match self.below(5) {
            0 => (vec![0.0; d], vec![free; d], Some(1.0)),
            1 => (vec![0.0; d], vec![1.0; d], Some(1.0)),
            2 => (vec![-0.4; d], vec![0.4; d], None),
            3 => (vec![0.0; d], vec![1.5 / d as f64; d], Some(1.0)),
            _ => (
                (0..d).map(|_| -self.unit()).collect(),
                (0..d).map(|_| self.unit()).collect(),
                Some(0.0),
            ),
        };
        Constraint { lo, hi, sum }
    }

    /// The centred moments of random rows: features in units `10^±6`
    /// apart, half of them with a spread down to `1e-13` of their mean, and
    /// a target `10^±8` in size.
    fn regression(&mut self, d: usize) -> (Vec<f64>, Vec<f64>) {
        let n = d + 3 + self.below(20);
        let mut x = vec![0.0; n * d];
        let common: Vec<f64> = (0..n).map(|_| self.sign()).collect();
        for j in 0..d {
            let (unit, mean) = (self.power(6.0), self.sign());
            let spread = if self.below(2) == 0 {
                10f64.powf(-13.0 * self.unit())
            } else {
                1.0
            };
            let rho = self.unit();
            for i in 0..n {
                let own = self.sign();
                x[i * d + j] = unit * (mean + spread * (rho * common[i] + (1.0 - rho) * own));
            }
        }
        let size = self.power(8.0);
        let y: Vec<f64> = (0..n)
            .map(|i| size * (common[i] + 0.3 * self.sign()))
            .collect();
        let mean = |v: &dyn Fn(usize) -> f64| (0..n).map(v).sum::<f64>() / n as f64;
        let m: Vec<f64> = (0..d).map(|j| mean(&|i| x[i * d + j])).collect();
        let my = mean(&|i| y[i]);
        let mut h = vec![0.0; d * d];
        for p in 0..d {
            for q in 0..d {
                h[p * d + q] = mean(&|i| (x[i * d + p] - m[p]) * (x[i * d + q] - m[q]));
            }
        }
        let c = (0..d)
            .map(|p| mean(&|i| (x[i * d + p] - m[p]) * (y[i] - my)))
            .collect();
        (h, c)
    }
}

/// Every answer called converged is one, over regressions whose features'
/// units, spreads and target differ by many powers of ten, standardized or
/// not, with a ridge or none, from a cold start and a warm one; and the
/// solver settles nearly all of them (a problem singular to its last bits
/// may be reported unsettled instead).
#[test]
fn every_regression_called_converged_is_optimal() {
    let mut r = Draw(5);
    let mut work = QpWork::default();
    let (mut solved, mut unsettled) = (0, 0);
    for case in 0..1500 {
        let d = 1 + r.below(6);
        let (h, c) = r.regression(d);
        let con = r.constraint(d);
        let ridge = [0.0, 1e-6, 1e-2][r.below(3)];
        let standardize = r.below(2) == 0;
        let warm: Option<Vec<f64>> = (r.below(2) == 0).then(|| (0..d).map(|_| r.sign()).collect());
        let mut x = vec![0.0; d];
        let got = solve_ridge_qp(
            &h,
            &c,
            d,
            ridge,
            standardize,
            None,
            None,
            &con,
            warm.as_deref(),
            &mut work,
            &mut x,
        );
        if got.status != QpStatus::Converged {
            unsettled += 1;
            continue;
        }
        solved += 1;
        let mut ridged = h.clone();
        for i in 0..d {
            let own = h[i * d + i];
            ridged[i * d + i] += if standardize { ridge * own } else { ridge };
        }
        let ones = vec![1.0; d];
        let eq = con.sum.map(|s| (ones.as_slice(), s));
        let miss = Miss::of(&ridged, &c, &con.lo, &con.hi, eq, &x);
        assert!(miss.optimal(d), "case {case}: {x:?} {miss:?}");
    }
    assert!(unsettled * 200 <= solved, "{unsettled} of {solved}");
}

/// A feature's units are not part of the answer: a column times `s` has a
/// coefficient `1 / s` times what it was, its bounds and its weight in the
/// sum scaled alike, for `s` from `1e-9` to `1e9` and beside a linear term
/// of any size.
#[test]
fn rescaling_a_column_rescales_its_coefficient() {
    let mut r = Draw(17);
    for case in 0..300 {
        let d = 2 + r.below(4);
        let rows: Vec<f64> = (0..(d + 4) * d).map(|_| r.sign()).collect();
        let gram = |p: usize, q: usize| -> f64 {
            (0..d + 4).map(|i| rows[i * d + p] * rows[i * d + q]).sum()
        };
        let size = r.power(8.0);
        let c: Vec<f64> = (0..d).map(|_| size * r.sign()).collect();
        let con = r.constraint(d);
        let at = |s: &[f64]| {
            let mut h = vec![0.0; d * d];
            for p in 0..d {
                for q in 0..d {
                    h[p * d + q] = gram(p, q) * s[p] * s[q];
                }
                h[p * d + p] += 0.1 * s[p] * s[p];
            }
            let over = |v: &[f64]| v.iter().zip(s).map(|(v, s)| v / s).collect::<Vec<f64>>();
            let c: Vec<f64> = c.iter().zip(s).map(|(v, s)| v * s).collect();
            let mut start = vec![0.0; d];
            con.project(&mut start, None, &mut ProjScratch::default());
            let eq = con.sum.map(|v| (s, v));
            let (got, x) = solve(&h, &c, &over(&con.lo), &over(&con.hi), eq, &over(&start));
            assert_eq!(got.status, QpStatus::Converged, "case {case}, scales {s:?}");
            x.iter().zip(s).map(|(x, s)| x * s).collect::<Vec<f64>>()
        };
        let plain = at(&vec![1.0; d]);
        let scaled = at(&(0..d).map(|_| r.power(9.0)).collect::<Vec<f64>>());
        // The two problems differ by the rounding of `c`, which reaches a
        // coefficient through a Hessian of condition 100 at most.
        let tol = 1e-13 * (1.0 + size);
        for (a, b) in plain.iter().zip(&scaled) {
            assert!((a - b).abs() <= tol, "case {case}: {plain:?} {scaled:?}");
        }
    }
}

/// Ties everywhere: small whole numbers for moments and bounds, Hessians of
/// every rank, linear terms in their range. Every problem ends, and ends
/// optimal; where an optimum is 0 the answer is the rounding of it.
#[test]
fn a_degenerate_problem_ends_at_an_optimum() {
    let mut r = Draw(23);
    for case in 0..1500 {
        let d = 1 + r.below(5);
        let m = 1 + r.below(d + 1);
        let rows: Vec<f64> = (0..m * d).map(|_| r.below(5) as f64 - 2.0).collect();
        let target: Vec<f64> = (0..m).map(|_| r.below(5) as f64 - 2.0).collect();
        let dot = |u: &dyn Fn(usize) -> f64| (0..m).map(u).sum::<f64>();
        let mut h = vec![0.0; d * d];
        for p in 0..d {
            for q in 0..d {
                h[p * d + q] = dot(&|i| rows[i * d + p] * rows[i * d + q]);
            }
        }
        let c: Vec<f64> = (0..d)
            .map(|p| dot(&|i| rows[i * d + p] * target[i]))
            .collect();
        let ones = vec![1.0; d];
        let (lo, eq) = if r.below(2) == 0 {
            (vec![0.0; d], Some((ones.as_slice(), 1.0)))
        } else {
            (vec![-1.0; d], None)
        };
        let hi = vec![1.0; d];
        let mut start = vec![0.0; d];
        start[r.below(d)] = 1.0;
        let (got, x) = solve(&h, &c, &lo, &hi, eq, &start);
        assert_eq!(got.status, QpStatus::Converged, "case {case}");
        assert!(got.iters < 10 * d + 10, "case {case}: {} steps", got.iters);
        // A coordinate within rounding of 0 is 0, for the check alone.
        let near: Vec<f64> = x
            .iter()
            .map(|&v| if v.abs() < 1e-14 { 0.0 } else { v })
            .collect();
        let miss = Miss::of(&h, &c, &lo, &hi, eq, &near);
        let sum_ok = miss.sum <= 1e-13;
        assert!(
            sum_ok && miss.gradient <= 4e-11,
            "case {case}: {x:?} {miss:?}"
        );
    }
}

/// An optimum of exactly 0 inside the box, on a singular Hessian: the
/// answer is what the step from 1 rounds to, `1e-16` or less, and that is
/// converged though its gradient is all rounding.
#[test]
fn an_optimum_at_zero_is_converged_at_its_rounding() {
    let h = [4.0, -2.0, 4.0, -2.0, 1.0, -2.0, 4.0, -2.0, 8.0];
    let start = [0.0, 0.0, 1.0];
    let (got, x) = solve(&h, &[0.0; 3], &[-1.0; 3], &[1.0; 3], None, &start);
    assert_eq!(got.status, QpStatus::Converged);
    assert!(x.iter().all(|v| v.abs() < 1e-15), "{x:?}");
}

/// A free coordinate with no moments at all is held to the sum's multiplier
/// by nothing it can be measured against, and the refinement stops where it
/// gains nothing rather than run to the cap.
#[test]
fn a_refinement_that_gains_nothing_stops() {
    #[rustfmt::skip]
    let h = [
        8.0, 0.0, -4.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        -4.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 2.0,
    ];
    let c = [4.0, 0.0, -2.0, 0.0];
    let eq = Some((&[1.0; 4][..], 1.0));
    let start = [0.0, 0.0, 0.0, 1.0];
    let (got, x) = solve(&h, &c, &[0.0; 4], &[1.0; 4], eq, &start);
    assert_eq!(got.status, QpStatus::Converged);
    assert!(got.iters < 20, "{} steps", got.iters);
    assert!((4.0 * x[0] - 2.0 * x[2] - 2.0).abs() < 1e-14, "{x:?}");
}

/// A bound whose multiplier is rounding is dropped once, not in turn with
/// its re-blocking until the cap.
#[test]
fn a_bound_that_blocks_as_soon_as_it_is_dropped_is_held() {
    #[rustfmt::skip]
    let h = [
        0.0, 0.0, 0.0, 0.0,
        0.0, 2.0, -4.0, 0.0,
        0.0, -4.0, 8.0, 0.0,
        0.0, 0.0, 0.0, 8.0,
    ];
    let c = [0.0, -4.0, 8.0, 0.0];
    let start = [
        0.0,
        0.3682391805699716,
        0.26352163886005675,
        0.3682391805699716,
    ];
    let eq = Some((&[1.0; 4][..], 1.0));
    let (got, x) = solve(&h, &c, &[0.0; 4], &[INF; 4], eq, &start);
    assert_eq!(got.status, QpStatus::Converged);
    assert!(got.iters < 20, "{} steps", got.iters);
    assert!((x[2] - 1.0).abs() < 1e-15, "{x:?}");
}

/// A solution without the sum that is `1e14` times the box, on one feature
/// and on two in units `1e19` apart: what the subtraction leaves of the sum
/// is taken out in the solve itself, which then ends at once.
#[test]
fn a_solution_far_larger_than_the_box_meets_the_sum_at_once() {
    let one = Constraint {
        lo: vec![0.0],
        hi: vec![1.5],
        sum: Some(1.0),
    };
    let two = Constraint {
        lo: vec![0.0; 2],
        hi: vec![1.0; 2],
        sum: Some(1.0),
    };
    let off = -1.1768695686131678e-9;
    type Case<'a> = (&'a [f64], &'a [f64], &'a Constraint, bool);
    let cases: [Case; 2] = [
        (
            &[8.362310203000239e-31],
            &[-1.1613330114101755e-14],
            &one,
            false,
        ),
        (
            &[46181406875.25461, off, off, 2.8534960325263965e-28],
            &[5238076.235036913, 1.264275835736494e-13],
            &two,
            true,
        ),
    ];
    for (h, c, con, standardize) in cases {
        let d = c.len();
        let mut x = vec![0.0; d];
        let mut work = QpWork::default();
        let got = solve_ridge_qp(
            h,
            c,
            d,
            0.0,
            standardize,
            None,
            None,
            con,
            None,
            &mut work,
            &mut x,
        );
        assert_eq!(got.status, QpStatus::Converged, "d = {d}");
        assert!(got.iters <= 3, "d = {d}: {} steps", got.iters);
        let ones = vec![1.0; d];
        let miss = Miss::of(h, c, &con.lo, &con.hi, Some((&ones, 1.0)), &x);
        assert!(miss.optimal(d), "d = {d}: {x:?} {miss:?}");
    }
}

/// A solve that starts from its own answer takes one step: the projection
/// moves the coordinates on their bounds off them by its rounding, and each
/// would take a step of its own to return.
#[test]
fn a_start_from_the_answer_ends_in_one_step() {
    let mut r = Draw(41);
    let d = 20;
    let mut work = QpWork::default();
    for case in 0..20 {
        let rows: Vec<f64> = (0..(d + 10) * d).map(|_| r.sign()).collect();
        let mut h = vec![0.0; d * d];
        for p in 0..d {
            for q in 0..d {
                h[p * d + q] = (0..d + 10)
                    .map(|i| rows[i * d + p] * rows[i * d + q])
                    .sum::<f64>();
            }
        }
        let c: Vec<f64> = (0..d).map(|_| r.sign()).collect();
        let con = Constraint {
            lo: vec![0.0; d],
            hi: vec![INF; d],
            sum: Some(1.0),
        };
        let mut from = |start: Option<&[f64]>| {
            let mut x = vec![0.0; d];
            let got = solve_ridge_qp(
                &h, &c, d, 0.0, false, None, None, &con, start, &mut work, &mut x,
            );
            assert_eq!(got.status, QpStatus::Converged);
            (got.iters, x)
        };
        let (_, x) = from(None);
        // Off the sum, as the next row's moments leave it.
        let moved: Vec<f64> = x.iter().map(|v| v * 1.01).collect();
        let on_bounds = x.iter().filter(|v| **v == 0.0).count();
        assert!(on_bounds > 3, "case {case}: {on_bounds}");
        let (iters, again) = from(Some(&x));
        assert_eq!((iters, again), (1, x), "case {case}");
        assert!(from(Some(&moved)).0 <= 2, "case {case}");
    }
}

/// Two features all but the same, whose solution apart is far larger than
/// the box: the first solve is off by its rounding, and is refined.
#[test]
fn nearly_equal_features_are_refined_to_their_optimum() {
    #[rustfmt::skip]
    let h = [
        5453.343295318471, 47069.046950486474,
        47069.046950486474, 406263.6553120449,
    ];
    let c = [10669.81772758142, 92093.63164218575];
    let eq = Some((&[1.0; 2][..], 1.0));
    let (got, x) = solve(&h, &c, &[0.0; 2], &[1.0; 2], eq, &[1.0, 0.0]);
    assert_eq!(got.status, QpStatus::Converged);
    let miss = Miss::of(&h, &c, &[0.0; 2], &[1.0; 2], eq, &x);
    assert!(miss.optimal(2), "{x:?} {miss:?}");
}

/// A singular block whose step is thousands long on two coordinates and
/// `1e-5` on the one that carries the sum: the step's rounding is not left
/// in the sum.
#[test]
fn a_long_singular_step_still_meets_the_sum() {
    #[rustfmt::skip]
    let h = [
        73511523.5352547, -3.2694080825575354e-5, 0.024565453455853935, 155978061.4028761,
        -3.2694080825575354e-5, 6.170250386305264e-15, -1.0925428725668145e-14, -6.936719433748041e-5,
        0.024565453455853935, -1.0925428725668145e-14, 8.209073550248451e-12, 0.052123417163148486,
        155978061.4028761, -6.936719433748041e-5, 0.052123417163148486, 330957031.8992319,
    ];
    let c = [
        925.5998318805977,
        -1.4663350463138359e-9,
        3.093090510829537e-7,
        1963.9530737129774,
    ];
    let con = Constraint {
        lo: vec![
            -0.37252161210851714,
            -0.681557517252716,
            -0.36622872007374757,
            -0.3727581061292436,
        ],
        hi: vec![
            0.35546403092012563,
            0.6548181174254668,
            0.7163065642714772,
            0.4147561735602118,
        ],
        sum: Some(0.0),
    };
    let mut x = [0.0; 4];
    let got = solve_ridge_qp(
        &h,
        &c,
        4,
        0.0,
        false,
        None,
        None,
        &con,
        None,
        &mut QpWork::default(),
        &mut x,
    );
    assert_eq!(got.status, QpStatus::Converged);
    let miss = Miss::of(&h, &c, &con.lo, &con.hi, Some((&[1.0; 4], 0.0)), &x);
    assert!(miss.optimal(4), "{x:?} {miss:?}");
}

/// A start on its bounds and off the sum is brought back to it, on either
/// side and whatever the signs of the weights; one bound may not have the
/// room, and the next takes the rest.
#[test]
fn a_start_pinned_off_the_sum_returns_to_it() {
    let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let c = [0.3, 0.2, 0.1];
    let (lo, hi) = ([0.0; 3], [1.0, 1.0, 0.5]);
    for (a, rhs) in [([1.0; 3], 1.0), ([1.0; 3], 2.25), ([1.0, -1.0, 2.0], -0.5)] {
        for start in [[0.0; 3], [1.0, 1.0, 0.5], [0.0, 1.0, 0.0]] {
            let eq = Some((a.as_slice(), rhs));
            let (got, x) = solve(&h, &c, &lo, &hi, eq, &start);
            assert_eq!(got.status, QpStatus::Converged, "{a:?} {rhs} {start:?}");
            let miss = Miss::of(&h, &c, &lo, &hi, eq, &x);
            assert!(miss.optimal(3), "{a:?} {rhs} {start:?}: {x:?} {miss:?}");
        }
    }
}

/// A sum past what the box can reach: by no more than the rounding of the
/// bounds' own sum, it is their end; by more, no point meets it and none is
/// called converged.
#[test]
fn a_sum_the_box_cannot_reach_is_not_converged() {
    let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let (lo, hi) = ([0.0; 3], [0.1, 0.2, 0.3]);
    let ones = [1.0; 3];
    for (rhs, meets) in [
        (0.6, true),
        (0.6 + 5e-13, true),
        (0.6 + 1e-11, false),
        (5.0, false),
        (-5e-13, true),
        (-1e-11, false),
    ] {
        let (got, x) = solve(&h, &[0.0; 3], &lo, &hi, Some((&ones, rhs)), &lo);
        let want = [QpStatus::Failed, QpStatus::Converged][usize::from(meets)];
        assert_eq!(got.status, want, "{rhs:e}");
        if meets {
            let end = if rhs > 0.0 { hi } else { lo };
            let off = x.iter().zip(end).map(|(x, e)| (x - e).abs());
            assert!(off.fold(0.0, f64::max) < 2e-16, "{rhs:e}: {x:?}");
        }
    }
}

/// Two equal features and no bound: a slope along their difference is
/// nothing to the tolerance, or too small to say the problem has no
/// minimum, or enough to. In between, the direction with curvature is
/// solved and the flat one left where the start had it.
#[test]
fn a_slope_no_curvature_stops_is_unbounded_only_past_rounding() {
    let h = [1.0; 4];
    for (part, want) in [
        (0.0, QpStatus::Converged),
        (1e-12, QpStatus::Converged),
        (1e-9, QpStatus::MaxIter),
        (1e-7, QpStatus::Failed),
    ] {
        let c = [1.0, 1.0 + part];
        let (got, x) = solve(&h, &c, &[-INF; 2], &[INF; 2], None, &[0.0; 2]);
        assert_eq!(got.status, want, "{part:e}");
        if want == QpStatus::Failed {
            assert!(x.iter().all(|v| v.is_nan()), "{part:e}: {x:?}");
        } else {
            let off = x.iter().map(|v| (v - 0.5).abs()).fold(0.0, f64::max);
            assert!(off < 1e-9, "{part:e}: {x:?}");
        }
    }
}

/// `x` minimising the problem, found with none of the solver's steps: every
/// choice of a bound or none for each coordinate, solved by elimination at
/// 400 bits, the first that meets every condition. `None` where none does.
/// A singular system's free unknowns are put at 0.
fn enumerated(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
) -> Option<Vec<Exact>> {
    let d = c.len();
    let big = |v: f64| exact(v).with_precision(400).value();
    let zero = big(0.0);
    // What elimination at 400 bits leaves of a number that is 0.
    let nil = |v: &Exact, of: &Exact| size(v) <= of * &big(1e-90);
    let at = |i: usize, j: usize| big(if i >= j { h[i * d + j] } else { h[j * d + i] });
    for choice in 0..3usize.pow(d as u32) {
        let side: Vec<usize> = (0..d).map(|i| choice / 3usize.pow(i as u32) % 3).collect();
        let bound = |i: usize| if side[i] == 1 { lo[i] } else { hi[i] };
        if (0..d).any(|i| side[i] != 0 && !bound(i).is_finite()) {
            continue;
        }
        let free: Vec<usize> = (0..d).filter(|&i| side[i] == 0).collect();
        let n = free.len();
        let m = n + usize::from(eq.is_some());
        let mut rows: Vec<Vec<Exact>> = Vec::new();
        for &i in &free {
            let mut row: Vec<Exact> = free.iter().map(|&j| at(i, j)).collect();
            let mut b = big(c[i]);
            for j in (0..d).filter(|&j| side[j] != 0) {
                b -= at(i, j) * big(bound(j));
            }
            if let Some((a, _)) = eq {
                row.push(-big(a[i]));
            }
            row.push(b);
            rows.push(row);
        }
        if let Some((a, rhs)) = eq {
            let mut row: Vec<Exact> = free.iter().map(|&j| big(a[j])).collect();
            let mut b = big(rhs);
            for j in (0..d).filter(|&j| side[j] != 0) {
                b -= big(a[j]) * big(bound(j));
            }
            row.push(zero.clone());
            row.push(b);
            rows.push(row);
        }
        let mut whole = big(1.0);
        for v in rows.iter().flatten() {
            whole += size(v);
        }
        // Reduce to echelon form, the largest pivot of each column.
        let mut pivots = Vec::new();
        for col in 0..m {
            let r = pivots.len();
            let Some(p) = (r..m).max_by(|&p, &q| {
                let (p, q) = (size(&rows[p][col]), size(&rows[q][col]));
                p.partial_cmp(&q).expect("finite")
            }) else {
                break;
            };
            if nil(&rows[p][col], &whole) {
                continue;
            }
            rows.swap(r, p);
            let pivot = rows[r].clone();
            for (k, row) in rows.iter_mut().enumerate() {
                if k != r {
                    let f = &row[col] / &pivot[col];
                    for (v, w) in row.iter_mut().zip(&pivot) {
                        *v -= &f * w;
                    }
                }
            }
            pivots.push(col);
        }
        if (pivots.len()..m).any(|r| !nil(&rows[r][m], &whole)) {
            continue;
        }
        let mut unknown = vec![zero.clone(); m];
        for (r, &col) in pivots.iter().enumerate() {
            unknown[col] = &rows[r][m] / &rows[r][col];
        }
        let mut x: Vec<Exact> = (0..d)
            .map(|i| {
                if side[i] == 0 {
                    zero.clone()
                } else {
                    big(bound(i))
                }
            })
            .collect();
        for (r, &i) in free.iter().enumerate() {
            x[i] = unknown[r].clone();
        }
        let slack = &whole * &big(1e-60);
        let inside = |i: usize| {
            (lo[i] == -INF || x[i] >= big(lo[i]) - &slack)
                && (hi[i] == INF || x[i] <= big(hi[i]) + &slack)
        };
        if !(0..d).all(inside) {
            continue;
        }
        // The multiplier's range: a point where nothing free is in the sum
        // leaves it open, and any other fixes it.
        let named = eq.is_some_and(|(a, _)| free.iter().any(|&i| a[i] != 0.0));
        let (mut below, mut above): (Vec<Exact>, Vec<Exact>) = (Vec::new(), Vec::new());
        let mut held = true;
        for i in (0..d).filter(|&i| side[i] != 0 && lo[i] != hi[i]) {
            let mut g = -big(c[i]);
            for (j, xj) in x.iter().enumerate() {
                g += at(i, j) * xj;
            }
            let a = eq.map_or(0.0, |(a, _)| a[i]);
            if a == 0.0 || named {
                let r = if a == 0.0 {
                    g
                } else {
                    g - &unknown[n] * &big(a)
                };
                held &= if side[i] == 1 {
                    r >= -slack.clone()
                } else {
                    r <= slack
                };
            } else if (side[i] == 1) == (a > 0.0) {
                above.push(g / big(a));
            } else {
                below.push(g / big(a));
            }
        }
        held &= below.iter().all(|b| above.iter().all(|t| *b <= t + &slack));
        if held {
            return Some(x);
        }
    }
    None
}

/// `1/2 x'Hx - c'x`, exactly, and the sizes of its terms.
fn objective(h: &[f64], c: &[f64], x: &[Exact]) -> (Exact, Exact) {
    let d = c.len();
    let (mut f, mut terms) = (Exact::ZERO, Exact::ZERO);
    for i in 0..d {
        let linear = exact(c[i]) * &x[i];
        terms += size(&linear);
        f -= linear;
        for j in 0..d {
            let (p, q) = if i >= j { (i, j) } else { (j, i) };
            let t = exact(h[p * d + q]) * &x[i] * &x[j] * exact(0.5);
            terms += size(&t);
            f += t;
        }
    }
    (f, terms)
}

/// Hold a converged answer to the enumerated optimum: the objective above
/// the least by no more than `1e-10` of its terms.
pub(super) fn holds_to_the_optimum(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    x: &[f64],
    tag: &str,
) -> Vec<f64> {
    let best = enumerated(h, c, lo, hi, eq).unwrap_or_else(|| panic!("{tag}: no optimum"));
    let own: Vec<Exact> = x.iter().map(|v| exact(*v)).collect();
    let ((f, terms), (least, more)) = (objective(h, c, &own), objective(h, c, &best));
    let gap = f - least;
    let terms = terms + more;
    // Past what the elimination's 400 bits leave of a 0.
    if gap > exact(1e-60) {
        let part = ratio(&gap, &terms);
        assert!(part <= 1e-10, "{tag}: {part:e} above, at {x:?}");
    }
    best.iter().map(|v| v.to_f64().value()).collect()
}

/// The answer against an optimum found another way, on small problems of
/// each kind: definite, whose answer is one point and is held to it; and of
/// low rank, with coordinates that have no moments, bounds open on either
/// side, bounds that meet, and weights of either sign or 0 in the sum.
#[test]
fn an_answer_is_the_optimum_an_enumeration_finds() {
    let mut r = Draw(71);
    let mut found = [0usize; 2];
    for case in 0..400 {
        let d = 1 + r.below(3);
        let definite = case % 2 == 0;
        let m = if definite { d + 3 } else { 1 + r.below(d) };
        let mut rows: Vec<f64> = (0..m * d)
            .map(|_| {
                if definite {
                    r.sign()
                } else {
                    r.below(5) as f64 - 2.0
                }
            })
            .collect();
        let whole = |r: &mut Draw| r.below(5) as f64 * 0.5 - 1.0;
        let (mut lo, mut hi) = (vec![-INF; d], vec![INF; d]);
        for i in 0..d {
            if !definite && r.below(5) == 0 {
                (0..m).for_each(|k| rows[k * d + i] = 0.0);
            }
            match r.below(5) {
                0 => lo[i] = whole(&mut r),
                1 => hi[i] = whole(&mut r),
                2 => (lo[i], hi[i]) = (-1.0, whole(&mut r) + 0.5),
                3 if !definite => {
                    lo[i] = whole(&mut r);
                    hi[i] = lo[i];
                }
                _ => {}
            }
        }
        let y: Vec<f64> = (0..m)
            .map(|_| {
                if definite {
                    r.sign()
                } else {
                    r.below(5) as f64 - 2.0
                }
            })
            .collect();
        let dot = |f: &dyn Fn(usize) -> f64| (0..m).map(f).sum::<f64>();
        let mut h = vec![0.0; d * d];
        for p in 0..d {
            for q in 0..d {
                h[p * d + q] = dot(&|k| rows[k * d + p] * rows[k * d + q]);
            }
        }
        let c: Vec<f64> = (0..d).map(|p| dot(&|k| rows[k * d + p] * y[k])).collect();
        // A start in the box, and a sum it meets.
        let start: Vec<f64> = (0..d)
            .map(|i| match (lo[i].is_finite(), hi[i].is_finite()) {
                (true, true) => 0.5 * (lo[i] + hi[i]),
                (true, false) => lo[i] + r.below(3) as f64,
                (false, true) => hi[i] - r.below(3) as f64,
                _ => 0.25,
            })
            .collect();
        let a: Vec<f64> = (0..d)
            .map(|_| [1.0, 1.0, -1.0, 2.0, 0.0][r.below(5)])
            .collect();
        let sum: f64 = a.iter().zip(&start).map(|(a, s)| a * s).sum();
        let eq = (r.below(3) > 0 && a.iter().any(|v| *v != 0.0)).then_some((a.as_slice(), sum));
        let (got, x) = solve(&h, &c, &lo, &hi, eq, &start);
        let tag = format!("case {case}: {h:?} {c:?} {lo:?} {hi:?} {eq:?} from {start:?}");
        assert_eq!(got.status, QpStatus::Converged, "{tag}");
        let best = holds_to_the_optimum(&h, &c, &lo, &hi, eq, &x, &tag);
        found[usize::from(definite)] += 1;
        if definite {
            let off = x.iter().zip(&best).map(|(x, b)| (x - b).abs());
            assert!(off.fold(0.0, f64::max) < 1e-11, "{tag}: {x:?} {best:?}");
        }
    }
    assert_eq!(found, [200, 200]);
}

/// One problem of [`every_hard_problem_is_solved`]: what makes it hard, and
/// `solve_ridge_qp`'s `standardize` where it goes through that.
struct Hard<'a> {
    what: &'a str,
    h: &'a [f64],
    c: &'a [f64],
    lo: &'a [f64],
    hi: &'a [f64],
    sum: Option<(&'a [f64], f64)>,
    start: Option<&'a [f64]>,
    standardize: Option<bool>,
}

/// Problems a random search found, each of which one step of the solver is
/// there for: without it the solve ends elsewhere, or says it did not end.
#[test]
fn every_hard_problem_is_solved() {
    let problems = [
        Hard {
            what: "a slight slope stopped by a bound just dropped",
            h: &[
                0.8209017344671632,
                -0.1284277835922517,
                0.8209017348572911,
                -0.1284277835922517,
                0.6321177285700588,
                -0.12842778391521498,
                0.8209017348572911,
                -0.12842778391521498,
                0.820901735247419,
            ],
            c: &[0.5692132401753619, -0.6588183124524153, 0.5692132407647518],
            lo: &[-INF, -3.0, -1.5],
            hi: &[INF, 0.0, INF],
            sum: Some((&[1.0, 1.0, 1.0], 0.0)),
            start: None,
            standardize: Some(true),
        },
        Hard {
            what: "a steep slope that the terms of the optimum dwarf",
            h: &[
                0.2673321176576095,
                255.3312807347225,
                -0.0018854129582093599,
                1.2684751921601877e-6,
                0.0003228799236956048,
                255.3312807347225,
                9806832.885038491,
                -2.3689324907924756,
                0.007980450185894522,
                0.30838547800363375,
                -0.0018854129582093599,
                -2.3689324907924756,
                0.0001833973110011929,
                -3.5550558367224672e-9,
                -2.277174909973291e-6,
                1.2684751921601877e-6,
                0.007980450185894522,
                -3.5550558367224672e-9,
                2.5501301823640414e-10,
                1.5320462981348663e-9,
                0.0003228799236956048,
                0.30838547800363375,
                -2.277174909973291e-6,
                1.5320462981348663e-9,
                3.8996977257779946e-7,
            ],
            c: &[
                0.00022731357400557553,
                -871.1180512736643,
                0.004053895468601567,
                -2.9910805378665863e-6,
                2.7454635525820295e-7,
            ],
            lo: &[-3.0, -INF, -INF, -INF, -INF],
            hi: &[INF, 1.0, INF, INF, INF],
            sum: None,
            start: None,
            standardize: Some(false),
        },
        Hard {
            what: "no moments, and the reflection's rounding",
            h: &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1610612736.0],
            c: &[0.0, 0.0, 49152.0],
            lo: &[-INF, -INF, -INF],
            hi: &[INF, -1024.0, INF],
            sum: Some((&[0.0, 0.001953125, 16384.0], -2.5)),
            start: Some(&[0.0, -1024.0, -3.0517578125e-5]),
            standardize: None,
        },
        Hard {
            what: "a slope the direction's rounding leaks",
            h: &[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 49152.0, -32768.0, 0.0, 0.0,
                -32768.0, 327680.0,
            ],
            c: &[0.0, 0.0, -512.0, -1024.0],
            lo: &[-INF, -INF, -0.03125, -INF],
            hi: &[INF, 8192.0, 0.015625, -0.00390625],
            sum: Some((&[0.0009765625, 0.00048828125, -128.0, -512.0], 0.5)),
            start: Some(&[-512.0, 2048.0, 0.015625, -0.00390625]),
            standardize: None,
        },
        Hard {
            what: "a flat block stationary far from its minimum",
            h: &[
                0.4766020065952631,
                -0.4523542330815826,
                0.47660196478925193,
                -0.05320695443755226,
                -0.4523542330815826,
                1.2091052055869005,
                -0.4523542493667526,
                -0.012175034690165,
                0.47660196478925193,
                -0.4523542493667526,
                0.4766019229832588,
                -0.05320692453793187,
                -0.05320695443755226,
                -0.012175034690165,
                -0.05320692453793187,
                0.4130681583414502,
            ],
            c: &[
                -0.17748137929218344,
                0.40236944418023723,
                -0.1774813895354998,
                -0.13426222096984577,
            ],
            lo: &[-INF, -INF, -INF, 1.0],
            hi: &[INF, 1.0, INF, INF],
            sum: Some((&[1.0, 1.0, 1.0, 1.0], 1.0)),
            start: None,
            standardize: Some(true),
        },
        Hard {
            what: "a flat block stationary far from its minimum",
            h: &[
                66040802.79423534,
                -0.054488075891026416,
                129.24689891715798,
                14553777.750555199,
                -55.63550453372793,
                -0.054488075891026416,
                2.5889383469513533e-9,
                5.01129020551648e-7,
                -0.012007838822739295,
                8.297798977587824e-6,
                129.24689891715798,
                5.01129020551648e-7,
                0.30206773263007036,
                28.482864950348883,
                -0.04274056631123694,
                14553777.750555199,
                -0.012007838822739295,
                28.482864950348883,
                3207296.668886718,
                -12.26070529139659,
                -55.63550453372793,
                8.297798977587824e-6,
                -0.04274056631123694,
                -12.26070529139659,
                0.1148704750458366,
            ],
            c: &[
                -6.922435441997368,
                -2.174544372985029e-8,
                0.0004073352546377838,
                -1.525535458589152,
                -0.00020058669534848988,
            ],
            lo: &[-INF, 0.0, -3.0, -INF, -1.0],
            hi: &[INF, 3.0, 0.0, -1.0, 1.0],
            sum: Some((&[1.0, 1.0, 1.0, 1.0, 1.0], -4.5)),
            start: None,
            standardize: Some(false),
        },
        Hard {
            what: "zeros by each coordinate's own size",
            h: &[
                4.0,
                -0.0001220703125,
                -0.0001220703125,
                1.1175870895385742e-8,
            ],
            c: &[0.0, -6.103515625e-5],
            lo: &[-INF, -INF],
            hi: &[INF, INF],
            sum: Some((&[0.0, 6.103515625e-5], 0.0)),
            start: Some(&[1.0, 0.0]),
            standardize: None,
        },
        Hard {
            what: "a bound reached within rounding",
            h: &[
                13.149626598359255,
                2.2397086357565406,
                13.149626600131914,
                2.2397086357565406,
                0.9048140252091998,
                2.2397086363071423,
                13.149626600131914,
                2.2397086363071423,
                13.149626601904574,
            ],
            c: &[-2.986682299466356, -0.08345985882512941, -2.986682299643393],
            lo: &[0.0, 0.0, 0.0],
            hi: &[1.0, 1.0, 1.0],
            sum: Some((&[1.0, 1.0, 1.0], 1.0)),
            start: None,
            standardize: Some(false),
        },
        Hard {
            what: "zeros by the largest size",
            h: &[0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0],
            c: &[0.0, 0.0, 0.0],
            lo: &[-INF, -INF, 0.0],
            hi: &[INF, 1.0, 2.0],
            sum: Some((&[1.0, 1.0, 2.0], 0.0)),
            start: Some(&[1.0, -1.0, 0.0]),
            standardize: None,
        },
        Hard {
            what: "a sum of 0 left at a subnormal",
            h: &[
                4.573402097209047e-7,
                0.067751806578141,
                0.067751806578141,
                10036.964161544207,
            ],
            c: &[0.0024928793536828004, 369.30293076501835],
            lo: &[0.0, -1.0],
            hi: &[2.0, INF],
            sum: Some((&[1.0, 1.0], 0.0)),
            start: None,
            standardize: Some(false),
        },
    ];
    let mut compared = 0;
    for p in problems {
        let d = p.c.len();
        let (got, x) = match p.standardize {
            None => solve(p.h, p.c, p.lo, p.hi, p.sum, p.start.expect("a start")),
            Some(standardize) => {
                let con = Constraint {
                    lo: p.lo.to_vec(),
                    hi: p.hi.to_vec(),
                    sum: p.sum.map(|(_, s)| s),
                };
                let (mut x, mut work) = (vec![0.0; d], QpWork::default());
                let got = solve_ridge_qp(
                    p.h,
                    p.c,
                    d,
                    0.0,
                    standardize,
                    None,
                    None,
                    &con,
                    p.start,
                    &mut work,
                    &mut x,
                );
                (got, x)
            }
        };
        assert_eq!(got.status, QpStatus::Converged, "{}", p.what);
        let miss = Miss::of(p.h, p.c, p.lo, p.hi, p.sum, &x);
        assert!(miss.optimal(d), "{}: {x:?} {miss:?}", p.what);
        // Two columns alike to their last digits leave a matrix that is
        // singular or indefinite by a rounding, and then no exact optimum.
        if enumerated(p.h, p.c, p.lo, p.hi, p.sum).is_some() {
            holds_to_the_optimum(p.h, p.c, p.lo, p.hi, p.sum, &x, p.what);
            compared += 1;
        }
    }
    assert_eq!(compared, 8);
}

/// Two features that are one column beside a third far larger, one bound
/// that is never active and no ridge: the slope along the two's difference
/// is the third's, by the rounding of the direction, and says nothing.
#[test]
fn a_slope_leaked_from_a_larger_feature_does_not_end_the_solve() {
    let h = [1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 1.0, 1.0];
    for r in [1e4, 1e5, 1e6, 1e7, 1e9] {
        let c = [r, 1.0, 1.0];
        let con = Constraint {
            lo: vec![-INF; 3],
            hi: vec![2.0 * r, INF, INF],
            sum: None,
        };
        for standardize in [false, true] {
            let mut x = [0.0; 3];
            let mut work = QpWork::default();
            let got = solve_ridge_qp(
                &h,
                &c,
                3,
                0.0,
                standardize,
                None,
                None,
                &con,
                None,
                &mut work,
                &mut x,
            );
            assert_eq!(got.status, QpStatus::Converged, "{r:e} {standardize}");
            holds_to_the_optimum(&h, &c, &con.lo, &con.hi, None, &x, &format!("{r:e}"));
        }
    }
}

/// A sum of 0 whose optimum is every coefficient at 0: exactly that, where
/// a subtraction would leave `1e-17` and the next `1e-33`.
#[test]
fn an_optimum_of_zeros_on_a_sum_of_zero_is_zeros() {
    let h = [2.0, 3.0, 3.0, 5.0];
    let eq = Some((&[1.0; 2][..], 0.0));
    for start in [[0.0, 0.0], [-0.25, 0.25], [-1.0, 1.0]] {
        let (got, x) = solve(&h, &[3.0, -3.0], &[-1.0, -2.0], &[0.0, 1.0], eq, &start);
        assert_eq!(got.status, QpStatus::Converged, "{start:?}");
        assert_eq!(x, [0.0, 0.0], "{start:?}");
    }
}

/// A vertex is not the optimum because its two moments agree to eleven
/// figures: the answer is the one inside, from every start.
#[test]
fn moments_that_agree_to_eleven_figures_do_not_hold_a_vertex() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let eq = Some((&[1.0; 2][..], 1.0));
    for r in [2e10, 1e11, 1e13] {
        let c = [r + 0.3, r - 0.3];
        for start in [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]] {
            let (got, x) = solve(&h, &c, &[0.0; 2], &[1.0; 2], eq, &start);
            assert_eq!(got.status, QpStatus::Converged);
            // `(1 + c0 - c1) / 2`, the difference of two doubles exact.
            let want = 0.5 * (1.0 + (c[0] - c[1]));
            assert!((x[0] - want).abs() < 1e-15, "{r:e} from {start:?}: {x:?}");
        }
    }
}

/// Rescaling by a power of 2 rounds nothing, so a problem and the same one
/// in other units take the same steps to the same bits: here one with two
/// columns all but the same, a slight slope along their difference and no
/// bound to end it, which is left near the start and not `1e10` away.
#[test]
fn units_apart_by_powers_of_two_give_the_same_bits() {
    #[rustfmt::skip]
    let h = [
        0.1984159621607717, 0.08614147859622728, 0.19841596212902887,
        0.08614147859622728, 0.1570974685806804, 0.08614147858244628,
        0.19841596212902887, 0.08614147858244628, 0.19841596209728607,
    ];
    let c = [
        0.07565128753382014,
        0.23023627401096103,
        0.07565128752171735,
    ];
    let (lo, hi) = (
        [-0.9124368594504321, -INF, -INF],
        [INF, 0.7232460644468054, INF],
    );
    let total = -0.07519965315973837;
    let start = [0.8317859659860078, -0.3284483643806937, -0.5785372547650525];
    let at = |s: [f64; 3]| {
        let h: Vec<f64> = (0..9).map(|k| h[k] * s[k / 3] * s[k % 3]).collect();
        let c: Vec<f64> = c.iter().zip(s).map(|(v, s)| v * s).collect();
        let over = |v: [f64; 3]| v.iter().zip(s).map(|(v, s)| v / s).collect::<Vec<f64>>();
        let eq = Some((&s[..], total));
        let (got, x) = solve(&h, &c, &over(lo), &over(hi), eq, &over(start));
        let x: Vec<f64> = x.iter().zip(s).map(|(x, s)| x * s).collect();
        (got.status, x)
    };
    let plain = at([1.0; 3]);
    assert_eq!(plain.0, QpStatus::Converged);
    assert!(plain.1.iter().all(|v| v.abs() < 10.0), "{plain:?}");
    assert_eq!(plain, at([2f64.powi(16), 2f64.powi(56), 2f64.powi(-52)]));
}

/// A coordinate with no moments and out of the sum has no slope, though the
/// reflection that takes the sum out of the others gives it their rounding.
#[test]
fn a_coordinate_without_moments_is_left_where_it_is() {
    #[rustfmt::skip]
    let h = [
        0.0, 0.0, 0.0, 0.0,
        0.0, 4.0, 4.0, -4.0,
        0.0, 4.0, 5.0, -4.0,
        0.0, -4.0, -4.0, 5.0,
    ];
    let c = [0.0, -32.0, -35.0, 35.0];
    let (lo, hi) = ([-INF, -INF, -INF, 0.0], [INF; 4]);
    let eq = Some((&[0.0, -2.0, -2.0, 2.0][..], 6.0));
    let (got, x) = solve(&h, &c, &lo, &hi, eq, &[0.0, -1.0, -1.0, 1.0]);
    assert_eq!(got.status, QpStatus::Converged);
    let best = [0.0, 3.0, -3.0, 3.0];
    let off = x.iter().zip(best).map(|(x, b)| (x - b).abs());
    assert!(off.fold(0.0, f64::max) < 1e-13, "{x:?}");
}

/// A coefficient whose optimum is its bound reads the bound, not `1e-16`
/// beside it, wherever the solve comes to it from.
#[test]
fn a_coefficient_at_its_bound_reads_the_bound() {
    let mut r = Draw(3);
    for case in 0..200 {
        let d = 2 + r.below(4);
        let mut h = vec![0.0; d * d];
        (0..d).for_each(|i| h[i * d + i] = 1.0 + r.below(3) as f64);
        // The last is at the bound with a multiplier of exactly 0.
        let c: Vec<f64> = (0..d).map(|i| if i + 1 == d { 0.0 } else { 0.7 }).collect();
        let start: Vec<f64> = (0..d).map(|_| r.unit()).collect();
        let (got, x) = solve(&h, &c, &vec![0.0; d], &vec![INF; d], None, &start);
        assert_eq!(got.status, QpStatus::Converged);
        assert_eq!(x[d - 1], 0.0, "case {case}: {x:?}");
    }
}

/// The residuals the other tests read take a coordinate inside a box
/// narrower than any fixed width for inside, and one on its bound for on it.
#[test]
fn the_residuals_tell_inside_from_on_a_bound_in_a_narrow_box() {
    let at = |x: f64| kkt_residuals(&[1.0], &[1.0], 1, &[0.0], &[1e-9], None, &[x]);
    assert_eq!(at(1e-9).max_err(), 0.0);
    assert!(at(5e-10).stationarity_err > 0.9);
    assert!(at(0.0).dual_err > 0.9);
}

#[path = "qp_scale_tests.rs"]
mod scale;
