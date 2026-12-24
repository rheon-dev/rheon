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
        assert_eq!(got.status == QpStatus::Converged, meets, "{rhs:e}");
        if meets {
            let end = if rhs > 0.0 { hi } else { lo };
            let off = x.iter().zip(end).map(|(x, e)| (x - e).abs());
            assert!(off.fold(0.0, f64::max) < 2e-16, "{rhs:e}: {x:?}");
        }
    }
}

/// Two equal features and no bound: a slope along their difference is
/// nothing to the tolerance, or too small to say the problem has no
/// minimum, or enough to.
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
        assert_eq!(x[0].is_nan(), want == QpStatus::Failed, "{part:e}: {x:?}");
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
