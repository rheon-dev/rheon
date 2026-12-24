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
            for j in 0..d {
                let (p, q) = if i >= j { (i, j) } else { (j, i) };
                let t = exact(h[p * d + q]) * exact(x[j]);
                s += size(&t);
                g += t;
            }
            // On a bound to the rounding of taking it through a scale.
            let near = |b: f64| (x[i] - b).abs() <= 8.0 * f64::EPSILON * b.abs();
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
