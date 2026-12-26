//! What a regressor's coefficient and the level are held to `max_se` in
//! (PLAN 1133; "What a regressor is held for" in `est.rs`): each reading
//! against the information inverted by faer's LU, or in 300-bit floats where
//! the persistence is high, on both sides of the bound, in the start's gate
//! and in the running one; and what a fit that passes is good for.

use super::super::est_tests::normal;
use super::*;
use crate::oracle;

/// `k` regressors and the orders `(p, q, P, Q)`, a season of 4.
fn shape(k: usize, [p, q, sp, sq]: [usize; 4]) -> Shape {
    Shape {
        k,
        p,
        q,
        sp,
        sq,
        s: 4,
        stationary: true,
        invertible: true,
    }
}

/// The rows of a case: its regressors, row by row.
type Rows = Vec<Vec<f64>>;

/// `n` rows of `row(t, noise)`.
fn made(n: usize, seed: u64, row: impl Fn(usize, &mut dyn FnMut() -> f64) -> Vec<f64>) -> Rows {
    let mut s = seed;
    (0..n).map(|t| row(t, &mut || normal(&mut s))).collect()
}

/// A lone regressor that stays at `c`.
fn constant(n: usize, c: f64) -> Rows {
    vec![vec![c]; n]
}

/// Half the regressors' sum and errors of `shape`'s orders, every one of its
/// coefficients `by`, and the buffer of it at weights that differ.
fn buffer(shape: &Shape, x: &Rows, by: f64, seed: u64) -> (Buffer, Vec<f64>) {
    let (mut s, mut buf, mut w) = (seed, Buffer::default(), Vec::new());
    let (mut u, mut e): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let on = |len: usize| if len > 0 { by } else { 0.0 };
    let (phi, theta, phi_s, theta_s) = (on(shape.p), on(shape.q), on(shape.sp), on(shape.sq));
    for (t, row) in x.iter().enumerate() {
        let back = |v: &[f64], lag: usize| if t >= lag { v[t - lag] } else { 0.0 };
        let new = normal(&mut s);
        let ar = phi * back(&u, 1) + phi_s * back(&u, 4) - phi * phi_s * back(&u, 5);
        let ma = theta * back(&e, 1) + theta_s * back(&e, 4) + theta * theta_s * back(&e, 5);
        u.push(ar + ma + new);
        e.push(new);
        let wt = [1.0, 0.5, 2.0][t % 3];
        buf.push(
            0.5 * row.iter().sum::<f64>() + u[t],
            wt,
            Some(row),
            row.len(),
        );
        w.push(wt);
    }
    (buf, w)
}

/// Which side of each `max` and `min` a reading took, and the standard
/// errors it gives, in innovations: the regressors', then the level's.
#[derive(Debug)]
struct Read {
    se: Vec<f64>,
    /// `Y^2 > l`: the other regressors add to the error.
    shared: Vec<bool>,
    /// `l > 1 / n`.
    slow: Vec<bool>,
    /// `a > lambda`: more of the move is along the level than one level.
    past: Vec<bool>,
    /// `g lambda > 1 / sqrt(n)`.
    capped: bool,
    lambda: f64,
    v: Vec<f64>,
    own: Vec<f64>,
}

/// The reading by its definition: `Y^2` the least variance of the move's
/// error less `c` times the level's, `|c| <= 1`, with the covariance from
/// faer's inverse of `h`.
fn read(h: &[f64], n: f64, m: &[f64], r: &[f64], gain: f64) -> Read {
    let size = h.len().isqrt();
    let cov = oracle::inverse(h);
    let with = |i: usize| oracle::dot((0..m.len()).map(|j| (cov[i * size + j] / n, m[j])));
    let var = oracle::dot((0..m.len()).map(|i| (m[i], with(i))));
    let mut out = Read {
        se: vec![],
        shared: vec![],
        slow: vec![],
        past: vec![],
        capped: gain * var.sqrt() > (1.0 / n).sqrt(),
        lambda: var.sqrt(),
        v: vec![],
        own: vec![],
    };
    for i in 0..m.len() {
        let v = r[i] * r[i] * cov[i * size + i] / n;
        let along = r[i] * with(i);
        let c = if var == 0.0 { 0.0 } else { along / var };
        let y = v - 2.0 * c.clamp(-1.0, 1.0) * along + c.clamp(-1.0, 1.0).powi(2) * var;
        let own = r[i] * r[i] / (n * h[i * size + i]);
        out.shared.push(y > own * (1.0 + 1e-9));
        out.slow.push(own * n > 1.0);
        out.past.push(c.abs() > 1.0);
        out.se.push(((y - own).max(0.0) + own.min(1.0 / n)).sqrt());
        out.v.push(v);
        out.own.push(own);
    }
    out.se.push((gain * var.sqrt()).min((1.0 / n).sqrt()));
    out
}

/// [`level_gain`] by the polynomials' values at 1.
fn gain(shape: &Shape, par: &[f64]) -> f64 {
    let (a, b, c, d) = (shape.k, shape.p, shape.q, shape.sp);
    let one = |from: usize, len: usize, sign: f64| {
        1.0 + sign * oracle::sum(par[from..from + len].iter().copied())
    };
    (one(a, b, -1.0) * one(a + b + c, d, -1.0)
        / (one(a + b, c, 1.0) * one(a + b + c + d, shape.sq, 1.0)))
    .abs()
}

/// The reading of an accepted start on the rows it was given.
fn read_start(shape: &Shape, a: &Accepted, x: &Rows, w: &[f64]) -> (Read, f64) {
    let sw = oracle::sum(w.iter().copied());
    let n = sw * sw / oracle::sum(w.iter().map(|w| w * w));
    let moment =
        |f: &dyn Fn(&Vec<f64>) -> f64| oracle::dot(x.iter().zip(w).map(|(r, w)| (f(r), *w))) / sw;
    let m: Vec<f64> = (0..shape.k).map(|i| moment(&|r| r[i])).collect();
    let r: Vec<f64> = (0..shape.k)
        .map(|i| moment(&|r| r[i] * r[i]).sqrt())
        .collect();
    let read = read(&a.rp, n, &m, &r, gain(shape, &a.par));
    let cov = oracle::inverse(&a.rp);
    let size = a.par.len();
    let polynomials = (shape.k..size)
        .map(|i| (a.sigma2 * cov[i * size + i] / n).sqrt())
        .fold(0.0, f64::max);
    let largest = read.se.iter().copied().fold(polynomials, f64::max);
    (read, largest)
}

struct Case {
    what: &'static str,
    orders: [usize; 4],
    /// Every coefficient of the orders.
    by: f64,
    x: Rows,
    /// For the first regressor, the sides of `Y^2 - l`, `l - 1 / n` and `a -
    /// lambda`, and whether the level's reading is past its bound.
    sides: [bool; 4],
    /// The standard error that decides: a regressor's place, `k` the
    /// level's.
    decides: usize,
}

const YES: bool = true;
const NO: bool = false;

fn cases() -> Vec<Case> {
    let ar = [1, 0, 0, 0];
    let turns = |t: usize| if t % 2 == 0 { 1.0 } else { -1.0 };
    let case = |what, orders, by, sides, decides, x| Case {
        what,
        orders,
        by,
        x,
        sides,
        decides,
    };
    vec![
        case(
            "a feature beside a constant, its mean 5 deviations",
            ar,
            0.6,
            [YES, YES, NO, NO],
            0,
            made(200, 1, |_, e| vec![5.0 + e(), 1.0]),
        ),
        case(
            "a near copy of a balanced feature",
            ar,
            0.6,
            [YES, NO, YES, NO],
            1,
            made(200, 2, |t, e| vec![turns(t), turns(t) + 1e-3 * e()]),
        ),
        case(
            "two near constants",
            ar,
            0.6,
            [YES, YES, YES, YES],
            0,
            made(200, 3, |_, e| vec![1.0 + 1e-3 * e(), 1.0 + 1e-3 * e()]),
        ),
        case(
            "a feature of mean 0 at these weights, alone",
            ar,
            0.8,
            [YES, NO, NO, NO],
            0,
            made(204, 4, |t, _| vec![if t / 2 % 2 == 0 { 1.0 } else { -1.0 }]),
        ),
        case(
            "a mean and a spread, the level read under its bound",
            ar,
            -0.8,
            [NO, NO, YES, NO],
            1,
            made(200, 5, |_, e| vec![1.0 + 0.3 * e()]),
        ),
        case(
            "a constant, the level read at less than its size",
            [0, 0, 1, 0],
            0.6,
            [NO, YES, NO, NO],
            0,
            constant(200, 0.3),
        ),
        case(
            "a constant, an autoregression below 0",
            ar,
            -0.8,
            [NO, NO, NO, YES],
            1,
            constant(200, 0.3),
        ),
        case(
            "a constant, a seasonal autoregression below 0",
            [0, 0, 1, 0],
            -0.6,
            [NO, NO, NO, YES],
            1,
            constant(200, 1.0),
        ),
        case(
            "a constant, a moving average below 0",
            [0, 1, 0, 0],
            -0.5,
            [NO, NO, NO, YES],
            1,
            constant(200, 1.0),
        ),
        case(
            "a constant, a seasonal moving average below 0",
            [0, 0, 0, 1],
            -0.5,
            [NO, NO, NO, YES],
            1,
            constant(200, 1.0),
        ),
        case(
            "two indicators that sum to 1",
            ar,
            0.6,
            [NO, YES, NO, YES],
            0,
            made(200, 7, |_, e| {
                let on = f64::from(u8::from(e() > 0.0));
                vec![on, 1.0 - on]
            }),
        ),
        case(
            "beside a regressor that is always 0",
            ar,
            0.6,
            [NO, YES, YES, NO],
            0,
            made(200, 6, |_, e| vec![1.0 + 0.5 * e(), 0.0]),
        ),
    ]
}

/// The start passes at the largest standard error the rule reads and not
/// just under it, and the run it becomes under a decay passes at the same;
/// between them the cases stand on both sides of every `max` and `min`.
#[test]
fn both_gates_read_each_regressor_and_the_level() {
    let mut work = Work::default();
    let mut wrong = Vec::new();
    for c in cases() {
        let what = c.what;
        let shape = shape(c.x[0].len(), c.orders);
        let (buf, w) = buffer(&shape, &c.x, c.by, 11);
        let a = match fit(&shape, &buf, 1e9, 1) {
            Ok(a) => a,
            Err(why) => panic!("{what}: {why:?} at a loose bound"),
        };
        // A regressor always 0 is read by neither gate: its column goes.
        let alive: Vec<usize> = (0..shape.k)
            .filter(|&i| c.x.iter().any(|r| r[i] != 0.0))
            .collect();
        let (read, se) = if alive.len() == shape.k {
            read_start(&shape, &a, &c.x, &w)
        } else {
            let keep: Vec<usize> = (0..a.par.len())
                .filter(|i| *i >= shape.k || alive.contains(i))
                .collect();
            let (size, less) = (a.par.len(), keep.len());
            let small = Accepted {
                par: keep.iter().map(|&i| a.par[i]).collect(),
                rp: (0..less * less)
                    .map(|at| a.rp[keep[at / less] * size + keep[at % less]])
                    .collect(),
                moments: vec![],
                rings: a.rings.clone(),
                ..a
            };
            let x = c.x.iter().map(|r| alive.iter().map(|&i| r[i]).collect());
            let k = alive.len();
            read_start(&Shape { k, ..shape }, &small, &x.collect(), &w)
        };
        let sides = [read.shared[0], read.slow[0], read.past[0], read.capped];
        let at = (0..read.se.len())
            .find(|&i| read.se[i] >= se * (1.0 - 1e-9))
            .unwrap_or(99);
        if sides != c.sides || at != c.decides {
            wrong.push(format!("{what}: {sides:?} {at} of {read:?}, {se}"));
            continue;
        }
        let start = |bound: f64| fit(&shape, &buf, bound, 1).map(|_| ());
        assert_eq!(start(se * (1.0 + 1e-6)), Ok(()), "{what}");
        assert_eq!(
            start(se * (1.0 - 1e-6)),
            Err(SarimaWait::NotIdentified),
            "{what}"
        );
        let run = Run::of(a, 1.0, true);
        assert_eq!(
            run.gate(&shape, se * (1.0 + 1e-6), &mut work),
            None,
            "{what}"
        );
        assert_eq!(
            run.gate(&shape, se * (1.0 - 1e-6), &mut work),
            Some(SarimaWait::NotIdentified),
            "{what}"
        );
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A run of `h`, `n` rows, the regressors' means `m` and root mean squares
/// `r`, at the polynomials `par`.
fn run_of(shape: &Shape, h: &[f64], n: f64, m: &[f64], r: &[f64], par: &[f64]) -> Run {
    let mut x = vec![0.5; shape.k];
    x.extend(par);
    Run {
        x,
        sigma2: 1.0,
        v: n,
        rm: h.to_vec(),
        rings: Rings::new(shape),
        v2: Some(n),
        xm: m.iter().zip(r).flat_map(|(m, r)| [*m, r * r]).collect(),
    }
}

/// Under a decay `R` holds gradients of older parameters: a run whose `R` is
/// a constant's at an AR(1) of -0.8 (`1.8^2`) reads the level by today's
/// parameter, up to the bound the fit would have. `lambda = 1 / (1.8 sqrt
/// n)`, and at -0.5, -0.8 and -0.95 `g lambda sqrt(n)` is 0.83, 1 and 1.08.
#[test]
fn the_level_is_read_at_todays_parameters_up_to_its_bound() {
    let shape = shape(1, [1, 0, 0, 0]);
    let n = 400.0;
    let h = [1.8 * 1.8, 0.0, 0.0, 1e6];
    let mut work = Work::default();
    for (phi, sqrt_n) in [(-0.5, 1.5 / 1.8), (-0.8, 1.0), (-0.95, 1.0)] {
        let run = run_of(&shape, &h, n, &[1.0], &[1.0], &[phi]);
        let se = sqrt_n / n.sqrt();
        assert_eq!(run.gate(&shape, se * (1.0 + 1e-6), &mut work), None);
        assert!(
            run.gate(&shape, se * (1.0 - 1e-6), &mut work).is_some(),
            "{phi}"
        );
    }
}

/// Means of exactly 0 carry no level: a coefficient is read at its whole
/// error, alone and beside another.
#[test]
fn with_no_level_a_regressor_is_read_whole() {
    let shape = shape(2, [0, 0, 0, 0]);
    let h = [1.0, 0.6, 0.6, 1.0];
    let run = run_of(&shape, &h, 100.0, &[0.0, 0.0], &[1.0, 1.0], &[]);
    let read = read(&h, 100.0, &[0.0, 0.0], &[1.0, 1.0], 1.0);
    // `C_ii = 1 / (1 - 0.36) / n`.
    let se = (1.0 / 64.0f64).sqrt();
    assert!((read.se[0] - se).abs() < 1e-15 && read.lambda == 0.0);
    let mut work = Work::default();
    assert_eq!(run.gate(&shape, se * (1.0 + 1e-9), &mut work), None);
    assert!(run.gate(&shape, se * (1.0 - 1e-9), &mut work).is_some());
}

/// The filter's gain on a level, by hand: `(1 - 0.5 + 0.2)(1 - 0.4) / ((1 +
/// 0.3)(1 - 0.6))`, and its size where the product is below 0.
#[test]
fn the_level_gain_is_the_filters_at_1() {
    let two = Shape {
        p: 2,
        ..shape(1, [1, 1, 1, 1])
    };
    let par = [9.0, 0.5, -0.2, 0.3, 0.4, -0.6];
    let want = 0.7 * 0.6 / (1.3 * 0.4);
    assert!((level_gain(&two, &par) - want).abs() < 1e-15);
    let ar = shape(1, [1, 0, 0, 0]);
    assert!((level_gain(&ar, &[9.0, 1.5]) - 0.5).abs() < 1e-15);
    assert_eq!(level_gain(&shape(1, [0; 4]), &[9.0]), 1.0);
}

/// Each side of each `max` and `min` at values whose result is exact, and no
/// reading that is not finite passes: `max` and `min` drop a NaN.
#[test]
fn a_reading_takes_each_side_and_none_that_is_not_finite() {
    // (v, a, lambda, own, kish)
    let read = regressor_se;
    // Y^2 = (25 - 16) + (4 - 1)^2 = 18, l = 2 <= 1 / n = 4: 16 + 2.
    assert_eq!(read(25.0, 4.0, 1.0, 2.0, 0.25), 18f64.sqrt());
    // The same at l = 9 past 1 / n = 7: 9 + 7.
    assert_eq!(read(25.0, 4.0, 1.0, 9.0, 1.0 / 7.0), 4.0);
    // a under lambda: Y^2 = 9, under l = 16, read at 1 / n = 4.
    assert_eq!(read(25.0, 4.0, 5.0, 16.0, 0.25), 2.0);
    // v rounded under a^2 is no less than nothing.
    assert_eq!(read(15.0, 4.0, 5.0, 1.0, 0.25), 1.0);
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    for bad in [nan, inf] {
        assert_eq!(read(bad, 1.0, 1.0, 1.0, 4.0), inf);
        assert_eq!(read(1.0, bad, 1.0, 1.0, 4.0), inf);
        assert_eq!(read(1.0, 1.0, bad, 1.0, 4.0), inf);
        assert_eq!(read(1.0, 1.0, 1.0, bad, 4.0), inf);
        assert_eq!(read(1.0, 1.0, 1.0, 1.0, bad), inf);
        assert_eq!(level_se(bad, 1.0, 4.0), inf);
        assert_eq!(level_se(1.0, bad, 4.0), inf);
        assert_eq!(level_se(1.0, 1.0, bad), inf);
    }
    // Negative variances/scales, non-positive kish, and a^2 or gain*lambda overflow
    // are all rejected rather than clamped to 0 or dropped by f64::min.
    for neg in [-1.0, -1e13, -inf] {
        assert_eq!(read(neg, 0.0, 0.0, 1.0, 200.0), inf);
        assert_eq!(read(1.0, neg, 1.0, 1.0, 200.0), inf);
        assert_eq!(read(1.0, 1.0, neg, 1.0, 200.0), inf);
        assert_eq!(read(1.0, 1.0, 1.0, neg, 200.0), inf);
        assert_eq!(level_se(neg, 1.0, 200.0), inf);
        assert_eq!(level_se(1.0, neg, 200.0), inf);
        assert_eq!(level_se(neg, neg, 200.0), inf);
    }
    for bad_kish in [0.0, -1.0, -inf] {
        assert_eq!(read(1.0, 0.0, 0.0, 1.0, bad_kish), inf);
        assert_eq!(level_se(0.2, 0.25, bad_kish), inf);
    }
    assert_eq!(read(1.5e308, 1.4e154, 1.4e154, 1.0, 200.0), inf);
    assert_eq!(level_se(1e200, 1e200, 200.0), inf);
    // Genuine PD rounding boundary: v >= 0 with a^2 just above v clamps cleanly to 0.
    assert_eq!(
        read(1.0, 1.0 + 1e-15, 1.0, 1.0, 200.0),
        (1.0 / 200.0f64).sqrt()
    );
    assert_eq!(level_se(inf, 0.0, 4.0), inf);
    assert_eq!(level_se(0.2, 0.25, 200.0), 0.05);
    assert_eq!(level_se(1.0, 0.25, 200.0), (1.0 / 200.0f64).sqrt());
    assert_eq!(level_se(2.0, 0.125, 4.0), 0.25);
    assert_eq!(level_se(2.0, 3.0, 4.0), 0.5);
    assert_eq!(along_level(3.0, -2.0, 4.0), 1.5);
    assert_eq!(along_level(3.0, 0.0, 0.0), 0.0);
    assert!(along_level(3.0, 1.0, nan).is_nan());
}

/// A uniform on `(0, 1)` from the normals' own stream.
fn uniform(s: &mut u64) -> f64 {
    let v = normal(s);
    0.5 * (1.0 + (v / (1.0 + v.abs())))
}

/// One feature of a design, of `n` rows after the features `had`: near
/// copies and near constants, slow ones, shifts, alternating signs,
/// indicators.
fn feature(s: &mut u64, n: usize, had: &[Vec<f64>]) -> Vec<f64> {
    let spread = 10f64.powf(-5.0 * uniform(s));
    let kind = (uniform(s) * 7.0) as usize;
    let mut last = 0.0;
    let before = had.last().cloned().unwrap_or_else(|| vec![1.0; n]);
    let (shift, share) = (3.0 * normal(s), uniform(s));
    (0..n)
        .map(|t| match kind {
            0 => before[t] + spread * normal(s),
            1 => 1.0 + spread * normal(s),
            2 => {
                last = 0.98 * last + 0.2 * normal(s);
                last
            }
            3 => shift + normal(s),
            4 => (if t % 2 == 0 { 1.0 } else { -1.0 }) + spread * normal(s),
            5 => f64::from(u8::from(uniform(s) < share)),
            _ => before[t] + shift + spread * normal(s),
        })
        .collect()
}

/// What a start that passes is good for: a move of any one feature by its
/// own size, alone, is mispredicted by `lambda + 2 sqrt(l + max_se^2)`
/// innovations at most, `lambda` the level's own error and `l` what the
/// feature alone would leave of its coefficient. Over designs made to break
/// it, `R` summed from the filtered rows, the covariance from faer's LU; and
/// the gate's verdict is the reading's.
#[test]
fn a_fit_that_passes_bounds_a_move_of_any_one_feature() {
    let mut s = 1133;
    let mut work = Work::default();
    let (mut passed, mut held_far) = (0, 0);
    for design in 0..6_000 {
        let k = 1 + design % 3;
        let phi = [-0.8, 0.0, 0.5, 0.8, 0.95][design / 3 % 5];
        let rows = 60 + (uniform(&mut s) * 540.0) as usize;
        let mut x: Vec<Vec<f64>> = Vec::new();
        for _ in 0..k {
            let new = feature(&mut s, rows, &x);
            x.push(new);
        }
        let n = (rows - 1) as f64;
        let f = |i: usize, t: usize| x[i][t] - phi * x[i][t - 1];
        let shape = shape(k, [1, 0, 0, 0]);
        let size = k + 1;
        let mut h = vec![0.0; size * size];
        for i in 0..k {
            for j in 0..k {
                h[i * size + j] = oracle::dot((1..rows).map(|t| (f(i, t), f(j, t)))) / n;
            }
        }
        // The autoregression known: its own check passes.
        h[k * size + k] = 1e9;
        let m: Vec<f64> = x
            .iter()
            .map(|x| oracle::sum(x.iter().copied()) / rows as f64)
            .collect();
        let r: Vec<f64> = x
            .iter()
            .map(|x| (oracle::dot(x.iter().map(|v| (*v, *v))) / rows as f64).sqrt())
            .collect();
        // Past this condition the two inverses share no digits.
        if (0..k).any(|i| h[i * size + i] <= 0.0) || oracle::jacobi_condition(&h) > 1e12 {
            continue;
        }
        let run = run_of(&shape, &h, n, &m, &r, &[phi]);
        let read = read(&h, n, &m, &r, 1.0 - phi);
        let passes = run.gate(&shape, MAX_SE, &mut work).is_none();
        let largest = read.se.iter().copied().fold(0.0, f64::max);
        if (largest - MAX_SE).abs() > 1e-4 * MAX_SE {
            assert_eq!(passes, largest < MAX_SE, "design {design}: {read:?}");
        }
        for i in 0..k {
            let (miss, own) = (read.v[i].sqrt(), read.own[i]);
            let bound = read.lambda + 2.0 * (own + MAX_SE * MAX_SE).sqrt();
            if passes {
                assert!(miss <= bound * (1.0 + 1e-6), "design {design}: {read:?}");
            } else if miss > 10.0 {
                held_far += 1;
            }
        }
        passed += usize::from(passes);
    }
    assert!(passed > 2_000 && held_far > 300, "{passed} {held_far}");
}

/// Powers of two in the target's units and the regressors' move no verdict
/// and no estimate, another factor none past the fit's own tolerance, and
/// the regressors' order none.
#[test]
fn the_gate_does_not_depend_on_units_or_order() {
    let x = made(200, 12, |_, e| vec![1.0 + 0.5 * e(), -2.0 + e(), e()]);
    let shape = shape(3, [1, 0, 0, 0]);
    let at = |cy: f64, cx: [f64; 3], order: [usize; 3], bound: f64| {
        let (mut s, mut u, mut buf) = (5, 0.0, Buffer::default());
        for r in &x {
            u = 0.6 * u + normal(&mut s);
            let row = order.map(|i| cx[i] * r[i]);
            buf.push(cy * (r[0] + r[1] + u), 1.0, Some(&row), 3);
        }
        fit(&shape, &buf, bound, 1)
    };
    let Ok(a) = at(1.0, [1.0; 3], [0, 1, 2], 1e9) else {
        panic!("no start at a loose bound");
    };
    let (_, se) = read_start(&shape, &a, &x, &[1.0; 200]);
    for (cy, cx, order) in [
        (1.0, [1.0; 3], [0, 1, 2]),
        (2f64.powi(40), [1.0; 3], [0, 1, 2]),
        (1.0, [2f64.powi(30), 2f64.powi(-30), 1.0], [0, 1, 2]),
        (2f64.powi(-20), [2f64.powi(-50), 1.0, 8.0], [0, 1, 2]),
        (3.7, [1e5, 0.3, 1e-4], [0, 1, 2]),
        (1.0, [1.0; 3], [2, 0, 1]),
        (1.0, [1.0; 3], [1, 0, 2]),
    ] {
        let up = at(cy, cx, order, se * (1.0 + 1e-5));
        let up = up.unwrap_or_else(|why| panic!("{cy} {cx:?} {order:?}: {why:?}"));
        assert!((up.par[3] - a.par[3]).abs() < 1e-7);
        let under = at(cy, cx, order, se * (1.0 - 1e-5)).map(|_| ()).err();
        assert_eq!(under, Some(SarimaWait::NotIdentified), "{cy} {cx:?}");
    }
}

/// The largest reading of the regressors and the level in 300-bit floats,
/// `h`, `m` and the squares `sq` as they are given.
fn exact(h: &[f64], n: f64, m: &[f64], sq: &[f64], gain: f64) -> f64 {
    use dashu_float::FBig;
    use dashu_float::round::mode::HalfEven;
    type F = FBig<HalfEven>;
    let big = |x: f64| F::try_from(x).unwrap().with_precision(300).value();
    let (k, size) = (m.len(), h.len().isqrt());
    // Gauss-Jordan on `[H | I]`: `H` is positive definite, so no pivot is 0.
    let mut a: Vec<Vec<F>> = (0..size)
        .map(|i| {
            let left = (0..size).map(|j| big(h[i * size + j]));
            let right = (0..size).map(|j| big(f64::from(u8::from(i == j))));
            left.chain(right).collect()
        })
        .collect();
    for c in 0..size {
        let pivot = a[c][c].clone();
        for v in &mut a[c] {
            *v = v.clone() / pivot.clone();
        }
        let row = a[c].clone();
        for (_, other) in a.iter_mut().enumerate().filter(|(r, _)| *r != c) {
            let by = other[c].clone();
            for (v, w) in other.iter_mut().zip(&row) {
                *v = v.clone() - by.clone() * w.clone();
            }
        }
    }
    let cov = |i: usize, j: usize| a[i][size + j].clone() / big(n);
    let with = |i: usize| (0..k).fold(big(0.0), |s, j| s + cov(i, j) * big(m[j]));
    let var = (0..k).fold(big(0.0), |s, i| s + with(i) * big(m[i]));
    // `Y^2` at the multiple of the level that leaves least, at most 1.
    let least = |i: usize| {
        let v = cov(i, i) * big(sq[i]);
        let along = big(sq[i].sqrt()) * with(i);
        let c = along.clone() / var.clone();
        if c.clone() * c > big(1.0) {
            let along = if along < big(0.0) { -along } else { along };
            v - along * big(2.0) + var.clone()
        } else {
            v - along.clone() * along / var.clone()
        }
    };
    let regressors = (0..k).map(|i| {
        let own = big(sq[i]) / (big(n) * big(h[i * size + i]));
        let one = big(1.0) / big(n);
        let rest = least(i) - own.clone();
        let rest = if rest < big(0.0) { big(0.0) } else { rest };
        rest + if own < one { own } else { one }
    });
    let largest = regressors.fold(big(0.0), |s, v| if v > s { v } else { s });
    let level = gain * var.to_f64().value().sqrt();
    largest
        .to_f64()
        .value()
        .sqrt()
        .max(level.min((1.0 / n).sqrt()))
}

/// At a high persistence `v` and `a^2` are large and near one another (`1 /
/// (1 - phi)^2`): the running gate's verdict is that of 300-bit floats to
/// one part in 1e8 at 0.98 and 0.999, for indicators and a constant beside
/// a feature.
#[test]
fn the_reading_keeps_its_digits_at_a_high_persistence() {
    let mut work = Work::default();
    let indicators = made(400, 21, |_, e| {
        let on = f64::from(u8::from(e() > 0.3));
        vec![on, 1.0 - on]
    });
    let beside = made(400, 22, |_, e| vec![1.0, 0.2 + e()]);
    // With the transform on, 0.999 is on the bound.
    let shape = Shape {
        stationary: false,
        ..shape(2, [1, 0, 0, 0])
    };
    for x in [indicators, beside] {
        for phi in [0.8, 0.98, 0.999] {
            let n = (x.len() - 1) as f64;
            let f = |i: usize, t: usize| x[t][i] - phi * x[t - 1][i];
            let mut h = vec![0.0; 9];
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                h[i * 3 + j] = oracle::dot((1..x.len()).map(|t| (f(i, t), f(j, t)))) / n;
            }
            h[8] = 1e9;
            let of = |i: usize| oracle::sum(x.iter().map(|r| r[i])) / x.len() as f64;
            let sq = |i: usize| oracle::dot(x.iter().map(|r| (r[i], r[i]))) / x.len() as f64;
            let (m, sq) = ([of(0), of(1)], [sq(0), sq(1)]);
            let mut run = run_of(&shape, &h, n, &m, &[1.0, 1.0], &[phi]);
            run.xm = vec![m[0], sq[0], m[1], sq[1]];
            let se = exact(&h, n, &m, &sq, 1.0 - phi);
            assert_eq!(run.gate(&shape, se * (1.0 + 1e-8), &mut work), None);
            assert!(
                run.gate(&shape, se * (1.0 - 1e-8), &mut work).is_some(),
                "{phi}: {se}"
            );
        }
    }
}

/// Exact collinear designs have singular information matrices whose zero
/// eigenvalue can round negative under LU inversion; `fit` rejects every one
/// as `NotIdentified` across 20 seeds, and opens when a genuine independent
/// perturbation breaks the collinearity.
#[test]
fn fit_rejects_exact_collinear_features_and_opens_when_perturbed() {
    type RowMaker = fn(&mut dyn FnMut() -> f64, bool) -> Vec<f64>;
    let families: &[(&str, usize, RowMaker)] = &[
        ("two constants [0.3, 0.7]", 2, |e, perturb| {
            vec![0.3, 0.7 + if perturb { 0.5 * e() } else { 0.0 }]
        }),
        ("proportional [v, 0.3*v]", 2, |e, perturb| {
            let v = e();
            vec![v, 0.3 * v + if perturb { 0.5 * e() } else { 0.0 }]
        }),
        ("shifted proportional [1+v, 0.3*(1+v)]", 2, |e, perturb| {
            let v = 1.0 + e();
            vec![v, 0.3 * v + if perturb { 0.5 * e() } else { 0.0 }]
        }),
        ("collinear triple [1, v, 0.3+0.7*v]", 3, |e, perturb| {
            let v = e();
            vec![
                1.0,
                v,
                0.3 + 0.7 * v + if perturb { 0.5 * e() } else { 0.0 },
            ]
        }),
    ];
    for &(name, k, make_row) in families {
        let sh = shape(k, [1, 0, 0, 0]);
        for seed in 1..=20 {
            let x = made(200, seed, |_, e| make_row(e, false));
            let (buf, _) = buffer(&sh, &x, 0.5, 100 + seed);
            let res = fit(&sh, &buf, MAX_SE, 1);
            assert_eq!(
                res.map(|_| ()),
                Err(SarimaWait::NotIdentified),
                "{name}, seed {seed}"
            );
        }
        // Perturbed counterpart opens normally on the PD side of the boundary.
        let x_ok = made(400, 1, |_, e| make_row(e, true));
        let (buf_ok, _) = buffer(&sh, &x_ok, 0.5, 101);
        assert!(
            fit(&sh, &buf_ok, MAX_SE, 1).is_ok(),
            "{name}: perturbed non-collinear design should open"
        );
    }
}

/// For a non-dyadic constant regressor, `spreads` sets `rms[i]` to the exact
/// compensated `c.abs()`, matching `moments[2 * i]` and `moments[2 * i + 1]`
/// without the 1–2 ulp drift of `(m2 / sw).sqrt()`.
#[test]
fn spreads_keeps_constant_rms_aligned_with_moments() {
    let sh = shape(3, [1, 0, 0, 0]);
    let cs = [0.1, 0.3, -0.3];
    let x = vec![cs.to_vec(); 200];
    let (buf, _) = buffer(&sh, &x, 0.5, 7);
    let (sd, rms, dead, _, moments) = spreads(&sh, &buf);
    for (i, &c) in cs.iter().enumerate() {
        assert!(!dead[i]);
        assert_eq!(sd[i], 0.0, "feature {i}");
        assert_eq!(moments[2 * i], c, "feature {i} mean");
        assert_eq!(moments[2 * i + 1], c * c, "feature {i} square");
        assert_eq!(rms[i], c.abs(), "feature {i} rms");
    }
}

/// A non-finite `level_se` is rejected even when `bound` is `f64::INFINITY`.
#[test]
fn run_gate_rejects_non_finite_level_se_at_infinite_bound() {
    let sh = shape(1, [0, 0, 0, 0]);
    let mut run = run_of(&sh, &[1.0], 100.0, &[1.0], &[1.0], &[]);
    // Zero square skips the regressor check, while infinite mean makes `level`
    // infinite so `level_se` returns `f64::INFINITY`.
    run.xm = vec![f64::INFINITY, 0.0];
    let mut work = Work::default();
    assert_eq!(
        run.gate(&sh, f64::INFINITY, &mut work),
        Some(SarimaWait::NotIdentified)
    );
}
