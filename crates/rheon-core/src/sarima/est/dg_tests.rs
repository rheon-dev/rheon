//! The start's fit, its gate and the recursive step against their
//! definitions: least squares, the grid, the concentrated log-likelihood,
//! the standard errors and pair test at their exact thresholds, the
//! prediction-error step, the running gate and the buffer's schedule.

use super::*;
use crate::oracle;

fn shape(k: usize, p: usize, q: usize, sp: usize, sq: usize) -> Shape {
    Shape {
        k,
        p,
        q,
        sp,
        sq,
        s: 4,
        stationary: false,
        invertible: false,
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn near(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{what}: {got} against {want}"
    );
}

/// Rows of three regressors (a varying one, a constant and one that is
/// always 0), a target linear in them, and weights that are not equal.
struct Linear {
    buf: Buffer,
    x: Vec<[f64; 3]>,
    y: Vec<f64>,
    w: Vec<f64>,
}

fn linear(n: usize, seed: u64) -> Linear {
    let mut s = seed;
    let (mut buf, mut x, mut y, mut w) = (Buffer::default(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let row = [2.0 + normal(&mut s), 5.0, 0.0];
        let target = 0.7 * row[0] - 0.3 * row[1] + 0.5 * normal(&mut s);
        let weight = 1.0 + (i % 3) as f64;
        buf.push(target, weight, Some(&row), 3);
        x.push(row);
        y.push(target);
        w.push(weight);
    }
    Linear { buf, x, y, w }
}

impl Linear {
    /// `sum w x_i x_j` and `sum w x_i y` over the live regressors, 2.
    fn normal_equations(&self) -> ([f64; 4], [f64; 2]) {
        let (mut a, mut b) = ([0.0; 4], [0.0; 2]);
        for ((row, &y), &w) in self.x.iter().zip(&self.y).zip(&self.w) {
            for i in 0..2 {
                b[i] += w * row[i] * y;
                for j in 0..2 {
                    a[i * 2 + j] += w * row[i] * row[j];
                }
            }
        }
        (a, b)
    }

    fn beta(&self) -> Vec<f64> {
        let (a, b) = self.normal_equations();
        oracle::solve(&a, &b)
    }

    /// `-(W/2) ln(S/W)` at the least squares' `S`.
    fn loglik(&self) -> f64 {
        let beta = self.beta();
        let (mut s, mut sw) = (0.0, 0.0);
        for ((row, &y), &w) in self.x.iter().zip(&self.y).zip(&self.w) {
            let e = y - beta[0] * row[0] - beta[1] * row[1];
            s += w * e * e;
            sw += w;
        }
        -0.5 * sw * (s / sw).ln()
    }
}

#[test]
fn the_grids_start_for_the_regressors_is_weighted_least_squares() {
    let data = linear(60, 4);
    let got = ols(&shape(3, 0, 0, 0, 0), &data.buf, &[false, false, true]);
    let want = data.beta();
    near(got[0], want[0], 1e-10, "beta 0");
    near(got[1], want[1], 1e-10, "beta 1");
    assert_eq!(got[2], 0.0);
}

/// Every combination of `-0.55`, 0 and `0.55` for up to four polynomial
/// coefficients, else 0 and each one alone at `±0.55`, the regressors' at
/// their least squares in front.
#[test]
fn the_grid_is_every_combination_of_up_to_four_coefficients() {
    let sorted = |mut v: Vec<Vec<f64>>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    };
    for m in [0usize, 2, 4] {
        let shape = shape(1, m, 0, 0, 0);
        let mut want = vec![vec![0.25]];
        for _ in 0..m {
            want = want
                .iter()
                .flat_map(|head| {
                    [-0.55, 0.0, 0.55].map(|v| {
                        let mut row = head.clone();
                        row.push(v);
                        row
                    })
                })
                .collect();
        }
        assert_eq!(sorted(grid(&shape, &[0.25])), sorted(want), "{m}");
    }
    let shape = shape(1, 3, 2, 0, 0);
    let mut want = vec![vec![0.25, 0.0, 0.0, 0.0, 0.0, 0.0]];
    for i in 1..=5 {
        for v in [-0.55, 0.55] {
            let mut row = want[0].clone();
            row[i] = v;
            want.push(row);
        }
    }
    assert_eq!(sorted(grid(&shape, &[0.25])), sorted(want));
}

/// With nothing to fit the likelihood is read at the target itself; with
/// regressors alone, at their least squares.
#[test]
fn the_best_likelihood_is_the_least_squares_one() {
    let data = linear(50, 9);
    let (mut s, mut sw) = (0.0, 0.0);
    for (&y, &w) in data.y.iter().zip(&data.w) {
        s += w * y * y;
        sw += w;
    }
    let got = best_loglik(&shape(0, 0, 0, 0, 0), &data.buf, &[], &[], &[]).unwrap();
    near(got, -0.5 * sw * (s / sw).ln(), 1e-12, "no parameter");
    let got = best_loglik(
        &shape(3, 0, 0, 0, 0),
        &data.buf,
        &[1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[false, false, true],
    )
    .unwrap();
    near(got, data.loglik(), 1e-8, "regressors");
}

/// The regressors' standard errors from the information at the fit: each
/// varying coefficient's times its regressor's standard deviation over the
/// innovations', the constant's times its root mean square, the dead one's
/// not read. The gate passes at the largest and not just under it.
#[test]
fn the_gate_reads_each_standard_error_at_its_regressors_unit() {
    for seed in [1, 2, 3] {
        let data = linear(80, seed);
        let shape = shape(3, 0, 0, 0, 0);
        let Ok(a) = fit(&shape, &data.buf, 1e9, 1) else {
            panic!("no start at a loose bound");
        };
        let sw: f64 = data.w.iter().sum();
        let sw2: f64 = data.w.iter().map(|w| w * w).sum();
        let kish = sw * sw / sw2;
        let beta = data.beta();
        near(a.par[0], beta[0], 1e-8, "par 0");
        near(a.par[1], beta[1], 1e-8, "par 1");
        near(a.v, sw, 1e-12, "v");
        near(a.w2, sw2, 1e-12, "w2");
        let (xx, _) = data.normal_equations();
        let info: Vec<f64> = xx.iter().map(|v| v / sw / a.sigma2).collect();
        let inverse = oracle::inverse(&info);
        let mean: f64 = data
            .x
            .iter()
            .zip(&data.w)
            .map(|(r, w)| w * r[0])
            .sum::<f64>()
            / sw;
        let square: f64 = data
            .x
            .iter()
            .zip(&data.w)
            .map(|(r, w)| w * r[0] * r[0])
            .sum::<f64>()
            / sw;
        let units = [(square - mean * mean).sqrt(), 5.0];
        let largest = (0..2)
            .map(|i| (inverse[i * 2 + i] / kish).sqrt() * units[i] / a.sigma2.sqrt())
            .fold(0.0_f64, f64::max);
        let at = |bound: f64| fit(&shape, &data.buf, bound, 1).map(|_| ());
        assert_eq!(at(largest * (1.0 + 1e-6)), Ok(()), "seed {seed}");
        assert_eq!(
            at(largest * (1.0 - 1e-6)),
            Err(SarimaWait::NotIdentified),
            "seed {seed}"
        );
    }
}

/// `n` slots of `y_t = phi y_{t-s} + e_t + theta e_{t-s}`, each weighted
/// `weight`.
fn arma(phi: f64, theta: f64, s: usize, n: usize, seed: u64, weight: f64) -> Buffer {
    let mut rng = seed;
    let (mut y, mut e) = (vec![0.0; n + 200], vec![0.0; n + 200]);
    for t in s..n + 200 {
        e[t] = normal(&mut rng);
        y[t] = phi * y[t - s] + e[t] + theta * e[t - s];
    }
    let mut buf = Buffer::default();
    for &v in &y[200..] {
        buf.push(v, weight, None, 0);
    }
    buf
}

/// The pair test: at the `j`-th try a pair is kept where `2 (l_full -
/// l_reduced) kish / W` reaches χ²₂'s point at `0.001 / (j (j + 1))`, which
/// rises with `j`; so the start passes at the last try whose point it
/// reaches and not at the next.
fn pair_at_its_cut(full: Shape, buf: &Buffer, n: usize) {
    let Ok(a) = fit(&full, buf, 1e9, 1) else {
        panic!("the pair is not kept at the first try");
    };
    let loglik = -0.5 * a.v * a.sigma2.ln();
    // Removing the pair leaves white noise: nothing to fit.
    let squares: f64 = buf.w.iter().zip(&buf.weight).map(|(y, w)| w * y * y).sum();
    let total: f64 = buf.weight.iter().sum();
    let without = -0.5 * total * (squares / total).ln();
    let kish = n as f64;
    let lr = 2.0 * (loglik - without) * kish / a.v;
    let cut = |j: u32| -2.0 * (0.001 / (f64::from(j) * f64::from(j + 1))).ln();
    assert!(
        lr > cut(1) + 0.01 && lr < cut(2000),
        "choose a series: {lr}"
    );
    let first_over = (2..).find(|&j| cut(j) > lr).unwrap();
    assert!((cut(first_over) - lr).abs() > 1e-6 && (cut(first_over - 1) - lr).abs() > 1e-6);
    let at = |j: u32| fit(&full, buf, 1e9, j).map(|_| ());
    assert_eq!(at(first_over - 1), Ok(()), "lr {lr}");
    assert_eq!(at(first_over), Err(SarimaWait::NotIdentified), "lr {lr}");
}

#[test]
fn the_pair_test_keeps_a_pair_where_the_rows_support_it() {
    // An ARMA(1, 1) near cancellation, at weights of 2 to hold the
    // statistic's scale to Kish's count.
    let buf = arma(0.55, -0.15, 1, 160, 5, 2.0);
    pair_at_its_cut(shape(0, 1, 1, 0, 0), &buf, 160);
    let buf = arma(0.55, -0.15, 4, 160, 8, 2.0);
    pair_at_its_cut(shape(0, 0, 0, 1, 1), &buf, 160);
    // White noise supports no pair: removing both leaves it as it is.
    for (seed, s, full) in [(3, 1, shape(0, 1, 1, 0, 0)), (4, 4, shape(0, 0, 0, 1, 1))] {
        let buf = arma(0.0, 0.0, s, 120, seed, 1.0);
        assert_eq!(
            fit(&full, &buf, 1e9, 1).map(|_| ()),
            Err(SarimaWait::NotIdentified),
            "seed {seed}"
        );
    }
}

/// The convergence and the gate are read per unit of Kish's count, so a
/// common scale on every weight moves neither the fit nor the verdict.
#[test]
fn the_start_is_the_same_at_any_scale_of_the_weights() {
    let shape = shape(0, 1, 0, 0, 0);
    let at = |c: f64| {
        let buf = arma(0.7, 0.0, 1, 300, 21, c);
        fit(&shape, &buf, MAX_SE, 1).map(|a| (a.par[0], a.sigma2))
    };
    let (par, sigma2) = at(1.0).unwrap();
    for c in [1e30, 1e-30] {
        let (p, s) = at(c).unwrap_or_else(|why| panic!("{c}: {why:?}"));
        near(p, par, 1e-9, "par");
        near(s, sigma2, 1e-9, "sigma2");
    }
}

fn accepted() -> Accepted {
    Accepted {
        par: vec![0.5, -0.25],
        sigma2: 2.0,
        v: 30.0,
        w2: 24.0,
        rp: vec![1.0, 0.0, 0.0, 1.0],
        moments: vec![1.0, 2.0],
        rings: Rings::new(&shape(1, 1, 0, 0, 0)),
    }
}

/// A decayed run's weights are the buffer's divided by its forward scale,
/// `V2` by its square; an undecayed run takes them as they are.
#[test]
fn a_run_takes_its_weights_at_the_buffers_scale() {
    let run = Run::of(accepted(), 4.0, true);
    assert_eq!(
        (run.v, run.v2, &run.xm[..]),
        (7.5, Some(1.5), &[1.0, 2.0][..])
    );
    let run = Run::of(accepted(), 4.0, false);
    assert_eq!((run.v, run.v2), (30.0, None));
    assert!(run.xm.is_empty());
}

fn regression_run(decayed: bool) -> Run {
    Run {
        x: vec![0.0, 0.0],
        sigma2: 1.0,
        v: 4.0,
        rm: vec![1.5, 0.25, 0.25, 0.75],
        rings: Rings::new(&shape(2, 0, 0, 0, 0)),
        v2: decayed.then_some(4.0),
        xm: if decayed {
            vec![0.0, 1.0, 0.0, 1.0]
        } else {
            Vec::new()
        },
    }
}

/// With regressors alone `psi` is the row's regressors and the step is
/// recursive weighted least squares: `a = w / (V + w)`, `R' = R + a (x x' -
/// R)`, the parameters by `a R'^{-1} x e`, `sigma2` by `a (e² - sigma2)`,
/// and under a decay each regressor's mean and mean square by `a`.
#[test]
fn the_step_is_recursive_least_squares_on_the_regressors() {
    let shape = shape(2, 0, 0, 0, 0);
    let mut s = 17;
    for decayed in [false, true] {
        let mut run = regression_run(decayed);
        let (mut x, mut r, mut sigma2, mut v, mut v2) =
            (vec![0.0, 0.0], run.rm.clone(), 1.0, 4.0, 4.0);
        let mut xm = run.xm.clone();
        let mut work = Work::default();
        for i in 0..20 {
            let row = [1.0 + normal(&mut s), normal(&mut s)];
            let w = 2.0 * row[0] - row[1] + 0.3 * normal(&mut s);
            let weight = 1.0 + (i % 3) as f64;
            let hat = run.slot(&shape, Some(w), weight, Some(&row), Some(&row), &mut work);
            let want_hat = x[0] * row[0] + x[1] * row[1];
            near(hat, want_hat, 1e-10, "prediction");
            let e = w - want_hat;
            v += weight;
            v2 += weight * weight;
            let a = weight / v;
            for i in 0..2 {
                for j in 0..2 {
                    r[i * 2 + j] += a * (row[i] * row[j] - r[i * 2 + j]);
                }
            }
            if decayed {
                for m in 0..2 {
                    xm[2 * m] += a * (row[m] - xm[2 * m]);
                    xm[2 * m + 1] += a * (row[m] * row[m] - xm[2 * m + 1]);
                }
            }
            let step = oracle::solve(&r, &[row[0] * e, row[1] * e]);
            x[0] += a * step[0];
            x[1] += a * step[1];
            sigma2 += a * (e * e - sigma2);
            for (got, want) in run.x.iter().zip(&x) {
                near(*got, *want, 1e-9, "parameter");
            }
            for (got, want) in run.rm.iter().zip(&r) {
                near(*got, *want, 1e-10, "R");
            }
            near(run.sigma2, sigma2, 1e-10, "sigma2");
            assert_eq!(run.v, v);
            assert_eq!(run.v2, decayed.then_some(v2));
            assert_eq!(run.xm.len(), xm.len());
            for (got, want) in run.xm.iter().zip(&xm) {
                near(*got, *want, 1e-10, "moments");
            }
        }
    }
}

/// A regressor that differences to 0 since the start, its row of `R` 0 off
/// the diagonal, keeps that diagonal; the others' still step.
#[test]
fn a_regressor_that_is_always_0_keeps_its_diagonal() {
    let shape = shape(2, 0, 0, 0, 0);
    let mut run = regression_run(false);
    run.rm = vec![2.0, 0.0, 0.0, 3.0];
    run.slot(
        &shape,
        Some(1.0),
        1.0,
        Some(&[1.0, 0.0]),
        Some(&[1.0, 0.0]),
        &mut Work::default(),
    );
    assert_eq!(run.rm[3], 3.0);
    assert_eq!(run.rm[0], 2.0 + (1.0 - 2.0) / 5.0);
}

/// A row of weight 0 learns nothing: the parameters and the sums stay, and
/// the rings keep nothing of its own.
#[test]
fn a_row_of_weight_0_keeps_nothing_in_the_rings() {
    let shape = shape(0, 1, 0, 0, 0);
    let mut start = regression_run(false);
    start.x = vec![0.5];
    start.rm = vec![1.0];
    start.rings = Rings::new(&shape);
    let mut work = Work::default();
    for v in [1.0, -0.5, 2.0] {
        start.slot(&shape, Some(v), 1.0, None, None, &mut work);
    }
    let mut skipped = start.clone();
    skipped.slot(&shape, Some(7.0), 0.0, None, None, &mut work);
    let mut missing = start.clone();
    missing.slot(&shape, None, 1.0, None, None, &mut work);
    assert_eq!(skipped, missing);
    assert_eq!((skipped.v, skipped.sigma2), (start.v, start.sigma2));
}

/// A run's step is underdetermined only where `V + w < n w`.
#[test]
fn a_run_restarts_where_its_weight_is_under_one_row_a_coordinate() {
    let mut run = regression_run(true);
    run.v = 3.0;
    assert!(!run.restarts(4, 1.0));
    run.v = 2.5;
    assert!(run.restarts(4, 1.0));
    assert!(!run.restarts(0, 1.0));
}

/// The running gate: Kish's count `V² / V2`, each standard error
/// `sqrt(sigma2 (R^-1)_ii / n)` in the coefficient's unit, and each factor
/// pair's Wald statistic against the cut.
#[test]
fn the_running_gate_reads_the_standard_errors_and_the_pair() {
    let shape = shape(1, 0, 0, 0, 0);
    let mut run = regression_run(true);
    run.x = vec![0.3];
    run.rm = vec![2.0];
    run.sigma2 = 4.0;
    run.v = 8.0;
    run.v2 = Some(2.0);
    // Mean 1, mean square 5: a standard deviation of 2.
    run.xm = vec![1.0, 5.0];
    // n = 32, se = sqrt(4 · 1/2 / 32) · 2 / 2 = 0.25.
    let mut work = Work::default();
    assert_eq!(run.gate(&shape, 0.25 + 1e-12, &mut work), None);
    assert_eq!(
        run.gate(&shape, 0.25 - 1e-12, &mut work),
        Some(SarimaWait::NotIdentified)
    );
    // A constant regressor is read in its root mean square.
    run.xm = vec![3.0, 9.0];
    // se = sqrt(1/16) · 3 / 2 = 0.375.
    assert_eq!(run.gate(&shape, 0.375 + 1e-12, &mut work), None);
    assert!(run.gate(&shape, 0.375 - 1e-12, &mut work).is_some());
    for (what, spoil) in [
        ("no weight", (0.0, 2.0, 4.0)),
        ("no sum of squares", (8.0, 0.0, 4.0)),
        ("no variance", (8.0, 2.0, 0.0)),
        ("an infinite variance", (8.0, 2.0, f64::INFINITY)),
    ] {
        let mut bad = run.clone();
        (bad.v, bad.sigma2) = (spoil.0, spoil.2);
        bad.v2 = Some(spoil.1);
        assert_eq!(
            bad.gate(&shape, 1e9, &mut work),
            Some(SarimaWait::NotIdentified),
            "{what}"
        );
    }
}

/// An ARMA(1, 1) pair with `R` the identity: the Wald statistic is `n |b|² /
/// sigma2 = 16 · 1.25 / 4`, 5 exactly, kept at a cut of 5 and dropped above it.
#[test]
fn the_running_gate_keeps_a_pair_whose_statistic_reaches_the_cut() {
    let shape = shape(0, 1, 1, 0, 0);
    let mut run = regression_run(true);
    run.x = vec![1.0, 0.5];
    run.rm = vec![1.0, 0.0, 0.0, 1.0];
    run.sigma2 = 4.0;
    run.v = 32.0;
    run.v2 = Some(64.0);
    run.xm = Vec::new();
    run.rings = Rings::new(&shape);
    let mut work = Work {
        pair_cut: 5.0,
        ..Work::default()
    };
    assert_eq!(run.gate(&shape, 1e9, &mut work), None);
    work.pair_cut = 5.000_001;
    assert_eq!(
        run.gate(&shape, 1e9, &mut work),
        Some(SarimaWait::NotIdentified)
    );
}

#[test]
fn kish_of_an_empty_buffer_is_0() {
    let mut est = Est::new();
    assert_eq!(est.kish(), 0.0);
    (est.sw, est.sw2) = (6.0, 12.0);
    assert_eq!(est.kish(), 3.0);
}

/// Going back to the start drops everything; a target that was still
/// filling its differencing keeps filling, any other buffers at once.
#[test]
fn forgetting_goes_back_to_filling_or_to_buffering() {
    let mut filling = Est::new();
    filling.sw = 1.0;
    filling.forget();
    assert_eq!((filling.wait, filling.sw), (SarimaWait::Filling, 0.0));
    let mut tried = Est::new();
    tried.wait = SarimaWait::NotConverged;
    tried.tries = 3;
    tried.forget();
    assert_eq!((tried.wait, tried.tries), (SarimaWait::Buffering, 0));
    let mut started = Est::new();
    started.run = Some(regression_run(false));
    started.forget();
    assert_eq!(started.wait, SarimaWait::Buffering);
    assert!(started.run.is_none());
}

/// A buffer holds an entry only before the start.
#[test]
fn a_target_is_buffering_while_it_holds_an_entry_and_no_run() {
    let mut est = Est::new();
    assert!(!est.buffering());
    est.buf.push_unseen(0);
    assert!(est.buffering());
    est.run = Some(regression_run(false));
    assert!(!est.buffering());
}

/// Past the ceiling the buffer's weights come down by a power of two and
/// the forward scale keeps the rest; the ratios they read are unchanged.
#[test]
fn the_forward_scale_stays_under_its_ceiling() {
    let ceiling = super::super::forward_ceiling();
    let mut est = Est::new();
    est.buf.push(1.0, 4.0, None, 0);
    (est.sw, est.sw2) = (4.0, 16.0);
    est.forward = ceiling / 2.0;
    est.decay(0.5);
    assert!(est.forward < ceiling, "{}", est.forward);
    let by = est.buf.weight[0] / 4.0;
    near(est.forward, ceiling / by.recip(), 1e-12, "the scale kept");
    near(est.sw, 4.0 * by, 0.0, "sum w");
    near(est.sw2, 16.0 * by * by, 0.0, "sum w²");
}

/// `scale_down` multiplies every positive weight by `2^-k` and `sum w²` by
/// `2^-2k`, in steps a double holds; a weight that would reach 0 stops at
/// the least subnormal and the markers of unseen runs and breaks stay.
#[test]
fn scaling_down_keeps_every_positive_weight_positive() {
    let mut est = Est::new();
    est.buf.push(1.0, 3.0, None, 0);
    est.buf.push_unseen(0);
    est.buf.push_break(0);
    est.buf.push(f64::NAN, 0.0, None, 0);
    (est.sw, est.sw2) = (3.0, 9.0);
    est.scale_down(3);
    assert_eq!(est.buf.weight, [0.375, -1.0, f64::NEG_INFINITY, 0.0]);
    assert_eq!((est.sw, est.sw2), (0.375, 0.140_625));
    let mut est = Est::new();
    est.buf.push(1.0, 1.0, None, 0);
    (est.sw, est.sw2) = (2.0f64.powi(600), 2.0f64.powi(600));
    est.scale_down(600);
    assert_eq!(est.buf.weight, [2.0f64.powi(-600)]);
    assert_eq!((est.sw, est.sw2), (1.0, 2.0f64.powi(-600)));
    est.scale_down(1100);
    assert_eq!(est.buf.weight, [f64::from_bits(1)]);
}

fn gate(floor: f64, cap: usize, decays: bool) -> Gate {
    Gate {
        floor,
        bound: MAX_SE,
        cap,
        decays,
    }
}

/// A buffered slot is one observed with a weight above 0 and its regressors
/// known: its weight at the forward scale counts in the sums; one without
/// regressors is an unseen entry, and one without a target keeps them.
#[test]
fn a_buffer_takes_a_slot_as_seen_only_where_it_is_weighed_and_known() {
    let shape = shape(1, 0, 0, 0, 0);
    let at = gate(f64::INFINITY, 100, false);
    let mut est = Est::new();
    est.forward = 2.0;
    est.buffer(&shape, Some(1.0), 1.5, Some(&[1.0]), &at);
    assert_eq!((est.sw, est.sw2, est.since), (3.0, 9.0, 1));
    assert_eq!(est.wait, SarimaWait::Buffering);
    for (w, weight, x) in [
        (Some(1.0), 0.0, Some(&[1.0][..])),
        (None, 1.0, Some(&[1.0][..])),
        (Some(1.0), 1.0, None),
        (Some(1.0), 1.0, None),
    ] {
        est.buffer(&shape, w, weight, x, &at);
    }
    assert_eq!((est.sw, est.since), (3.0, 1));
    // The rows with regressors and nothing observed keep them; the two
    // without are one run of unseen slots.
    assert_eq!(est.buf.weight, [3.0, 0.0, 0.0, -2.0]);
    assert_eq!(est.buf.xw.len(), 4);
}

/// Past the cap the oldest entry goes, its weight out of both sums.
#[test]
fn a_buffer_at_its_cap_drops_its_oldest_entry() {
    let shape = shape(0, 0, 0, 0, 0);
    let at = gate(f64::INFINITY, 2, false);
    let mut est = Est::new();
    for weight in [4.0, 2.0, 3.0] {
        est.buffer(&shape, Some(0.0), weight, None, &at);
    }
    assert_eq!(est.buf.weight, [2.0, 3.0]);
    assert_eq!((est.sw, est.sw2), (5.0, 13.0));
}

/// A fit is tried once Kish's count passes the floor, then as it grows by
/// half, and at the cap, or under a decay, once half the buffer has turned
/// over since the last try. Every try fails here: a series of zeros.
#[test]
fn a_failed_start_is_tried_again_on_its_schedule() {
    let shape = shape(0, 1, 0, 0, 0);
    // Counting rows from 1, at a floor of 2. Unit weights: Kish's count is
    // the rows held, so tries at 3, 5 (4.5), 8 (7.5), 12, 18 and 27. Under
    // a cap of 10 the count stops there, and after 8 a try comes each time
    // 5 rows have turned over. Weights of 1.25 to the row under a decay:
    // the count settles at 9, so after 3, 5 and 9 a try comes once the rows
    // since are half those held.
    let cases: [(usize, bool, f64, &[usize]); 3] = [
        (1000, false, 1.0, &[3, 5, 8, 12, 18, 27]),
        (10, false, 1.0, &[3, 5, 8, 13, 18, 23, 28, 33, 38]),
        (1000, true, 1.25, &[3, 5, 9, 18, 36]),
    ];
    for (cap, decays, growth, rows) in cases {
        let mut est = Est::new();
        let at = gate(2.0, cap, decays);
        let mut tried = Vec::new();
        for row in 1..=40 {
            let before = est.tries;
            est.buffer(&shape, Some(0.0), f64::powi(growth, row as i32), None, &at);
            if est.tries != before {
                assert_eq!((est.tries, est.since), (before + 1, 0));
                tried.push(row);
            }
        }
        assert_eq!(tried, rows, "cap {cap}, decays {decays}");
    }
}

/// A varying regressor alone, its mean away from 0: its standard error is
/// in its standard deviation, not its root mean square.
#[test]
fn a_varying_regressors_standard_error_is_in_its_standard_deviation() {
    let shape = shape(1, 0, 0, 0, 0);
    let mut s = 8;
    let (mut buf, mut x) = (Buffer::default(), Vec::new());
    for _ in 0..90 {
        let v = 5.0 + normal(&mut s);
        buf.push(0.4 * v + normal(&mut s), 1.0, Some(&[v]), 1);
        x.push(v);
    }
    let Ok(a) = fit(&shape, &buf, 1e9, 1) else {
        panic!("no start at a loose bound");
    };
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let square = x.iter().map(|v| v * v).sum::<f64>() / n;
    let info = square / a.sigma2;
    let se = (1.0 / info / n).sqrt() * (square - mean * mean).sqrt() / a.sigma2.sqrt();
    let at = |bound: f64| fit(&shape, &buf, bound, 1).map(|_| ());
    assert_eq!(at(se * (1.0 + 1e-6)), Ok(()));
    assert_eq!(at(se * (1.0 - 1e-6)), Err(SarimaWait::NotIdentified));
}

/// The start's fit is the same whatever the units of its regressors and of
/// its target: a coefficient takes the inverse of its regressor's unit.
#[test]
fn the_start_does_not_depend_on_the_units_of_its_series() {
    let shape = shape(1, 1, 0, 0, 0);
    let at = |cx: f64, cy: f64| {
        let mut s = 12;
        let mut buf = Buffer::default();
        let mut u = 0.0;
        for _ in 0..200 {
            let v = 3.0 + normal(&mut s);
            u = 0.6 * u + normal(&mut s);
            buf.push(cy * (0.8 * v + u), 1.0, Some(&[cx * v]), 1);
        }
        let a = fit(&shape, &buf, 1e9, 1).unwrap_or_else(|why| panic!("{cx} {cy}: {why:?}"));
        (a.par[0] * cx / cy, a.par[1], a.sigma2 / (cy * cy))
    };
    let (beta, phi, sigma2) = at(1.0, 1.0);
    let big = 2.0f64.powi(100);
    let volume = 2.0f64.powi(30);
    for (cx, cy) in [
        (big, 1.0),
        (1.0 / big, 1.0),
        (1.0, big),
        (1.0, 1.0 / big),
        (volume, 1.0),
    ] {
        let (b, p, s) = at(cx, cy);
        near(b, beta, 1e-6, "beta");
        near(p, phi, 1e-6, "phi");
        near(s, sigma2, 1e-6, "sigma2");
    }
}

/// A single moving-average or seasonal autoregressive factor has no pair to
/// test: one small beside white noise is kept where its standard error
/// passes, though no likelihood ratio would keep it.
#[test]
fn a_weak_factor_without_a_partner_has_no_pair_to_test() {
    for (full, s, phi, theta) in [
        (shape(0, 0, 1, 0, 0), 1, 0.0, 0.05),
        (shape(0, 0, 0, 1, 0), 4, 0.05, 0.0),
    ] {
        let buf = arma(phi, theta, s, 1500, 2, 1.0);
        assert_eq!(fit(&full, &buf, MAX_SE, 1).map(|_| ()), Ok(()), "{full:?}");
    }
}

/// A variance of 0 determines no standard error, so the running gate holds
/// back a polynomial's coefficient too.
#[test]
fn the_running_gate_refuses_a_variance_of_0() {
    let shape = shape(0, 1, 0, 0, 0);
    let mut run = regression_run(true);
    run.x = vec![0.3];
    run.rm = vec![1.0];
    run.v = 100.0;
    run.v2 = Some(100.0);
    run.xm = Vec::new();
    run.rings = Rings::new(&shape);
    let mut work = Work::default();
    assert_eq!(run.gate(&shape, 1e9, &mut work), None);
    run.sigma2 = 0.0;
    assert_eq!(
        run.gate(&shape, 1e9, &mut work),
        Some(SarimaWait::NotIdentified)
    );
}

/// Kish's count of 0 or past a double determines nothing, even where no
/// coefficient is read at all: a regressor that is always 0 is skipped, so
/// the count alone holds the gate.
#[test]
fn the_running_gate_refuses_a_count_of_rows_that_is_none() {
    let dead = shape(1, 0, 0, 0, 0);
    let mut run = regression_run(true);
    run.x = vec![0.0];
    run.rm = vec![1.0];
    run.xm = vec![0.0, 0.0];
    run.rings = Rings::new(&dead);
    let mut work = Work::default();
    assert_eq!(run.gate(&dead, 1e9, &mut work), None);
    run.v2 = Some(0.0);
    assert_eq!(
        run.gate(&dead, 1e9, &mut work),
        Some(SarimaWait::NotIdentified)
    );
    let ar = shape(0, 1, 0, 0, 0);
    let mut run = regression_run(true);
    run.x = vec![0.3];
    run.rm = vec![1.0];
    run.xm = Vec::new();
    run.rings = Rings::new(&ar);
    (run.v, run.v2) = (1e200, Some(1e-200));
    assert_eq!(
        run.gate(&ar, 1e9, &mut work),
        Some(SarimaWait::NotIdentified)
    );
}

/// A target that never changes has no spread to take a regressor's unit
/// from, and its start still converges.
#[test]
fn a_constant_target_beside_varying_regressors_converges() {
    let shape = shape(2, 1, 0, 0, 0);
    for seed in [3, 4] {
        let mut s = seed;
        let mut buf = Buffer::default();
        for _ in 0..100 {
            let x = [normal(&mut s), normal(&mut s)];
            buf.push(3.0, 1.0, Some(&x), 2);
        }
        let a = fit(&shape, &buf, 1e9, 1).unwrap_or_else(|why| panic!("seed {seed}: {why:?}"));
        // The level is carried by the autoregression, at 1.
        assert!((a.par[2] - 1.0).abs() < 1e-3, "seed {seed}: {}", a.par[2]);
    }
}

/// The start's verdict and estimates of `y` on regressors `x`, the
/// regressors multiplied by `scale`: each coefficient read back in units of
/// 1.
fn fit_at_scale(
    shape: &Shape,
    x: &[Vec<f64>],
    y: &[f64],
    scale: f64,
) -> Result<Vec<f64>, SarimaWait> {
    let mut buf = Buffer::default();
    for (row, &v) in x.iter().zip(y) {
        let row: Vec<f64> = row.iter().map(|r| r * scale).collect();
        buf.push(v, 1.0, Some(&row), shape.k);
    }
    fit(shape, &buf, MAX_SE, 1).map(|a| {
        let mut out: Vec<f64> = a.par;
        for beta in &mut out[..shape.k] {
            *beta *= scale;
        }
        out.push(a.sigma2);
        out
    })
}

/// A volume or a notional, 2^30 times a regressor of spread 1, starts as
/// that regressor does: the same verdict and the same fit.
fn a_start_does_not_depend_on_a_volume_scale(shape: Shape, n: usize, seeds: u64) {
    for seed in 1..=seeds {
        let mut s = seed;
        let (mut x, mut y) = (Vec::new(), Vec::new());
        let mut last = normal(&mut s);
        for _ in 0..n {
            let row: Vec<f64> = (0..shape.k).map(|_| 3.0 + normal(&mut s)).collect();
            let e = normal(&mut s);
            y.push(0.8 * row.iter().sum::<f64>() + e + 0.9 * last);
            x.push(row);
            last = e;
        }
        let one = fit_at_scale(&shape, &x, &y, 1.0);
        let volume = fit_at_scale(&shape, &x, &y, 2.0f64.powi(30));
        match (&one, &volume) {
            (Ok(a), Ok(b)) => {
                for (got, want) in b.iter().zip(a) {
                    near(*got, *want, 1e-6, "estimate");
                }
            }
            _ => assert_eq!(volume, one, "seed {seed}"),
        }
    }
}

#[test]
fn a_moving_average_start_on_a_volume_does_not_depend_on_its_scale() {
    a_start_does_not_depend_on_a_volume_scale(shape(1, 0, 1, 0, 0), 200, 12);
}

#[test]
fn a_seasonal_start_on_two_volumes_does_not_depend_on_their_scale() {
    a_start_does_not_depend_on_a_volume_scale(shape(2, 0, 1, 0, 1), 60, 40);
}

/// A dummy that is 1 on half the rows against a target that is too: both of
/// one spread, and the start converges.
#[test]
fn a_dummy_and_a_target_of_the_same_spread_converge() {
    let shape = shape(1, 0, 1, 0, 0);
    for seed in 1..=10 {
        let mut s = seed;
        let mut halves = || {
            let mut v: Vec<f64> = (0..100).map(|i| f64::from(u8::from(i < 50))).collect();
            for i in (1..v.len()).rev() {
                let j = (lcg(&mut s) * (i + 1) as f64) as usize;
                v.swap(i, j);
            }
            v
        };
        let (x, y) = (halves(), halves());
        let mut buf = Buffer::default();
        for (&x, &y) in x.iter().zip(&y) {
            buf.push(y, 1.0, Some(&[x]), 1);
        }
        let got = fit(&shape, &buf, 1e9, 1).map(|_| ());
        assert_ne!(got, Err(SarimaWait::NotConverged), "seed {seed}");
    }
}

/// A moving average about a level read through a constant regressor of 1
/// converges: the regressor has no spread to take a unit from.
#[test]
fn a_moving_average_about_a_constant_regressor_converges() {
    let shape = shape(1, 0, 1, 0, 0);
    for seed in 1..=170 {
        let mut s = seed;
        let mut buf = Buffer::default();
        let mut last = normal(&mut s);
        for _ in 0..60 {
            let e = normal(&mut s);
            buf.push(0.8 + e + 0.9 * last, 1.0, Some(&[1.0]), 1);
            last = e;
        }
        let got = fit(&shape, &buf, 0.5, 1).map(|_| ());
        assert_ne!(got, Err(SarimaWait::NotConverged), "seed {seed}");
    }
}
