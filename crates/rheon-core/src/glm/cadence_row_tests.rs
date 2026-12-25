//! A cadence's row with its guards on the block's step: the second-order
//! term, the cap, the curvature re-read and the share the block holds,
//! against a longhand whose systems `crate::oracle`'s LU solves; and the
//! rows that join or teach nothing.

use super::super::tests::{cfg_of, stream_of};
use super::super::*;
use super::Held;
use crate::{Decay, OnlineModel, oracle};

const RIDGE: f64 = 1.5;

/// The held system and the block, written out for two features and an
/// intercept under a Poisson log link, penalty `[0, R, R]`.
struct Longhand {
    lam: f64,
    cap: f64,
    second_order: bool,
    g: Vec<f64>,
    e: Vec<f64>,
    held: Vec<f64>,
    pen_held: [f64; 3],
    info: f64,
    beta: Vec<f64>,
    /// The rows' decayed weights and squared weights, `Σ λ^age` and
    /// `Σ λ^(2 age)`, before the row.
    w: f64,
    d: f64,
}

impl Longhand {
    fn new(lam: f64, cap: f64, second_order: bool) -> Self {
        Self {
            lam,
            cap,
            second_order,
            g: vec![0.0; 9],
            e: vec![0.0; 3],
            held: Vec::new(),
            pen_held: [0.0; 3],
            info: 0.0,
            beta: vec![0.0; 3],
            w: 0.0,
            d: 0.0,
        }
    }

    fn with_pen(&self, pen: [f64; 3]) -> Vec<f64> {
        let mut a = self.g.clone();
        for i in 0..3 {
            a[i * 4] += pen[i];
        }
        a
    }

    fn row(&mut self, x: &[f64], y: f64, due: bool) {
        let z = [1.0, x[0], x[1]];
        let eta: f64 = z.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        let mu = eta.exp();
        let s = y - mu;
        self.g.iter_mut().for_each(|v| *v *= self.lam);
        self.e.iter_mut().for_each(|v| *v *= self.lam);
        self.info *= self.lam;
        if self.held.is_empty() {
            // `G` is 0 at the first row, so the intercept is held at `R` too.
            self.pen_held = [RIDGE; 3];
            self.held = self.with_pen(self.pen_held);
        }
        let a = oracle::solve(&self.held, &z);
        let q: f64 = z.iter().zip(&a).map(|(u, v)| u * v).sum();
        let shrink = 1.0 + mu * q;
        let qp = q / shrink;
        // The share of the fit's variance that decay leaves, `λ d / w`.
        let rho = if self.w > 0.0 {
            self.lam * self.d / self.w
        } else {
            1.0
        };
        self.w = self.lam * self.w + 1.0;
        self.d = self.lam * self.lam * self.d + 1.0;
        let mut mult = s;
        if self.second_order {
            let v = q - a
                .iter()
                .zip(self.pen_held)
                .map(|(a, p)| p * a * a)
                .sum::<f64>();
            mult -= 0.5 * mu * (rho * v.max(0.0)).min(1.0 / 16.0);
        }
        let moved = mult * qp;
        let step = if moved.abs() > self.cap {
            self.cap / moved.abs() * mult
        } else {
            mult
        };
        for i in 0..3 {
            for j in 0..3 {
                self.g[i * 3 + j] += mu * z[i] * z[j];
            }
        }
        for (e, zi) in self.e.iter_mut().zip(z) {
            *e += step * zi;
        }
        let sigma = 1.0 + s / self.g[0];
        if sigma > 0.0 {
            self.g.iter_mut().for_each(|v| *v *= sigma);
            self.e.iter_mut().for_each(|v| *v *= sigma);
        }
        self.info += mu * q;
        if due {
            let pen = [0.0, RIDGE, RIDGE];
            let a = self.with_pen(pen);
            let d = oracle::solve(&a, &self.e);
            for (b, v) in self.beta.iter_mut().zip(&d) {
                *b += v;
            }
            self.held = a;
            self.pen_held = pen;
            self.e = vec![0.0; 3];
            self.info = 0.0;
        }
    }
}

fn model(lam: f64, cap: f64, second_order: bool, every: u32) -> Glm {
    let c = GlmCfg {
        decay: Decay::Lam(lam),
        ridge: RIDGE,
        standardize: Some(false),
        solve_every: Some(f64::from(every)),
        max_step: cap,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let mut m = Glm::new(c).unwrap().unlevelled();
    m.work.unguarded = true;
    m.work.first_order = !second_order;
    m.work.no_share_solve = true;
    m.work.no_floor = true;
    m
}

/// Row by row, the coefficients, the block's steps and its share, and the
/// information, with a step capped at a size that bites, with the
/// second-order term, and with decay.
#[test]
fn a_cadences_row_is_its_definition() {
    let data = stream_of(GlmFamily::Poisson, 3, 200, 45);
    for (lam, cap, second_order) in [
        (1.0, 0.04, false),
        (1.0, f64::INFINITY, true),
        (0.97, 0.04, false),
        (0.97, f64::INFINITY, true),
    ] {
        let every = 9;
        let mut m = model(lam, cap, second_order, every);
        let mut lh = Longhand::new(lam, cap, second_order);
        for (t, (x, y)) in data.iter().enumerate() {
            let row = t as u32 + 1;
            m.step(x, &[Some(*y)], 1.0, 1.0);
            lh.row(x, *y, row.is_multiple_of(every));
            let held = m.schedule.as_ref().unwrap().held[0].as_ref().unwrap();
            let what = format!("lam {lam}, cap {cap}, row {row}");
            let near = |got: &[f64], want: &[f64], name: &str| {
                let size = want.iter().fold(1.0f64, |a, b| a.max(b.abs()));
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (g - w).abs() <= 1e-9 * size,
                        "{what}: {name} {got:?} {want:?}"
                    );
                }
            };
            near(&m.beta[0], &lh.beta, "beta");
            near(&held.score, &lh.e, "score");
            near(&[held.info], &[lh.info], "info");
            let g: Vec<f64> = (0..3)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| lh.g[i * 3 + j])
                .collect();
            near(&m.gram[0], &g, "gram");
        }
    }
}

/// A row whose weighted squares pass the doubles teaches the block nothing:
/// `G` stays finite.
#[test]
fn a_row_too_large_for_the_information_teaches_nothing() {
    let data = stream_of(GlmFamily::Poisson, 3, 20, 46);
    let mut m = model(1.0, 1.0, false, 5);
    for (x, y) in &data {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let gram = m.gram[0].clone();
    // Along the slope, so that `μ` is large and `c x²` passes the doubles.
    let far = 1e100_f64.copysign(m.beta[0][1]);
    assert!(far != 0.0 && m.beta[0][1] != 0.0);
    m.step(&[far, 0.0], &[Some(1.0)], 1.0, 1e100);
    assert!(m.gram[0].iter().all(|v| v.is_finite()), "{:?}", m.gram[0]);
    assert_eq!(m.gram[0], gram);
}

/// Where `G + P` has no factor, the intercept held or not, the target does
/// not join the cadence, and the failure is counted for each row: here a
/// `G` of rank 1 whose ridge is below its rounding.
#[test]
fn a_block_that_cannot_start_is_counted() {
    let c = GlmCfg {
        standardize: Some(false),
        solve_every: Some(5.0),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(c).unwrap().unlevelled();
    m.gram[0] = vec![2f64.powi(1000); 3];
    for n in 1..4 {
        m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(m.solve_failures, n);
    }
    assert!(m.schedule.as_ref().unwrap().held[0].is_none());
}

/// The guard's scaling of a step is counted.
#[test]
fn a_guarded_step_is_counted() {
    let mut m = model(1.0, f64::INFINITY, false, 100);
    m.work.unguarded = false;
    m.step(&[0.5, -0.5], &[Some(500.0)], 1.0, 1.0);
    assert_eq!(m.work.guarded, 1);
}

/// A block held at penalty `pen`, with the steps `score`, for the next solve.
fn block(m: &mut Glm, pen: Vec<f64>, score: Vec<f64>) {
    let k = score.len();
    m.schedule.as_mut().unwrap().held[0] = Some(Held {
        factor: vec![1.0; k * (k + 1) / 2],
        pen,
        score,
        stale: true,
        info: 0.0,
    });
}

fn scheduled(fit_intercept: bool) -> Glm {
    let c = GlmCfg {
        ridge: RIDGE,
        fit_intercept,
        solve_every: Some(1000.0),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    Glm::new(c).unwrap().unlevelled()
}

/// A penalty the features moved since the last solve is re-solved for,
/// with no intercept as with one: `β' = (G + P)⁻¹ (G + P_last) β`, then the
/// block's step. `P = R v` for a feature of mean square `v = 2`.
#[test]
fn the_re_solve_runs_without_an_intercept() {
    let mut m = scheduled(false);
    m.gram[0] = vec![4.0];
    m.beta[0] = vec![1.0];
    m.x_square = vec![2.0];
    block(&mut m, vec![1.5], vec![0.5]);
    m.cadence_solve(0);
    let want = ((4.0 + 1.5) + 0.5) / (4.0 + 3.0);
    assert!((m.beta[0][0] - want).abs() < 1e-12, "{:?}", m.beta[0]);
}

/// A system with no factor is counted and moves nothing: the re-solve for the
/// moved penalty, and the block's step.
#[test]
fn each_solve_without_a_factor_is_counted() {
    for (held_pen, failures) in [(1.5, 2), (3.0, 1)] {
        let mut m = scheduled(true);
        m.gram[0] = vec![2f64.powi(1000); 3];
        m.beta[0] = vec![0.5, 1.0];
        m.x_square = vec![2.0];
        block(&mut m, vec![0.0, held_pen], vec![0.5, 0.5]);
        m.cadence_solve(0);
        assert_eq!(m.solve_failures, failures, "pen {held_pen}");
        assert_eq!(m.beta[0], [0.5, 1.0]);
    }
}

/// A step that leaves the coefficients past the doubles is counted and not
/// taken.
#[test]
fn a_step_past_the_doubles_is_counted_and_not_taken() {
    let mut m = scheduled(true);
    m.gram[0] = vec![1.0, 0.0, 1.0];
    m.beta[0] = vec![1.7e308, 0.0];
    m.x_square = vec![2.0];
    block(&mut m, vec![0.0, 3.0], vec![1e308, 0.0]);
    m.cadence_solve(0);
    assert_eq!(m.solve_failures, 1);
    assert_eq!(m.beta[0], [1.7e308, 0.0]);
}

/// In the first period a solve comes due by the weight learned since the last
/// reaching its share of the model's weight: at 1,000 rows of weight, `ln 2 /
/// 50` of it is 13.9, past the 1 learned.
#[test]
fn the_first_period_waits_for_its_share_of_the_weight() {
    for (w_sum, solves) in [(1000.0, false), (10.0, true)] {
        let mut m = scheduled(true);
        m.gram[0] = vec![10.0, 0.0, 10.0];
        m.x_square = vec![2.0];
        block(&mut m, vec![0.0, 3.0], vec![0.5, 0.5]);
        m.w_sum = w_sum;
        let sc = m.schedule.as_mut().unwrap();
        sc.first_period = true;
        sc.weight = 1.0;
        m.run_cadence();
        assert_eq!(m.beta[0] != [0.0, 0.0], solves, "{w_sum}");
    }
}

/// A feature of `1e-160` has a mean square of `1e-320`, whose ridge of `1e-10`
/// underflows to 0: with no intercept to hold, `G + P` has no factor, the
/// target does not join the cadence, and each row's failure is counted. Such
/// a row's products are below the doubles, so learning nothing of it is
/// accepted.
#[test]
fn a_penalty_that_underflows_leaves_no_factor_to_join_with() {
    let c = GlmCfg {
        ridge: 1e-10,
        fit_intercept: false,
        solve_every: Some(5.0),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(c).unwrap().unlevelled();
    for n in 1..4 {
        m.step(&[1e-160], &[Some(2.0)], 1.0, 1.0);
        assert_eq!(m.solve_failures, n);
    }
    assert!(m.schedule.as_ref().unwrap().held[0].is_none());
    assert_eq!(m.beta[0], [0.0]);
}
