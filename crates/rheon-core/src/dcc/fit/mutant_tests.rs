//! The start's sums, standard errors and gain against their definitions, and
//! the choices `fit` makes from them.

use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    // `libm`, so the streams are the same on every platform.
    (-2.0 * libm::log(u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
}

/// `xᵀMx`, summed directly.
fn form(m: &[f64], x: &[f64]) -> f64 {
    let p = x.len();
    (0..p * p).map(|ij| x[ij / p] * m[ij] * x[ij % p]).sum()
}

/// `n` rows of `k` residuals, their targets, and unit weights.
struct Data {
    z: Vec<f64>,
    w: Vec<f64>,
    qbar: Vec<f64>,
    nbar: Vec<f64>,
    k: usize,
}

impl Data {
    /// Independent standard normals: no dynamics to find.
    fn noise(k: usize, n: usize, seed: u64) -> Self {
        let mut s = seed;
        let z: Vec<f64> = (0..n * k).map(|_| normal(&mut s)).collect();
        Self::of(k, z)
    }

    /// Residuals at a correlation that wanders, so a recursion has
    /// something to find.
    fn moving(k: usize, n: usize, seed: u64) -> Self {
        let mut s = seed;
        let z: Vec<f64> = (0..n)
            .flat_map(|t| {
                let rho = 0.45 + 0.4 * (t as f64 / 40.0).sin();
                let f = normal(&mut s);
                let row: Vec<f64> = (0..k)
                    .map(|_| rho.sqrt() * f + (1.0 - rho).sqrt() * normal(&mut s))
                    .collect();
                row
            })
            .collect();
        Self::of(k, z)
    }

    fn of(k: usize, z: Vec<f64>) -> Self {
        let n = z.len() / k;
        let (mut qbar, mut nbar) = (vec![0.0; k * k], vec![0.0; k * k]);
        for t in 0..n {
            let row = &z[t * k..(t + 1) * k];
            for i in 0..k {
                for j in 0..k {
                    qbar[i * k + j] += row[i] * row[j] / n as f64;
                    nbar[i * k + j] += row[i].min(0.0) * row[j].min(0.0) / n as f64;
                }
            }
        }
        let w = vec![1.0; n];
        Self {
            z,
            w,
            qbar,
            nbar,
            k,
        }
    }

    /// The rows as the fit of `p` parameters reads them: no `N̄` for the
    /// symmetric model.
    fn rows(&self, p: usize) -> Rows<'_> {
        Rows {
            z: &self.z,
            stride: self.k,
            w: &self.w,
            k: self.k,
            qbar: &self.qbar,
            nbar: if p == 3 { &self.nbar } else { &[] },
        }
    }
}

/// Each row's score and information, stepping `Q` and its sensitivities as
/// the recursion does.
fn per_row(d: &Data, theta: &[f64]) -> Vec<(f64, Vec<f64>, Vec<f64>)> {
    let (k, p) = (d.k, theta.len());
    let mut work = Work::default();
    let mut q = d.qbar.clone();
    let mut dq = vec![0.0; p * k * k];
    (0..d.w.len())
        .map(|t| {
            let z = &d.z[t * k..(t + 1) * k];
            let ld = read(&q, k, &mut work).unwrap();
            let l = -0.5 * (ld + quad(z, k, &mut work));
            score_info(&q, &dq, k, p, &mut work);
            let out = (l, work.g.clone(), work.info.clone());
            let nbar: &[f64] = if p == 3 { &d.nbar } else { &[] };
            advance(theta, &d.qbar, nbar, z, k, &mut q, &mut dq);
            out
        })
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * b.abs().max(1.0)
}

/// The value, gradient, information and Kish-scaled outer product are the
/// weighted sums of the rows'.
#[test]
fn the_objective_sums_its_rows() {
    let mut d = Data::moving(2, 60, 3);
    for (t, w) in d.w.iter_mut().enumerate() {
        *w = 0.5 + (t % 3) as f64;
    }
    for theta in [vec![0.04, 0.9], vec![0.03, 0.9, 0.02]] {
        let p = theta.len();
        let each = per_row(&d, &theta);
        let scale = 2.5;
        let (mut f, mut g, mut h, mut j) = (0.0, vec![0.0; p], vec![0.0; p * p], vec![0.0; p * p]);
        for ((l, gt, it), &w) in each.iter().zip(&d.w) {
            f += w * l;
            for a in 0..p {
                g[a] += w * gt[a];
                for b in 0..p {
                    h[a * p + b] += w * it[a * p + b];
                    j[a * p + b] += (scale * w) * (scale * w) * gt[a] * gt[b];
                }
            }
        }
        let mut work = Work::default();
        let (of, og, oh) = objective(&d.rows(p), &theta, true, &mut work).unwrap();
        let m = objective_with_meat(&d.rows(p), &theta, scale, &mut work).unwrap();
        assert!(close(of, f) && close(m.f, f));
        for a in 0..p {
            assert!(close(og[a], g[a]) && close(m.g[a], g[a]), "g {a}");
        }
        for i in 0..p * p {
            assert!(close(oh[i], h[i]) && close(m.h[i], h[i]), "h {i}");
            assert!(close(m.j[i], j[i]), "j {i}: {} {}", m.j[i], j[i]);
        }
    }
}

/// `x = H⁻¹v` by faer's LU, the variance `vᵀx` and the sandwich `xᵀJx`
/// beside it.
fn pair(h: &[f64], j: &[f64], v: &[f64]) -> (f64, f64) {
    let p = v.len();
    let x = oracle::solve(h, v);
    let var_g: f64 = v.iter().zip(&x).map(|(a, b)| a * b).sum();
    let bw = form(j, &x);
    assert_eq!(x.len(), p);
    (var_g.sqrt(), var_g.max(bw).sqrt())
}

const H3: [f64; 9] = [3.0, 1.0, 0.4, 1.0, 2.0, 0.3, 0.4, 0.3, 1.5];
const J3: [f64; 9] = [2.0, 0.5, 0.1, 0.5, 4.0, 0.6, 0.1, 0.6, 9.0];

#[test]
fn a_standard_error_pair_is_the_inverse_and_the_sandwich() {
    for v in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.6]] {
        // the sandwich above the information's variance, and below it
        for j in [J3.to_vec(), J3.iter().map(|x| x * 1e-3).collect()] {
            let got = quad_se_pair(&H3, &j, 3, &v).unwrap();
            let want = pair(&H3, &j, &v);
            assert!(
                close(got.0, want.0) && close(got.1, want.1),
                "{got:?} {want:?}"
            );
        }
    }
}

#[test]
fn a_standard_error_pair_needs_a_variance_above_0_and_finite() {
    let id = [1.0, 0.0, 0.0, 1.0];
    let neg = [-1.0, 0.0, 0.0, -1.0];
    assert!(quad_se_pair(&id, &id, 2, &[1.0, 0.0]).is_some());
    assert_eq!(quad_se_pair(&id, &id, 2, &[0.0, 0.0]), None);
    assert_eq!(quad_se_pair(&neg, &id, 2, &[1.0, 0.0]), None);
    assert_eq!(quad_se_pair(&id, &id, 2, &[1e200, 0.0]), None);
    assert_eq!(
        quad_se_pair(&id, &[1e308, 0.0, 0.0, 1.0], 2, &[10.0, 0.0]),
        None
    );
    assert_eq!(quad_se_pair(&[0.0; 4], &id, 2, &[1.0, 0.0]), None);
}

const INF5: (f64, f64, f64, f64, f64) = (
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
);

/// The metrics by their definitions from `scale·H`, `J`, `θ` and `c`.
#[test]
fn the_error_bars_are_the_definitions() {
    for (theta, c, h, j) in [
        (
            vec![0.05, 0.9, 0.02],
            vec![1.0, 1.0, 0.6],
            H3.to_vec(),
            J3.to_vec(),
        ),
        (
            vec![0.1, 0.7],
            vec![1.0, 1.0],
            vec![3.0, 1.0, 1.0, 2.0],
            vec![2.0, 0.5, 0.5, 4.0],
        ),
    ] {
        let p = theta.len();
        for scale in [0.5, 4.0] {
            let scaled: Vec<f64> = h.iter().map(|v| v * scale).collect();
            let (mut worst, mut bw) = (0.0f64, 0.0f64);
            for i in 0..p {
                let mut e = vec![0.0; p];
                e[i] = 1.0;
                let (g, b) = pair(&scaled, &j, &e);
                worst = worst.max(c[i] * g);
                bw = bw.max(c[i] * b);
            }
            let mut cf = vec![0.0; p];
            cf[0] = 1.0;
            let mut feedback = theta[0];
            if p == 3 {
                cf[2] = c[2];
                feedback += c[2] * theta[2];
            }
            let one_minus_p = 1.0 - c.iter().zip(&theta).map(|(a, b)| a * b).sum::<f64>();
            let fb = pair(&scaled, &j, &cf).1 / feedback;
            let (ig, ib) = pair(&scaled, &j, &c);
            let want = (worst, ig / one_minus_p, bw, fb, ib / one_minus_p);
            let got = se_metrics(&theta, &h, &j, p, &c, scale);
            for (a, b) in [
                (got.0, want.0),
                (got.1, want.1),
                (got.2, want.2),
                (got.3, want.3),
                (got.4, want.4),
            ] {
                assert!(close(a, b), "{got:?} {want:?}");
            }
        }
    }
}

#[test]
fn error_bars_that_cannot_be_read_are_infinite() {
    let id = [1.0, 0.0, 0.0, 1.0];
    let c = [1.0, 1.0];
    let at = |theta: &[f64], scale: f64| se_metrics(theta, &id, &id, 2, &c, scale);
    assert!(at(&[0.1, 0.7], 1.0).0.is_finite());
    for scale in [0.0, f64::INFINITY, f64::NAN] {
        assert_eq!(at(&[0.1, 0.7], scale), INF5, "{scale}");
    }
    // A negative scale reads nothing, whatever the information.
    let neg = [-1.0, 0.0, 0.0, -1.0];
    assert_eq!(se_metrics(&[0.1, 0.7], &neg, &id, 2, &c, -1.0), INF5);
    // No shock feedback: neither relative error is a number.
    let got = at(&[0.0, 0.7], 1.0);
    assert_eq!(
        (got.3, got.1, got.4),
        (f64::INFINITY, f64::INFINITY, f64::INFINITY)
    );
    assert!(got.0.is_finite());
    // Negative feedback reads the same.
    let got = at(&[-0.1, 0.7], 1.0);
    assert_eq!(
        (got.3, got.1, got.4),
        (f64::INFINITY, f64::INFINITY, f64::INFINITY)
    );
    // At and past the wall P = 1 the intercept's is none, the rest stand.
    for theta in [[0.5, 0.5], [0.5, 0.6]] {
        let got = at(&theta, 1.0);
        assert_eq!((got.1, got.4), (f64::INFINITY, f64::INFINITY), "{theta:?}");
        assert!(got.3.is_finite());
    }
    // A feedback of -0.0 is none.
    let c3 = [1.0, 1.0, 1.0];
    let id3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let got = se_metrics(&[-0.0, 0.9, -0.0], &id3, &id3, 3, &c3, 1.0);
    assert_eq!(got.3, f64::INFINITY);
    // A bar past the floats makes them all none.
    let big = [1.0, 1.0, 1e300];
    let j = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e20];
    assert_eq!(se_metrics(&[0.1, 0.7, 0.01], &id3, &j, 3, &big, 1.0), INF5);
}

/// The fit's gain, statistic and feedback are those of the point it reached,
/// at Kish's count of the weights, `Σw/Σw²` times it.
#[test]
fn a_fit_reads_its_checks_at_kish_count() {
    let mut d = Data::moving(2, 400, 7);
    d.w = vec![0.5; 400];
    let scale = 2.0;
    let mut work = Work::default();
    let got = fit(&d.rows(2), 2, 0.0, &mut work).unwrap();
    let m = objective_with_meat(&d.rows(2), &got.theta, scale, &mut work).unwrap();
    let c = coefs(2, 0.0);
    let gain = projected_gain(&got.theta, &m.g, &m.h, &c) * scale;
    // The same sums through the same function, so to the bit; at an optimum
    // the gain is near 0, where a tolerance would pass any multiple of it.
    assert!(gain != 0.0);
    assert_eq!(got.gain, gain);
    let f0 = objective(&d.rows(2), &[0.0, 0.0], false, &mut work)
        .unwrap()
        .0;
    assert!(close(got.lr, 2.0 * (m.f - f0) * scale), "{}", got.lr);
    assert!(got.feedback);
}

/// Independent noise can have no feedback: the fit then ends at `a = g = 0`
/// exactly, as a coordinate the projection holds at 0 is 0, and says so. On
/// other streams of the same noise it finds some, and says that.
#[test]
fn a_fit_with_no_shock_feedback_says_so() {
    let mut work = Work::default();
    let (mut none, mut some) = (0, 0);
    for seed in 0..200u64 {
        let d = Data::noise(2, 300, seed);
        let got = fit(&d.rows(3), 3, 1.0, &mut work).unwrap();
        let (a, g) = (got.theta[0], got.theta[2]);
        for v in [a, g] {
            assert!(v == 0.0 || v > 1e-9, "seed {seed}: a residue, {v:e}");
        }
        assert_eq!(got.feedback, a > 0.0 || g > 0.0, "seed {seed}");
        if got.feedback {
            some += 1;
        } else {
            none += 1;
        }
    }
    assert!(none > 10 && some > 10, "{none} {some}");
}

/// The fit starts at its best grid point and ascends, so it is never less
/// likely than one, and it stops in a few steps at its optimum.
#[test]
fn a_fit_is_at_least_as_likely_as_its_grid_and_stops_soon() {
    let mut work = Work::default();
    for seed in 0..40u64 {
        let d = if seed % 2 == 0 {
            Data::noise(2, 120, seed)
        } else {
            Data::moving(2, 200, seed)
        };
        for p in [2usize, 3] {
            let c = coefs(p, 1.0);
            let got = fit(&d.rows(p), p, 1.0, &mut work).unwrap();
            let f = objective(&d.rows(p), &got.theta, false, &mut work)
                .unwrap()
                .0;
            let eye = super::super::region::identity(p);
            for point in grid(p) {
                let th = project(&point, &eye, &c, PERSISTENCE_CAP);
                let fg = objective(&d.rows(p), &th, false, &mut work).unwrap().0;
                assert!(f >= fg - 1e-9 * fg.abs(), "seed {seed} p {p}: {f} {fg}");
            }
            assert!((1..100).contains(&got.iterations), "{}", got.iterations);
        }
    }
}

/// The gain is that of the step `(G + 1e-10 diag G)⁻¹g`, by faer's LU, on a
/// `G` whose conditioning lets the ridge show, inside the set.
#[test]
fn the_gain_is_that_of_the_ridged_newton_step() {
    let theta = [0.3, 0.3, 0.1];
    let c = [1.0, 1.0, 0.5];
    let eps = 1e-9;
    let d = [2.0, 3.0, 5.0];
    let m = [1.0, 1.0 - eps, 0.0, 1.0 - eps, 1.0, 0.0, 0.0, 0.0, 1.0];
    let h: Vec<f64> = (0..9).map(|i| d[i / 3] * m[i] * d[i % 3]).collect();
    // a gradient along the information's thin direction
    let t = 1e-10;
    let g = [2.0 * t, -3.0 * t, 1e-12];
    let mut ridged = h.clone();
    for i in 0..3 {
        ridged[i * 4] += 1e-10 * h[i * 4];
    }
    let step = oracle::solve(&ridged, &g);
    for (th, s) in theta.iter().zip(&step) {
        assert!(th + s > 0.0, "inside the set");
    }
    let lin: f64 = g.iter().zip(&step).map(|(a, b)| a * b).sum();
    let want = (lin - 0.5 * form(&h, &step)).abs();
    let got = projected_gain(&theta, &g, &h, &c);
    assert!((got - want).abs() <= 1e-4 * want, "{got} {want}");
}

impl Data {
    /// Two series whose correlation is 0, wanders, or breaks halfway, by
    /// `seed % 3`: the streams the fit's stopping rules were measured on.
    fn regimes(n: usize, seed: u64) -> Self {
        let mut s = seed + 1;
        let z: Vec<f64> = (0..n)
            .flat_map(|t| {
                let rho: f64 = match seed % 3 {
                    0 => 0.0,
                    1 => 0.45 + 0.4 * (t as f64 / 20.0).sin(),
                    _ if t < n / 2 => 0.8,
                    _ => -0.2,
                };
                let f = normal(&mut s);
                let g = normal(&mut s);
                [f, rho * f + (1.0 - rho * rho).sqrt() * g]
            })
            .collect();
        Self::of(2, z)
    }
}

/// The fit of `p` parameters on `d`, with `δ` its targets'.
fn fit_of(d: &Data, p: usize, work: &mut Work) -> (Fit, f64) {
    let dlt = if p == 3 {
        super::super::region::delta(&d.qbar, &d.nbar, d.k, &mut Vec::new()).unwrap()
    } else {
        0.0
    };
    (fit(&d.rows(p), p, dlt, work).unwrap(), dlt)
}

/// The steps run until one moves no parameter or the likelihood: the point
/// reached is the optimum, the projected step's gain within its bound. So too
/// on short streams, whose first step often lands in the corner `a = b = 0`.
#[test]
fn a_fit_runs_to_its_optimum() {
    let mut work = Work::default();
    let (mut capped, mut corner) = (0, 0);
    for seed in 0..400u64 {
        let (got, _) = fit_of(&Data::regimes(12, seed), 2, &mut work);
        if got.iterations == MAX_ITER {
            capped += 1;
            continue;
        }
        assert!(got.sound(), "seed {seed}: {}", got.gain);
        corner += usize::from(got.theta == [0.0, 0.0]);
    }
    assert!(capped < 20 && corner > 100, "{capped} {corner}");
}

/// A fit that keeps ascending stops at its 100th step.
#[test]
fn a_fit_stops_at_100_steps() {
    let mut work = Work::default();
    let d = Data::regimes(60, 12);
    let (got, _) = fit_of(&d, 2, &mut work);
    assert_eq!(got.iterations, MAX_ITER);
}

/// Where no residual is below 0, `N̄` and `δ` are 0 and `g` moves nothing:
/// every `g` of the grid is exactly as likely, and the first is kept.
#[test]
fn of_grid_points_equally_likely_the_first_is_kept() {
    let z = Data::noise(2, 120, 4).z.iter().map(|v| v.abs()).collect();
    let d = Data::of(2, z);
    assert!(d.nbar.iter().all(|&v| v == 0.0));
    let mut work = Work::default();
    let got = fit(&d.rows(3), 3, 0.0, &mut work).unwrap();
    // The steps leave it there but for the projection's rounding.
    assert!((got.theta[2] - 0.01).abs() < 1e-15, "{:?}", got.theta);
}
