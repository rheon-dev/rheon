//! `tobit`'s unit tests: one row's score and information against finite
//! differences of its log-likelihood, the batch fit against its optimality
//! conditions and `crate::oracle`'s LU, the censored mean against a
//! quadrature of its definition, the one-pass fit against the batch fit and
//! the simulation's truth, rows of weight 0, a factor on the weights, the
//! state's bytes and its shape.

use super::fit::{self, Design, EXACT, LEFT, RIGHT};
use super::*;
use crate::model::Extra;
use crate::oracle;

pub(super) fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

pub(super) fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// `n` rows of `k` standard normal features, a latent `y* = 1 + Σ β_i x_i +
/// σ ε` (`β_i = 0.5, −0.3, 0.2, …`, `σ = 1.5`), seen through the limits.
pub(super) fn stream(
    k: usize,
    n: usize,
    seed: u64,
    lo: Option<f64>,
    hi: Option<f64>,
) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 812;
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
            let lin: f64 = 1.0 + x.iter().zip(truth(k)).map(|(a, b)| a * b).sum::<f64>();
            let mut y = lin + 1.5 * normal(&mut s);
            if let Some(l) = lo {
                y = y.max(l);
            }
            if let Some(u) = hi {
                y = y.min(u);
            }
            (x, y)
        })
        .collect()
}

/// The slopes [`stream`] draws from.
pub(super) fn truth(k: usize) -> Vec<f64> {
    [0.5, -0.3, 0.2, 0.4, -0.1, 0.25]
        .iter()
        .cycle()
        .take(k)
        .copied()
        .collect()
}

pub(super) fn cfg(k: usize, lo: Option<f64>, hi: Option<f64>) -> TobitCfg {
    TobitCfg {
        n_features: k,
        left: lo,
        right: hi,
        ..TobitCfg::default()
    }
}

/// An extra's numbers by their bits, NaN equal to NaN.
fn bits(e: &Option<Extra>) -> Vec<u64> {
    match e {
        Some(Extra::Tobit { values }) => values.iter().map(|v| v.to_bits()).collect(),
        _ => Vec::new(),
    }
}

fn run(m: &mut Tobit, rows: &[(Vec<f64>, f64)]) -> Vec<Step> {
    rows.iter()
        .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0))
        .collect()
}

/// The buffer of [`stream`]'s rows at weight 1, censored at the limits.
pub(super) fn buffer(rows: &[(Vec<f64>, f64)], lo: Option<f64>, hi: Option<f64>) -> Vec<f64> {
    let mut out = Vec::new();
    for (x, y) in rows {
        let (t, kind) = classify(*y, 0.0, lo, hi).unwrap();
        out.extend_from_slice(x);
        out.extend_from_slice(&[t, kind, 1.0]);
    }
    out
}

/// A row's score and information at `ψ`, against central differences of
/// its log-likelihood, for each kind of row, in both tails of the censored
/// ones (`e` from −40 to 8).
#[test]
fn a_rows_score_and_information_are_its_likelihoods_derivatives() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: false,
        about: None,
    };
    let x = [0.7, -1.3];
    let ll =
        |psi: &[f64], t: f64, kind: f64| fit::read_row(d.zg(&x, psi), psi[3], t, kind).unwrap().ll;
    for (t, kind) in [(0.4, EXACT), (-2.0, EXACT), (0.0, LEFT), (1.0, RIGHT)] {
        for shift in [-40.0, -8.0, -1.0, 0.0, 2.0, 8.0] {
            // A fit whose `e = θt − z'γ` is near `shift`.
            let mut psi = vec![0.0, 0.3, -0.2, 1.1];
            psi[0] = psi[3] * t - d.zg(&x, &psi) + psi[0] - shift;
            let r = fit::read_row(d.zg(&x, &psi), psi[3], t, kind).unwrap();
            let mut w = vec![0.0; 4];
            d.tilde(&x, t, &mut w);
            let mut score: Vec<f64> = w.iter().map(|v| r.g * v).collect();
            let mut info: Vec<f64> = (0..16).map(|i| r.c * w[i / 4] * w[i % 4]).collect();
            if r.exact {
                score[3] += 1.0 / psi[3];
                info[15] += 1.0 / (psi[3] * psi[3]);
            }
            let h = 1e-5;
            for i in 0..4 {
                let (mut a, mut b) = (psi.clone(), psi.clone());
                a[i] += h;
                b[i] -= h;
                let fd = (ll(&a, t, kind) - ll(&b, t, kind)) / (2.0 * h);
                let tol = 1e-6 * (1.0 + fd.abs());
                assert!(
                    (fd - score[i]).abs() < tol,
                    "{kind} {shift} {i}: {fd} {}",
                    score[i]
                );
                for m in 0..4 {
                    let (mut a2, mut b2) = (psi.clone(), psi.clone());
                    a2[m] += h;
                    b2[m] -= h;
                    let sc = |q: &[f64]| {
                        let rr = fit::read_row(d.zg(&x, q), q[3], t, kind).unwrap();
                        let mut s = rr.g * w[i];
                        if rr.exact && i == 3 {
                            s += 1.0 / q[3];
                        }
                        s
                    };
                    let fd2 = -(sc(&a2) - sc(&b2)) / (2.0 * h);
                    let tol = 1e-5 * (1.0 + fd2.abs());
                    assert!(
                        (fd2 - info[4 * i + m]).abs() < tol,
                        "{kind} {shift} {i} {m}: {fd2} {}",
                        info[4 * i + m]
                    );
                }
            }
        }
    }
}

/// The inverse Mills ratio and `ln Φ` against their definitions where `Φ`
/// keeps its digits, and against the asymptotic series in the far tail;
/// `excess` against a quadrature of `E[(a − Z)⁺]`.
#[test]
fn the_normal_tails_keep_their_digits() {
    for a in [-4.9_f64, -2.0, 0.0, 1.5, 6.0] {
        let phi = (-0.5 * a * a).exp() / (std::f64::consts::TAU).sqrt();
        let cdf = crate::special::norm_cdf(a);
        assert!((fit::ln_cdf_at(a).lam - phi / cdf).abs() < 1e-14 * (phi / cdf).max(1.0));
        // Above 0 `ln Φ` is `ln(1 − Φ(−a))`, whose digits `ln` of the rounded
        // `Φ(a)` does not keep: held to the rounding of `Φ(a)` itself.
        let tol = if a > 0.0 {
            2e-16
        } else {
            1e-14 * cdf.ln().abs()
        };
        assert!((fit::ln_cdf(a) - cdf.ln()).abs() <= tol, "{a}");
    }
    for z in [6.0, 30.0, 300.0] {
        // λ(−z) = z + 1/z − 2/z³ + … ; ln Φ(−z) = −z²/2 − ln z − ½ ln 2π − 1/z² + …
        let lam = fit::ln_cdf_at(-z).lam;
        let series = z + 1.0 / z - 2.0 / z.powi(3) + 10.0 / z.powi(5);
        assert!(
            (lam - series).abs() < 80.0 / z.powi(7) + 4.0 * f64::EPSILON * z,
            "{z} {lam} {series}"
        );
        let ln = fit::ln_cdf(-z);
        let lser =
            -0.5 * z * z - z.ln() - 0.918_938_533_204_672_8 - 1.0 / (z * z) + 2.5 / z.powi(4);
        assert!(
            (ln - lser).abs() < 40.0 / z.powi(6) + 1e-12 * ln.abs(),
            "{z}"
        );
    }
    // `E[(a − Z)⁺] = ∫ (a − z)⁺ φ(z) dz`, by Simpson's rule on [−12, a].
    for a in [-6.0, -1.0, 0.0, 0.7, 3.0] {
        let n = 20_000;
        let (lo, hi) = (-12.0_f64, a);
        let h = (hi - lo) / n as f64;
        let f = |z: f64| (a - z) * fit::density(z);
        let mut s = f(lo) + f(hi);
        for i in 1..n {
            s += f(lo + h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        let quad = s * h / 3.0;
        assert!(
            (fit::excess(a) - quad).abs() < 1e-10 * quad.max(1e-12),
            "{a}"
        );
    }
}

/// The censored mean and the chance of censoring, against a quadrature of
/// the clamped variable over the latent normal.
#[test]
fn the_censored_mean_is_the_clamped_variables_mean() {
    for (mu, sigma, lo, hi) in [
        (0.3, 1.2, Some(0.0), None),
        (-2.0, 0.5, None, Some(-1.0)),
        (1.0, 2.0, Some(-0.5), Some(2.5)),
        (10.0, 1.0, Some(0.0), Some(3.0)),
    ] {
        let n = 40_000;
        let (a, b) = (mu - 14.0 * sigma, mu + 14.0 * sigma);
        let h = (b - a) / n as f64;
        let clamp = |y: f64| {
            let y = lo.map_or(y, |l: f64| y.max(l));
            hi.map_or(y, |u: f64| y.min(u))
        };
        let dens = |y: f64| fit::density((y - mu) / sigma) / sigma;
        let (mut mean, mut prob) = (0.0, 0.0);
        for i in 0..=n {
            let y = a + h * i as f64;
            let wgt = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            } * h
                / 3.0;
            mean += wgt * clamp(y) * dens(y);
            if lo.is_some_and(|l| y <= l) || hi.is_some_and(|u| y >= u) {
                prob += wgt * dens(y);
            }
        }
        let (m, p) = fit::censored(mu, sigma, lo, hi);
        // Simpson's rule across the clamp's kinks is good to `h²`.
        assert!(
            (m - mean).abs() < 1e-6 * mean.abs().max(1.0),
            "{mu} {m} {mean}"
        );
        assert!((p - prob).abs() < 2e-3, "{mu} {p} {prob}");
    }
}

/// The batch fit stands where its likelihood's gradient, by central
/// differences of the likelihood alone, is 0 in every direction (the
/// optimality conditions), its information is the Hessian's negative by
/// differences, and the leverages sum to the fit's `k + 2` numbers and are
/// each `v c w̃'I⁻¹w̃` (plus `θ`'s part) by `crate::oracle`'s LU.
#[test]
fn the_batch_fit_meets_its_optimality_conditions() {
    let (lo, hi) = (Some(0.0), Some(3.0));
    let rows = stream(2, 300, 3, lo, hi);
    let buf = buffer(&rows, lo, hi);
    let d = Design {
        nf: 2,
        icpt: true,
        two: false,
        about: None,
    };
    let mut wk = fit::Work::default();
    let fit::Fit::Converged { psi, info, .. } = fit::fit(&d, &buf, 1.0, None, 300.0, &mut wk)
    else {
        panic!("no fit");
    };
    let f = |q: &[f64]| {
        fit::evaluate(&d, &buf, 1.0, None, q, false, &mut fit::Work::default()).unwrap()
    };
    let h = 1e-6;
    for i in 0..4 {
        let (mut a, mut b) = (psi.clone(), psi.clone());
        a[i] += h;
        b[i] -= h;
        let g = (f(&a) - f(&b)) / (2.0 * h);
        assert!(g.abs() < 1e-5, "gradient {i}: {g}");
    }
    // The information against the likelihood's second differences.
    let full: Vec<f64> = (0..16)
        .map(|q| info[fit::at((q / 4).max(q % 4), (q / 4).min(q % 4))])
        .collect();
    let h2 = 1e-4;
    for i in 0..4 {
        for m in 0..4 {
            let at = |di: f64, dm: f64| {
                let mut q = psi.clone();
                q[i] += di;
                q[m] += dm;
                f(&q)
            };
            let hess = (at(h2, h2) - at(h2, -h2) - at(-h2, h2) + at(-h2, -h2)) / (4.0 * h2 * h2);
            assert!(
                (-hess - full[4 * i + m]).abs() < 1e-4 * full[4 * i + m].abs().max(1.0),
                "{i} {m}: {} {}",
                -hess,
                full[4 * i + m]
            );
        }
    }
    let lev = fit::leverage(&d, &buf, 1.0, &psi, &info, &mut wk).unwrap();
    assert!((lev.edf - 4.0).abs() < 1e-10, "{}", lev.edf);
    let mut h_max = 0.0_f64;
    for row in buf.chunks_exact(d.width()) {
        let (x, t, kind) = (&row[..2], row[2], row[3]);
        let r = fit::read_row(d.zg(x, &psi), psi[3], t, kind).unwrap();
        let mut w = vec![0.0; 4];
        d.tilde(x, t, &mut w);
        let u = oracle::solve(&full, &w);
        let mut hv = r.c * w.iter().zip(&u).map(|(a, b)| a * b).sum::<f64>();
        if r.exact {
            let e = oracle::solve(&full, &[0.0, 0.0, 0.0, 1.0]);
            hv += e[3] / (psi[3] * psi[3]);
        }
        h_max = h_max.max(hv);
    }
    assert!((lev.h_max - h_max).abs() < 1e-12, "{} {h_max}", lev.h_max);
}

/// Exact rows on a line have a likelihood with no maximum (`σ → 0`): the
/// fit does not converge. Rows every one censored at one limit cannot tell
/// the level from the spread (`θL` is an intercept), nor can a feature
/// constant over the rows be told from the intercept: neither fit is
/// identified.
#[test]
fn a_fit_with_no_maximum_or_no_information_is_named() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: false,
        about: None,
    };
    let mut wk = fit::Work::default();
    let mut s = 5u64;
    let on_a_line: Vec<f64> = (0..40)
        .flat_map(|_| {
            let x = normal(&mut s);
            [x, 3.0 + 0.5 * x, EXACT, 1.0]
        })
        .collect();
    assert_eq!(
        fit::fit(&d, &on_a_line, 1.0, None, 40.0, &mut wk),
        fit::Fit::NotConverged
    );
    let all_left: Vec<f64> = (0..40)
        .flat_map(|_| [normal(&mut s), -1.0, LEFT, 1.0])
        .collect();
    assert_eq!(
        fit::fit(&d, &all_left, 1.0, None, 40.0, &mut wk),
        fit::Fit::NotIdentified
    );
    let constant: Vec<f64> = (0..40)
        .flat_map(|_| [2.0, normal(&mut s) + 3.0, EXACT, 1.0])
        .collect();
    assert_eq!(
        fit::fit(&d, &constant, 1.0, None, 40.0, &mut wk),
        fit::Fit::NotIdentified
    );
}

/// The one-pass fit at 4,000 rows, left censored at 0 (about a third of the
/// rows), within a quarter of a standard error of the batch fit of the same
/// rows in every direction, and the batch fit within four of the
/// simulation's truth; the same two-limited.
#[test]
fn the_one_pass_fit_follows_the_batch_fit() {
    for (lo, hi) in [
        (Some(0.0), None),
        (Some(-0.5), Some(2.5)),
        (None, Some(1.0)),
    ] {
        for seed in 0..3 {
            let rows = stream(3, 4000, seed, lo, hi);
            let mut m = Tobit::new(cfg(3, lo, hi)).unwrap();
            run(&mut m, &rows);
            assert!(m.start[0].done, "{seed}: not committed");
            let buf = buffer(&rows, lo, hi);
            let d = m.cfg.design();
            let fit::Fit::Converged { psi, info, .. } =
                fit::fit(&d, &buf, 1.0, None, 4000.0, &mut fit::Work::default())
            else {
                panic!("no fit");
            };
            let gap = crate::refit_rule::replay(&info, &[], &m.psi[0], &psi, 1.0);
            assert!(gap < 0.25, "{lo:?} {hi:?} {seed}: {gap}");
            let mut want = vec![1.0];
            want.extend(truth(3));
            want.push(1.5);
            let olsen: Vec<f64> = want[..4]
                .iter()
                .map(|b| b / 1.5)
                .chain([1.0 / 1.5])
                .collect();
            let off = crate::refit_rule::replay(&info, &[], &olsen, &psi, 1.0);
            assert!(off < 4.0, "{lo:?} {hi:?} {seed}: truth {off}");
            let coef = m.coefficients();
            assert!((coef[0][4] - 1.5).abs() < 0.15, "{:?}", coef[0]);
        }
    }
}

/// Predictions before the row: the step's `pred` and extras are
/// `predict`'s on the state before it, and a target with no fit predicts
/// nothing, its wait named.
#[test]
fn the_prediction_is_read_before_the_row() {
    let rows = stream(2, 400, 7, Some(0.0), None);
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    assert_eq!(m.own_reason(), Reason::WarmRows);
    for (i, (x, y)) in rows.iter().enumerate() {
        let before = m.predict_with(x, &[Some(*y)], 1.0);
        let step = m.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(
            before.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{i}"
        );
        assert_eq!(bits(&before.extra), bits(&step.extra), "{i}");
        if i == 0 {
            assert!(step.pred[0].is_nan());
            assert_eq!(step.withheld, Reason::WarmRows);
        }
    }
    let last = m.predict(&[0.2, -0.1], 1.0);
    let Some(Extra::Tobit { values }) = last.extra else {
        panic!()
    };
    // The censored mean above the latent one under a left limit, a chance
    // of censoring, `σ`, and no standardized residual without a target.
    let (mean, mu, p, sigma) = (last.pred[0], values[0], values[1], values[2]);
    assert!(
        mu.is_finite() && p > 0.0 && p < 1.0 && mean > mu && sigma > 0.0 && values[3].is_nan(),
        "{mean} {values:?}"
    );
    assert_eq!(sigma.to_bits(), m.coefficients()[0][3].to_bits());
}

/// A row of weight 0 learns nothing and leaves no NaN, as the first row
/// too; the next row decays by its own step alone at the bank, and a row
/// stepped here at weight 0 only ages the state.
#[test]
fn rows_of_weight_zero_learn_nothing() {
    let rows = stream(2, 300, 11, Some(0.0), None);
    let c = TobitCfg {
        decay: Decay::Halflife(50.0),
        ..cfg(2, Some(0.0), None)
    };
    let mut a = Tobit::new(c.clone()).unwrap();
    let mut b = Tobit::new(c).unwrap();
    b.step(&rows[0].0, &[Some(rows[0].1)], 1.0, 0.0);
    assert_eq!(b.w_sum, 0.0);
    assert!(b.start[0].rows.is_empty());
    let mut b2 = Tobit::new(b.cfg.clone()).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        a.step(x, &[Some(*y)], 1.0, 1.0);
        b.step(x, &[Some(*y)], 1.0, 1.0);
        b2.step(x, &[Some(*y)], 1.0, 1.0);
        if i % 7 == 3 {
            // At weight 0 with no clock step: nothing moves at all.
            b2.step(x, &[Some(*y + 5.0)], 0.0, 0.0);
        }
    }
    assert_eq!(a, b2);
    assert_eq!(a.psi, b.psi);
    assert!(a.psi[0].iter().all(|v| v.is_finite()));
}

/// Every weight times 4: the same fit and predictions, the weight's sums
/// times 4.
#[test]
fn a_factor_on_every_weight_moves_no_fit() {
    let rows = stream(2, 1500, 13, Some(0.0), Some(4.0));
    let c = TobitCfg {
        decay: Decay::Halflife(400.0),
        ..cfg(2, Some(0.0), Some(4.0))
    };
    let mut a = Tobit::new(c.clone()).unwrap();
    let mut b = Tobit::new(c).unwrap();
    let mut s = 3u64;
    for (x, y) in &rows {
        let w = 0.5 + lcg(&mut s);
        let pa = a.step(x, &[Some(*y)], 1.0, w);
        let pb = b.step(x, &[Some(*y)], 1.0, 4.0 * w);
        for (u, v) in pa.pred.iter().zip(&pb.pred) {
            assert!((u.is_nan() && v.is_nan()) || (u - v).abs() <= 1e-9 * u.abs().max(1.0));
        }
    }
    assert!((4.0 * a.w_sum - b.w_sum).abs() < 1e-9 * b.w_sum);
}

/// A row whose limits are not ordered has its censored outputs
/// null, its prediction withheld (it has no censored mean), and teaches
/// nothing.
#[test]
fn a_row_with_unordered_limits_teaches_nothing() {
    let c = TobitCfg {
        left: None,
        left_column: true,
        right_column: true,
        ..cfg(1, None, None)
    };
    let mut m = Tobit::new(c).unwrap();
    let rows = stream(1, 300, 17, Some(0.0), Some(3.0));
    for (x, y) in &rows {
        m.step(&[x[0], 0.0, 3.0], &[Some(*y)], 1.0, 1.0);
    }
    let before = m.clone();
    let s = m.step(&[0.1, 2.0, 1.0], &[Some(1.5)], 0.0, 1.0);
    assert!(s.pred[0].is_nan());
    assert_eq!(s.withheld, Reason::OutsideLinkRange);
    let Some(Extra::Tobit { values }) = &s.extra else {
        panic!()
    };
    assert!(values.iter().all(|v| v.is_nan()));
    assert_eq!(m.psi, before.psi);
    assert_eq!(m.w_target, before.w_target);
    assert_eq!(m.w_sum, before.w_sum + 1.0);
}

/// Limits read from columns give the fit fixed limits give, to the bit,
/// and an offset column is the latent mean's shift.
#[test]
fn column_limits_and_an_offset_are_read_from_the_row() {
    let rows = stream(2, 600, 19, Some(0.0), Some(3.0));
    let mut fixed = Tobit::new(cfg(2, Some(0.0), Some(3.0))).unwrap();
    let mut cols = Tobit::new(TobitCfg {
        left: None,
        right: None,
        left_column: true,
        right_column: true,
        ..cfg(2, None, None)
    })
    .unwrap();
    let mut shifted = Tobit::new(TobitCfg {
        offset: true,
        left: Some(10.0),
        right: Some(13.0),
        ..cfg(2, None, None)
    })
    .unwrap();
    for (x, y) in &rows {
        let a = fixed.step(x, &[Some(*y)], 1.0, 1.0);
        let b = cols.step(&[x[0], x[1], 0.0, 3.0], &[Some(*y)], 1.0, 1.0);
        let c = shifted.step(&[x[0], x[1], 10.0], &[Some(*y + 10.0)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
        assert_eq!(bits(&a.extra), bits(&b.extra));
        if a.pred[0].is_finite() {
            assert!(
                (a.pred[0] + 10.0 - c.pred[0]).abs() < 1e-9,
                "{} {}",
                a.pred[0],
                c.pred[0]
            );
        }
    }
}

/// A saved state loads, continues to the bit and re-saves byte for byte,
/// at every stage of its start.
#[test]
fn a_state_continues_to_the_bit() {
    let rows = stream(2, 900, 23, Some(0.0), None);
    let c = TobitCfg {
        decay: Decay::Halflife(300.0),
        ..cfg(2, Some(0.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        if i % 37 == 0 {
            let st = m.state();
            let mut r = Tobit::restore(&st).unwrap();
            assert_eq!(r, m);
            let mut m2 = m.clone();
            for (x2, y2) in rows[i..(i + 10).min(rows.len())].iter() {
                let a = m2.step(x2, &[Some(*y2)], 1.0, 1.0);
                let b = r.step(x2, &[Some(*y2)], 1.0, 1.0);
                assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
            }
            assert_eq!(r, m2);
        }
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
}

/// A state whose vectors are not the settings' shape is refused as
/// damaged, never loaded to panic later.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let rows = stream(1, 100, 29, Some(0.0), None);
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    run(&mut m, &rows);
    let cut = |f: &dyn Fn(&mut Tobit)| {
        let mut b = m.clone();
        f(&mut b);
        let err = Tobit::restore(&b.state()).unwrap_err().to_string();
        assert!(err.contains("damaged"), "{err}");
    };
    cut(&|b| b.psi[0].pop().map(|_| ()).unwrap_or(()));
    cut(&|b| b.gram[0].push(1.0));
    cut(&|b| b.w_target.push(1.0));
    cut(&|b| b.start[0].rows.push(1.0));
    cut(&|b| b.start.push(Start::new()));
    cut(&|b| {
        let p = b.cfg.n_params() - 1;
        b.psi[0][p] = -1.0;
    });
    cut(&|b| b.w_sum = f64::NAN);
}

/// The state stays within its cap at every row, the buffer within its
/// room, and a cap with no room for the first try is refused at `new`.
#[test]
fn the_state_holds_its_cap() {
    let c = TobitCfg {
        max_state_bytes: Some(6_000),
        ..cfg(3, Some(0.0), None)
    };
    let mut m = Tobit::new(c.clone()).unwrap();
    let rows = stream(3, 2000, 31, Some(0.0), None);
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        assert!(m.state_bytes() <= m.cfg.cap(), "{}", m.state_bytes());
        assert!(m.start[0].held(m.cfg.design().width()) <= m.cfg.room_rows());
    }
    let err = Tobit::new(TobitCfg {
        max_state_bytes: Some(1_000),
        ..c
    })
    .unwrap_err();
    assert!(err.contains("the start's buffer needs room"), "{err}");
}

/// The settings' refusals: no limit, both forms of one limit, limits out
/// of order or not finite.
#[test]
fn the_settings_are_checked() {
    let bad = |c: TobitCfg, says: &str| {
        let e = Tobit::new(c).unwrap_err();
        assert!(e.contains(says), "{e}");
    };
    bad(cfg(1, None, None), "it needs a limit");
    bad(cfg(1, Some(2.0), Some(1.0)), "left must be below right");
    bad(cfg(1, Some(f64::NAN), None), "left must be a finite number");
    bad(
        TobitCfg {
            left_column: true,
            ..cfg(1, Some(0.0), None)
        },
        "left and left_column",
    );
    bad(
        TobitCfg {
            n_targets: 0,
            ..cfg(1, Some(0.0), None)
        },
        "at least one target",
    );
}
