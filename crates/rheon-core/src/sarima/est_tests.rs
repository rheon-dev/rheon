//! The estimator: its transforms, its gradient, the start's gate on both
//! sides, and the rules every model keeps (out of sample, zero weights and
//! nulls, saves at every row, a break, the state's bound).

// Index loops over a matrix's rows and columns read plainest as indices.
#![allow(clippy::needless_range_loop)]

use super::est::{self, Buffer, Polys, Rings, Shape};
use super::transform::{constrain, partials, unconstrain};
use super::*;
use crate::model::OnlineModel;
use serde::{Deserialize, Serialize};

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

pub(super) fn params(
    ar: &[f64],
    ma: &[f64],
    sar: &[f64],
    sma: &[f64],
    sigma2: f64,
) -> SarimaParams {
    SarimaParams {
        exog: vec![],
        ar: ar.to_vec(),
        ma: ma.to_vec(),
        seasonal_ar: sar.to_vec(),
        seasonal_ma: sma.to_vec(),
        sigma2,
    }
}

/// `n` values of the model with `truth`'s parameters and `x` its regressors
/// (`n x k`, row-major), after a burn-in: the ARMA part by its two
/// polynomials, integrated, the regressors' part added.
pub(super) fn simulate(
    order: [usize; 3],
    seasonal_order: [usize; 4],
    truth: &SarimaParams,
    x: &[f64],
    n: usize,
    seed: u64,
) -> Vec<f64> {
    let s = seasonal_order[3].max(1);
    let a = poly::polymul(
        &poly::lag_poly(&truth.ar, 1, -1.0),
        &poly::lag_poly(&truth.seasonal_ar, s, -1.0),
    );
    let c = poly::polymul(
        &poly::lag_poly(&truth.ma, 1, 1.0),
        &poly::lag_poly(&truth.seasonal_ma, s, 1.0),
    );
    let mut rng = seed;
    let burn = 500;
    let (mut u, mut e) = (Vec::new(), Vec::new());
    for t in 0..n + burn {
        e.push(truth.sigma2.sqrt() * normal(&mut rng));
        let mut v = 0.0;
        for (i, ai) in a.iter().enumerate().skip(1) {
            if t >= i {
                v -= ai * u[t - i];
            }
        }
        for (j, cj) in c.iter().enumerate() {
            if t >= j {
                v += cj * e[t - j];
            }
        }
        u.push(v);
    }
    let mut y: Vec<f64> = u[burn..].to_vec();
    for _ in 0..seasonal_order[1] {
        for t in s..n {
            y[t] += y[t - s];
        }
    }
    for _ in 0..order[1] {
        for t in 1..n {
            y[t] += y[t - 1];
        }
    }
    let k = truth.exog.len();
    for t in 0..n {
        for m in 0..k {
            y[t] += x[t * k + m] * truth.exog[m];
        }
    }
    y.iter().map(|v| v + 10.0).collect()
}

pub(super) fn estimated(order: [usize; 3], seasonal_order: [usize; 4], k: usize) -> SarimaCfg {
    SarimaCfg {
        n_targets: 1,
        n_features: k,
        order,
        seasonal_order,
        params: vec![],
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: Some(4 << 20),
        decay: crate::Decay::Halflife(f64::INFINITY),
        estimate: Some(SarimaEstimate::default()),
    }
}

/// Each row's prediction, through `step` with unit clock steps and weights.
pub(super) fn run(m: &mut Sarima, ys: &[Option<f64>], x: &[f64], w: &[f64]) -> Vec<f64> {
    let k = m.cfg().n_features;
    let mut out = Step::default();
    let mut preds = Vec::with_capacity(ys.len());
    for (t, y) in ys.iter().enumerate() {
        m.step_into(&x[t * k..(t + 1) * k], &[*y], 1.0, w[t], &mut out);
        preds.push(out.pred[0]);
    }
    preds
}

pub(super) fn some(ys: &[f64]) -> Vec<Option<f64>> {
    ys.iter().map(|v| Some(*v)).collect()
}

/// The first row whose prediction is a number.
pub(super) fn opened(preds: &[f64]) -> Option<usize> {
    preds.iter().position(|v| v.is_finite())
}

#[test]
fn the_transforms_are_statsmodels() {
    // `SARIMAX(order=(3, 0, 2)).transform_params([0.3, -1.2, 0.7, 0.4,
    // -0.9, 1.1])`, statsmodels 0.15.0.
    let (ar, _) = constrain(&[0.3, -1.2, 0.7], true);
    let (ma, _) = constrain(&[0.4, -0.9], false);
    let want_ar = [0.37394485076073986, 0.7300280421874836, -0.5734623443633283];
    let want_ma = [0.12294341221980065, -0.6689647316224496];
    for (a, b) in ar.iter().chain(&ma).zip(want_ar.iter().chain(&want_ma)) {
        assert!((a - b).abs() <= 4.0 * f64::EPSILON, "{a} {b}");
    }
    // Every image stationary by the step-down test, and the inverse.
    let mut rng = 11;
    for n in 1..=5 {
        for _ in 0..50 {
            let u: Vec<f64> = (0..n).map(|_| 1.5 * normal(&mut rng)).collect();
            let (phi, _) = constrain(&u, true);
            assert!(poly::stationary(&phi), "{phi:?}");
            let back = unconstrain(&phi, true).unwrap();
            for (a, b) in u.iter().zip(&back) {
                assert!((a - b).abs() <= 1e-8 * (1.0 + a.abs()), "{u:?} {back:?}");
            }
            // An invertible MA factor is a stationary AR factor of -theta.
            let (theta, _) = constrain(&u, false);
            let neg: Vec<f64> = theta.iter().map(|v| -v).collect();
            assert!(poly::stationary(&neg));
        }
    }
    assert!(unconstrain(&[1.0], true).is_none());
}

#[test]
fn the_jacobian_is_the_transforms_derivative() {
    let u = [0.3, -1.2, 0.7, 2.0];
    for ar in [true, false] {
        let (_, jac) = constrain(&u, ar);
        for m in 0..u.len() {
            let h = 1e-6;
            let (mut up, mut dn) = (u, u);
            up[m] += h;
            dn[m] -= h;
            let (a, _) = constrain(&up, ar);
            let (b, _) = constrain(&dn, ar);
            for i in 0..u.len() {
                let fd = (a[i] - b[i]) / (2.0 * h);
                assert!(
                    (fd - jac[i * 4 + m]).abs() < 1e-8,
                    "{i} {m} {fd} {}",
                    jac[i * 4 + m]
                );
            }
        }
    }
}

fn psi_buffer(missing: bool) -> Buffer {
    let mut rng = 5;
    let mut buf = Buffer::default();
    for t in 0..300 {
        let gap = missing && t % 37 == 5;
        buf.w
            .push_back(if gap { f64::NAN } else { normal(&mut rng) });
        buf.weight
            .push_back(if gap { 0.0 } else { 0.5 + lcg(&mut rng) });
        buf.xw.push_back(normal(&mut rng));
        buf.xw.push_back(if missing && t == 90 {
            f64::NAN
        } else {
            normal(&mut rng)
        });
    }
    buf
}

const PSI_SHAPE: Shape = Shape {
    k: 2,
    p: 1,
    q: 1,
    sp: 1,
    sq: 1,
    s: 4,
    stationary: true,
    invertible: true,
};

const PSI_PAR: [f64; 6] = [0.7, -0.4, 0.5, 0.3, 0.4, -0.5];

/// PLAN 584 M12-9. A null target on a row of weight above 0 learns nothing
/// from it, but the row's features are known: the slot keeps them and its
/// prediction, so the next row predicts through it, as at given parameters
/// and as `SARIMAX` does with `endog` NaN and `exog` known. With a
/// difference and a feature, the start still opens with a null before it,
/// and after the start the row after a null reports a prediction (it was
/// null, with no reason, while a null discarded the row's features).
#[test]
fn a_null_target_keeps_its_rows_features() {
    let (order, seasonal) = ([1, 1, 0], [0, 0, 1, 4]);
    let mut truth = params(&[0.4], &[], &[], &[-0.4], 0.7);
    truth.exog = vec![1.5];
    let n = 600;
    let mut rng = 8;
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let ys = simulate(order, seasonal, &truth, &x, n, 21);
    let nulls = [20, 450];
    let mut m = Sarima::new(estimated(order, seasonal, 1)).unwrap();
    let mut out = Step::default();
    let mut preds = Vec::new();
    for t in 0..n {
        let y = (!nulls.contains(&t)).then_some(ys[t]);
        m.step_into(&x[t..t + 1], &[y], 1.0, 1.0, &mut out);
        preds.push(out.pred[0]);
    }
    let open = opened(&preds).expect("the start opened");
    assert!(open < 450, "opened at {open}");
    for t in 451..456 {
        assert!(preds[t].is_finite(), "row {t} after the null at 450");
    }
}

/// The start's gradient is exact: the conditional sum of squares'
/// gradient, `-2 sum w e psi`, against its central difference, at a
/// seasonal spec with regressors, missing slots and a regressor not known.
#[test]
fn the_starts_gradient_is_the_sum_of_squares_gradient() {
    let buf = psi_buffer(true);
    let g = est::run(&PSI_SHAPE, &buf, &PSI_PAR, true).g;
    for i in 0..6 {
        let h = 1e-6;
        let (mut up, mut dn) = (PSI_PAR, PSI_PAR);
        up[i] += h;
        dn[i] -= h;
        let s_up = est::run(&PSI_SHAPE, &buf, &up, false).s;
        let s_dn = est::run(&PSI_SHAPE, &buf, &dn, false).s;
        let fd = (s_up - s_dn) / (2.0 * h);
        let exact = -2.0 * g[i];
        assert!(
            (fd - exact).abs() <= 1e-6 * (1.0 + exact.abs()),
            "{i}: {fd} {exact}"
        );
    }
}

/// With no slot missing, the filtered signals the per-row step reads give
/// the same `psi` as the exact derivatives: they are the conditional sum of
/// squares' derivatives at fixed parameters.
#[test]
fn the_signals_are_the_exact_psi_with_no_slot_missing() {
    let buf = psi_buffer(false);
    let pol = Polys::new(&PSI_SHAPE, &PSI_PAR);
    let mut rings = Rings::new(&PSI_SHAPE);
    let (mut xf, mut psi) = (Vec::new(), Vec::new());
    let (mut g, mut s) = (vec![0.0; 6], 0.0);
    for t in 0..buf.w.len() {
        let x: Vec<f64> = buf.xw.range(2 * t..2 * t + 2).copied().collect();
        let x = &x[..];
        if let Some(e) = rings
            .pass(&PSI_SHAPE, &pol, Some(buf.w[t]), Some(x), &mut xf, &mut psi)
            .e
        {
            s += buf.weight[t] * e * e;
            for i in 0..6 {
                g[i] += buf.weight[t] * e * psi[i];
            }
        }
    }
    let exact = est::run(&PSI_SHAPE, &buf, &PSI_PAR, true);
    assert_eq!(s.to_bits(), exact.s.to_bits());
    for i in 0..6 {
        assert!(
            (g[i] - exact.g[i]).abs() <= 1e-10 * (1.0 + g[i].abs()),
            "{i}: {} {}",
            g[i],
            exact.g[i]
        );
    }
}

/// PLAN 584 B2 (rule 9). With slots missing, the regressors' signals are
/// still the exact derivative: an unobserved slot keeps `-dẑ_t / d beta`
/// in place of its regressors, so a regressor coefficient's `psi` is the
/// exact one (the ARMA coefficients' leave out what a filled `z_t` owes
/// them, which needs a derivative ring a parameter).
#[test]
fn the_regressors_signals_are_exact_with_slots_missing() {
    let buf = psi_buffer(true);
    let pol = Polys::new(&PSI_SHAPE, &PSI_PAR);
    let mut rings = Rings::new(&PSI_SHAPE);
    let (mut xf, mut psi) = (Vec::new(), Vec::new());
    let mut g = [0.0; 2];
    let mut x = Vec::new();
    buf.walk(2, |ev| {
        let est::Ev::Slot(w, wt, xw) = ev else {
            unreachable!("no break in the buffer")
        };
        x.clear();
        x.extend(xw.unwrap_or(&[]).iter().copied());
        let xw = xw.map(|_| &x[..]);
        if let Some(e) = rings.pass(&PSI_SHAPE, &pol, w, xw, &mut xf, &mut psi).e {
            for i in 0..2 {
                g[i] += wt * e * psi[i];
            }
        }
    });
    let exact = est::run(&PSI_SHAPE, &buf, &PSI_PAR, true);
    for i in 0..2 {
        assert!(
            (g[i] - exact.g[i]).abs() <= 1e-10 * (1.0 + g[i].abs()),
            "{i}: {} {}",
            g[i],
            exact.g[i]
        );
    }
}

/// Both sides of the gate: below the structural minimum nothing is
/// fitted; past it, on a series its spec identifies, a start is accepted,
/// its parameters near the truth, and every row from the next one
/// predicts.
#[test]
fn the_gate_opens_on_an_identified_start() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let n = 1500;
    let ys = simulate(order, seasonal, &truth, &[], n, 3);
    let c = estimated(order, seasonal, 0);
    assert_eq!(c.structural_minimum(), 3.0);
    let mut m = Sarima::new(c).unwrap();
    let w = vec![1.0; n];
    let preds = run(&mut m, &some(&ys[..6]), &[], &w);
    assert!(preds.iter().all(|v| v.is_nan()));
    // The first four rows fill the seasonal difference; the next two are
    // buffered, Kish's count 2, under the minimum of 3.
    assert_eq!(m.wait(0), Some(SarimaWait::Buffering));
    assert_eq!(m.buffered_kish(0), Some(2.0));
    let rest = run(&mut m, &some(&ys[6..]), &[], &w[6..]);
    let open = opened(&rest).expect("the start was never accepted") + 6;
    assert_eq!(m.wait(0), None);
    assert!(rest[open - 6..].iter().all(|v| v.is_finite()));
    // Opened once the standard errors came under the bound: well after the
    // structural minimum and well before the end.
    assert!((60..800).contains(&open), "opened at row {open}");
    let fit = m.params(0).unwrap();
    for (got, want) in [
        (fit.ar[0], 0.6),
        (fit.seasonal_ma[0], -0.5),
        (fit.sigma2, 1.0),
    ] {
        assert!((got - want).abs() < 0.12, "{fit:?}");
    }
    // The buffer is gone, and the state is the run's.
    assert_eq!(m.bytes(), Sarima::state_bytes(m.cfg()));
}

/// `max_se` on both sides, on the series the gate opens on above: at the
/// default the start is accepted; tightened to 0.02, past the standard
/// error 1,500 rows can give (about `1 / sqrt(1500)`, 0.026, for `sigma2`'s
/// relative one and more for the coefficients'), it is withheld and says
/// why; loosened to 0.3 it opens earlier. The bound reads `sigma2`'s
/// coefficients' standard errors as they are (not `sigma2`'s, which no
/// prediction reads), so the same series in other units (times 1,024, exact
/// in binary) opens at the same row.
#[test]
fn max_se_is_the_gate_on_both_sides() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let n = 1500;
    let ys = simulate(order, seasonal, &truth, &[], n, 3);
    let w = vec![1.0; n];
    let at = |bound: f64, scale: f64| {
        let c = SarimaCfg {
            decay: crate::Decay::Halflife(f64::INFINITY),
            estimate: Some(SarimaEstimate {
                max_se: bound,
                ..SarimaEstimate::default()
            }),
            ..estimated(order, seasonal, 0)
        };
        let mut m = Sarima::new(c).unwrap();
        let ys: Vec<f64> = ys.iter().map(|v| v * scale).collect();
        let preds = run(&mut m, &some(&ys), &[], &w);
        (opened(&preds), m.wait(0), m.params(0))
    };
    let (open, wait, fit) = at(SarimaEstimate::MAX_SE, 1.0);
    let open = open.expect("accepted at the default bound");
    assert_eq!(wait, None);
    assert!((fit.unwrap().ar[0] - 0.6).abs() < 0.12);
    let (tight, wait, fit) = at(0.02, 1.0);
    assert_eq!(tight, None);
    assert_eq!(wait, Some(SarimaWait::NotIdentified));
    assert_eq!(
        wait.unwrap().name(),
        "start not identified: standard errors past the bound, or a factor pair the rows \
         do not support"
    );
    assert!(fit.is_none());
    let (loose, wait, _) = at(0.3, 1.0);
    assert_eq!(wait, None);
    assert!(loose.unwrap() < open, "{loose:?} against {open}");
    let (scaled, wait, fit) = at(SarimaEstimate::MAX_SE, 1024.0);
    assert_eq!((scaled, wait), (Some(open), None));
    assert!((fit.unwrap().sigma2 / (1024.0 * 1024.0) - 1.0).abs() < 0.12);
}

/// A bound that is not finite and above 0 is refused, naming it.
#[test]
fn max_se_must_be_finite_and_above_zero() {
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let c = SarimaCfg {
            decay: crate::Decay::Halflife(f64::INFINITY),
            estimate: Some(SarimaEstimate {
                max_se: bad,
                ..SarimaEstimate::default()
            }),
            ..estimated([1, 0, 0], [0, 0, 0, 0], 0)
        };
        let e = Sarima::new(c).unwrap_err();
        assert!(e.contains("max_se must be finite and above 0"), "{e}");
    }
}

/// With regressors: their coefficients estimated beside the polynomials'.
#[test]
fn regressors_are_estimated_with_the_polynomials() {
    let order = [1, 1, 0];
    let seasonal = [0, 0, 0, 0];
    let mut truth = params(&[0.5], &[], &[], &[], 0.5);
    truth.exog = vec![2.0, -1.0];
    let n = 2000;
    let mut rng = 77;
    let x: Vec<f64> = (0..2 * n).map(|_| normal(&mut rng)).collect();
    let ys = simulate(order, seasonal, &truth, &x, n, 9);
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let preds = run(&mut m, &some(&ys), &x, &vec![1.0; n]);
    assert!(opened(&preds).is_some());
    let fit = m.params(0).unwrap();
    assert!((fit.exog[0] - 2.0).abs() < 0.1, "{fit:?}");
    assert!((fit.exog[1] + 1.0).abs() < 0.1, "{fit:?}");
    assert!((fit.ar[0] - 0.5).abs() < 0.1, "{fit:?}");
}

/// The withheld side, each with its reason. Two regressors that are the
/// same column: the likelihood is flat along `beta_1 + beta_2` held, its
/// information singular, so the standard errors are past the bound at any
/// length.
fn flat(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut truth = params(&[0.5], &[], &[], &[], 1.0);
    truth.exog = vec![1.0, 1.0];
    let mut rng = 31;
    let mut x = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let v = normal(&mut rng);
        x.extend([v, v]);
    }
    (simulate([1, 0, 0], [0, 0, 0, 0], &truth, &x, n, 6), x)
}

#[test]
fn a_flat_likelihood_is_not_identified() {
    let (order, seasonal, n) = ([1, 0, 0], [0, 0, 0, 0], 1500);
    let (ys, x) = flat(n);
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let preds = run(&mut m, &some(&ys), &x, &vec![1.0; n]);
    assert!(preds.iter().all(|v| v.is_nan()));
    assert_eq!(m.wait(0), Some(SarimaWait::NotIdentified));
    assert!(m.params(0).is_none());
}

/// Two regressors, `x_1` standard normal and `x_2 = rho x_1 + sqrt(1 -
/// rho^2) u` with `u` independent, so `rho` is their correlation, both
/// coefficients 1 under an ARIMA(1,1,0) of `phi = 0.5` (differenced, so
/// the simulation's level is no constant `trend="n"` lacks).
fn pair(rho: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut truth = params(&[0.5], &[], &[], &[], 1.0);
    truth.exog = vec![1.0, 1.0];
    let mut rng = 47;
    let mut x = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let (a, u) = (normal(&mut rng), normal(&mut rng));
        x.extend([a, rho * a + (1.0 - rho * rho).sqrt() * u]);
    }
    (simulate([1, 1, 0], [0, 0, 0, 0], &truth, &x, n, 12), x)
}

/// The regressors' standardized standard errors are a gate of their own.
/// Two near-identical regressors (correlation 0.99995, `1 - rho^2` about
/// `1e-4`) leave the polynomial and `sigma2` identified, so the ARMA part
/// alone would pass, but not the split between the two coefficients: when
/// measured, from Kish's count 365 on `phi`'s standard error (0.044) and
/// `sigma2`'s relative one (0.083) were under the default 0.1, while each
/// regressor's standardized one was 3.7 there and still 2.1 at the last
/// fit, 1,233, so the start is withheld through the whole stream. The same
/// series with the first regressor alone, which carries the two
/// coefficients' sum, is accepted (at row 211 when measured): what withholds
/// the pair is its split.
#[test]
fn near_identical_regressors_are_not_identified() {
    let (order, seasonal, n) = ([1, 1, 0], [0, 0, 0, 0], 1500);
    let (ys, x) = pair(0.99995, n);
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let preds = run(&mut m, &some(&ys), &x, &vec![1.0; n]);
    assert_eq!(opened(&preds), None);
    assert_eq!(m.wait(0), Some(SarimaWait::NotIdentified));
    assert!(m.params(0).is_none());
    let x1: Vec<f64> = x.iter().step_by(2).copied().collect();
    let mut one = Sarima::new(estimated(order, seasonal, 1)).unwrap();
    let preds = run(&mut one, &some(&ys), &x1, &vec![1.0; n]);
    let open = opened(&preds).expect("one of the pair is identified");
    assert!(open < 300, "opened at row {open}");
    let fit = one.params(0).unwrap();
    assert!((fit.exog[0] - 2.0).abs() < 0.1, "{fit:?}");
    assert!((fit.ar[0] - 0.5).abs() < 0.1, "{fit:?}");
}

/// The other side: a pair correlated 0.5, well separated, is accepted at
/// the default bound, each coefficient near its own truth (when measured,
/// at row 366, the regressors' standardized standard errors 0.044 there
/// and `sigma2`'s relative one, 0.083, the last to come under 0.1).
#[test]
fn a_well_separated_regressor_pair_is_accepted() {
    let (order, seasonal, n) = ([1, 1, 0], [0, 0, 0, 0], 1500);
    let (ys, x) = pair(0.5, n);
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let preds = run(&mut m, &some(&ys), &x, &vec![1.0; n]);
    let open = opened(&preds).expect("a well-separated pair is identified");
    assert!(open < 600, "opened at row {open}");
    assert_eq!(m.wait(0), None);
    let fit = m.params(0).unwrap();
    for (got, want) in [(fit.exog[0], 1.0), (fit.exog[1], 1.0), (fit.ar[0], 0.5)] {
        assert!((got - want).abs() < 0.1, "{fit:?}");
    }
}

/// A series that alternates in sign, with a little noise, is an AR(1)
/// with `phi` a hair above -1: the fit runs to the stationarity bound.
#[test]
fn a_fit_on_the_stationarity_bound_is_withheld() {
    let (order, seasonal) = ([1, 0, 0], [0, 0, 0, 0]);
    let mut rng = 4;
    let ys: Vec<f64> = (0..600)
        .map(|t| if t % 2 == 0 { 5.0 } else { -5.0 } + 0.01 * normal(&mut rng))
        .collect();
    let mut m = Sarima::new(estimated(order, seasonal, 0)).unwrap();
    let preds = run(&mut m, &some(&ys), &[], &vec![1.0; ys.len()]);
    assert!(preds.iter().all(|v| v.is_nan()));
    assert_eq!(m.wait(0), Some(SarimaWait::OnBound));
    // Held to no bound, the same rows never name one.
    let mut free = Sarima::new(SarimaCfg {
        decay: crate::Decay::Halflife(f64::INFINITY),
        estimate: Some(SarimaEstimate {
            enforce_stationarity: false,
            ..SarimaEstimate::default()
        }),
        ..estimated(order, seasonal, 0)
    })
    .unwrap();
    let mut out = Step::default();
    for y in &ys {
        free.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
        assert_ne!(free.wait(0), Some(SarimaWait::OnBound));
    }
}

/// A buffer whose likelihood has no finite value (every differenced value
/// 0, so the residuals' mean square is 0) never converges, and says so.
#[test]
fn a_fit_with_no_finite_likelihood_has_not_converged() {
    let mut m = Sarima::new(estimated([1, 1, 0], [0, 0, 0, 0], 0)).unwrap();
    let ys = vec![Some(3.0); 50];
    run(&mut m, &ys, &[], &[1.0; 50]);
    assert_eq!(m.wait(0), Some(SarimaWait::NotConverged));
    let shape = m.cfg().shape().unwrap();
    let buf = &m.est[0].buf;
    assert!(matches!(
        est::fit(&shape, buf, est::MAX_SE, 1),
        Err(SarimaWait::NotConverged)
    ));
}

/// A target the features give exactly, `y = 2 x_1 - x_2` with no noise,
/// has innovations of variance 0, where the likelihood has no maximum: the
/// start is withheld on every row, by the fit's own condition (it does not
/// converge, or `sigma2` is not above its standard error), and the fits it
/// tries grow with the log of the rows, never one a row (when measured: not
/// converged, 12 fits in 600 rows). With noise of standard deviation
/// `1e-3`, small but above 0, the same series opens at the default bound
/// (row 210 when measured), its coefficients the truth: both sides.
#[test]
fn innovations_of_variance_zero_are_withheld_and_a_little_noise_opens() {
    let (order, seasonal, n) = ([1, 0, 0], [0, 0, 0, 0], 600);
    let mut rng = 23;
    let x: Vec<f64> = (0..2 * n).map(|_| normal(&mut rng)).collect();
    let line: Vec<f64> = (0..n).map(|t| 2.0 * x[2 * t] - x[2 * t + 1]).collect();
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let mut tries = 0;
    let mut next = m.est[0].next_try;
    let mut out = Step::default();
    for t in 0..n {
        m.step_into(&x[2 * t..2 * t + 2], &[Some(line[t])], 1.0, 1.0, &mut out);
        assert!(out.pred[0].is_nan(), "row {t} predicted");
        if m.est[0].next_try != next {
            tries += 1;
            next = m.est[0].next_try;
        }
    }
    let wait = m.wait(0).unwrap();
    assert!(
        matches!(wait, SarimaWait::NotConverged | SarimaWait::NotIdentified),
        "{wait:?}"
    );
    // A fit each time Kish's count grows by half: about log_1.5(600 / 4).
    assert!(tries <= 16, "{tries} fits in {n} rows");
    let noisy: Vec<f64> = line.iter().map(|v| v + 1e-3 * normal(&mut rng)).collect();
    let mut m = Sarima::new(estimated(order, seasonal, 2)).unwrap();
    let preds = run(&mut m, &some(&noisy), &x, &vec![1.0; n]);
    let open = opened(&preds).expect("a little noise opens the start");
    assert_eq!(m.wait(0), None);
    let fit = m.params(0).unwrap();
    assert!(
        (fit.exog[0] - 2.0).abs() < 1e-3 && (fit.exog[1] + 1.0).abs() < 1e-3,
        "{fit:?}"
    );
    assert!(open < 400, "opened at row {open}");
}

/// A retry waits for Kish's count to grow by the stated factor: the fits
/// a long wait costs grow with the log of its length.
#[test]
fn a_withheld_start_is_tried_again_as_its_count_grows() {
    let (ys, x) = flat(1000);
    let mut m = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 2)).unwrap();
    let mut out = Step::default();
    let mut tries = Vec::new();
    let mut last = 0.0;
    for (t, y) in ys.iter().enumerate() {
        m.step_into(&x[2 * t..2 * t + 2], &[Some(*y)], 1.0, 1.0, &mut out);
        let next = m.est[0].next_try;
        if next != last {
            tries.push(next / est::RETRY_GROWTH);
            last = next;
        }
    }
    assert!(tries[0] > m.cfg().structural_minimum());
    for pair in tries.windows(2) {
        assert!(pair[1] >= pair[0] * est::RETRY_GROWTH, "{tries:?}");
    }
    // From the minimum's first try at 5 to 1,000 rows: log_1.5(1000 / 5)
    // is 13.1, so 14 tries at most.
    assert!(tries.len() <= 14, "{tries:?}");
}

/// Hard rule 2: changing row `t`'s value moves no prediction up to and
/// including row `t`, before the start and after it.
#[test]
fn predictions_are_out_of_sample() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let ys = simulate(order, seasonal, &truth, &[], 900, 3);
    let c = estimated(order, seasonal, 0);
    let base = run(
        &mut Sarima::new(c.clone()).unwrap(),
        &some(&ys),
        &[],
        &[1.0; 900],
    );
    let open = opened(&base).unwrap();
    for t in [40, open - 1, open, open + 50] {
        let mut moved = ys.clone();
        moved[t] += 100.0;
        let got = run(
            &mut Sarima::new(c.clone()).unwrap(),
            &some(&moved),
            &[],
            &[1.0; 900],
        );
        for i in 0..=t {
            assert_eq!(
                got[i].to_bits(),
                base[i].to_bits(),
                "row {i} moved by row {t}"
            );
        }
    }
}

/// Hard rule 9: a row of weight 0 and a null target are the same missing
/// slot, kept in its place; a zero-weight first row learns nothing.
#[test]
fn a_zero_weight_and_a_null_are_the_same_missing_slot() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let n = 900;
    let ys = simulate(order, seasonal, &truth, &[], n, 8);
    let gone = |t: usize| t == 0 || t % 13 == 7 || (300..320).contains(&t);
    let w: Vec<f64> = (0..n).map(|t| if gone(t) { 0.0 } else { 1.0 }).collect();
    let nulls: Vec<Option<f64>> = (0..n).map(|t| (!gone(t)).then_some(ys[t])).collect();
    let c = estimated(order, seasonal, 0);
    let mut a = Sarima::new(c.clone()).unwrap();
    let mut b = Sarima::new(c).unwrap();
    let pa = run(&mut a, &some(&ys), &[], &w);
    let pb = run(&mut b, &nulls, &[], &[1.0; 900]);
    assert!(opened(&pa).is_some());
    for (x, y) in pa.iter().zip(&pb) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert_eq!(a.params(0), b.params(0));
    // Every slot is kept: the zero-weight slots are in the count of slots
    // the estimator saw, so the seasonal positions after them stay put.
    let mut first = Sarima::new(estimated(order, seasonal, 0)).unwrap();
    let mut out = Step::default();
    first.step_into(&[], &[Some(5.0)], 1.0, 0.0, &mut out);
    assert_eq!(out.n_eff, 0.0);
    assert_eq!(first.n_eff(), 0.0);
    assert!(first.series[0].seen.iter().all(|s| !s));
}

/// Chunk invariance (hard rule 3) at the model: a save and a load at every
/// row, through the buffer, the start and the steps after it, continues to
/// the bit.
#[test]
fn a_save_at_every_row_continues_to_the_bit() {
    let order = [1, 1, 0];
    let seasonal = [0, 0, 1, 4];
    let mut truth = params(&[0.4], &[], &[], &[-0.4], 0.7);
    truth.exog = vec![1.5];
    let n = 700;
    let mut rng = 2;
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let ys = simulate(order, seasonal, &truth, &x, n, 12);
    let c = estimated(order, seasonal, 1);
    let mut whole = Sarima::new(c.clone()).unwrap();
    let mut saved = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let mut opened_at = None;
    for t in 0..n {
        let w = if t % 17 == 3 {
            0.0
        } else {
            1.0 + (t % 3) as f64
        };
        let y = (t % 29 != 11).then_some(ys[t]);
        let d = if t % 41 == 40 { 3.0 } else { 1.0 };
        whole.step_into(&x[t..t + 1], &[y], d, w, &mut out);
        let a = out.pred[0];
        let bytes = rmp_serde::to_vec_named(&saved.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        saved = Sarima::restore(&state).unwrap();
        saved.step_into(&x[t..t + 1], &[y], d, w, &mut out);
        assert_eq!(a.to_bits(), out.pred[0].to_bits(), "row {t}");
        if a.is_finite() && opened_at.is_none() {
            opened_at = Some(t);
        }
    }
    assert!(opened_at.is_some(), "the start never opened");
    assert_eq!(whole, saved);
}

/// The state reads back from JSON as it was, at every row, before the
/// start and after it, through [`crate::tagged`]: its NaNs (a slot not
/// observed in the buffer, a regressor the clock skipped, a ring's value
/// with no prediction) are written as `"nan"` or `"-nan"`, which JSON has a
/// literal for, not as `null`.
#[test]
fn the_state_reads_back_from_json_at_every_row() {
    let (order, seasonal) = ([1, 1, 0], [0, 0, 1, 4]);
    let mut truth = params(&[0.4], &[], &[], &[-0.4], 0.7);
    truth.exog = vec![1.5];
    let n = 400;
    let mut rng = 5;
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let ys = simulate(order, seasonal, &truth, &x, n, 13);
    let c = SarimaCfg {
        decay: crate::Decay::Halflife(f64::INFINITY),
        estimate: Some(SarimaEstimate {
            max_se: 0.3,
            ..SarimaEstimate::default()
        }),
        ..estimated(order, seasonal, 1)
    };
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let (mut nans, mut opened) = (0, false);
    for t in 0..n {
        let w = if t % 17 == 3 { 0.0 } else { 1.0 };
        let y = (t % 29 != 11).then_some(ys[t]);
        let d = if t % 41 == 40 { 3.0 } else { 1.0 };
        m.step_into(&x[t..t + 1], &[y], d, w, &mut out);
        opened |= out.pred[0].is_finite();
        let state = m.state();
        let mut text = Vec::new();
        state
            .serialize(crate::tagged::Ser(&mut serde_json::Serializer::new(
                &mut text,
            )))
            .unwrap();
        let text = String::from_utf8(text).unwrap();
        nans += text.matches("\"nan\"").count() + text.matches("\"-nan\"").count();
        let mut de = serde_json::Deserializer::from_str(&text);
        let back = State::deserialize(crate::tagged::De(&mut de))
            .unwrap_or_else(|e| panic!("row {t}: {e}"));
        assert_eq!(
            rmp_serde::to_vec_named(&back).unwrap(),
            rmp_serde::to_vec_named(&state).unwrap(),
            "row {t}"
        );
    }
    assert!(opened, "the start never opened");
    assert!(nans > 0, "no NaN was written, so the test held nothing");
}

/// PLAN 584 M12-2. A break keeps the fitted parameters (they describe the
/// process, not the adjacency): only the differencing's ring and the
/// recursion's rings start again, the rings at zero, and once the
/// differencing has its `d + sD` slots back the kept fit predicts. The
/// weights are kept. A target still buffering keeps its buffer, the break
/// marked in it.
#[test]
fn a_break_keeps_the_fit() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let ys = simulate(order, seasonal, &truth, &[], 1200, 3);
    let mut m = Sarima::new(estimated(order, seasonal, 0)).unwrap();
    run(&mut m, &some(&ys), &[], &[1.0; 1200]);
    let fit = m.params(0).expect("started");
    let weight = m.series[0].weight;
    m.clear_lags();
    assert_eq!(m.wait(0), None);
    assert_eq!(m.params(0), Some(fit));
    assert_eq!(m.series[0].weight, weight);
    let after = run(&mut m, &some(&ys[..300]), &[], &[1.0; 300]);
    assert!(
        after[..4].iter().all(|v| v.is_nan()),
        "the differencing refills"
    );
    assert!(
        after[4..].iter().all(|v| v.is_finite()),
        "then the kept fit predicts"
    );

    // Buffering: the buffer is kept and the break is an entry of it.
    let mut b = Sarima::new(estimated(order, seasonal, 0)).unwrap();
    run(&mut b, &some(&ys[..30]), &[], &[1.0; 30]);
    let held = b.est[0].buf.len();
    assert!(held > 0 && b.wait(0).is_some());
    b.clear_lags();
    assert_eq!(b.est[0].buf.len(), held + 1);
    assert_eq!(b.est[0].buf.weight.back(), Some(&f64::NEG_INFINITY));
    b.clear_lags();
    assert_eq!(b.est[0].buf.len(), held + 1, "one break marks two");
}

/// PLAN 584 M12-3. The buffer is held under `max_state_bytes` as a window of
/// its newest slots: at its share of the cap the oldest entry goes as each
/// new one comes, nothing is refused and no run is stopped, and the fit is
/// tried again each time half the window has turned over. A start its
/// buffer never identifies withholds, naming why; with Kish's count of the
/// window below the structural minimum it reads `AtCap`.
#[test]
fn the_buffer_is_a_window_under_the_cap() {
    let c = estimated([1, 0, 0], [0, 0, 0, 0], 2);
    let fixed = Sarima::state_bytes(&c);
    let slot = Sarima::buffer_bytes(&c);
    assert_eq!(slot, 36);
    let (ys, x) = flat(400);
    let cap = fixed + 100 * slot;
    let mut m = Sarima::new(SarimaCfg {
        max_state_bytes: Some(cap),
        ..c.clone()
    })
    .unwrap();
    assert_eq!(m.cfg().buffer_slots(), 100);
    let mut out = Step::default();
    for t in 0..400 {
        m.step_into(&x[2 * t..2 * t + 2], &[Some(ys[t])], 1.0, 1.0, &mut out);
        assert!(m.bytes() <= cap);
        assert!(m.take_state_warning().is_none());
        assert!(m.state_over_cap().is_none());
    }
    assert_eq!(m.est[0].buf.len(), 100);
    assert_eq!(m.wait(0), Some(SarimaWait::NotIdentified));
    let file = rmp_serde::to_vec_named(&m.state()).unwrap().len() as u64;
    assert!(file <= m.bytes(), "{file} > {}", m.bytes());

    // A window whose slots are mostly not observed holds a Kish's count
    // under the minimum: it says so.
    let mut sparse = Sarima::new(SarimaCfg {
        max_state_bytes: Some(cap),
        ..c.clone()
    })
    .unwrap();
    for t in 0..400 {
        let y = (t % 40 == 0).then_some(ys[t]);
        sparse.step_into(&x[2 * t..2 * t + 2], &[y], 1.0, 1.0, &mut out);
    }
    assert_eq!(sparse.wait(0), Some(SarimaWait::AtCap));

    // A cap too small to buffer a start is refused when the model is built.
    let tiny = SarimaCfg {
        max_state_bytes: Some(fixed + 4 * slot),
        ..c
    };
    assert!(
        Sarima::new(tiny)
            .unwrap_err()
            .contains("buffered slots a target")
    );
}

/// PLAN 584 M12-3. A clock that skips slots costs one buffer entry a run,
/// not one a slot: a run of unobserved slots with no regressor known is
/// held as its length, and the likelihood reads it as that many slots.
#[test]
fn a_run_of_skipped_slots_is_one_entry() {
    let order = [1, 0, 0];
    let truth = params(&[0.6], &[], &[], &[], 1.0);
    let ys = simulate(order, [0, 0, 0, 0], &truth, &[], 60, 4);
    let mut m = Sarima::new(estimated(order, [0, 0, 0, 0], 0)).unwrap();
    let mut out = Step::default();
    m.step_into(&[], &[Some(ys[0])], 1.0, 1.0, &mut out);
    m.step_into(&[], &[Some(ys[1])], 500.0, 1.0, &mut out);
    // The first slot, a run of 499, the row's own.
    assert_eq!(m.est[0].buf.len(), 3);
    assert_eq!(m.est[0].buf.weight[1], -499.0);
    // A run's count is exact to `2^53`, where subtracting 1 stops moving
    // it; one past what a count holds is no run a stream wrote, and walked
    // `0..usize::MAX` slots at the next try (review 2026-12-05, IMP-12).
    let top = 9_007_199_254_740_992.0;
    assert_eq!(-top - 1.0, -top);
    for (run, loads) in [
        (-top, true),
        (-2.0 * top, false),
        (-1e30, false),
        (-1.5, false),
    ] {
        let mut crafted = m.clone();
        crafted.est[0].buf.weight[1] = run;
        assert_eq!(Sarima::restore(&crafted.state()).is_ok(), loads, "{run}");
    }
}

/// The state's size, as the docs state it: per target the run, `9 (n + 2 +
/// n^2 + L (6 + 2k))` bytes with `L = max(p + sP, q + sQ, 1)`, linear in
/// the season where the filter's is quadratic, and the file within it.
#[test]
fn the_state_after_the_start_is_linear_in_the_season() {
    let at = |s: usize| {
        Sarima::state_bytes(&SarimaCfg {
            n_targets: 1,
            ..estimated([1, 1, 1], [1, 1, 1, s], 0)
        })
    };
    let (a, b, c) = (at(24), at(48), at(96));
    assert_eq!(c - b, 2 * (b - a), "{a} {b} {c}");
    let shape = estimated([1, 1, 1], [1, 1, 1, 168], 0).shape().unwrap();
    assert_eq!(shape.lags(), 169);
    assert_eq!(est::Run::len(&shape), 4 + 2 + 16 + 169 * 6);
    // A running state's file is within its bound.
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let ys = simulate(order, seasonal, &truth, &[], 1200, 3);
    let mut m = Sarima::new(estimated(order, seasonal, 0)).unwrap();
    run(&mut m, &some(&ys), &[], &[1.0; 1200]);
    assert!(m.params(0).is_some());
    let file = rmp_serde::to_vec_named(&m.state()).unwrap().len() as u64;
    assert!(file <= Sarima::state_bytes(m.cfg()), "{file}");
    assert!(
        4 * file > Sarima::state_bytes(m.cfg()),
        "the bound is loose: {file}"
    );
}

/// The partial autocorrelations the bound test reads are the transform's.
#[test]
fn the_bound_reads_the_partial_autocorrelations() {
    let shape = Shape {
        k: 0,
        p: 2,
        q: 1,
        sp: 0,
        sq: 0,
        s: 0,
        stationary: true,
        invertible: true,
    };
    assert!(!shape.on_bound(&[0.5, -2.0, 1.0]));
    // |r| = 1 - 1e-3 at u = r / sqrt(1 - r^2) = 22.33...
    assert!(shape.on_bound(&[0.5, 23.0, 1.0]));
    assert!(shape.on_bound(&[0.5, 1.0, -23.0]));
    let r: Vec<f64> = partials(&[22.0]).collect();
    assert!(r[0] < 1.0 - est::BOUND_MARGIN);
    let off = Shape {
        invertible: false,
        ..shape
    };
    assert!(!off.on_bound(&[0.5, 1.0, -23.0]));
}

/// `min_weight` reads the target's own weight, on top of the gate.
#[test]
fn min_weight_is_on_top_of_the_gate() {
    let order = [1, 0, 0];
    let seasonal = [0, 1, 1, 4];
    let truth = params(&[0.6], &[], &[], &[-0.5], 1.0);
    let ys = simulate(order, seasonal, &truth, &[], 1200, 3);
    let c = estimated(order, seasonal, 0);
    let free = run(
        &mut Sarima::new(c.clone()).unwrap(),
        &some(&ys),
        &[],
        &[1.0; 1200],
    );
    let open = opened(&free).unwrap();
    let floor = (open + 100) as f64;
    let gated = run(
        &mut Sarima::new(SarimaCfg {
            min_weight: floor,
            ..c
        })
        .unwrap(),
        &some(&ys),
        &[],
        &[1.0; 1200],
    );
    let first = opened(&gated).unwrap();
    // The target's weight counts the rows that observed it before this one.
    assert_eq!(first, open + 100);
    for t in first..1200 {
        assert_eq!(gated[t].to_bits(), free[t].to_bits());
    }
}

/// PLAN 584 M12-4. The gate holds what the prediction reads: an
/// ARIMA(0,1,0) has no coefficient, predicts `y_{t-1}`, and opens past the
/// structural minimum (it waited about 200 rows for `sigma2`'s relative
/// standard error, `sqrt((kurt - 1) / n)`, a row count under another name).
/// And one wild value in the buffer no longer holds a start for good.
#[test]
fn the_gate_reads_only_the_coefficients() {
    let truth = params(&[], &[], &[], &[], 1.0);
    let ys = simulate([0, 1, 0], [0, 0, 0, 0], &truth, &[], 300, 12);
    let mut m = Sarima::new(estimated([0, 1, 0], [0, 0, 0, 0], 0)).unwrap();
    let preds = run(&mut m, &some(&ys), &[], &[1.0; 300]);
    let open = opened(&preds).expect("opened");
    assert!(open < 10, "opened at {open}");
    // AR(1) with one innovation of 50 sigma among the buffered rows.
    let truth = params(&[0.6], &[], &[], &[], 1.0);
    let mut ys = simulate([1, 0, 0], [0, 0, 0, 0], &truth, &[], 3000, 13);
    ys[30] += 50.0;
    let mut m = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 0)).unwrap();
    let preds = run(&mut m, &some(&ys), &[], &[1.0; 3000]);
    assert!(
        opened(&preds).is_some_and(|t| t < 1000),
        "{:?}",
        opened(&preds)
    );
}

/// PLAN 584 M12-6. White noise under `order=(1,0,1)` is a cancelling pair:
/// the fit lands on a random point of the ridge `phi = -theta`, and where
/// it lands near the unit circle both standard errors are small. The
/// likelihood-ratio test against the pair removed withholds it, naming
/// `NotIdentified`; a true ARMA(1,1) passes the same test and opens.
#[test]
#[ignore = "extended: a statistical test, 5 seeds of 6,000 rows"]
fn a_cancelling_pair_is_not_identified() {
    for seed in [1, 2, 3, 4, 5] {
        let truth = params(&[], &[], &[], &[], 1.0);
        // Zero-mean: `simulate` adds a level of 10, which a model with no
        // constant reads through a root near 1, rightly.
        let ys: Vec<f64> = simulate([0, 0, 0], [0, 0, 0, 0], &truth, &[], 6000, seed)
            .iter()
            .map(|v| v - 10.0)
            .collect();
        let mut m = Sarima::new(estimated([1, 0, 1], [0, 0, 0, 0], 0)).unwrap();
        let preds = run(&mut m, &some(&ys), &[], &[1.0; 6000]);
        assert_eq!(opened(&preds), None, "seed {seed}: {:?}", m.params(0));
        assert!(
            matches!(
                m.wait(0),
                Some(SarimaWait::NotIdentified | SarimaWait::OnBound)
            ),
            "seed {seed}: {:?}",
            m.wait(0)
        );
    }
    let truth = params(&[0.5], &[0.3], &[], &[], 1.0);
    let ys = simulate([1, 0, 1], [0, 0, 0, 0], &truth, &[], 3000, 9);
    let mut m = Sarima::new(estimated([1, 0, 1], [0, 0, 0, 0], 0)).unwrap();
    let preds = run(&mut m, &some(&ys), &[], &[1.0; 3000]);
    assert!(opened(&preds).is_some(), "{:?}", m.wait(0));
}

/// PLAN 584 M12-8. A feature that differences to exactly 0 (a column of
/// ones under `d = 1`) carries no information: its coefficient is held at
/// 0 and the start opens on the others, where its zero column held the
/// start's Newton step singular on every try.
#[test]
fn a_feature_that_differences_to_zero_is_held_at_zero() {
    let mut truth = params(&[0.5], &[], &[], &[], 1.0);
    truth.exog = vec![0.0, 1.5];
    let n = 1500;
    let mut rng = 17;
    let mut x = Vec::with_capacity(2 * n);
    for _ in 0..n {
        x.extend([1.0, normal(&mut rng)]);
    }
    let ys = simulate([1, 1, 0], [0, 0, 0, 0], &truth, &x, n, 18);
    let mut m = Sarima::new(estimated([1, 1, 0], [0, 0, 0, 0], 2)).unwrap();
    let preds = run(&mut m, &some(&ys), &x, &vec![1.0; n]);
    assert!(opened(&preds).is_some(), "{:?}", m.wait(0));
    let fit = m.params(0).unwrap();
    assert_eq!(fit.exog[0], 0.0);
    assert!((fit.exog[1] - 1.5).abs() < 0.1, "{fit:?}");
}

/// PLAN 584 M12-13 and M12-20. A slot is a place on the clock's grid: the
/// remainder of each step is carried, so steps a slot apart with jitter up
/// to half a slot count one slot each and never drift, and both sides of
/// each rounding edge hold. `MAX_GAP_SLOTS` on both sides: a step leaving
/// `MAX_GAP_SLOTS` slots between is predicted through, one more is a break.
#[test]
fn slots_are_places_on_the_grid() {
    let c = estimated([1, 0, 0], [0, 0, 0, 0], 0);
    let mut m = Sarima::new(c.clone()).unwrap();
    // A unit grid with jitter of ±0.45: every step one slot.
    let mut rng = 3;
    let mut last = 0.0;
    assert_eq!(m.missing_slots(0.0), Some(0));
    for t in 1..10_000 {
        let at = t as f64 + 0.9 * (lcg(&mut rng) - 0.5);
        assert_eq!(m.missing_slots(at - last), Some(0), "row {t}");
        last = at;
    }
    // Each edge from a row on its slot: 0.49 and 1.49 round down, 0.51
    // and 1.51 up.
    for (step, missing) in [
        (1.49, Some(0)),
        (1.51, Some(1)),
        (2.49, Some(1)),
        (2.51, Some(2)),
    ] {
        let mut m = Sarima::new(c.clone()).unwrap();
        m.missing_slots(0.0);
        assert_eq!(m.missing_slots(step), missing, "{step}");
    }
    let mut m = Sarima::new(c.clone()).unwrap();
    m.missing_slots(0.0);
    m.missing_slots(0.49);
    assert_eq!(
        m.pos, 0.0,
        "a step under half a slot takes the next slot afresh"
    );
    let mut m = Sarima::new(c.clone()).unwrap();
    m.missing_slots(0.0);
    assert_eq!(
        m.missing_slots((MAX_GAP_SLOTS + 1) as f64),
        Some(MAX_GAP_SLOTS)
    );
    assert_eq!(m.missing_slots((MAX_GAP_SLOTS + 2) as f64), None);
    assert_eq!(m.pos, 0.0);
}

/// Each row's prediction through `step`, the rows in `gone` left out as the
/// bank leaves a row of weight 0 (it never steps one): the row after takes
/// their clock step too, and their slots are skipped ones.
fn run_skipping(m: &mut Sarima, ys: &[f64], x: &[f64], gone: &[usize]) -> Vec<f64> {
    let k = m.cfg().n_features;
    let mut out = Step::default();
    let mut preds = vec![f64::NAN; ys.len()];
    let mut d = 1.0;
    for t in 0..ys.len() {
        if gone.contains(&t) {
            d += 1.0;
            continue;
        }
        m.step_into(&x[t * k..(t + 1) * k], &[Some(ys[t])], d, 1.0, &mut out);
        preds[t] = out.pred[0];
        d = 1.0;
    }
    preds
}

/// PLAN 584 B2 (rule 9) with regressors, at estimated parameters: a null
/// target on a row of weight 1 and a row of weight 0 (which the bank never
/// steps, so its slot is a skipped one, its features unknown) leave every
/// later row the same, to the bit, before the start (the slot buffered) and
/// after it (the slot through the run's rings). A slot not observed has
/// `e_t = 0` and `z_t = ẑ_t`, so what it owes a regressor's coefficient is
/// `dẑ_t / d beta`, whatever the slot's regressors are: the null's known
/// ones once entered the rings as an observed slot's (`dz_t = -xw_t`), the
/// skipped slot's as 0, and the run's steps after differed (about 1e-5 in
/// the predictions). Under a difference the one row after reports a
/// prediction after the null and none after the skipped slot, whose value
/// it reads and whose regressors are unknown.
#[test]
fn a_null_and_a_zero_weight_row_are_the_same_slot_with_regressors() {
    for (order, gone) in [
        ([1, 0, 0], vec![30, 1400, 1401, 1700]),
        ([1, 0, 1], vec![40, 1500, 1800]),
        ([1, 1, 0], vec![40, 1500, 1800]),
    ] {
        let seasonal = [0, 0, 0, 0];
        let mut truth = params(&[0.5], &[], &[], &[], 0.8);
        if order[2] == 1 {
            truth.ma = vec![0.3];
        }
        // A constant beside a regressor: `simulate`'s level of 10 is the
        // constant's to fit, as a series with a level needs at d = 0.
        truth.exog = vec![2.0, -1.0];
        let n = 2000;
        let mut rng = 11;
        let x: Vec<f64> = (0..2 * n)
            .map(|i| if i % 2 == 0 { 1.0 } else { normal(&mut rng) })
            .collect();
        let ys = simulate(order, seasonal, &truth, &x, n, 4);
        let nulls: Vec<Option<f64>> = (0..n)
            .map(|t| (!gone.contains(&t)).then_some(ys[t]))
            .collect();
        let c = estimated(order, seasonal, 2);
        let mut a = Sarima::new(c.clone()).unwrap();
        let mut b = Sarima::new(c).unwrap();
        let pa = run(&mut a, &nulls, &x, &[1.0; 2000]);
        let pb = run_skipping(&mut b, &ys, &x, &gone);
        let open = opened(&pa).expect("the start opened");
        assert!(open < gone[1], "{order:?}: opened at {open}");
        for t in (0..n).filter(|t| !gone.contains(t)) {
            // Under a difference the row after reads the slot's value: the
            // null's own prediction, from its known regressors; the skipped
            // slot has none, so that row reports nothing. What either
            // learns is the same.
            if order[1] == 1 && t > open && gone.contains(&(t - 1)) {
                assert!(pa[t].is_finite() && pb[t].is_nan(), "{order:?}: row {t}");
                continue;
            }
            assert_eq!(pa[t].to_bits(), pb[t].to_bits(), "{order:?}: row {t}");
        }
        assert_eq!(a.params(0), b.params(0));
    }
}

/// PLAN 584 B2: a series with a level and no mean term, at `d = 0`, reads
/// as an autoregression near 1, whose interval `phi ± 2 se` reaches the
/// unit circle: the start is withheld as on the bound, and the reason says
/// so and names the remedies. Each remedy opens it: a constant feature, or
/// a difference.
#[test]
fn a_level_without_a_mean_is_withheld_as_a_unit_root() {
    let truth = params(&[0.5], &[], &[], &[], 1.0);
    let n = 1500;
    let ys = simulate([1, 0, 0], [0, 0, 0, 0], &truth, &[], n, 6);
    let mut level = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 0)).unwrap();
    let preds = run(&mut level, &some(&ys), &[], &vec![1.0; n]);
    assert!(preds.iter().all(|v| v.is_nan()));
    assert_eq!(level.wait(0), Some(SarimaWait::OnBound));
    let why = SarimaWait::OnBound.name();
    assert!(why.contains("unit root") && why.contains("difference") && why.contains("constant"));
    let ones = vec![1.0; n];
    let mut mean = Sarima::new(estimated([1, 0, 0], [0, 0, 0, 0], 1)).unwrap();
    assert!(opened(&run(&mut mean, &some(&ys), &ones, &ones)).is_some());
    let mut diffed = Sarima::new(estimated([1, 1, 0], [0, 0, 0, 0], 0)).unwrap();
    assert!(opened(&run(&mut diffed, &some(&ys), &[], &ones)).is_some());
}

/// Each row's prediction and its fitted moving-average coefficient (NaN
/// before the start), through `step` with unit clock steps and weights.
fn run_theta(m: &mut Sarima, ys: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut out = Step::default();
    let (mut preds, mut theta) = (Vec::new(), Vec::new());
    for y in ys {
        m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
        preds.push(out.pred[0]);
        theta.push(m.params(0).map_or(f64::NAN, |p| p.ma[0]));
    }
    (preds, theta)
}

/// PLAN 785: with `enforce_invertibility` off the start once accepted a fit
/// whose `C(B)` is not invertible: outside the region the filters `1 /
/// C(B)` explode, and the curvature they give reads as a small standard
/// error. Before the fix, on these seeds: the MA(1) at -0.95 started at
/// `theta = -1.185` at row 8 (seed 3), and white noise differenced once
/// (`theta = -1` exactly) started outside on 4 of 8 seeds (`-2.90` at row
/// 6, `-1.15` at row 13), two of which ran away (predictions to 1e151 and
/// 1e93). A fit whose `C(B)` is not invertible is withheld on the bound
/// whatever the transforms, so no start lands outside the region, and the
/// predictions stay of the series' own size.
#[test]
fn a_start_whose_ma_is_not_invertible_is_withheld_whatever_the_transforms() {
    let n = 20_000;
    let free = |order: [usize; 3]| {
        Sarima::new(SarimaCfg {
            estimate: Some(SarimaEstimate {
                enforce_stationarity: false,
                enforce_invertibility: false,
                ..SarimaEstimate::default()
            }),
            ..estimated(order, [0, 0, 0, 0], 0)
        })
        .unwrap()
    };
    for (order, ys_of) in [
        (
            [0, 0, 1],
            Box::new(|seed| {
                let truth = params(&[], &[-0.95], &[], &[], 1.0);
                // `simulate` adds a level of 10, which no term here fits.
                let ys = simulate([0, 0, 1], [0; 4], &truth, &[], n, seed);
                ys.iter().map(|v| v - 10.0).collect()
            }) as Box<dyn Fn(u64) -> Vec<f64>>,
        ),
        (
            [0, 1, 1],
            Box::new(|seed: u64| {
                let mut rng = 300 + seed;
                (0..n).map(|_| normal(&mut rng)).collect()
            }),
        ),
    ] {
        let mut started = 0;
        for seed in 0..8 {
            let ys = ys_of(seed);
            let mut m = free(order);
            let (preds, theta) = run_theta(&mut m, &ys);
            let Some(open) = opened(&preds) else {
                continue;
            };
            started += 1;
            // The start's fit is invertible, with the bound's margin.
            assert!(
                theta[open].abs() < 1.0 - est::BOUND_MARGIN,
                "{order:?} seed {seed}: started at theta {} at row {open}",
                theta[open]
            );
            let worst = preds[open..].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(
                worst.is_finite() && worst < 100.0,
                "{order:?} seed {seed}: predictions to {worst:e}"
            );
        }
        assert!(started >= 4, "{order:?}: {started} of 8 started");
    }
}

/// PLAN 785: with its transform off a moving-average factor is read from
/// its coefficients by the step-down recursion, every factor, seasonal
/// included, on both sides; with the transform on, `on_bound` reads `x`.
#[test]
fn the_ma_bound_reads_the_coefficients_where_no_transform_holds_them() {
    // (beta, phi, theta_1, theta_2, Theta_1)
    let shape = Shape {
        k: 1,
        p: 1,
        q: 2,
        sp: 0,
        sq: 1,
        s: 4,
        stationary: false,
        invertible: false,
    };
    // Invertible: an autoregressive or regressor coefficient past 1 is
    // no matter of this test.
    assert!(!shape.ma_outside(&[5.0, 1.5, 0.5, 0.3, -0.9]));
    // (1 - 1.2 B)(1 + 0.6 B) = 1 - 0.6 B - 0.72 B^2: each coefficient under
    // 1 in size, a root inside the circle.
    assert!(shape.ma_outside(&[0.0, 0.0, -0.6, -0.72, 0.0]));
    // The seasonal factor on its own, on both sides of the margin.
    assert!(!shape.ma_outside(&[0.0, 0.0, 0.0, 0.0, -0.998]));
    assert!(shape.ma_outside(&[0.0, 0.0, 0.0, 0.0, -(1.0 - est::BOUND_MARGIN)]));
    assert!(shape.ma_outside(&[0.0, 0.0, 0.0, 0.0, 1.2]));
    assert!(shape.ma_outside(&[0.0, 0.0, 0.0, 0.0, f64::NAN]));
    // With the transform on the coefficients are inside by construction,
    // and `on_bound` reads their partials from `x`.
    let on = Shape {
        invertible: true,
        ..shape
    };
    assert!(!on.ma_outside(&[0.0, 0.0, -0.6, -0.72, 1.2]));
}

/// A model with both transforms off.
fn free_of(order: [usize; 3], targets: usize) -> Sarima {
    let mut c = estimated(order, [0, 0, 0, 0], 0);
    c.estimate = Some(SarimaEstimate {
        enforce_stationarity: false,
        enforce_invertibility: false,
        ..SarimaEstimate::default()
    });
    c.n_targets = targets;
    Sarima::new(c).unwrap()
}

/// An MA(1) at `theta` with the level of 10 taken off, `n` rows.
fn ma1_series(theta: f64, n: usize, seed: u64) -> Vec<f64> {
    let truth = params(&[], &[theta], &[], &[], 1.0);
    simulate([0, 0, 1], [0; 4], &truth, &[], n, seed)
        .iter()
        .map(|v| v - 10.0)
        .collect()
}

/// The model saved and loaded, its bytes re-saved the same.
fn round_trip(m: &Sarima) -> Sarima {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: State = rmp_serde::from_slice(&bytes).unwrap();
    let back = Sarima::restore(&state).unwrap();
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
    back
}

/// Each target's prediction, `step` row by row; `None` targets are null.
fn feed(m: &mut Sarima, rows: &[(Vec<Option<f64>>, f64)]) -> Vec<Vec<f64>> {
    let mut out = Step::default();
    rows.iter()
        .map(|(ys, w)| {
            m.step_into(&[], ys, 1.0, *w, &mut out);
            out.pred.clone()
        })
        .collect()
}

/// PLAN 787 (A), a step: with the transform off, a candidate inside the
/// region is taken and equals 2.2.0's step to the bit; one outside leaves
/// the parameters as they were while `V`, `R` and `sigma2` step as 2.2.0's
/// did. White noise fitted as `(0, 1, 1)`, whose `theta` sits on the bound.
#[test]
fn a_candidate_outside_the_region_is_not_taken() {
    let n = 6000;
    let mut rng = 301;
    let ys: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let mut m = free_of([0, 1, 1], 1);
    let mut out = Step::default();
    let (mut kept, mut taken) = (0, 0);
    for y in &ys {
        let started = m.est[0].run.is_some();
        let mut old = m.clone();
        est::UNPROJECTED.with(|c| c.set(true));
        old.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
        est::UNPROJECTED.with(|c| c.set(false));
        let before = m.est[0].run.as_ref().map(|r| r.x.clone());
        m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
        let (Some(before), true) = (before, started) else {
            continue;
        };
        let (a, b) = (
            m.est[0].run.as_ref().unwrap(),
            old.est[0].run.as_ref().unwrap(),
        );
        if b.x[0].abs() < 1.0 {
            assert_eq!(m, old, "a step inside is 2.2.0's");
            taken += 1;
        } else {
            assert_eq!(a.x, before, "a step outside is not taken");
            assert_eq!(a.v.to_bits(), b.v.to_bits());
            assert_eq!(a.rm, b.rm);
            assert_eq!(a.sigma2.to_bits(), b.sigma2.to_bits());
            kept += 1;
        }
        assert!(a.x[0].abs() < 1.0);
    }
    assert!(kept > 0 && taken > 0, "{kept} kept, {taken} taken");
}

/// PLAN 787 (A), the other side of the switch: a transform-off stream
/// whose steps never come near the bound (an MA(1) at -0.5) is 2.2.0's to
/// the bit, row for row.
#[test]
fn a_transform_off_fit_away_from_the_bound_is_as_before() {
    let ys = ma1_series(-0.5, 6000, 4);
    let run = |unprojected: bool| {
        est::UNPROJECTED.with(|c| c.set(unprojected));
        let mut m = free_of([0, 0, 1], 1);
        let (preds, _) = run_theta(&mut m, &ys);
        est::UNPROJECTED.with(|c| c.set(false));
        (preds, m)
    };
    let (new, a) = run(false);
    let (old, b) = run(true);
    assert!(opened(&new).is_some_and(|t| t < 1000));
    assert_eq!(
        new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a, b);
}

/// A started MA(1) target with the transforms off, its `theta` then set.
fn started_at(theta: f64, targets: usize) -> (Sarima, Vec<f64>) {
    let ys = ma1_series(-0.5, 3000, 4);
    let mut m = free_of([0, 0, 1], targets);
    let mut out = Step::default();
    for y in &ys[..1500] {
        m.step_into(&[], &vec![Some(*y); targets], 1.0, 1.0, &mut out);
    }
    assert!(m.est.iter().all(|e| e.run.is_some()));
    m.est[0].run.as_mut().unwrap().x[0] = theta;
    (m, ys[1500..].to_vec())
}

/// PLAN 787 (B), outside: a started target whose moving-average part is
/// not invertible (`theta` -1.2, or exactly -1), as only a state saved by
/// 2.2.0 can hold, loads and re-saves the same bytes; its next row is
/// withheld as buffering, the run gone, and the target starts again
/// inside, every later prediction bounded. A first row of weight 0 or a
/// null target sends it back too, and the rows after are those of the
/// stream from its next row.
#[test]
fn a_run_outside_the_region_goes_back_to_its_start() {
    for theta in [-1.2, -1.0] {
        let (m, ys) = started_at(theta, 1);
        let mut m = round_trip(&m);
        let mut out = Step::default();
        m.step_into(&[], &[Some(ys[0])], 1.0, 1.0, &mut out);
        assert!(
            out.pred[0].is_nan(),
            "theta {theta}: the first row reported"
        );
        assert_eq!(out.withheld, crate::Reason::WarmRows);
        assert!(m.est[0].run.is_none(), "theta {theta}: the run kept");
        let (preds, th) = run_theta(&mut m, &ys[1..]);
        let open = opened(&preds).expect("never started again");
        assert!(th[open..].iter().all(|t| t.abs() < 1.0));
        assert!(
            preds[open..]
                .iter()
                .all(|p| p.is_finite() && p.abs() < 100.0)
        );
    }
    let (m, ys) = started_at(-1.2, 1);
    let rows: Vec<_> = ys.iter().map(|y| (vec![Some(*y)], 1.0)).collect();
    let mut plain = m.clone();
    let want = feed(&mut plain, &rows[1..]);
    for first in [(vec![Some(ys[0])], 0.0), (vec![None], 1.0)] {
        let mut a = m.clone();
        let head = feed(&mut a, std::slice::from_ref(&first));
        assert!(head[0][0].is_nan());
        assert!(a.est[0].run.is_none());
        let got = feed(&mut a, &rows[1..]);
        let bits = |v: &[Vec<f64>]| v.iter().map(|r| r[0].to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "first row {first:?}");
    }
}

/// PLAN 787 (B), inside: `theta` at -0.9999 (inside the region, within
/// the start's margin) is not sent back and steps as 2.2.0 did; a
/// non-stationary `phi` beside an invertible `theta` is not sent back; a
/// second target beside one sent back is untouched, to the bit.
#[test]
fn a_run_inside_the_region_is_not_sent_back() {
    let (m, ys) = started_at(-0.9999, 1);
    let mut a = round_trip(&m);
    let mut b = a.clone();
    let mut out = Step::default();
    a.step_into(&[], &[Some(ys[0])], 1.0, 1.0, &mut out);
    let got = out.pred[0];
    est::UNPROJECTED.with(|c| c.set(true));
    b.step_into(&[], &[Some(ys[0])], 1.0, 1.0, &mut out);
    est::UNPROJECTED.with(|c| c.set(false));
    assert!(got.is_finite() && a.est[0].run.is_some());
    assert_eq!(got.to_bits(), out.pred[0].to_bits());

    let truth = params(&[0.5], &[0.3], &[], &[], 1.0);
    let ys: Vec<f64> = simulate([1, 0, 1], [0; 4], &truth, &[], 3000, 5)
        .iter()
        .map(|v| v - 10.0)
        .collect();
    let mut m = free_of([1, 0, 1], 1);
    for y in &ys[..2000] {
        m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
    }
    m.est[0].run.as_mut().unwrap().x[0] = 1.2;
    m.step_into(&[], &[Some(ys[2000])], 1.0, 1.0, &mut out);
    assert!(m.est[0].run.is_some(), "a non-stationary phi sent back");
    assert!(out.pred[0].is_finite());

    let (two, ys) = started_at(-1.2, 2);
    let mut alone = two.clone();
    alone.est[0].run.as_mut().unwrap().x[0] = alone.est[1].run.as_ref().unwrap().x[0];
    let rows: Vec<_> = ys.iter().map(|y| (vec![Some(*y); 2], 1.0)).collect();
    let mut two = two;
    let (got, want) = (feed(&mut two, &rows), feed(&mut alone, &rows));
    assert!(got[0][0].is_nan(), "the target outside reported");
    let second = |v: &[Vec<f64>]| v.iter().map(|r| r[1].to_bits()).collect::<Vec<_>>();
    assert_eq!(second(&got), second(&want));
    assert_eq!(two.est[1], alone.est[1]);
}

/// PLAN 787 (A), a stream: white noise differenced once (`theta = -1`
/// exactly, on the bound) and fitted as `(0, 1, 1)` with the transforms
/// off. 2.2.0's step walked outside the region on most of these seeds once
/// its start was past; the projected step keeps `|theta| < 1` at every row,
/// and every prediction is of the series' own size.
#[test]
fn the_undecayed_step_keeps_a_transform_off_fit_invertible() {
    let n = 20_000;
    let mut walked = 0;
    for seed in 0..8 {
        let mut rng = 300 + seed;
        let ys: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        for unprojected in [true, false] {
            est::UNPROJECTED.with(|c| c.set(unprojected));
            let (preds, theta) = run_theta(&mut free_of([0, 1, 1], 1), &ys);
            est::UNPROJECTED.with(|c| c.set(false));
            let open = opened(&preds).expect("never started");
            let outside = theta[open..].iter().filter(|t| t.abs() >= 1.0).count();
            if unprojected {
                walked += usize::from(outside > 0);
                continue;
            }
            assert_eq!(outside, 0, "seed {seed}");
            let worst = preds[open..].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(worst.is_finite() && worst < 10.0, "seed {seed}: {worst:e}");
        }
    }
    assert!(walked >= 4, "2.2.0's step left the region on {walked} of 8");

    // An MA(1) at -0.99 whose valid start (at row 27, inside) the unprojected
    // step leaves the invertible region (`|theta| > 1`, reaching `1.002` under
    // Levinson–Szegő rescaling and `1.049` without it), while the projected
    // step keeps `|theta| < 1` at every row.
    let mut rng = 1282;
    let e: Vec<f64> = (0..=n).map(|_| normal(&mut rng)).collect();
    let ys: Vec<f64> = (1..=n).map(|t| e[t] - 0.99 * e[t - 1]).collect();
    for unprojected in [true, false] {
        est::UNPROJECTED.with(|c| c.set(unprojected));
        let (preds, theta) = run_theta(&mut free_of([0, 0, 1], 1), &ys);
        est::UNPROJECTED.with(|c| c.set(false));
        let open = opened(&preds).expect("never started");
        assert!(theta[open].abs() < 1.0);
        let widest = theta[open..].iter().fold(0.0f64, |a, t| a.max(t.abs()));
        if unprojected {
            assert!(widest > 1.0, "unprojected step: {widest}");
        } else {
            assert!(widest < 1.0, "{widest}");
            let worst = preds[open..].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(worst.is_finite() && worst < 10.0, "{worst:e}");
        }
    }
}

/// PLAN 786: for a pure AR model with `enforce_stationarity = true`, stepping
/// directly in parameter coordinates makes the undecayed RPEM recursion exact
/// recursive weighted least squares from the accepted start's `(par_0, V_0, R_0)`
/// (verified against an independent dense LU solve via `crate::oracle::solve`).
/// In the old unconstrained `u`-coordinates, Jacobian averaging drifted by
/// ~1.3e-3 on AR(1)=0.95 and ~8.4e-3 on AR(2)=[0.5, -0.3].
#[test]
fn pure_ar_undecayed_matches_exact_wls_oracle() {
    for (ar, seed) in [(&[0.85][..], 11u64), (&[0.5, -0.3][..], 23u64)] {
        let p = ar.len();
        let truth = params(ar, &[], &[], &[], 1.0);
        // `simulate` adds a level of 10; remove it for zero-mean `d = 0, k = 0`.
        let ys: Vec<f64> = simulate([p, 0, 0], [0; 4], &truth, &[], 1500, seed)
            .into_iter()
            .map(|v| v - 10.0)
            .collect();
        let cfg = SarimaCfg {
            n_targets: 1,
            n_features: 0,
            order: [p, 0, 0],
            seasonal_order: [0, 0, 0, 0],
            params: vec![],
            spacing: 1.0,
            min_weight: 0.0,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
            estimate: Some(SarimaEstimate {
                enforce_stationarity: true,
                enforce_invertibility: true,
                ..SarimaEstimate::default()
            }),
        };
        let mut m = Sarima::new(cfg).unwrap();
        let mut out = Step::default();
        let mut start_at = None;
        let mut h = vec![0.0; p * p];
        let mut g = vec![0.0; p];
        for (t, &y) in ys.iter().enumerate() {
            let w = 1.0 + (t % 3) as f64 * 0.5;
            if start_at.is_some() {
                // Exact regressor vector for pure AR(p): psi = [y_{t-1}, ..., y_{t-p}].
                let psi: Vec<f64> = (1..=p).map(|lag| ys[t - lag]).collect();
                for i in 0..p {
                    g[i] += w * psi[i] * y;
                    for j in 0..p {
                        h[i * p + j] += w * psi[i] * psi[j];
                    }
                }
            }
            m.step_into(&[], &[Some(y)], 1.0, w, &mut out);
            if start_at.is_none()
                && let Some(run) = m.est[0].run.as_ref()
            {
                start_at = Some(t);
                // Seed exact normal equations with the accepted start's prior
                // quadratic `V_0 * R_0` centered at `par_0 = run.x`.
                for i in 0..p {
                    let mut rhs = 0.0;
                    for j in 0..p {
                        let hij = run.v * run.rm[i * p + j];
                        h[i * p + j] = hij;
                        rhs += hij * run.x[j];
                    }
                    g[i] = rhs;
                }
            }
        }
        let open = start_at.expect("pure AR start should open well before 1500 rows");
        assert!(open < 1200, "ar={ar:?} opened late at {open}");
        let got = m.params(0).unwrap().ar;
        let want = crate::oracle::solve(&h, &g);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err < 1e-13,
            "ar={ar:?} (open={open}): got={got:?} want={want:?} err={err:e}"
        );
    }
}

/// PLAN 786: schema `< 76` pull-back loader converts undecayed runs from
/// unconstrained coordinates `(u, R_u = J^T R_p J)` into parameter coordinates
/// `(par, R_p = sym(J^{-T} R_u J^{-1}))`, preserving bit-exact row-0
/// predictions, first-step linearized pushforward, and schema-76 round-trip
/// idempotence, while rejecting corrupted `< 76` states (`|u_k| = 1e8`
/// unit-circle rounding, non-finite entries, singular `J`, negative diagonal).
#[test]
fn schema_75_pullback_loader_and_unit_circle_guards() {
    let cfg = SarimaCfg {
        n_targets: 1,
        n_features: 2,
        order: [2, 0, 2],
        seasonal_order: [1, 0, 1, 4],
        params: vec![],
        spacing: 1.0,
        min_weight: 0.0,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
        estimate: Some(SarimaEstimate {
            enforce_stationarity: true,
            enforce_invertibility: true,
            ..SarimaEstimate::default()
        }),
    };
    let shape = cfg.shape().unwrap();
    let n = shape.n();
    assert_eq!(n, 8);
    assert!(shape.transforms());

    // Distinct non-zero unconstrained coordinates (non-symmetric 2x2 Levinson
    // Jacobians on both AR(2) and MA(2), plus seasonal AR(1)/MA(1) and 2 exog).
    let u = vec![0.4, -0.7, 0.65, -0.35, -0.5, 0.3, 0.8, -0.6];
    let (par_want, jac) = shape.params(&u);

    // Construct a well-conditioned symmetric positive-definite `R_p`, then push
    // forward `R_u = J^T R_p J` as schema 75 stored it.
    let mut r_p_want = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let off = 0.08 / (1.0 + i.abs_diff(j) as f64);
            r_p_want[i * n + j] = if i == j { 1.5 + 0.1 * i as f64 } else { off };
        }
    }
    let mut r_u = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for a in 0..n {
                for b in 0..n {
                    s += jac[a * n + i] * r_p_want[a * n + b] * jac[b * n + j];
                }
            }
            r_u[i * n + j] = s;
        }
    }

    // Build a started schema-75 state with `(u, R_u)` and non-zero ring history.
    let mut base = Sarima::new(cfg.clone()).unwrap();
    let mut rings = Rings::new(&shape);
    let mut pol = Polys::default();
    pol.set(&shape, &par_want);
    let (mut xf, mut psi_buf) = (Vec::new(), Vec::new());
    for t in 0..12 {
        let w = ((t as f64) * 0.7).sin() + 0.3 * ((t as f64) * 1.1).cos();
        let xw = [0.5 * (t as f64).cos(), -0.4 * (t as f64).sin()];
        rings.pass(&shape, &pol, Some(w), Some(&xw), &mut xf, &mut psi_buf);
    }
    base.est[0].run = Some(est::Run {
        x: u.clone(),
        sigma2: 0.75,
        v: 200.0,
        rm: r_u.clone(),
        rings,
        v2: None,
        xm: Vec::new(),
    });
    let mut state_75 = base.state();
    state_75.schema_version = 75;

    let restored = Sarima::restore(&state_75).expect("valid schema-75 state loads");
    let run = restored.est[0].run.as_ref().unwrap();

    // 1. Parameters match bit-for-bit, so row-0 prediction is bit-exact.
    assert_eq!(
        run.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        par_want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let mut ref_m = restored.clone();
    ref_m.est[0].run.as_mut().unwrap().x = par_want.clone();
    ref_m.est[0].run.as_mut().unwrap().rm = r_p_want.clone();
    let pred_loaded = restored.predict(&[0.3, -0.9], 1.0).pred[0];
    let pred_ref = ref_m.predict(&[0.3, -0.9], 1.0).pred[0];
    assert_eq!(pred_loaded.to_bits(), pred_ref.to_bits());

    // 2. Pulled-back `R_p` matches `r_p_want` to machine precision and is symmetric.
    for i in 0..n {
        for j in 0..n {
            assert_eq!(
                run.rm[i * n + j].to_bits(),
                run.rm[j * n + i].to_bits(),
                "symmetry at ({i},{j})"
            );
            assert!(
                (run.rm[i * n + j] - r_p_want[i * n + j]).abs() < 1e-13,
                "R_p({i},{j}): got {} want {}",
                run.rm[i * n + j],
                r_p_want[i * n + j]
            );
        }
    }

    // 3. Linearized first-step pushforward `J * (a * R_u^{-1} * J^T * psi * e)`
    //    matches `a * R_p^{-1} * psi * e` to machine precision.
    let psi: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64 + 1.0).sin()).collect();
    let e = 0.42;
    let a = 1.0 / 201.0;
    let mut jt_psi = vec![0.0; n];
    for i in 0..n {
        for c in 0..n {
            jt_psi[i] += jac[c * n + i] * psi[c] * e;
        }
    }
    let du = crate::oracle::solve(&r_u, &jt_psi);
    let mut push_du = vec![0.0; n];
    for c in 0..n {
        for i in 0..n {
            push_du[c] += a * jac[c * n + i] * du[i];
        }
    }
    let psi_e: Vec<f64> = psi.iter().map(|v| v * e).collect();
    let dp: Vec<f64> = crate::oracle::solve(&run.rm, &psi_e)
        .into_iter()
        .map(|v| a * v)
        .collect();
    let push_err = push_du
        .iter()
        .zip(&dp)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(push_err < 1e-14, "pushforward err={push_err:e}");

    // 4. Schema-76 round-trip idempotence (must NOT convert a second time).
    let saved_76 = restored.state();
    assert_eq!(saved_76.schema_version, crate::SCHEMA_VERSION);
    let again = Sarima::restore(&saved_76).expect("schema-76 round-trip");
    assert_eq!(again, restored);

    // 5. Carbon Catch D refusal guards on corrupted schema-75 states:
    // (a) `|u_k| = 1e8` rounds partial autocorrelation to `±1.0` on the unit
    //     circle while `dr != 0` and `R_p` would still be finite.
    let mut unit_circle = base.clone();
    unit_circle.est[0].run.as_mut().unwrap().x[2] = 1e8;
    let mut s_uc = unit_circle.state();
    s_uc.schema_version = 75;
    assert!(
        Sarima::restore(&s_uc).is_err(),
        "|u|=1e8 unit-circle rounding must be refused"
    );

    // (b) Huge `|u_k| = 1e120` collapses Jacobian to singular.
    let mut singular = base.clone();
    singular.est[0].run.as_mut().unwrap().x[2] = 1e120;
    let mut s_sing = singular.state();
    s_sing.schema_version = 75;
    assert!(
        Sarima::restore(&s_sing).is_err(),
        "singular J must be refused"
    );

    // (c) Non-finite `u` or `rm`.
    for bad in [f64::NAN, f64::INFINITY] {
        let mut bad_u = base.clone();
        bad_u.est[0].run.as_mut().unwrap().x[2] = bad;
        let mut su = bad_u.state();
        su.schema_version = 75;
        assert!(Sarima::restore(&su).is_err(), "non-finite u={bad}");

        let mut bad_rm = base.clone();
        bad_rm.est[0].run.as_mut().unwrap().rm[0] = bad;
        let mut srm = bad_rm.state();
        srm.schema_version = 75;
        assert!(Sarima::restore(&srm).is_err(), "non-finite rm={bad}");
    }

    // (d) Negative diagonal in pulled-back `R_p`.
    let mut neg_diag = base.clone();
    for v in &mut neg_diag.est[0].run.as_mut().unwrap().rm {
        *v = -*v;
    }
    let mut s_neg = neg_diag.state();
    s_neg.schema_version = 75;
    assert!(
        Sarima::restore(&s_neg).is_err(),
        "negative diagonal R_p must be refused"
    );
}

/// PLAN 786: near-boundary undecayed AR(1)=0.96 and MA(1)=-0.92 streams with
/// transforms enabled remain strictly inside `Shape::inside` at every step
/// (Ljung-Söderström projection in parameter coordinates, zero overshoot).
#[test]
fn near_boundary_undecayed_stays_strictly_inside_region() {
    for (order, truth, seed) in [
        ([1, 0, 0], params(&[0.96], &[], &[], &[], 1.0), 7u64),
        ([0, 0, 1], params(&[], &[-0.92], &[], &[], 1.0), 13u64),
    ] {
        let ys: Vec<f64> = simulate(order, [0; 4], &truth, &[], 3000, seed)
            .into_iter()
            .map(|v| v - 10.0)
            .collect();
        let cfg = SarimaCfg {
            n_targets: 1,
            n_features: 0,
            order,
            seasonal_order: [0, 0, 0, 0],
            params: vec![],
            spacing: 1.0,
            min_weight: 0.0,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
            estimate: Some(SarimaEstimate {
                enforce_stationarity: true,
                enforce_invertibility: true,
                max_se: 0.25,
            }),
        };
        let shape = cfg.shape().unwrap();
        let mut m = Sarima::new(cfg).unwrap();
        let mut out = Step::default();
        let (mut pa, mut pb) = (Vec::new(), Vec::new());
        let mut started = 0usize;
        for &y in &ys {
            let was_started = m.est[0].run.is_some();
            m.step_into(&[], &[Some(y)], 1.0, 1.0, &mut out);
            if let Some(run) = m.est[0].run.as_ref() {
                started += 1;
                assert!(
                    shape.inside(&run.x, &mut pa, &mut pb),
                    "order={order:?} stepped outside region: {:?}",
                    run.x
                );
                if was_started {
                    assert!(
                        out.pred[0].is_finite() && out.pred[0].abs() < 100.0,
                        "order={order:?} wild prediction: {}",
                        out.pred[0]
                    );
                }
            }
        }
        assert!(
            started > 1500,
            "order={order:?} started only {started} rows"
        );
        let got = m.params(0).unwrap();
        if order[0] == 1 {
            assert!((got.ar[0] - 0.96).abs() < 0.03, "got={}", got.ar[0]);
        } else {
            assert!((got.ma[0] + 0.92).abs() < 0.04, "got={}", got.ma[0]);
        }
    }
}

/// Exact Toeplitz autocovariance matrix `Gamma_q(theta)` of the causal filter
/// `1 / (1 + theta_1 B + ... + theta_q B^q)` via direct power-series impulse
/// response (`sum_{k>=0} h_k h_{k+|i-j|}` to convergence) for verifying
/// [`est::levinson_whitener_into`].
fn ma_filter_toeplitz(theta: &[f64]) -> Vec<f64> {
    let q = theta.len();
    let m = 2000usize;
    let mut h = vec![0.0; m];
    h[0] = 1.0;
    for t in 1..m {
        let mut s = 0.0;
        for (j, &th) in theta.iter().enumerate() {
            if t > j {
                s -= th * h[t - 1 - j];
            }
        }
        h[t] = s;
    }
    let mut g = vec![0.0; q * q];
    for i in 0..q {
        for j in 0..q {
            let lag = i.abs_diff(j);
            let mut s = 0.0;
            for t in 0..m - lag {
                s += h[t] * h[t + lag];
            }
            g[i * q + j] = s;
        }
    }
    g
}

/// PLAN 786: Levinson–Szegő whitening factor satisfies `W Gamma_q(theta) W^T = I_q`
/// to machine precision for `q = 1, 2, 3`, and `rescale_ma_block` preserves exact
/// symmetry, positive definiteness, and group composition `T(c2<-c1) T(c1<-c0) = T(c2<-c0)`.
#[test]
fn levinson_whitener_and_ma_congruence_properties() {
    let (mut pa, mut pb, mut polys, mut rs, mut w) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for theta in [
        &[0.75_f64][..],
        &[-0.88][..],
        &[0.5, -0.3][..],
        &[-0.9, 0.25][..],
        &[0.4, -0.25, 0.15][..],
    ] {
        let q = theta.len();
        assert!(est::levinson_whitener_into(
            theta, &mut pa, &mut pb, &mut polys, &mut rs, &mut w
        ));
        let gamma = ma_filter_toeplitz(theta);
        let mut err = 0.0_f64;
        for i in 0..q {
            for j in 0..q {
                let mut v = 0.0;
                for a in 0..q {
                    for b in 0..q {
                        v += w[i * q + a] * gamma[a * q + b] * w[j * q + b];
                    }
                }
                let want = if i == j { 1.0 } else { 0.0 };
                err = err.max((v - want).abs());
            }
        }
        assert!(err < 1e-13, "theta={theta:?}: ||W G W^T - I|| = {err:e}");
    }
    // Non-invertible factor is rejected cleanly.
    assert!(!est::levinson_whitener_into(
        &[1.0],
        &mut pa,
        &mut pb,
        &mut polys,
        &mut rs,
        &mut w
    ));
    assert!(!est::levinson_whitener_into(
        &[0.0, -1.0],
        &mut pa,
        &mut pb,
        &mut polys,
        &mut rs,
        &mut w
    ));

    // Group composition & SPD on a 4x4 matrix with MA(2) block at offset 1:
    // stepping c0 -> c1 -> c2 must match c0 -> c2 directly to machine precision.
    let n = 4;
    let mut r0 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            r0[i * n + j] = if i == j {
                2.0 + 0.3 * i as f64
            } else {
                0.15 / (1.0 + i.abs_diff(j) as f64)
            };
        }
    }
    let c0 = [0.6, -0.25];
    let c1 = [-0.7, 0.15];
    let c2 = [0.35, 0.2];
    let mut ma = est::MaWork::default();
    let mut r_two = r0.clone();
    est::rescale_ma_block(&mut r_two, n, 1, &c0, &c1, &mut pa, &mut pb, &mut ma);
    est::rescale_ma_block(&mut r_two, n, 1, &c1, &c2, &mut pa, &mut pb, &mut ma);
    let mut r_direct = r0;
    est::rescale_ma_block(&mut r_direct, n, 1, &c0, &c2, &mut pa, &mut pb, &mut ma);
    let mut l = Vec::new();
    assert!(crate::garch::linalg::cholesky_into(&r_two, n, &mut l));
    for i in 0..n {
        for j in 0..n {
            assert_eq!(r_two[i * n + j].to_bits(), r_two[j * n + i].to_bits());
            assert!(
                (r_two[i * n + j] - r_direct[i * n + j]).abs() < 1e-13,
                "composition mismatch at ({i},{j}): {} vs {}",
                r_two[i * n + j],
                r_direct[i * n + j]
            );
        }
    }
}

/// A break is an entry of the buffer, and comes before its row's slot: on a
/// row that buffers no slot (a regressor missing), a buffer at its cap ends
/// in a break one entry past it, until the next slot takes the oldest out.
/// Such a state loads, saves the same bytes and goes on; one entry more, or
/// one past the cap that ends in a slot, is damage.
#[test]
fn a_buffer_at_its_cap_that_ends_in_a_break_loads() {
    let c = estimated([1, 0, 0], [0, 0, 0, 0], 2);
    let (ys, x) = flat(400);
    let mut m = Sarima::new(SarimaCfg {
        max_state_bytes: Some(Sarima::state_bytes(&c) + 100 * Sarima::buffer_bytes(&c)),
        ..c
    })
    .unwrap();
    let mut out = Step::default();
    let step = |m: &mut Sarima, t: usize, out: &mut Step| {
        m.step_into(&x[2 * t..2 * t + 2], &[Some(ys[t])], 1.0, 1.0, out);
    };
    for held in [99, 100] {
        while m.est[0].buf.len() < held {
            let t = m.est[0].buf.len();
            step(&mut m, t, &mut out);
        }
        let mut cut = m.clone();
        cut.clear_lags();
        cut.clear_lags();
        assert_eq!(cut.est[0].buf.len(), held + 1);
        let mut back = Sarima::restore(&cut.state()).unwrap();
        let bytes = |m: &Sarima| rmp_serde::to_vec(&m.state()).unwrap();
        assert_eq!(bytes(&back), bytes(&cut));
        for t in 200..210 {
            step(&mut cut, t, &mut out);
            step(&mut back, t, &mut out);
            assert!(cut.est[0].buf.len() <= 100);
            assert_eq!(bytes(&back), bytes(&cut), "{held} {t}");
        }
    }
    let mut cut = m.clone();
    cut.clear_lags();
    let mut slot = cut.clone();
    *slot.est[0].buf.weight.back_mut().unwrap() = -1.0;
    assert!(
        Sarima::restore(&slot.state()).is_err(),
        "a slot past the cap"
    );
    let mut two = cut.clone();
    let b = &mut two.est[0].buf;
    b.w.push_front(f64::NAN);
    b.weight.push_front(-1.0);
    for _ in 0..2 {
        b.xw.push_front(f64::NAN);
    }
    assert!(Sarima::restore(&two.state()).is_err(), "two past the cap");
}

/// `transforms` says whether the coordinates the start fits in differ from
/// the parameters: over every mix of orders and settings, exactly where
/// `params` moves a point outside the region.
#[test]
fn the_shape_says_where_its_coordinates_are_not_the_parameters() {
    for bits in 0..64u32 {
        let on = |b: u32| (bits >> b) & 1 == 1;
        let shape = Shape {
            k: 1,
            p: usize::from(on(0)),
            q: usize::from(on(1)) * 2,
            sp: usize::from(on(2)) * 2,
            sq: usize::from(on(3)),
            s: 4,
            stationary: on(4),
            invertible: on(5),
        };
        let x = vec![2.0; shape.n()];
        assert_eq!(shape.transforms(), shape.params(&x).0 != x, "{shape:?}");
    }
}

/// A regressor that is 0 on every row, the second of two: the start's `R`
/// holds 1 on its diagonal and 0 beside it, and the replay's `sum w psi
/// psi' / W` everywhere else.
#[test]
fn a_dead_regressors_place_in_the_starts_curvature_is_its_diagonal() {
    let shape = Shape {
        k: 2,
        p: 0,
        q: 1,
        sp: 0,
        sq: 0,
        s: 1,
        stationary: true,
        invertible: true,
    };
    let mut rng = 11;
    let mut buf = Buffer::default();
    let mut last = 0.0;
    for _ in 0..600 {
        let (x, e) = (normal(&mut rng), normal(&mut rng));
        buf.w.push_back(1.5 * x + e + 0.4 * last);
        buf.weight.push_back(1.0);
        buf.xw.extend([x, 0.0]);
        last = e;
    }
    let a = est::fit(&shape, &buf, est::MAX_SE, 1).unwrap_or_else(|why| panic!("{why:?}"));
    let sums = est::run(&shape, &buf, &a.par, true);
    let n = shape.n();
    for i in 0..n {
        for j in 0..n {
            let want = if (i, j) == (1, 1) {
                1.0
            } else {
                sums.h[i * n + j] / sums.w
            };
            assert_eq!(a.rp[i * n + j], want, "({i}, {j})");
        }
    }
}

/// The autocovariance matrix, `q x q`, of `x_t + theta_1 x_{t-1} + ... +
/// theta_q x_{t-q} = e_t` with `var e = 1`, from its moving-average weights.
fn ar_gamma(theta: &[f64]) -> Vec<f64> {
    let q = theta.len();
    let mut psi = vec![1.0];
    for j in 1..4000 {
        let next: f64 = (1..=q.min(j)).map(|i| -theta[i - 1] * psi[j - i]).sum();
        psi.push(next);
    }
    let lag = |h: usize| -> f64 { psi[h..].iter().zip(&psi).map(|(a, b)| a * b).sum() };
    (0..q * q)
        .map(|at| lag((at / q).abs_diff(at % q)))
        .collect()
}

/// `R` around a moving-average block of `theta`'s autocovariance `G`: one
/// coordinate before it and one after, each tied to the block by `G`'s first
/// column, once and twice.
fn around_a_block(theta: &[f64]) -> (Vec<f64>, usize) {
    let q = theta.len();
    let (g, n) = (ar_gamma(theta), q + 2);
    let mut r = vec![0.0; n * n];
    r[0] = 50.0;
    r[n * n - 1] = 70.0;
    r[n - 1] = 3.0;
    r[(n - 1) * n] = 3.0;
    for i in 0..q {
        for j in 0..q {
            r[(1 + i) * n + 1 + j] = g[i * q + j];
        }
        for (other, times) in [(0, 1.0), (n - 1, 2.0)] {
            r[(1 + i) * n + other] = times * g[i * q];
            r[other * n + 1 + i] = times * g[i * q];
        }
    }
    (r, n)
}

/// A step of a moving-average factor's coefficients carries its block of `R`
/// by the lower-triangular `T` that takes the old autocovariance of `1 /
/// theta(B)` to the new, `T G(old) T' = G(new)`. So a block that is `G(old)`
/// becomes `G(new)`; `T` of `G(old)`'s first column is `G(new)`'s first
/// column times `sqrt(G(old)_00 / G(new)_00)`; and the rest of `R` stands.
/// Orders 1, 2 and 3, each way.
#[test]
fn an_ma_step_carries_its_block_of_the_curvature() {
    let pairs: [(&[f64], &[f64]); 6] = [
        (&[0.6], &[-0.3]),
        (&[-0.2], &[0.7]),
        (&[0.5, -0.3], &[-0.4, 0.2]),
        (&[0.9, 0.2], &[0.1, 0.6]),
        (&[0.4, -0.2, 0.3], &[-0.5, 0.1, -0.2]),
        (&[-0.6, 0.3, 0.1], &[0.3, 0.3, 0.3]),
    ];
    for (old, new) in pairs {
        let q = old.len();
        let (mut r, n) = around_a_block(old);
        let before = r.clone();
        let mut ma = est::MaWork::default();
        let (mut pa, mut pb) = (Vec::new(), Vec::new());
        est::rescale_ma_block(&mut r, n, 1, old, new, &mut pa, &mut pb, &mut ma);
        let (g0, g1) = (ar_gamma(old), ar_gamma(new));
        let near = |a: f64, b: f64, at: &str| {
            assert!(
                (a - b).abs() <= 1e-10 * b.abs().max(1.0),
                "{old:?} {new:?} {at}: {a} for {b}"
            );
        };
        let s = (g0[0] / g1[0]).sqrt();
        for i in 0..q {
            for j in 0..q {
                near(r[(1 + i) * n + 1 + j], g1[i * q + j], "block");
            }
            for (other, times) in [(0, 1.0), (n - 1, 2.0)] {
                near(
                    r[(1 + i) * n + other],
                    times * s * g1[i * q],
                    "cross column",
                );
                near(r[other * n + 1 + i], times * s * g1[i * q], "cross row");
            }
        }
        for i in [0, n - 1] {
            for j in [0, n - 1] {
                near(r[i * n + j], before[i * n + j], "outside");
            }
        }
    }
}

/// Where either end of a step is not invertible, `R` stands as it was.
#[test]
fn an_ma_step_to_or_from_the_outside_leaves_the_curvature() {
    let pairs: [(&[f64], &[f64]); 7] = [
        (&[0.6], &[1.0]),
        (&[0.6], &[-1.5]),
        (&[1.0], &[0.3]),
        (&[1.5], &[1.2]),
        (&[0.5, -0.3], &[0.4, 1.1]),
        (&[0.4, -1.1], &[0.5, -0.3]),
        (&[0.5, -0.3], &[2.5, 1.0]),
    ];
    for (old, new) in pairs {
        let q = old.len();
        let n = q + 1;
        let mut r: Vec<f64> = (0..n * n)
            .map(|at| 1.0 + ((at / n) + (at % n)) as f64 + 5.0 * f64::from(at % (n + 1) == 0))
            .collect();
        let before = r.clone();
        let mut ma = est::MaWork::default();
        let (mut pa, mut pb) = (Vec::new(), Vec::new());
        est::rescale_ma_block(&mut r, n, 1, old, new, &mut pa, &mut pb, &mut ma);
        assert_eq!(r, before, "{old:?} {new:?}");
    }
}

/// An undecayed run of `shape` at `x` with the curvature `rm` and new rings.
fn run_at(shape: &Shape, x: Vec<f64>, rm: Vec<f64>) -> est::Run {
    est::Run {
        x,
        sigma2: 1.0,
        v: 100.0,
        rm,
        rings: Rings::new(shape),
        v2: None,
        xm: Vec::new(),
    }
}

/// A diagonal matrix.
fn diag(d: &[f64]) -> Vec<f64> {
    let n = d.len();
    (0..n * n)
        .map(|at| if at / n == at % n { d[at / n] } else { 0.0 })
        .collect()
}

/// What a saved run of the unconstrained coordinates is refused for, each
/// alone, and the run left as it was: a vector of the wrong length, a value
/// not finite, a transformed factor that rounds onto the unit circle, and a
/// pulled-back curvature with a negative diagonal. A diagonal of 0, and an
/// untransformed factor outside the circle, are kept.
#[test]
#[allow(clippy::type_complexity)]
fn a_saved_run_is_pulled_back_or_refused() {
    let shape = Shape {
        k: 2,
        p: 1,
        q: 0,
        sp: 0,
        sq: 0,
        s: 1,
        stationary: true,
        invertible: true,
    };
    let good = run_at(&shape, vec![1.0, -2.0, 0.5], diag(&[2.0, 3.0, 4.0]));
    let refused = |run: &est::Run, shape: &Shape, what: &str| {
        let mut run = run.clone();
        let before = (run.x.clone(), run.rm.clone());
        assert!(!run.pull_back_unconstrained(shape), "{what}");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&run.x), bits(&before.0), "{what}");
        assert_eq!(bits(&run.rm), bits(&before.1), "{what}");
    };
    let broken: [(&str, fn(&mut est::Run)); 7] = [
        ("a short x", |r| r.x.truncate(2)),
        ("a long x", |r| r.x.push(0.0)),
        ("a short curvature", |r| r.rm.truncate(4)),
        ("a NaN in x", |r| r.x[0] = f64::NAN),
        ("an infinity in the curvature", |r| r.rm[1] = f64::INFINITY),
        ("a factor on the circle", |r| r.x[2] = 1e10),
        ("a negative diagonal", |r| r.rm = diag(&[2.0, 3.0, -4.0])),
    ];
    for (what, change) in broken {
        let mut run = good.clone();
        change(&mut run);
        refused(&run, &shape, what);
    }
    for first in [diag(&[-1.0, 3.0, 4.0]), diag(&[2.0, -1.0, 4.0])] {
        refused(
            &run_at(&shape, good.x.clone(), first),
            &shape,
            "a negative one",
        );
    }
    let mut zero = run_at(&shape, good.x.clone(), diag(&[0.0, 0.0, 0.0]));
    assert!(zero.pull_back_unconstrained(&shape), "a diagonal of 0");
    let free = Shape {
        stationary: false,
        ..shape
    };
    let mut outside = run_at(&free, vec![1.0, -2.0, 1.5], good.rm.clone());
    assert!(
        outside.pull_back_unconstrained(&free),
        "an untransformed factor"
    );
    assert_eq!(outside.x, vec![1.0, -2.0, 1.5]);
    assert_eq!(outside.rm, good.rm);
}

/// One slot of an undecayed run is Ljung and Söderström's step, `R' = R + a
/// (psi psi' - R)` and `x' = x + a R'^-1 psi e`, and then each
/// moving-average block of `R'` carried to its new coefficients, the factor's
/// at `k + p` and the seasonal factor's at `k + p + q + sp`.
#[test]
fn a_slot_carries_each_moving_average_block_to_its_new_coefficients() {
    let shape = Shape {
        k: 1,
        p: 2,
        q: 3,
        sp: 1,
        sq: 2,
        s: 4,
        stationary: true,
        invertible: true,
    };
    let n = shape.n();
    let x = vec![0.5, 0.2, -0.1, 0.3, -0.2, 0.1, 0.25, 0.4, -0.3];
    let mut rm = diag(&vec![2.0; n]);
    for i in 0..n {
        for j in 0..n {
            rm[i * n + j] += 0.1 / (1.0 + (i + j) as f64);
        }
    }
    let mut run = run_at(&shape, x.clone(), rm.clone());
    let pol = Polys::new(&shape, &x);
    let mut rng = 3;
    let (mut xf, mut psi) = (Vec::new(), Vec::new());
    for _ in 0..20 {
        let (w, z) = (normal(&mut rng), [normal(&mut rng)]);
        run.rings
            .pass(&shape, &pol, Some(w), Some(&z), &mut xf, &mut psi);
    }
    let (w, xw) = (1.7, [0.9]);
    // The slot's `psi` and residual, read from a copy of its rings.
    let mut rings = run.rings.clone();
    let e = w - rings.w_hat(&pol, Some(&xw));
    rings.pass(&shape, &pol, Some(w), Some(&xw), &mut xf, &mut psi);
    let a = 1.0 / (run.v + 1.0);
    let mut want: Vec<f64> = (0..n * n)
        .map(|at| rm[at] + a * (psi[at / n] * psi[at % n] - rm[at]))
        .collect();
    let inverse = crate::oracle::inverse(&want);
    let next: Vec<f64> = (0..n)
        .map(|i| {
            let d: f64 = (0..n).map(|j| inverse[i * n + j] * psi[j] * e).sum();
            x[i] + a * d
        })
        .collect();
    let mut ma = est::MaWork::default();
    let (mut pa, mut pb) = (Vec::new(), Vec::new());
    for (off, len) in [(3, 3), (7, 2)] {
        est::rescale_ma_block(
            &mut want,
            n,
            off,
            &x[off..off + len],
            &next[off..off + len],
            &mut pa,
            &mut pb,
            &mut ma,
        );
    }
    run.slot(
        &shape,
        Some(w),
        1.0,
        Some(&xw),
        Some(&xw),
        &mut est::Work::default(),
    );
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
    assert!(x.iter().zip(&next).any(|(a, b)| !near(*a, *b)), "no step");
    for i in 0..n {
        assert!(near(run.x[i], next[i]), "x {i}: {} {}", run.x[i], next[i]);
        for j in 0..n {
            let (got, want) = (run.rm[i * n + j], want[i * n + j]);
            assert!(near(got, want), "R ({i}, {j}): {got} {want}");
        }
    }
}
