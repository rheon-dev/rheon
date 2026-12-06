//! Review 2026-12-05 THY-10 (PLAN 633): several rows at one clock instant.
//! The instants' weight scale is the drift's and the prior's, one step of
//! the clock's information; a readout describes one row and reads one
//! row's noise, `R / w`: the row's own weight where the row is scored, the
//! EW mean weight of a row where none is given. 2.1.0 read the instant's
//! summed weight there, and with 100 unit-weight rows at one instant a row
//! at `x = 3` read an `error_inflation` of 3.35 where 2.0.0 read 1.05.

use super::*;

/// SplitMix64 and Box-Muller: the streams' draws.
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The spec's form, unstandardized and through the origin on `k` features.
fn cfg(k: usize, half_life: f64) -> KalmanCfg {
    KalmanCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: false,
        decay: Decay::Halflife(200.0),
        half_life: vec![half_life],
        q: None,
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

/// The calibration oracle at `K` rows an instant: a stream drawn from the
/// model's own truth -- the coefficients walk once an instant at the drift
/// the filter derives for `K` rows of weight `w̄` an instant, `(ln 2 / h)²
/// / (K w̄)`, and each row's noise is `1 / w` -- so a row's squared
/// innovation over its predictive variance, `e² / (σ² (z'P⁻z + 1 / w))`, is
/// one draw of `χ²₁`, mean 1. The gate's statistic gives that variance as
/// `σ² infl² / w`, `infl` read at the row's own weight. Read at the
/// instant's summed weight, `infl² = 1 + K w̄ z'P⁻z`, its mean was below 1
/// and fell with `K`.
fn calibration(k_rows: usize, weight: &dyn Fn(&mut Draws) -> f64, seed: u64) -> f64 {
    let (k, h, instants, burn) = (3, 20.0, 3_000, 500);
    let mut m = Kalman::new(cfg(k, h)).unwrap();
    let mut r = Draws(seed);
    let mut beta: Vec<f64> = (0..k).map(|_| r.normal()).collect();
    let mut infl = Vec::new();
    let (mut sum, mut rows) = (0.0, 0.0);
    // The filter's drift is measured at the instants' scale, the summed
    // weight an instant; the truth walks at the same rate.
    let mut w_mean = 0.0;
    for t in 0..instants {
        let ws: Vec<f64> = (0..k_rows).map(|_| weight(&mut r)).collect();
        w_mean += (ws.iter().sum::<f64>() - w_mean) / (t + 1) as f64;
        let drift = std::f64::consts::LN_2 / h / w_mean.sqrt();
        for b in &mut beta {
            *b += drift * r.normal();
        }
        for (i, &w) in ws.iter().enumerate() {
            let x: Vec<f64> = (0..k).map(|_| r.normal()).collect();
            let y = x.iter().zip(&beta).map(|(x, b)| x * b).sum::<f64>() + r.normal() / w.sqrt();
            let d = if t > 0 && i == 0 { 1.0 } else { 0.0 };
            let s2 = m.sigma2()[0];
            assert!(m.row_error_inflation_at(&x, d, Some(w), &mut infl));
            let pred = m.step(&x, &[Some(y)], d, w).pred[0];
            if t >= burn && pred.is_finite() {
                let e = y - pred;
                sum += e * e * w / (s2 * infl[0] * infl[0]);
                rows += 1.0;
            }
        }
    }
    sum / rows
}

fn unit(_: &mut Draws) -> f64 {
    1.0
}

#[test]
fn a_row_at_a_shared_instant_reads_one_rows_noise() {
    let spread: &dyn Fn(&mut Draws) -> f64 = &|r| 0.3 + 2.7 * r.uniform();
    for k_rows in [1, 5, 20] {
        for (name, weight) in [
            ("unit", &unit as &dyn Fn(&mut Draws) -> f64),
            ("0.3 to 3", spread),
        ] {
            let got = calibration(k_rows, weight, 633 + k_rows as u64);
            assert!(
                (got - 1.0).abs() < 0.05,
                "K={k_rows} weights {name}: mean squared standardized innovation {got}"
            );
        }
    }
}

/// The readouts against a longhand Kalman recursion on a stream with
/// several rows an instant, weight-0 rows among them (hard rule 9): `R` and
/// `Q` given, unstandardized, so each row's innovation variance is `z'Pz +
/// R / w` with `P` taking `Q` once an instant. The row's `error_inflation`
/// at its own weight is `sqrt(s w / R)`, to rounding; with no weight, and
/// for a row of weight 0, it and `pred_var` and the forecasts' variance
/// read the EW mean weight of the rows, `Σ λ w / Σ λ` over the rows of
/// weight above 0.
#[test]
fn the_readouts_follow_a_longhand_recursion_at_tied_instants() {
    let (k, r_noise, q, p0) = (2, 0.7, 0.01, 2.0);
    let mut c = cfg(k, f64::INFINITY);
    c.noise_units = false;
    c.obs_var = Some(r_noise);
    c.q = Some(vec![q; k]);
    c.p0 = p0;
    c.horizons = vec![0.0, 3.0];
    let decay = c.decay;
    let mut m = Kalman::new(c).unwrap();
    let mut rd = Draws(19);
    // The longhand state: `b`, `P`, and the rows' EW weight and count.
    let mut b = vec![0.0; k];
    let mut p = vec![0.0; k * k];
    let (mut wsum, mut wcount) = (0.0_f64, 0.0_f64);
    let mut sized = false;
    // The clock since the last row that observed the target: a row of
    // weight 0 observes nothing, so its step is charged at the next.
    let mut gap = 0.0;
    let mut infl = Vec::new();
    let (mut checked, mut worst): (usize, f64) = (0, 0.0);
    for t in 0..120 {
        let k_rows = 1 + (t % 4) * 3;
        for i in 0..k_rows {
            let d = if t > 0 && i == 0 { 1.0 } else { 0.0 };
            let w = match (t + i) % 5 {
                0 => 0.0,
                1 => 2.5,
                2 => 0.4,
                _ => 1.0,
            };
            let x: Vec<f64> = (0..k).map(|_| rd.normal()).collect();
            let y = 0.5 * x[0] - x[1] + 0.3 * rd.normal();
            let lam = decay.factor(d);
            wsum *= lam;
            wcount *= lam;
            // `P` as the row finds it: the drift for the clock since the
            // last observation, once an instant.
            gap += d;
            let mut pp = p.clone();
            if sized && gap > 0.0 {
                for i in 0..k {
                    pp[i * k + i] += q * gap * gap;
                }
            }
            let quad = |pp: &[f64]| {
                let mut s = 0.0;
                for a in 0..k {
                    for bb in 0..k {
                        s += x[a] * pp[a * k + bb] * x[bb];
                    }
                }
                s
            };
            let mean_w = if wcount > 0.0 { wsum / wcount } else { 1.0 };
            if sized {
                let qd = quad(&pp);
                let own = if w > 0.0 { w } else { mean_w };
                assert!(m.row_error_inflation_at(&x, d, Some(w), &mut infl));
                let want = (1.0 + qd * own / r_noise).sqrt();
                worst = worst.max((infl[0] - want).abs() / want);
                assert!(m.row_error_inflation_at(&x, d, None, &mut infl));
                let want = (1.0 + qd * mean_w / r_noise).sqrt();
                worst = worst.max((infl[0] - want).abs() / want);
                // The forecast at a span of 0 is the prediction's variance
                // at the mean row weight, as `pred_var` reads it.
                let read = m.predict(&x, d);
                let want = qd + r_noise / mean_w;
                worst = worst.max((read.pred[3] - want).abs() / want);
                if gap == 0.0 {
                    let pv = m.pred_var(&x)[0];
                    worst = worst.max((pv - want).abs() / want);
                }
                checked += 1;
            }
            let pred = m.step(&x, &[Some(y)], d, w).pred[0];
            if w == 0.0 {
                continue;
            }
            gap = 0.0;
            if !sized {
                // The prior, sized on the first row at its weight.
                for i in 0..k {
                    p[i * k + i] = p0 * r_noise / w;
                }
                sized = true;
            } else {
                p = pp;
            }
            let s = quad(&p) + r_noise / w;
            let pz: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|bb| p[a * k + bb] * x[bb]).sum())
                .collect();
            let e = y - x.iter().zip(&b).map(|(x, b)| x * b).sum::<f64>();
            if pred.is_finite() {
                assert!((pred - (y - e)).abs() < 1e-9, "row {t}.{i}: pred {pred}");
            }
            for a in 0..k {
                b[a] += pz[a] / s * e;
                for bb in 0..k {
                    p[a * k + bb] -= pz[a] * pz[bb] / s;
                }
            }
            wsum += w;
            wcount += 1.0;
        }
    }
    assert!(checked > 500, "{checked} rows checked");
    assert!(worst < 1e-10, "worst relative difference {worst}");
}

/// The case the review measured, on the model: 100 unit-weight rows at one
/// instant, then a row at `x = 3`. Its `error_inflation` is its own, 1.05
/// as 2.0.0 read it (the drift differs from 2.0.0's, measured at the
/// instant's scale, so not to the bit), not 3.35 at the instant's summed
/// weight, which `max_error_inflation = 2` withheld.
#[test]
fn a_hundred_rows_at_one_instant_do_not_inflate_the_next_row() {
    let mut c = cfg(1, 100.0);
    c.fit_intercept = true;
    c.half_life = vec![100.0, 1e9];
    c.decay = Decay::Halflife(100.0);
    c.revert_half_life = vec![f64::INFINITY; 2];
    let mut m = Kalman::new(c).unwrap();
    let mut r = Draws(0);
    for _ in 0..100 {
        let x = r.normal();
        m.step(&[x], &[Some(1.0 + 0.5 * x + r.normal())], 0.0, 1.0);
    }
    let mut infl = Vec::new();
    assert!(m.row_error_inflation_at(&[3.0], 1.0, Some(1.0), &mut infl));
    assert!(infl[0] < 1.2, "own weight: {}", infl[0]);
    assert!(m.row_error_inflation_at(&[3.0], 1.0, None, &mut infl));
    assert!(infl[0] < 1.2, "mean row weight: {}", infl[0]);
}

/// THY-10 (3): a nonlinear filter whose level waits for the observation
/// that starts it predicts nothing, so `pred_var` reads no variance of a
/// prediction there either, as `predicts` reads it; before, unstandardized
/// with the slopes' prior sized, it read the slopes' variance at an index
/// of 0. Once a row starts the level, both read.
#[test]
fn a_nonlinear_level_waiting_for_its_start_has_no_pred_var() {
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        let obs = KalmanObs {
            family: KalmanFamily::Poisson,
            link: KalmanLink::Log,
            filter,
            ..KalmanObs::default()
        };
        let mut c = cfg(2, f64::INFINITY);
        c.fit_intercept = true;
        c.half_life = Vec::new();
        c.q = Some(vec![1e-4; 3]);
        c.calibrated_noise = false;
        c.obs = obs;
        let mut m = Kalman::new(c).unwrap();
        // A row whose target is null starts nothing.
        let s = m.step(&[0.2, -0.1], &[None], 0.0, 1.0);
        assert!(s.pred[0].is_nan(), "{filter:?}: predicted {}", s.pred[0]);
        let pv = m.pred_var(&[0.2, -0.1])[0];
        assert!(pv.is_nan(), "{filter:?}: pred_var {pv} with the level open");
        m.step(&[0.1, 0.3], &[Some(4.0)], 1.0, 1.0);
        let pv = m.pred_var(&[0.2, -0.1])[0];
        assert!(
            pv.is_finite() && pv > 0.0,
            "{filter:?}: pred_var {pv} once started"
        );
    }
}
