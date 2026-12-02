//! Review 584's M1-2 and M1-4: under `calibrated_noise` the noise estimate
//! is the model's noise, whatever the leverage and the weights, and a weight
//! column's scale moves no prediction. Each stream is drawn from the model's
//! own truth, so the squared innovation over its predictive variance is one
//! draw of `χ²₁` a row, mean 1, where the filter is calibrated.

use super::*;
use crate::Extra;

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

/// The spec's form, unstandardized and through the origin on `k` features,
/// emitting `mahal`.
fn cfg(k: usize, half_life: f64, calibrated: bool) -> KalmanCfg {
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
        emit_mahal: true,
        calibrated_noise: calibrated,
    }
}

/// What a run read: the mean squared `mahal` and the mean `σ²` over the
/// rows past the first `burn` (one stream, the noise's variance 1 at a
/// weight of 1).
struct Read {
    mahal2: f64,
    sigma2: f64,
}

/// `n` rows of the model's truth on `k` standard normal features: the
/// coefficients walk at the drift `coef_half_life = h` implies when `walk`,
/// and the target's noise is `1 / w` with `w` from `weight`.
fn run(
    k: usize,
    h: f64,
    walk: bool,
    weight: &dyn Fn(&mut Draws) -> f64,
    calibrated: bool,
    seed: u64,
) -> Read {
    let (n, burn) = (12_000, 2_000);
    let mut m = Kalman::new(cfg(k, h, calibrated)).unwrap();
    let mut r = Draws(seed);
    let mut beta: Vec<f64> = (0..k).map(|_| r.normal()).collect();
    let drift = if walk && h.is_finite() {
        std::f64::consts::LN_2 / h
    } else {
        0.0
    };
    let (mut m2, mut s2, mut rows) = (0.0, 0.0, 0.0);
    for t in 0..n {
        for b in &mut beta {
            *b += drift * r.normal();
        }
        let x: Vec<f64> = (0..k).map(|_| r.normal()).collect();
        let w = weight(&mut r);
        let y = x.iter().zip(&beta).map(|(x, b)| x * b).sum::<f64>() + r.normal() / w.sqrt();
        let d = if t == 0 { 0.0 } else { 1.0 };
        let step = m.step(&x, &[Some(y)], d, w);
        if t >= burn {
            let Some(Extra::Kalman { values }) = step.extra else {
                panic!("row {t}: no mahal")
            };
            m2 += values[0] * values[0];
            s2 += m.sigma2()[0];
            rows += 1.0;
        }
    }
    Read {
        mahal2: m2 / rows,
        sigma2: s2 / rows,
    }
}

fn unit(_: &mut Draws) -> f64 {
    1.0
}

/// The noise estimate under leverage (M1-2, part 1): the mean of `e²` read
/// `σ² (1 + z' P⁻ z)` averaged, too large by the mean leverage, which grows
/// with `k / coef_half_life`; measured by the review 1.28 at `k = 20, h =
/// 50` and 1.85 at `h = 20`, the predictive variance 1.3 and 1.9 times too
/// large. The conjugate estimate reads `σ²` and the squared `mahal` 1.
#[test]
fn the_noise_estimate_is_the_noise_at_any_leverage() {
    for (k, h) in [(10, 50.0), (20, 50.0), (20, 20.0)] {
        let got = run(k, h, true, &unit, true, 584 + k as u64);
        assert!(
            (got.mahal2 - 1.0).abs() < 0.05,
            "k={k} h={h}: mean mahal² {}",
            got.mahal2
        );
        assert!(
            (got.sigma2 - 1.0).abs() < 0.08,
            "k={k} h={h}: mean σ² {}",
            got.sigma2
        );
        // The estimate as it was, the mean of `e²`, on the same stream.
        let was = run(k, h, true, &unit, false, 584 + k as u64);
        assert!(was.sigma2 > 1.1, "k={k} h={h}: σ² as it was {}", was.sigma2);
    }
}

/// The noise estimate under a weight column (M1-2, part 2): the gain reads
/// a weight as a precision, `s = z' P z + 1 / w`, where `Σ w e² / Σ w` read
/// `σ² / w̄`; measured by the review, the mean squared `mahal` was 50.7 for
/// weights of 1 or 100 and 1.65 for weights uniform on 0.3 to 3. Read as a
/// precision throughout, it is 1 under either.
#[test]
fn the_noise_estimate_reads_a_weight_as_a_precision() {
    let half: &dyn Fn(&mut Draws) -> f64 = &|r| if r.uniform() < 0.5 { 1.0 } else { 100.0 };
    let spread: &dyn Fn(&mut Draws) -> f64 = &|r| 0.3 + 2.7 * r.uniform();
    for (name, weight) in [("1 or 100", half), ("0.3 to 3", spread)] {
        let got = run(3, f64::INFINITY, false, weight, true, 41);
        assert!(
            (got.mahal2 - 1.0).abs() < 0.05,
            "{name}: mean mahal² {}",
            got.mahal2
        );
        let was = run(3, f64::INFINITY, false, weight, false, 41);
        assert!(
            (was.mahal2 - 1.0).abs() > 0.3,
            "{name}: mean mahal² as it was {}",
            was.mahal2
        );
    }
}

/// `coef_half_life` is a half-life on the clock at any weight scale (M1-4):
/// the drift is matched to EW-RLS at the information the rows carry, so a
/// weight column times a constant moves no prediction. Measured by the
/// review at a constant weight, a step in the truth took 51 rows to half
/// learn at `w = 1`, 26 at 4, 6 at 100 and 501 at 0.01.
#[test]
fn a_weight_column_times_a_constant_moves_no_prediction() {
    for standardize in [false, true] {
        for intercept in [false, true] {
            let mut base = cfg(2, 30.0, true);
            base.standardize = standardize;
            base.fit_intercept = intercept;
            base.emit_mahal = false;
            let mut a = Kalman::new(base.clone()).unwrap();
            let mut b = Kalman::new(base).unwrap();
            let mut r = Draws(7);
            let mut worst: f64 = 0.0;
            for t in 0..600 {
                let x = [1.0 + r.normal(), -2.0 + 3.0 * r.normal()];
                let w = 0.2 + r.uniform();
                let y = 0.5 + (1.0 + t as f64 / 300.0) * x[0] - x[1] + r.normal() / w.sqrt();
                let d = if t == 0 { 0.0 } else { 1.0 };
                let pa = a.step(&x, &[Some(y)], d, w).pred[0];
                let pb = b.step(&x, &[Some(y)], d, 100.0 * w).pred[0];
                assert_eq!(pa.is_nan(), pb.is_nan(), "row {t}");
                if pa.is_finite() {
                    worst = worst.max((pa - pb).abs() / pa.abs().max(1.0));
                    // The predictive variance is the same number too.
                    let (va, vb) = (a.pred_var(&x)[0], b.pred_var(&x)[0]);
                    assert!(
                        (va - vb).abs() <= 1e-9 * va.abs(),
                        "row {t}: pred_var {va} vs {vb}"
                    );
                }
            }
            assert!(
                worst < 1e-10,
                "standardize={standardize} intercept={intercept}: {worst}"
            );
        }
    }
}

/// The rows a step in the truth takes to be half learned, at a constant
/// weight `w` on noise-free rows (the review's `weight_halflife.py`): the
/// same at every `w`, as EW-RLS's at a half-life of 50.
#[test]
fn a_step_is_half_learned_in_the_same_rows_at_any_weight() {
    let half_time = |w: f64| {
        let mut base = cfg(1, 50.0, true);
        base.emit_mahal = false;
        let mut m = Kalman::new(base).unwrap();
        let mut r = Draws(3);
        let z = |r: &mut Draws| if r.uniform() < 0.5 { -1.0 } else { 1.0 };
        // Settle on a slope of 1, with a little noise to size the noise.
        for t in 0..4_000 {
            let x = z(&mut r);
            let d = if t == 0 { 0.0 } else { 1.0 };
            m.step(&[x], &[Some(x + 1e-3 * r.normal() / w.sqrt())], d, w);
        }
        for t in 1..2_000 {
            let x = z(&mut r);
            m.step(&[x], &[Some(2.0 * x)], 1.0, w);
            if m.coefficients()[0][0] >= 1.5 {
                return t;
            }
        }
        panic!("w={w}: never half learned");
    };
    let at_one = half_time(1.0);
    for w in [0.01, 4.0, 100.0] {
        assert_eq!(half_time(w), at_one, "w={w}");
    }
}

/// A weight `k` is the row repeated `k` times at one clock instant: the
/// weight scale counts the instants that observed a target, the rows of one
/// instant summed, so the copies' scale is the weighted row's and the drift
/// and the prior read the same number. Before, the scale counted rows, and
/// the copies, each of weight 1, read a scale of 1 where the weighted rows
/// read their mean weight: predictions 12% apart. The first row is single:
/// the prior is sized on an instant's first row, and a standardized slot's
/// scale can become usable between two copies, as `tests/test_common_parameters.py`'s
/// stream also avoids.
#[test]
fn a_weight_k_is_k_copies_of_the_row_at_one_instant() {
    for standardize in [false, true] {
        for intercept in [false, true] {
            for obs_var in [None, Some(1.0)] {
                let mut base = cfg(2, 30.0, true);
                base.standardize = standardize;
                base.fit_intercept = intercept;
                base.emit_mahal = false;
                if obs_var.is_some() {
                    base.noise_units = false;
                    base.obs_var = obs_var;
                }
                let mut a = Kalman::new(base.clone()).unwrap();
                let mut b = Kalman::new(base).unwrap();
                let mut r = Draws(11);
                let (mut worst, mut moved): (f64, f64) = (0.0, 0.0);
                for t in 0..600 {
                    let x = [1.0 + r.normal(), -2.0 + 3.0 * r.normal()];
                    let k = if t % 3 == 0 && t > 0 { 2 + t % 2 } else { 1 };
                    let y = 0.5 + (1.0 + t as f64 / 300.0) * x[0] - x[1] + r.normal();
                    let d = if t == 0 { 0.0 } else { 1.0 };
                    let pa = a.step(&x, &[Some(y)], d, k as f64).pred[0];
                    let pb = b.step(&x, &[Some(y)], d, 1.0).pred[0];
                    for _ in 1..k {
                        b.step(&x, &[Some(y)], 0.0, 1.0);
                    }
                    assert_eq!(pa.is_nan(), pb.is_nan(), "row {t}");
                    if pa.is_finite() {
                        worst = worst.max((pa - pb).abs() / pa.abs().max(1.0));
                    }
                    for (ca, cb) in a.coefficients()[0].iter().zip(&b.coefficients()[0]) {
                        moved = moved.max((ca - cb).abs() / ca.abs().max(1.0));
                    }
                }
                let label =
                    format!("standardize={standardize} intercept={intercept} obs_var={obs_var:?}");
                assert!(worst < 1e-12, "{label}: pred {worst}");
                assert!(moved < 1e-12, "{label}: coef {moved}");
            }
        }
    }
}
