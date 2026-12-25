//! The model against the module's recursion written out one coordinate at a
//! time: every loss, rate and cap, rows that teach nothing, weights of more
//! than one size, and enough features for a kernel's lanes and their tail.

use super::*;

/// One target's sums, as the module docs name them.
struct Target {
    n: Vec<f64>,
    zz: Vec<f64>,
    d: Vec<f64>,
    /// The decay owed since the last row that taught the sums.
    owed: f64,
    /// The decayed weight of the rows that taught.
    w: f64,
    /// `Σλ^a w` and `Σλ^a` over them: the weights' own size.
    u: (f64, f64),
    /// The target's decayed mean and variance, where it is scaled.
    spread: (f64, f64),
}

fn forgets(c: &FtrlCfg) -> bool {
    matches!(c.decay, Decay::Halflife(h) if h.is_finite())
}

impl Target {
    fn new(c: &FtrlCfg) -> Self {
        let k = c.k_total();
        Self {
            n: vec![0.0; k],
            zz: vec![0.0; k],
            d: vec![if forgets(c) { c.beta / c.alpha } else { 0.0 }; k],
            owed: 1.0,
            w: 0.0,
            u: (0.0, 0.0),
            spread: (0.0, 0.0),
        }
    }

    fn coefficient(&self, c: &FtrlCfg, i: usize) -> f64 {
        let slope = !(c.fit_intercept && i == 0);
        let (l1, l2) = if slope { (c.l1, c.l2) } else { (0.0, 0.0) };
        let zz = self.zz[i];
        if zz.abs() <= l1 {
            return 0.0;
        }
        let rate = if forgets(c) {
            self.d[i] + l2
        } else {
            (c.beta + self.n[i].sqrt()) / c.alpha + l2
        };
        if rate > 0.0 {
            -(zz - zz.signum() * l1) / rate
        } else {
            0.0
        }
    }

    /// Score the row `z` and learn from it, giving the prediction.
    fn step(&mut self, c: &FtrlCfg, z: &[f64], y: Option<f64>, lam: f64, weight: f64) -> f64 {
        if self.w > 0.0 || self.owed != 1.0 {
            self.owed *= lam;
        }
        let coef: Vec<f64> = (0..z.len()).map(|i| self.coefficient(c, i)).collect();
        let raw: f64 = z.iter().zip(&coef).map(|(z, b)| z * b).sum();
        let scaled = c.standardize && c.loss == FtrlLoss::Squared;
        let (my, sy) = (self.spread.0, self.spread.1.sqrt());
        let p = match c.loss {
            FtrlLoss::Logistic => 1.0 / (1.0 + (-raw.clamp(-30.0, 30.0)).exp()),
            FtrlLoss::Squared if scaled => {
                let mean = if c.fit_intercept { my } else { 0.0 };
                mean + sy * raw
            }
            FtrlLoss::Squared => raw,
        };
        self.u = (self.u.0 * lam, self.u.1 * lam);
        let held = self.w * lam;
        self.w = held;
        let Some(y) = y.filter(|_| weight > 0.0) else {
            return p;
        };
        self.u = (self.u.0 + weight, self.u.1 + 1.0);
        self.w = held + weight;
        let step = weight / (self.u.0 / self.u.1);
        let mut err = p - y;
        if scaled {
            // The spread with the row in, about the mean where there is an
            // intercept and about zero without one. A history whose share
            // of it is below the normal doubles is forgotten.
            let held = if held / (held + weight) >= f64::MIN_POSITIVE {
                held
            } else {
                0.0
            };
            let (a, b) = (held / (held + weight), weight / (held + weight));
            let (my, vy) = self.spread;
            self.spread = if c.fit_intercept {
                if held == 0.0 {
                    (y, 0.0)
                } else {
                    (my + b * (y - my), a * vy + a * b * (y - my) * (y - my))
                }
            } else if held == 0.0 {
                (0.0, y * y)
            } else {
                (0.0, a * vy + b * y * y)
            };
            if self.spread.1 == 0.0 {
                return p;
            }
            err /= self.spread.1.sqrt();
        }
        let max_step = c
            .max_step
            .unwrap_or(if c.loss == FtrlLoss::Logistic && forgets(c) {
                1.0
            } else {
                f64::INFINITY
            });
        let fisher = c.loss == FtrlLoss::Logistic && forgets(c);
        for (i, &zi) in z.iter().enumerate() {
            let slope = !(c.fit_intercept && i == 0);
            let n_old = self.n[i] * self.owed * self.owed;
            let zz_old = self.zz[i] * self.owed;
            let d_old = self.d[i] * self.owed;
            let mut g = err * zi * step;
            let n = n_old
                + if fisher {
                    p * (1.0 - p) * (zi * step) * (zi * step)
                } else {
                    g * g
                };
            let s = (n.sqrt() - n_old.sqrt()) / c.alpha;
            let d = d_old + s;
            if max_step.is_finite() {
                let l2 = if slope { c.l2 } else { 0.0 };
                let rate = if forgets(c) {
                    d + l2
                } else {
                    (c.beta + n.sqrt()) / c.alpha + l2
                };
                g = g.clamp(-max_step * rate, max_step * rate);
            }
            self.zz[i] = zz_old + g - s * coef[i];
            self.n[i] = n;
            self.d[i] = d;
        }
        self.owed = 1.0;
        p
    }
}

/// A value in `[-1, 1)` from the row and the column.
fn value(i: usize, j: usize) -> f64 {
    let h = (i as u64 + 1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((j as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    ((h >> 40) % 2000) as f64 / 1000.0 - 1.0
}

/// Run `c` over 60 rows beside the recursion written out.
fn agree(c: FtrlCfg, weights: &[f64]) {
    let mut model = Ftrl::new(c.clone()).unwrap();
    let mut want = Target::new(&c);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()));
    for i in 0..60 {
        let x: Vec<f64> = (0..c.n_features).map(|j| value(i, j)).collect();
        let signal = 3.0 * x[0] - 2.0 * x[x.len() - 1] + 0.5 * value(i, 99);
        let y = match c.loss {
            FtrlLoss::Logistic => f64::from(u8::from(signal > 0.0)),
            FtrlLoss::Squared => signal,
        };
        // Now and then no target, and a longer step of the clock.
        let y = (i % 5 != 3).then_some(y);
        let d_clock = if i % 7 == 6 { 3.0 } else { 1.0 };
        let weight = weights[i % weights.len()];
        let got = model.step(&x, &[y], d_clock, weight).pred[0];
        let lam = c.decay.factor(d_clock);
        // The row read: `[1, x]`, or under `standardize` `[1, z]`, whose
        // moments are the scaler's and tested beside it.
        let z = if c.standardize {
            model.zbuf.clone()
        } else {
            let one = c.fit_intercept.then_some(1.0);
            one.into_iter().chain(x.iter().copied()).collect()
        };
        let p = want.step(&c, &z, y, lam, weight);
        assert!(close(got, p), "row {i}: {got} {p} of {c:?}, {weights:?}");
    }
    for (i, got) in model.n[0].iter().enumerate() {
        let n = want.n[i] * want.owed * want.owed;
        let held = got * model.pending[0] * model.pending[0];
        assert!(close(held, n), "n[{i}]: {held} {n} of {c:?}");
        let (zz, d) = (want.zz[i] * want.owed, want.d[i] * want.owed);
        assert!(
            close(model.zz[0][i] * model.pending[0], zz),
            "zz[{i}] of {c:?}"
        );
        assert!(
            close(model.prox[0][i] * model.pending[0], d),
            "d[{i}] of {c:?}"
        );
    }
    let coefficients = model.coefficients();
    let mut row = vec![f64::NAN; coefficients[0].len()];
    assert!(model.coefficient_row_into(0, &mut row));
    for (a, b) in row.iter().zip(&coefficients[0]) {
        assert_eq!(a.to_bits(), b.to_bits(), "{c:?}");
    }
    assert!(!model.coefficient_row_into(1, &mut row));
    let mut long = vec![7.0; row.len() + 1];
    assert!(!model.coefficient_row_into(0, &mut long));
    assert!(long.iter().all(|&v| v == 7.0));
}

fn base(loss: FtrlLoss, n_features: usize) -> FtrlCfg {
    FtrlCfg {
        n_features,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        alpha: 0.7,
        beta: 1.0,
        l1: 0.0,
        l2: 0.0,
        min_weight: 0.0,
        strict_binary: false,
        loss,
        standardize: false,
        max_step: None,
    }
}

#[test]
fn the_model_is_the_recursion_one_coordinate_at_a_time() {
    for loss in [FtrlLoss::Logistic, FtrlLoss::Squared] {
        for decay in [Decay::Halflife(20.0), Decay::Halflife(f64::INFINITY)] {
            // 3 slopes are all scalar; 11 are two lanes of four and a tail.
            for k in [3, 11] {
                for max_step in [None, Some(0.05), Some(1.0), Some(f64::INFINITY)] {
                    for (l1, l2) in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.5), (0.2, 0.5)] {
                        for weights in [&[1.0][..], &[2.5], &[1.0, 3.0, 0.5]] {
                            let c = FtrlCfg {
                                decay,
                                max_step,
                                l1,
                                l2,
                                // Large, so the cap of 1 binds too.
                                alpha: if max_step == Some(1.0) { 8.0 } else { 0.7 },
                                ..base(loss, k)
                            };
                            agree(c.clone(), weights);
                            let fit_intercept = false;
                            agree(FtrlCfg { fit_intercept, ..c }, weights);
                        }
                    }
                }
            }
        }
    }
}

/// The default cap under decayed logistic loss binds, at a rate large enough.
#[test]
fn the_default_cap_of_decayed_logistic_loss_binds() {
    let c = FtrlCfg {
        alpha: 8.0,
        ..base(FtrlLoss::Logistic, 11)
    };
    agree(c, &[1.0]);
}

/// Without an intercept, and without the round-0 weight `beta / alpha`.
#[test]
fn the_model_is_the_recursion_without_an_intercept_or_a_prior() {
    for fit_intercept in [false, true] {
        for k in [3, 11] {
            let c = FtrlCfg {
                fit_intercept,
                beta: 0.0,
                ..base(FtrlLoss::Squared, k)
            };
            agree(c.clone(), &[1.0]);
            agree(FtrlCfg { l1: 0.2, ..c }, &[1.0, 3.0]);
        }
    }
}

/// Under `standardize` the squared loss reads the target in units of its
/// spread.
#[test]
fn a_standardized_squared_loss_is_the_recursion_in_the_targets_spread() {
    for fit_intercept in [false, true] {
        for decay in [Decay::Halflife(20.0), Decay::Halflife(f64::INFINITY)] {
            for weights in [&[1.0][..], &[1.0, 3.0, 0.5]] {
                let c = FtrlCfg {
                    standardize: true,
                    fit_intercept,
                    decay,
                    ..base(FtrlLoss::Squared, 11)
                };
                agree(c, weights);
            }
        }
    }
}
