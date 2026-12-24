use super::*;

/// A uniform draw on `(-1, 1)`.
pub(super) fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

pub(super) fn cfg(p: usize, k: usize) -> FmCfg {
    FmCfg {
        n_features: p,
        n_factors: k,
        seed: 7,
        ..FmCfg::default()
    }
}

pub(super) type Data = Vec<(Vec<f64>, f64)>;

/// A planted FM: `y = 0.5 + x·w + Σ_{i<j} ⟨u_i, u_j⟩ x_i x_j + noise`.
pub(super) fn planted(p: usize, n: usize, seed: u64) -> Data {
    let mut s = seed;
    let w: Vec<f64> = (0..p).map(|_| lcg(&mut s)).collect();
    let u: Vec<Vec<f64>> = (0..p)
        .map(|_| (0..2).map(|_| lcg(&mut s)).collect())
        .collect();
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..p).map(|_| lcg(&mut s)).collect();
            let mut y = 0.5;
            for i in 0..p {
                y += w[i] * x[i];
                for j in i + 1..p {
                    y += (u[i][0] * u[j][0] + u[i][1] * u[j][1]) * x[i] * x[j];
                }
            }
            (x, y + 0.05 * lcg(&mut s))
        })
        .collect()
}

/// One-hot users and items, `c` of each, the popularity falling off as
/// `1/rank`: features of two values, some rare.
fn ratings(c: usize, n: usize, seed: u64) -> Data {
    let mut s = seed;
    let taste: Vec<f64> = (0..2 * c).map(|_| 1.5 * lcg(&mut s)).collect();
    let pick = |s: &mut u64| {
        let total: f64 = (1..=c).map(|r| 1.0 / r as f64).sum();
        let mut u = (lcg(s) + 1.0) / 2.0 * total;
        (0..c)
            .find(|&r| {
                u -= 1.0 / (r + 1) as f64;
                u < 0.0
            })
            .unwrap_or(c - 1)
    };
    (0..n)
        .map(|_| {
            let (a, b) = (pick(&mut s), c + pick(&mut s));
            let mut x = vec![0.0; 2 * c];
            (x[a], x[b]) = (1.0, 1.0);
            (x, 1.0 + taste[a] * taste[b] + 0.5 * lcg(&mut s))
        })
        .collect()
}

pub(super) fn run(
    c: &FmCfg,
    data: &[(Vec<f64>, f64)],
    weight: impl Fn(usize) -> f64,
) -> (Vec<f64>, Fm) {
    let mut m = Fm::new(c.clone()).unwrap();
    let p = data
        .iter()
        .enumerate()
        .map(|(i, (x, y))| m.step(x, &[Some(*y)], 1.0, weight(i)).pred[0])
        .collect();
    (p, m)
}

pub(super) fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{what}: {a} vs {b}");
}

/// The mean squared error of `p` for the target over `rows`.
pub(super) fn mse(p: &[f64], data: &[(Vec<f64>, f64)], rows: std::ops::Range<usize>) -> f64 {
    let n = rows.len() as f64;
    rows.map(|i| (p[i] - data[i].1).powi(2)).sum::<f64>() / n
}

/// The pairs' weights of target 0 times `σ_0`, longhand: `⟨v_{i,f_j},
/// v_{j,f_i}⟩`, 0 on the diagonal.
fn pair_weights(c: &FmCfg, v: &[f64], unit: f64) -> Vec<Vec<f64>> {
    let (p, k, nf) = (c.n_features, c.n_factors, c.n_fields());
    let field = |i: usize| c.fields.as_ref().map_or(0, |f| f[i] as usize);
    let at = |i: usize, g: usize| &v[(i * nf + g) * k..][..k];
    (0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    if i == j {
                        return 0.0;
                    }
                    let (a, b) = (at(i, field(j)), at(j, field(i)));
                    unit * a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>()
                })
                .collect()
        })
        .collect()
}

/// `w_0 + Σ w_i x_i + Σ_{i<j} P_ij x_i x_j`.
fn quadratic(level: f64, w: &[f64], pairs: &[Vec<f64>], x: &[f64]) -> f64 {
    let mut r = level;
    for i in 0..x.len() {
        r += w[i] * x[i];
        for j in i + 1..x.len() {
            r += pairs[i][j] * x[i] * x[j];
        }
    }
    r
}

#[test]
fn the_prediction_is_the_pairs_sum_in_the_callers_units() {
    for fields in [None, Some(vec![0, 1, 1, 2, 0])] {
        for fit_intercept in [true, false] {
            let c = FmCfg {
                fields: fields.clone(),
                fit_intercept,
                ..cfg(5, 7)
            };
            let data = planted(5, 400, 3);
            let (_, m) = run(&c, &data, |_| 1.0);
            assert!((0..5).all(|i| m.scaler.is_known(i)));
            let (b, v) = (&m.coefficients()[0], &m.latents()[0]);
            let off = usize::from(fit_intercept);
            let level = if fit_intercept { b[0] } else { 0.0 };
            let pairs = pair_weights(&c, v, 1.0);
            for (x, _) in &data[..50] {
                let want = quadratic(level, &b[off..], &pairs, x);
                close(m.predict(x, 1.0).pred[0], want, 1e-13, "the score");
            }
        }
    }
}

/// While the scales are not known the coefficients are still in the
/// caller's units: at the moments as they stand they are the fit about the
/// mean, `a_i = (x_i − m_i)/s_i`.
#[test]
fn coefficients_before_the_scales_are_known_are_in_the_callers_units() {
    let c = cfg(4, 3);
    let data = planted(4, 9, 5);
    let (_, m) = run(&c, &data, |_| 1.0);
    assert!((0..4).all(|i| !m.scaler.is_known(i)));
    let (b, v) = (&m.coefficients()[0], &m.latents()[0]);
    let pairs = pair_weights(&c, v, 1.0);
    let held = pair_weights(&c, &m.latent[0], m.target[0].pair);
    for (x, _) in &data {
        let z: Vec<f64> = (0..4)
            .map(|i| (x[i] - m.scaler.center[i] - m.scaler.offset[i]) / m.scaler.sd(i))
            .collect();
        let want = quadratic(m.beta[0][0], &m.beta[0][1..], &held, &z);
        close(quadratic(b[0], &b[1..], &pairs, x), want, 1e-13, "the fit");
    }
    // A feature that never varied has no effect to state.
    let still: Data = data.iter().map(|(x, y)| (vec![x[0], 3.0], *y)).collect();
    let (_, m) = run(&cfg(2, 3), &still, |_| 1.0);
    assert_eq!(m.coefficients()[0][2], 0.0);
    assert!(m.latents()[0][3..].iter().all(|&v| v == 0.0));
}

/// The value target 0 is read at: `y`, as it is on the row that ends a run,
/// or, past where a row of one row's weight at most would more than double the
/// variance, where the row doubles it, once 1/0.3² rows bear on it.
pub(super) fn longhand_target(m: &Fm, y: f64, lam: f64, weight: f64) -> f64 {
    let t = &m.target[0];
    let aged = lam * m.w_target[0];
    let one = m.own_size(0);
    let after = one + (weight - one) / (aged / one + 1.0);
    let h = f64::max(aged, after.min(m.w_target[0]));
    let reach = |w: f64| (t.var * (h + w) / w).sqrt();
    let rows = 1.0 / t.crowd;
    let known = t.var > 0.0 && 0.09 * rows * t.mad.powi(2) >= t.var;
    if t.run > 0.0 {
        let near = (y - t.mean).abs() <= reach(weight.min(one)) * (t.run / t.var).sqrt();
        assert!(near, "a row held back takes no step");
        y
    } else if known && (y - t.mean).abs() > reach(weight.min(one)) {
        t.mean + reach(weight).copysign(y - t.mean)
    } else {
        y
    }
}

/// One step of target 0 by the module docs' equations, each sum over pairs
/// written out: `(w_0, w, v)` before the centres move, from the state before
/// the row, and `q`.
fn longhand_step(
    m: &Fm,
    x: &[f64],
    y: f64,
    lam: f64,
    weight: f64,
) -> (f64, Vec<f64>, Vec<f64>, f64) {
    let c = &m.cfg;
    let (p, k, nf) = (c.n_features, c.n_factors, c.n_fields());
    let sc = &m.scaler;
    let on = c.fit_intercept;
    let one = sc.weight / sc.rows;
    let held = f64::max(lam * sc.weight, one.min(sc.weight));
    let (old, new) = (held / (held + one), one / (held + one));
    // Each value about the mean with the row in it, and its variance.
    let mut a = vec![0.0; p];
    let mut dev = vec![0.0; p];
    let mut var = vec![0.0; p];
    for i in 0..p {
        let mean = if on { sc.center[i] + sc.offset[i] } else { 0.0 };
        if on {
            let after = mean + new * (x[i] - mean);
            dev[i] = x[i] - after;
            var[i] = old * sc.var[i] + old * (mean - after).powi(2) + new * (x[i] - after).powi(2);
        } else {
            dev[i] = x[i];
            var[i] = old * sc.var[i] + new * x[i] * x[i];
        }
        if sc.is_known(i) {
            a[i] = x[i] - if on { sc.center[i] } else { 0.0 };
        } else {
            dev[i] /= if var[i] > 0.0 { var[i].sqrt() } else { 1.0 };
            var[i] = 1.0;
            a[i] = dev[i];
        }
    }
    let logistic = c.loss == FmLoss::Logistic;
    let t = m.target.first().cloned().unwrap_or(Target {
        pair: 1.0,
        ..Default::default()
    });
    let off = usize::from(on);
    let w = &m.beta[0][off..];
    let level = if on { m.beta[0][0] } else { 0.0 };
    let v = &m.latent[0];
    let r = quadratic(level, w, &pair_weights(c, v, t.pair), &a);
    let y = if logistic {
        y
    } else {
        longhand_target(m, y, lam, weight)
    };
    let e = if logistic {
        1.0 / (1.0 + (-r).exp())
    } else {
        r
    } - y;
    let before = lam * m.w_target[0];
    let u = m.own_size(0);
    let u = u + (weight - u) / (before / u + 1.0);
    let omega = weight / u;
    let g = match c.schedule {
        LearningRate::InvScaling { power } => c.learning_rate / (1.0 + before / u).powf(power),
        _ => c.learning_rate,
    };
    let (eta, curve) = if logistic { (4.0 * g, 0.25) } else { (g, 1.0) };
    let (sy, alpha) = if logistic {
        (1.0, eta * omega)
    } else {
        let h = f64::max(before, u.min(m.w_target[0]));
        let (o, n) = (h / (h + weight), weight / (h + weight));
        let var = o * t.var + o * n * (y - t.mean).powi(2);
        (
            var.sqrt(),
            f64::max(eta * omega, weight / (t.level + weight)),
        )
    };
    let field = |i: usize| c.fields.as_ref().map_or(0, |f| f[i] as usize);
    let block = |i: usize, h: usize| (i * nf + h) * k;
    let mut q = curve * alpha;
    let mut step = vec![0.0; v.len()];
    for i in 0..p {
        let z2 = dev[i] * dev[i] / var[i];
        q += curve * omega * eta * z2;
        for h in 0..nf {
            let others: Vec<usize> = (0..p).filter(|&j| j != i && field(j) == h).collect();
            if others.is_empty() {
                continue;
            }
            let part = |n: usize| -> f64 {
                others
                    .iter()
                    .map(|&j| v[block(j, field(i)) + n] * a[j])
                    .sum()
            };
            let met: Vec<f64> = (0..k).map(part).collect();
            let size: f64 = others
                .iter()
                .map(|&j| {
                    let at = block(j, field(i));
                    v[at..at + k].iter().map(|v| v * v).sum::<f64>() * var[j]
                })
                .sum();
            let d = sy + t.pair * size;
            q += curve
                * omega
                * eta
                * c.latent_rate
                * t.pair
                * z2
                * met.iter().map(|m| m * m).sum::<f64>()
                / d;
            for (n, met) in met.iter().enumerate() {
                let at = block(i, h) + n;
                step[at] = eta * c.latent_rate / d
                    * (omega * e * dev[i] / var[i] * met + c.l2_latent * sy * v[at]);
            }
        }
    }
    q += eta * f64::max(c.l2, c.latent_rate * c.l2_latent);
    let cap = f64::min(1.0, 1.0 / q);
    let mut level = level - cap * alpha * e;
    let mut next = w.to_vec();
    for i in 0..p {
        next[i] -= cap * eta * (omega * e * dev[i] / var[i] + c.l2 * w[i]);
        // The intercept is the level at the mean with the row in it.
        level -= (next[i] - w[i]) * (a[i] - dev[i]);
    }
    let v = v.iter().zip(&step).map(|(v, s)| v - cap * s).collect();
    (level, next, v, q)
}

/// Every form of the step against its equations longhand, on the rows of a
/// stream with uneven weights, before the scales are known and after, with
/// the cap at work and not.
#[test]
fn the_step_is_its_equations() {
    let base = cfg(4, 5);
    let forms = [
        base.clone(),
        FmCfg {
            fields: Some(vec![0, 1, 0, 2]),
            l2: 0.3,
            ..base.clone()
        },
        FmCfg {
            loss: FmLoss::Logistic,
            l2: 0.02,
            l2_latent: 0.01,
            ..base.clone()
        },
        FmCfg {
            fit_intercept: false,
            schedule: LearningRate::InvScaling { power: 0.7 },
            l2_latent: 0.05,
            ..base.clone()
        },
        FmCfg {
            fields: Some(vec![1, 0, 0, 1]),
            schedule: LearningRate::Constant,
            learning_rate: 0.12,
            latent_rate: 3.0,
            ..base.clone()
        },
    ];
    for (form, c) in forms.into_iter().enumerate() {
        let c = FmCfg {
            decay: Decay::Halflife(25.0),
            ..c
        };
        let mut m = Fm::new(c.clone()).unwrap();
        let (mut capped, mut free, mut unknown, mut known, mut bounded) = (0, 0, 0, 0, 0);
        let mut s = 21;
        let mut data = planted(4, 200, 9);
        // One feature starts late, so pairs are read before its scale is known.
        data.iter_mut().take(60).for_each(|(x, _)| x[3] = 0.0);
        // Targets far out, once the spread is known: the bounded rows.
        data.iter_mut()
            .skip(90)
            .step_by(17)
            .for_each(|(_, y)| *y *= 40.0);
        for (i, (x, y)) in data.iter().enumerate() {
            let y = match c.loss {
                FmLoss::Squared => 10.0 * y,
                FmLoss::Logistic => f64::from(*y > 0.5),
            };
            let weight = 1.0 + 0.6 * lcg(&mut s);
            let was = m.clone();
            m.step(x, &[Some(y)], 1.0, weight);
            let scored = was.target.first().is_none_or(|t| t.pair > 0.0);
            // The first rows give the intercept and `σ_0`: their own test.
            if i < 3 || !scored {
                continue;
            }
            let lam = 0.5f64.powf(1.0 / 25.0);
            let (level, w, v, q) = longhand_step(&was, x, y, lam, weight);
            if !was.target.is_empty() && longhand_target(&was, y, lam, weight) != y {
                bounded += 1;
            }
            if q > 1.0 {
                capped += 1;
            } else {
                free += 1;
            }
            // What the row's step left, in the coordinates it was taken in.
            let mut at = was.clone();
            at.beta[0].clear();
            if c.fit_intercept {
                at.beta[0].push(level);
            }
            at.beta[0].extend(&w);
            at.latent[0] = v;
            at.scaler = m.scaler.clone();
            let moves = moved(&was, &m);
            let mut work = Work {
                moves,
                ..Work::default()
            };
            at.follow(&mut work);
            for (n, (a, b)) in m.beta[0]
                .iter()
                .chain(&m.latent[0])
                .zip(at.beta[0].iter().chain(&at.latent[0]))
                .enumerate()
            {
                close(*a, *b, 1e-11, &format!("form {form} row {i} number {n}"));
            }
            if (0..4).all(|i| was.scaler.is_known(i)) {
                known += 1;
            } else {
                unknown += 1;
            }
        }
        assert!(known > 50 && unknown > 5, "form {form}: {known} {unknown}");
        assert!(capped > 5, "form {form}: {capped} capped");
        assert!(free > 5, "form {form}: {free} free");
        let squared = c.loss == FmLoss::Squared;
        assert_eq!(bounded > 2, squared, "form {form}: {bounded} bounded");
    }
}

/// What moved between two states' coordinates.
fn moved(was: &Fm, now: &Fm) -> Moves {
    let (a, b) = (&was.scaler, &now.scaler);
    let mut out = Moves::default();
    for i in 0..a.var.len() {
        let by = if a.is_known(i) && !a.center.is_empty() {
            b.center[i] - a.center[i]
        } else {
            0.0
        };
        out.shifted |= by != 0.0;
        out.shift.push(by);
        match (a.is_known(i), b.is_known(i)) {
            (false, true) => out.rescaled.push((i, 1.0 / b.sd(i))),
            (true, false) => out.rescaled.push((i, b.sd(i))),
            _ => {}
        }
    }
    out
}

/// A move of the centres against its sum over pairs, longhand, and no
/// prediction moved.
#[test]
fn moving_the_centres_moves_no_prediction() {
    for fields in [None, Some(vec![0, 1, 1, 2, 0])] {
        let c = FmCfg {
            fields,
            ..cfg(5, 6)
        };
        let data = planted(5, 300, 8);
        let (_, mut m) = run(&c, &data, |_| 1.0);
        let by = vec![0.4, -1.3, 0.0, 2.5, 0.7];
        let pairs = pair_weights(&c, &m.latent[0], m.target[0].pair);
        let b = m.beta[0].clone();
        let mut level = b[0];
        let mut w = b[1..].to_vec();
        for i in 0..5 {
            level += b[1 + i] * by[i];
            for j in 0..5 {
                w[i] += pairs[i][j] * by[j];
                if j > i {
                    level += pairs[i][j] * by[i] * by[j];
                }
            }
        }
        let rows: Vec<_> = data[..20].iter().map(|(x, _)| x.clone()).collect();
        let before: Vec<f64> = rows.iter().map(|x| m.predict(x, 1.0).pred[0]).collect();
        let mut work = Work::default();
        work.moves.shift = by.clone();
        work.moves.shifted = true;
        m.follow(&mut work);
        for i in 0..5 {
            m.scaler.center[i] += by[i];
            m.scaler.offset[i] -= by[i];
            close(m.beta[0][1 + i], w[i], 1e-13, "a slope");
        }
        close(m.beta[0][0], level, 1e-13, "the level");
        for (x, was) in rows.iter().zip(before) {
            close(m.predict(x, 1.0).pred[0], was, 1e-12, "a prediction");
        }
    }
}

/// Features, one feature, the target or the weights times a power of two:
/// the same fit to the bit; times 3, or moved by a level, near rounding.
#[test]
fn a_unit_moves_no_prediction() {
    let shapes = [
        (None, planted(6, 700, 4)),
        (Some(vec![0, 0, 1, 1, 2, 2]), planted(6, 700, 4)),
        (None, ratings(3, 700, 6)),
    ];
    for (fields, mut data) in shapes {
        (data[300].1, data[500].1) = (1e4, -60.0);
        for half_life in [12.0, f64::INFINITY] {
            let c = FmCfg {
                fields: fields.clone(),
                decay: Decay::Halflife(half_life),
                l2: 0.01,
                l2_latent: 0.01,
                ..cfg(6, 4)
            };
            let base = run(&c, &data, |i| 1.0 + (i % 3) as f64).0;
            let scaled = |fx: &dyn Fn(usize, f64) -> f64, ty: f64, tw: f64| -> Vec<f64> {
                let d: Data = data
                    .iter()
                    .map(|(x, y)| {
                        let x = x.iter().enumerate().map(|(i, &v)| fx(i, v)).collect();
                        (x, y * ty)
                    })
                    .collect();
                let p = run(&c, &d, |i| tw * (1.0 + (i % 3) as f64)).0;
                p.iter().map(|p| p / ty).collect()
            };
            let two = |n: i32| 2f64.powi(n);
            for (what, got) in [
                ("features", scaled(&|_, v| v * two(9), 1.0, 1.0)),
                ("features down", scaled(&|_, v| v * two(-30), 1.0, 1.0)),
                (
                    "one feature",
                    scaled(&|i, v| if i == 2 { v * two(-7) } else { v }, 1.0, 1.0),
                ),
                ("target", scaled(&|_, v| v, two(13), 1.0)),
                ("target down", scaled(&|_, v| v, two(-21), 1.0)),
                ("weights", scaled(&|_, v| v, 1.0, two(-5))),
            ] {
                for (i, (a, b)) in got.iter().zip(&base).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{what}, row {i}: {a} vs {b}");
                }
            }
            for (what, got) in [
                ("features by 3", scaled(&|_, v| 3.0 * v, 1.0, 1.0)),
                ("target by 3", scaled(&|_, v| v, 3.0, 1.0)),
                ("weights by 3", scaled(&|_, v| v, 1.0, 3.0)),
                (
                    "features moved",
                    scaled(&|i, v| v + 16.0 * i as f64, 1.0, 1.0),
                ),
            ] {
                for (i, (a, b)) in got.iter().zip(&base).enumerate() {
                    close(
                        *a,
                        *b,
                        1e-9,
                        &format!("{what}, half-life {half_life}, row {i}"),
                    );
                }
            }
        }
    }
}

/// A feature at `1e9` and a target at `1e10`, each with a spread of about 1,
/// fit as the ones about 0 do.
#[test]
fn a_level_is_no_part_of_the_fit() {
    let data = planted(5, 3000, 12);
    let high: Data = data
        .iter()
        .map(|(x, y)| (x.iter().map(|v| v + 1e9).collect(), y + 1e10))
        .collect();
    for schedule in [
        LearningRate::InvScaling { power: 1.0 },
        LearningRate::Constant,
    ] {
        let c = FmCfg {
            schedule,
            learning_rate: if schedule == LearningRate::Constant {
                0.01
            } else {
                1.0
            },
            l2: 0.01,
            ..cfg(5, 4)
        };
        let low = mse(&run(&c, &data, |_| 1.0).0, &data, 2000..3000);
        let got = mse(&run(&c, &high, |_| 1.0).0, &high, 2000..3000);
        assert!(
            (got / low - 1.0).abs() < 0.01,
            "{schedule:?}: {got} vs {low}"
        );
        assert!(low < 0.02, "{schedule:?}: {low}");
    }
}

/// A target's first row is its intercept, wherever the features are: one
/// that starts late at a level leaves none of it in the slopes.
#[test]
fn a_targets_first_row_is_its_level() {
    let c = FmCfg {
        n_targets: 2,
        l2: 0.1,
        ..cfg(3, 2)
    };
    let mut m = Fm::new(c).unwrap();
    let data = planted(3, 200, 2);
    for (x, y) in &data[..100] {
        m.step(x, &[Some(*y), None], 1.0, 1.0);
    }
    let latent = m.latent[1].clone();
    m.step(&data[100].0, &[None, Some(1e9)], 1.0, 1.0);
    assert_eq!(m.beta[1], [1e9, 0.0, 0.0, 0.0]);
    assert_eq!(m.latent[1], latent);
    m.step(&data[101].0, &[None, Some(1e9 + 2.0)], 1.0, 1.0);
    m.step(&data[102].0, &[None, Some(1e9 - 7.0)], 1.0, 1.0);
    assert_eq!(m.target[1].pair, 0.0, "a spread three rows give");
    assert_eq!(m.latent[1], latent, "and no pair read");
    assert!(
        m.beta[1][1..].iter().all(|w| w.abs() < 100.0),
        "{:?}",
        m.beta[1]
    );
}

#[test]
fn a_planted_machine_is_learned() {
    let data = planted(6, 6000, 5);
    let var = {
        let mean = data.iter().map(|d| d.1).sum::<f64>() / 6000.0;
        data.iter().map(|d| (d.1 - mean).powi(2)).sum::<f64>() / 6000.0
    };
    for (schedule, learning_rate, share) in [
        (LearningRate::InvScaling { power: 1.0 }, 1.0, 0.02),
        (LearningRate::InvScaling { power: 0.6 }, 1.0, 0.05),
        (LearningRate::Constant, 0.01, 0.05),
    ] {
        let c = FmCfg {
            schedule,
            learning_rate,
            ..cfg(6, 4)
        };
        let tail = mse(&run(&c, &data, |_| 1.0).0, &data, 5000..6000);
        assert!(tail < share * var, "{schedule:?}: {tail} of {var}");
    }
}

#[test]
fn a_logistic_machine_classifies_an_interaction() {
    // The label is the sign of x0·x1, which no linear score separates.
    let c = FmCfg {
        loss: FmLoss::Logistic,
        ..cfg(3, 2)
    };
    let mut m = Fm::new(c).unwrap();
    let mut s = 9;
    let mut right = 0;
    for i in 0..8000 {
        let x: Vec<f64> = (0..3).map(|_| 100.0 * lcg(&mut s)).collect();
        let y = f64::from(x[0] * x[1] > 0.0);
        let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        assert!((0.0..=1.0).contains(&p));
        if i >= 7000 && (p > 0.5) == (y == 1.0) {
            right += 1;
        }
    }
    assert!(right > 900, "{right} of 1000");
}

/// One-hot columns rarer than the memory: `s²` decays towards 0 between a
/// category's rows, and a step divided by it ran away (to 1e6 and past) with
/// its scale held as known for good.
#[test]
fn a_category_rarer_than_the_memory_does_not_run_away() {
    let data = ratings(20, 20_000, 3);
    for fields in [None, Some((0..40).map(|i| i / 20).collect::<Vec<u32>>())] {
        for half_life in [3.0, 5.0, 10.0, 20.0] {
            let c = FmCfg {
                decay: Decay::Halflife(half_life),
                fields: fields.clone(),
                ..cfg(40, 6)
            };
            let (p, m) = run(&c, &data, |_| 1.0);
            let worst = p.iter().fold(0.0f64, |a, p| a.max(p.abs()));
            assert!(worst < 30.0, "half-life {half_life}: {worst}");
            let err = mse(&p, &data, 1000..20_000);
            assert!(err < 4.0, "half-life {half_life}: {err}");
            if half_life == 20.0 {
                let known = (0..40).filter(|&i| m.scaler.is_known(i)).count();
                assert!(known > 0 && known < 40, "{known} of 40 scales known");
            }
        }
    }
}

/// A constant column has no scale and no coefficient, and a column that is 0
/// for 2,000 rows and then matters is learned without disturbing the rest.
#[test]
fn a_constant_column_and_a_late_one() {
    let mut data = planted(4, 4000, 6);
    let clean = run(&cfg(4, 3), &data, |_| 1.0).0;
    for (i, (x, y)) in data.iter_mut().enumerate() {
        x.push(7.0);
        // Starts at row 2,000, and matters from there.
        let late = if i < 2000 {
            0.0
        } else {
            (i as f64 * 0.7).sin()
        };
        x.push(late);
        *y += 0.5 * late;
    }
    let (p, m) = run(&cfg(6, 3), &data, |_| 1.0);
    assert!(!m.scaler.is_known(4), "a constant has no scale");
    assert_eq!(m.coefficients()[0][5], 0.0);
    assert!(m.scaler.is_known(5));
    assert!((m.coefficients()[0][6] - 0.5).abs() < 0.1);
    assert!(p.iter().all(|p| p.abs() < 20.0));
    let (got, plain) = (
        mse(&p, &data, 3500..4000),
        mse(&clean, &planted(4, 4000, 6), 3500..4000),
    );
    assert!(got < plain + 0.03, "{got} vs {plain}");
}

/// Across a gap of 60 half-lives the coefficients stay, the history keeps
/// one row's weight, and the fit is back within its memory.
#[test]
fn a_long_gap_keeps_the_fit() {
    let c = FmCfg {
        decay: Decay::Halflife(100.0),
        ..cfg(5, 4)
    };
    let data = planted(5, 3000, 14);
    let mut m = Fm::new(c).unwrap();
    let mut p = Vec::new();
    for (i, (x, y)) in data.iter().enumerate() {
        let d = if i == 1500 { 6000.0 } else { 1.0 };
        if i == 1500 {
            let far = m.predict(x, d).pred[0];
            let near = m.predict(x, 1.0).pred[0];
            close(far, near, 1e-12, "a known fit reads no moment");
        }
        p.push(m.step(x, &[Some(*y)], d, 1.0).pred[0]);
        if i == 1500 {
            assert!(m.scaler.weight >= 1.9, "{}", m.scaler.weight);
        }
    }
    let worst = (1500..3000).fold(0.0f64, |a, i| a.max((p[i] - data[i].1).abs()));
    assert!(worst < 6.0, "{worst}");
    let (before, after) = (mse(&p, &data, 1200..1500), mse(&p, &data, 2700..3000));
    assert!(after < 1.3 * before, "{after} vs {before}");
}

/// One feature's unit times 100 at one row, on this stream: learned within 30
/// half-lives, the median over draws of the latents. On other streams it is
/// not, on any draw: the feature's latents are then 100 times too long in its
/// spreads, which holds its partners' steps down (PLAN 954). Every feature's
/// at once multiplies the pairs' terms by 1e4: the error falls from there, and
/// on some streams and draws not to where it was.
#[test]
fn a_change_of_units_is_absorbed() {
    for (which, near) in [(4..5, true), (0..5, false)] {
        let mut data = planted(5, 6000, 14);
        for (x, _) in data.iter_mut().skip(2000) {
            for i in which.clone() {
                x[i] *= 100.0;
            }
        }
        let mut ratio: Vec<f64> = (0..7)
            .map(|seed| {
                let c = FmCfg {
                    decay: Decay::Halflife(100.0),
                    seed,
                    ..cfg(5, 4)
                };
                let p = run(&c, &data, |_| 1.0).0;
                let from = if near { 1500..2000 } else { 2000..2100 };
                mse(&p, &data, 5000..6000) / mse(&p, &data, from)
            })
            .collect();
        ratio.sort_by(f64::total_cmp);
        let most = if near { 1.5 } else { 0.01 };
        assert!(ratio[3] < most, "{which:?}: {ratio:?}");
    }
}

/// The cap binds where the step would take away more than the row's error,
/// and there the row's own error is gone at first order: at a constant rate
/// of 1 every row is at the cap or past it, and a linear fit's error after
/// the row is `1 − q γ = 0`.
#[test]
fn the_cap_holds_a_step_to_the_rows_error() {
    // One feature has no pairs, so the step is linear and `q` exact.
    let c = FmCfg {
        schedule: LearningRate::Constant,
        ..cfg(1, 1)
    };
    for (rate, bound) in [(1.0, true), (0.05, false)] {
        let mut m = Fm::new(FmCfg {
            learning_rate: rate,
            ..c.clone()
        })
        .unwrap();
        for (x, y) in &planted(1, 100, 3) {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        let x = [0.9];
        let before = m.predict(&x, 1.0).pred[0];
        m.step(&x, &[Some(before + 1.0)], 1.0, 1.0);
        let left = before + 1.0 - m.predict(&x, 1.0).pred[0];
        if bound {
            close(left, 0.0, 1e-12, "the whole error taken");
        } else {
            assert!(left > 0.7 && left < 1.0, "{left}");
        }
    }
}

/// Both sides of the scale's switch: `rows · mad² / var` at `1/0.09` and
/// under it, and at a quarter of it, with and without the spread fallen.
#[test]
fn a_scale_is_known_and_lost_at_its_bounds() {
    use super::scaler::{knows, lost, off_centre};
    let edge = 1.0 / (crate::WARMUP_PRECISION * crate::WARMUP_PRECISION);
    let under = |v: f64| f64::from_bits(v.to_bits() - 1);
    assert!(knows(edge, 1.0) && !knows(under(edge), 1.0));
    assert!(!lost(edge / 4.0, 1.0, 2.0) && lost(under(edge / 4.0), 1.0, 2.0));
    assert!(!lost(0.1, 1.0, 1.0), "a spread that has not fallen is kept");
    assert!(!knows(0.0, 0.0) && lost(0.0, 0.0, 1.0));
    assert!(knows(1e-190, 1e-200) && !knows(1e-190, under(1e-200)));
    assert!(lost(1.0, under(1e-200), 1e-201));
    assert!(!off_centre(0.25, 6.25) && off_centre(0.2501, 6.25) && off_centre(-0.2501, 6.25));
}

/// The centre stays while the mean is within a tenth of a spread of it and
/// goes to the mean past that, a feature at a level included.
#[test]
fn the_centre_follows_the_mean_past_a_tenth_of_a_spread() {
    let c = FmCfg {
        decay: Decay::Halflife(50.0),
        ..cfg(3, 2)
    };
    let mut m = Fm::new(c).unwrap();
    let (mut moves, mut stays) = (0, 0);
    for (i, (x, y)) in planted(3, 1500, 4).iter().enumerate() {
        let drift = i as f64 * 0.002;
        let x: Vec<f64> = x.iter().map(|v| 1e6 + v + drift).collect();
        let was = m.clone();
        let next = [1e6 + drift, 1e6 + drift + 0.3, 1e6 + drift - 0.2];
        m.step(&x, &[Some(*y)], 1.0, 1.0);
        for f in 0..3 {
            let (o, s) = (m.scaler.offset[f], m.scaler.sd(f));
            assert!(o.abs() <= 0.1 * s * (1.0 + 1e-9), "row {i}: {o} of {s}");
            if !was.scaler.is_known(f) {
                continue;
            }
            if m.scaler.center[f] == was.scaler.center[f] {
                stays += 1;
            } else {
                assert!(o.abs() < 1e-9, "at the mean: {o}");
                moves += 1;
            }
        }
        assert!(m.predict(&next, 1.0).pred[0].is_finite());
    }
    assert!(
        moves > 20 && stays > 20 * moves,
        "{moves} moves, {stays} stays"
    );
}

#[test]
fn predict_is_the_step_and_a_zero_weight_row_teaches_nothing() {
    let c = FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(30.0),
        fields: Some(vec![0, 1, 1]),
        ..cfg(3, 2)
    };
    let mut a = Fm::new(c.clone()).unwrap();
    let mut s = 1;
    for i in 0..300 {
        let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
        let y = [Some(x[0] * x[1]), (i % 3 != 0).then_some(x[2])];
        let d = if i % 50 == 49 { 400.0 } else { 1.0 };
        let p = a.predict(&x, d);
        let st = a.step(&x, &y, d, 1.0 + (i % 2) as f64);
        assert_eq!(p.n_eff.to_bits(), st.n_eff.to_bits());
        for (u, v) in p.pred.iter().zip(&st.pred) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
    }
    // At no decay a zero-weight row leaves every number where it was.
    let (_, mut a) = run(&cfg(3, 2), &planted(3, 60, 1), |_| 1.0);
    let before = a.clone();
    a.step(&[0.5, -0.2, 0.3], &[Some(4.0)], 1.0, 0.0);
    assert_eq!(a, before);
    // A gap in two steps, the row between them of weight 0, is the gap.
    let (mut one, mut two) = (before.clone(), before);
    one.cfg.decay = Decay::Halflife(3.0);
    two.cfg.decay = Decay::Halflife(3.0);
    two.step(&[0.5, -0.2, 0.3], &[Some(4.0)], 6.0, 0.0);
    one.step(&[0.1, 0.2, 0.3], &[Some(1.0)], 9.0, 1.0);
    two.step(&[0.1, 0.2, 0.3], &[Some(1.0)], 3.0, 1.0);
    for (a, b) in one.beta[0].iter().zip(&two.beta[0]) {
        close(*a, *b, 1e-13, "a gap split");
    }
    close(one.scaler.weight, two.scaler.weight, 1e-13, "its weight");
}

#[test]
fn a_zero_weight_first_row_leaves_no_nan() {
    for fit_intercept in [true, false] {
        let mut m = Fm::new(FmCfg {
            decay: Decay::Halflife(5.0),
            fit_intercept,
            ..cfg(2, 2)
        })
        .unwrap();
        let fresh = m.clone();
        let s = m.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 0.0);
        assert_eq!(s.n_eff, 0.0);
        assert_eq!(m, fresh);
        assert_eq!(m.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 1.0).pred[0], 0.0);
        assert!(m.predict(&[1.0, 2.0], 1.0).pred[0].is_finite());
    }
}

#[test]
fn the_draws_are_the_seeds_the_groups_and_the_targets() {
    let at = |seed, group_hash, slot| {
        Fm::new(FmCfg {
            n_targets: 2,
            seed,
            group_hash,
            slot,
            ..cfg(3, 4)
        })
        .unwrap()
        .latent
    };
    let a = at(1, 2, 3);
    assert_eq!(a, at(1, 2, 3));
    assert_ne!(a, at(2, 2, 3));
    assert_ne!(a, at(1, 3, 3));
    assert_ne!(a, at(1, 2, 4));
    assert_ne!(a[0], a[1]);
    // The pairs' sum on independent standardized features spreads by
    // `init_scale`, whatever the shape: over many seeds, its mean square.
    for (p, k) in [(8, 3), (30, 10)] {
        let mut sum = 0.0;
        let mut s = 5;
        for seed in 0..2000 {
            let c = FmCfg {
                seed,
                init_scale: 0.2,
                ..cfg(p, k)
            };
            let m = Fm::new(c.clone()).unwrap();
            // Signs: mean 0, variance 1.
            let x: Vec<f64> = (0..p).map(|_| lcg(&mut s).signum()).collect();
            let pairs = pair_weights(&c, &m.latent[0], 1.0);
            sum += quadratic(0.0, &vec![0.0; p], &pairs, &x).powi(2);
        }
        let sd = (sum / 2000.0).sqrt();
        assert!((sd - 0.2).abs() < 0.015, "p {p}, k {k}: {sd}");
    }
}

/// The features' order picks which draw each feature starts at, and nothing
/// else: with the draws carried along, the reversed columns are the same fit.
#[test]
fn the_features_order_moves_only_the_draws() {
    let (p, k) = (5, 3);
    let data = planted(p, 1_500, 21);
    for fields in [None, Some(vec![0u32, 1, 1, 2, 0])] {
        let c = FmCfg {
            fields: fields.clone(),
            ..cfg(p, k)
        };
        let back = FmCfg {
            fields: fields.map(|f| f.into_iter().rev().collect()),
            ..c.clone()
        };
        let (mut a, mut b) = (Fm::new(c.clone()).unwrap(), Fm::new(back).unwrap());
        let drawn = b.latent[0].clone();
        let block = c.n_fields() * k;
        b.latent[0] = a.latent[0].chunks(block).rev().flatten().copied().collect();
        assert_ne!(drawn, b.latent[0], "the draws are by place");
        for (t, (x, y)) in data.iter().enumerate() {
            let w = 0.5 + (t % 3) as f64;
            let turned: Vec<f64> = x.iter().rev().copied().collect();
            let (f, g) = (
                a.step(x, &[Some(*y)], 0.99, w).pred[0],
                b.step(&turned, &[Some(*y)], 0.99, w).pred[0],
            );
            if t > 0 {
                close(g, f, 1e-11, &format!("row {t}"));
            }
        }
    }
}

/// A row at the bound of what a stream takes leaves every number finite,
/// and a target whose step would not be starts again from its draws, on the
/// first row within the features' bounds.
#[test]
fn a_step_that_would_not_be_finite_starts_the_target_again() {
    let (_, mut m) = run(&cfg(2, 2), &planted(2, 50, 1), |_| 1.0);
    m.beta[0][1] = 1e300;
    let was = m.latent.clone();
    m.step(&[1e100, 1e100], &[Some(1e100)], 1.0, 1.0);
    assert_eq!((&m.latent, m.beta[0][1]), (&was, 1e300));
    let sd = [m.scaler.sd(0), m.scaler.sd(1)];
    m.step(&[0.6, 0.6], &[Some(0.6)], 1.0, 1.0);
    let draws = &Fm::new(cfg(2, 2)).unwrap().latent[0];
    for (i, (v, d)) in m.latent[0].iter().zip(draws).enumerate() {
        close(v * sd[i / 2], *d, 1e-14, "a draw in the feature's units");
    }
    assert_eq!(m.beta[0], [m.target[0].mean, 0.0, 0.0]);
    assert_eq!((m.w_sum, m.w_target[0]), (52.0, 52.0));
    // Latents whose squared length overflows give no step, though the score
    // of a row at the centre is finite.
    let data = planted(2, 3000, 1);
    let (_, mut m) = run(&cfg(2, 2), &data, |_| 1.0);
    m.latent[0][0] = 1e180;
    for (x, y) in &data {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let left = m.predict(&data[0].0, 1.0).pred[0] - data[0].1;
    assert!(left.abs() < 0.5, "{left}");
    let mut m = Fm::new(cfg(2, 2)).unwrap();
    for (i, v) in [1e100, -1e100, 1e-100, 0.0, 1e100].into_iter().enumerate() {
        m.step(&[v, 1.0 - v], &[Some(v)], 1.0, 1.0);
        let all = m.beta[0].iter().chain(&m.latent[0]);
        assert!(all.clone().all(|b| b.is_finite()), "row {i}");
        assert!(m.scaler.is_valid(), "row {i}");
    }
}

/// The two doubles beside each other that `starts` tells apart, within
/// `[no, yes]`.
pub(super) fn edge(mut no: f64, mut yes: f64, starts: impl Fn(f64) -> bool) -> (f64, f64) {
    assert!(!starts(no) && starts(yes));
    while yes.to_bits() - no.to_bits() > 1 {
        let mid = f64::from_bits((no.to_bits() + yes.to_bits()) / 2);
        *if starts(mid) { &mut yes } else { &mut no } = mid;
    }
    (no, yes)
}

/// A target starts again just past `σ_0 ΣT √ε = s_y`, or `max(s_y, σ_0)`
/// where `s_y` is not known, found by moving one latent's length a bit at a
/// time through the step itself, with the spread above `σ_0` and far under it.
#[test]
fn a_target_starts_again_past_half_a_doubles_digits() {
    let (_, m) = run(&cfg(2, 2), &planted(2, 200, 1), |_| 1.0);
    let (x, y) = &planted(2, 200, 1)[150];
    // `mad² / var`: a sound target's, and one of a single row in 200.
    // The spread against the target's level: `s_y` reads as known down to
    // half a double's digits of it, on both sides here.
    let cases = [(9.0f64, 0.5), (1e-14, 0.5), (0.25, 0.5), (1e-4, 0.5)];
    let half = f64::EPSILON * y * y;
    for ((var, pair), bears) in cases
        .into_iter()
        .chain([(1.01 * half, 0.5), (0.98 * half, 0.5)])
        .flat_map(|c| [(c, true), (c, false)])
    {
        let known = bears && var > half;
        let mut m = m.clone();
        m.latent[0].copy_from_slice(&[0.0, 0.0, 0.0, 0.3]);
        let t = &mut m.target[0];
        let mad = (var * if bears { 0.7 } else { 0.01 }).sqrt();
        // The row stands at the mean, so the ratio is the one set.
        (t.pair, t.var, t.mad, t.mean) = (pair, var, mad, *y);
        let step = |v: f64| {
            let mut m = m.clone();
            m.latent[0][0] = v;
            m.step(x, &[Some(*y)], 1.0, 1.0);
            m
        };
        let (no, yes) = edge(1.0, 1e12, |v| step(v).target[0].pair == 0.0);
        // Its draws in each feature's units, and the target's mean, which
        // its intercept goes on from as the mean of the rows it rests on.
        let (new, draws) = (step(yes), Fm::new(cfg(2, 2)).unwrap().latent);
        for (i, (v, d)) in new.latent[0].iter().zip(&draws[0]).enumerate() {
            assert!(m.scaler.is_known(i / 2));
            close(v * m.scaler.sd(i / 2), *d, 1e-14, "a draw");
        }
        let t = &new.target[0];
        close(t.level, 1.0 / t.crowd, 1e-14, "the mean's rows");
        assert_eq!(new.beta[0], vec![t.mean, 0.0, 0.0]);
        // The variances and the spread with the row in them.
        let after = step(no);
        let var = |i: usize| after.scaler.var[i];
        let span = pair * (yes * yes * var(0) + 0.09 * var(1)) * f64::EPSILON.sqrt();
        let sy = after.target[0].var.sqrt();
        let digits = if known { sy } else { sy.max(pair) };
        close(span / digits, 1.0, 1e-9, "the bound");
    }
}

/// A target whose spread falls for good, by any factor, is fitted as well as
/// one a million times as large is: the latents the large rows left are far
/// past the digits of the small ones, though not of `σ_0`, taken on the
/// large. With pairs in the truth and without.
#[test]
fn a_target_whose_spread_falls_is_fitted_again() {
    let fall = 1500;
    for half_life in [30.0, 100.0] {
        // The large rows' variance, 1e40 of the small ones', needs 133
        // half-lives to be under it.
        let (n, last) = (fall + 200 * half_life as usize, 40 * half_life as usize);
        let c = FmCfg {
            decay: Decay::Halflife(half_life),
            ..cfg(3, 3)
        };
        for truth in [0.0, 1.0] {
            let mut s = 7;
            let data: Data = planted(3, n, 9)
                .into_iter()
                .map(|(x, _)| {
                    let mean = 1.0 + 2.0 * x[0] - x[1] + truth * x[0] * x[2];
                    (x, mean + lcg(&mut s))
                })
                .collect();
            let after = |by: f64| {
                let mut data = data.clone();
                data[..fall].iter_mut().for_each(|d| d.1 *= by);
                mse(&run(&c, &data, |_| 1.0).0, &data, n - last..n).sqrt()
            };
            let plain = after(1.0);
            for by in [1e12, 1e20] {
                let got = after(by);
                assert!(
                    got < 1.5 * plain,
                    "half-life {half_life}, pairs {truth}, a fall by {by:e}: {got} vs {plain}"
                );
            }
        }
    }
}

/// `σ_0`, the machine before the row that set it, and that row.
type Known = (f64, Fm, (Vec<f64>, f64, f64));

/// `σ_0` is the target's spread on the first row whose `n · mad² / var` is
/// at `1/0.3²`, longhand along streams of even and uneven weights, at a
/// memory whose decayed count never gets there; and just at the bound,
/// found by moving the count a bit at a time through the step itself.
#[test]
fn the_pairs_scale_is_the_first_known_spread() {
    let bar = 1.0 / (crate::WARMUP_PRECISION * crate::WARMUP_PRECISION);
    for (half_life, uneven) in [(f64::INFINITY, false), (5.0, false), (5.0, true)] {
        let c = FmCfg {
            decay: Decay::Halflife(half_life),
            ..cfg(3, 2)
        };
        let mut m = Fm::new(c).unwrap();
        let mut s = 5;
        let mut set: Option<Known> = None;
        for (i, (x, y)) in planted(3, 200, 8).iter().enumerate() {
            let w = if uneven { 1.0 + 0.8 * lcg(&mut s) } else { 1.0 };
            let before = m.clone();
            m.step(x, &[Some(*y)], 1.0, w);
            let (t, u) = (&m.target[0], m.own_size(0));
            let bears = t.level / u * t.mad * t.mad / t.var;
            match set {
                None if t.pair == 0.0 => {
                    assert!(i == 0 || bears < bar, "row {i}: {bears}");
                    // Only a scale that becomes known moves them.
                    for i in (0..3).filter(|&i| before.scaler.is_known(i) == m.scaler.is_known(i)) {
                        let of = |m: &Fm| m.latent[0][2 * i..][..2].to_vec();
                        assert_eq!(of(&m), of(&before), "no pair is read");
                    }
                }
                None => {
                    assert!(bears >= bar && i > 11, "row {i}: {bears}");
                    assert_eq!(t.pair, t.var.sqrt());
                    set = Some((t.pair, before, (x.clone(), *y, w)));
                }
                Some((pair, ..)) => assert_eq!(t.pair, pair, "row {i}: it stays"),
            }
        }
        let (_, before, (x, y, w)) = set.expect("known within 200 rows");
        let step = |level: f64| {
            let mut m = before.clone();
            m.target[0].level = level;
            m.step(&x, &[Some(y)], 1.0, w);
            m
        };
        let (no, yes) = edge(1.0, 1e3, |level| step(level).target[0].pair > 0.0);
        for (level, known) in [(no, false), (yes, true)] {
            let m = step(level);
            let t = &m.target[0];
            let bears = t.level / m.own_size(0) * t.mad * t.mad;
            assert_eq!(bears >= bar * t.var, known, "{bears} of {}", bar * t.var);
        }
    }
}

/// The target's mean absolute deviation, longhand about each row's mean
/// before it, and its variance.
#[test]
fn a_targets_moments_are_the_decayed_sums() {
    let c = FmCfg {
        decay: Decay::Halflife(9.0),
        ..cfg(2, 2)
    };
    let data = planted(2, 60, 3);
    let mut m = Fm::new(c).unwrap();
    let (mut mean, mut var, mut mad, mut big) = (0.0, 0.0, 0.0, 0.0);
    for (x, y) in &data {
        m.step(x, &[Some(*y)], 1.0, 2.0);
        // One row's weight of history is kept, as the second row's shows.
        let aged = 0.5f64.powf(1.0 / 9.0) * big;
        let held = f64::max(aged, f64::min(2.0, big));
        big = aged + 2.0;
        let (o, n) = (held / (held + 2.0), 2.0 / (held + 2.0));
        (var, mad) = (
            o * var + o * n * (y - mean) * (y - mean),
            o * mad + n * (y - (mean + n * (y - mean))).abs() * f64::from(held > 0.0),
        );
        mean += n * (y - mean);
        close(m.target[0].mean, mean, 1e-12, "mean");
        close(m.target[0].var, var, 1e-12, "variance");
        close(m.target[0].mad, mad, 1e-12, "mean absolute deviation");
    }
}

/// Two long latents at right angles give a finite score and step, and would
/// stay at the rounding of their product.
#[test]
fn latents_past_a_doubles_digits_start_again() {
    let data = planted(2, 4000, 1);
    let (_, mut m) = run(&cfg(2, 2), &data[..2000], |_| 1.0);
    m.latent[0] = vec![1e60, 0.0, 1e-30, 1e60];
    let p: Vec<f64> = data[2000..]
        .iter()
        .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0).pred[0])
        .collect();
    let err = mse(&p, &data[2000..], 1500..2000);
    assert!(err < 0.02, "{err}");
}

/// How far apart a target's first two values are sets no scale: the pairs
/// are learned as well wherever the second lies. (One 1,000 spreads out is
/// an outlier in the spread itself, wherever it comes.)
#[test]
fn the_first_two_targets_do_not_set_the_pairs_scale() {
    let c = FmCfg {
        decay: Decay::Halflife(1000.0),
        ..cfg(5, 4)
    };
    let data = planted(5, 6000, 5);
    let sd = {
        let mean = data.iter().map(|d| d.1).sum::<f64>() / 6000.0;
        (data.iter().map(|d| (d.1 - mean).powi(2)).sum::<f64>() / 6000.0).sqrt()
    };
    let at = |gap: Option<f64>| {
        let mut data = data.clone();
        if let Some(gap) = gap {
            data[1].1 = data[0].1 + gap * sd;
        }
        mse(&run(&c, &data, |_| 1.0).0, &data, 4000..6000).sqrt()
    };
    let plain = at(None);
    for gap in [0.0, 1e-12, 1e-6, 30.0] {
        let got = at(Some(gap));
        assert!(got < 1.5 * plain, "a gap of {gap}: {got} vs {plain}");
    }
}

/// Rows that stand still for 200 half-lives, a closed market's, leave the
/// target a spread past a double's digits of the pairs' terms, and nothing
/// is lost: the machine goes on, at the constant. So it does where the target
/// alone is still, at 0 and at a level, whose decayed mean stops some ulps
/// off it and so shows a spread that never falls to 0.
#[test]
fn a_target_that_stands_still_does_not_start_again() {
    // At 30 rows the spread is known on every row that moves, at 5 on none.
    for (half_life, whole, at) in [
        (5.0, true, 1.0),
        (5.0, false, 1.0),
        (30.0, true, 1.0),
        (30.0, false, 1.0),
        (30.0, false, 0.0),
        (30.0, false, -37.5),
        (30.0, false, 1e6),
    ] {
        let c = FmCfg {
            decay: Decay::Halflife(half_life),
            ..cfg(5, 4)
        };
        let still = 200 * half_life as usize;
        let mut data = planted(5, 800 + still, 5);
        let held = data[599].clone();
        for d in &mut data[600..600 + still] {
            d.1 = at;
            if whole {
                d.0.clone_from(&held.0);
            }
        }
        let mut m = Fm::new(c.clone()).unwrap();
        for (i, (x, y)) in data.iter().enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let rows = m.target[0].level;
            assert_eq!(rows, (i + 1) as f64, "row {i} at {at} started again");
            if (600 + 100 * half_life as usize..600 + still).contains(&i) {
                let off = (p - at).abs();
                assert!(off <= 1e-4 * at.abs().max(1.0), "row {i} at {at}: {off}");
            }
        }
    }
}

/// A target that stops moving keeps a finite step as its spread decays away.
#[test]
fn a_target_that_stops_moving_is_held() {
    let c = FmCfg {
        decay: Decay::Halflife(2.0),
        ..cfg(3, 2)
    };
    let mut m = Fm::new(c).unwrap();
    let data = planted(3, 5000, 3);
    for (i, (x, y)) in data.iter().enumerate() {
        let y = if i < 200 { *y } else { 2.5 };
        let p = m.step(x, &[Some(y)], 1.0, 1.0).pred[0];
        assert!(p.is_finite(), "row {i}");
        if i > 4000 {
            close(p, 2.5, 1e-6, "the constant");
        }
    }
}

#[test]
fn each_setting_is_refused_by_name() {
    let refused = |c: FmCfg, word: &str| {
        let e = Fm::new(c).unwrap_err();
        assert!(e.contains(word), "{e}");
    };
    let ok = cfg(2, 2);
    let with = |f: fn(&mut FmCfg)| {
        let mut c = ok.clone();
        f(&mut c);
        c
    };
    refused(with(|c| c.n_targets = 0), "target");
    refused(with(|c| c.n_features = 0), "feature");
    refused(with(|c| c.n_factors = 0), "n_factors");
    refused(with(|c| c.learning_rate = 0.0), "learning_rate must be");
    refused(
        with(|c| c.learning_rate = f64::INFINITY),
        "learning_rate must be",
    );
    refused(with(|c| c.latent_rate = 0.0), "latent_rate must be");
    refused(with(|c| c.latent_rate = f64::NAN), "latent_rate must be");
    refused(with(|c| c.schedule = LearningRate::Optimal), "optimal");
    refused(with(|c| c.schedule = LearningRate::AdaGrad), "adagrad");
    refused(
        with(|c| c.schedule = LearningRate::InvScaling { power: -1.0 }),
        "power",
    );
    refused(with(|c| c.l2 = -1.0), "l2 must be");
    refused(with(|c| c.l2_latent = f64::NAN), "l2_latent");
    refused(with(|c| c.init_scale = 0.0), "init_scale");
    refused(with(|c| c.init_scale = f64::INFINITY), "init_scale");
    refused(with(|c| c.min_weight = -1.0), "min_weight");
    refused(with(|c| c.fields = Some(vec![0])), "one field per feature");
    refused(
        with(|c| c.fields = Some(vec![0, 2])),
        "field 1 has no feature",
    );
    refused(with(|c| c.decay = Decay::Halflife(0.0)), "half_life");
    refused(with(|c| c.max_state_bytes = Some(0)), "max_state_bytes");
}

/// The numbers a state holds, counted.
fn numbers(m: &Fm) -> usize {
    let s = &m.scaler;
    m.beta.iter().chain(&m.latent).map(Vec::len).sum::<usize>()
        + [&s.center, &s.offset, &s.var, &s.mad, &s.known]
            .iter()
            .map(|v| v.len())
            .sum::<usize>()
        // The moments' 4 sums and count, and a bar a feature in a run.
        + 5
        + m.cfg.n_features
        + 7 * m.target.len()
        + m.w_target.len()
        + 1
}

#[test]
fn the_state_is_its_stated_size_and_held_to_the_cap() {
    let c = FmCfg {
        n_targets: 2,
        ..cfg(50, 8)
    };
    // Two targets of 451 coefficients and 8 more, 6 moments a feature, 6.
    assert_eq!(c.state_bytes(), Some(8 * (2 * 459 + 300 + 6)));
    let ffm = FmCfg {
        fields: Some((0..50).map(|i| i % 10).collect()),
        ..c.clone()
    };
    for c in [
        c.clone(),
        ffm,
        FmCfg {
            fit_intercept: false,
            ..c.clone()
        },
        FmCfg {
            loss: FmLoss::Logistic,
            ..c.clone()
        },
    ] {
        let m = Fm::new(c.clone()).unwrap();
        assert_eq!(c.state_bytes(), Some(8 * numbers(&m) as u64));
    }
    let need = c.state_bytes().unwrap();
    assert!(
        Fm::new(FmCfg {
            max_state_bytes: Some(need),
            ..c.clone()
        })
        .is_ok()
    );
    let e = Fm::new(FmCfg {
        max_state_bytes: Some(need - 1),
        ..c.clone()
    })
    .unwrap_err();
    assert!(e.contains(&format!("at least {need}")), "{e}");
    // A field-aware machine of 200 features in 50 fields is past 256 KB.
    let e = Fm::new(FmCfg {
        fields: Some((0..200).map(|i| i % 50).collect()),
        ..cfg(200, 10)
    })
    .unwrap_err();
    assert!(e.contains("n_factors"), "{e}");
}

/// Saved at every stage: before a row, before the scales are known, after,
/// and with some lost.
#[test]
fn a_state_round_trips_and_goes_on_to_the_bit() {
    let hot = ratings(4, 400, 4);
    for (at, loss, fit_intercept) in [
        (0, FmLoss::Squared, true),
        (1, FmLoss::Squared, true),
        (8, FmLoss::Squared, false),
        (60, FmLoss::Logistic, true),
        (200, FmLoss::Squared, true),
    ] {
        let c = FmCfg {
            n_targets: 2,
            decay: Decay::Halflife(15.0),
            fields: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
            loss,
            fit_intercept,
            ..cfg(8, 3)
        };
        let mut a = Fm::new(c).unwrap();
        for (x, y) in &hot[..at] {
            a.step(x, &[Some(*y), Some(-y)], 1.0, 0.5);
        }
        let mut b = Fm::restore(&a.state()).unwrap();
        assert_eq!(a, b);
        for (x, y) in &hot[at..] {
            let p = a.step(x, &[Some(*y), None], 1.0, 1.5).pred;
            let q = b.step(x, &[Some(*y), None], 1.0, 1.5).pred;
            assert_eq!(p[0].to_bits(), q[0].to_bits());
        }
        assert_eq!(a, b);
    }
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let (_, m) = run(&cfg(3, 2), &planted(3, 100, 2), |_| 1.0);
    let edits: [fn(&mut Fm); 18] = [
        |m| m.beta[0].pop().map(drop).unwrap_or(()),
        |m| m.latent[0].push(0.0),
        |m| m.scaler.center.clear(),
        |m| m.scaler.offset.push(0.0),
        |m| m.scaler.known.push(0.0),
        |m| m.target.clear(),
        |m| m.w_target.push(0.0),
        |m| m.latent[0][0] = f64::NAN,
        |m| m.beta[0][0] = f64::INFINITY,
        |m| m.scaler.var[0] = -1.0,
        |m| m.scaler.offset[1] = f64::NAN,
        |m| m.scaler.rows = 0.0,
        |m| m.target[0].var = -1.0,
        |m| m.target[0].mean = f64::NAN,
        |m| m.target[0].mad = -1.0,
        |m| m.target[0].crowd = -1.0,
        |m| m.w_target[0] = -1.0,
        |m| m.w_sum = -1.0,
    ];
    for (i, edit) in edits.into_iter().enumerate() {
        let mut bad = m.clone();
        edit(&mut bad);
        let e = Fm::restore(&State::new(ModelState::Fm(Box::new(bad)))).unwrap_err();
        assert!(e.to_string().contains("damaged"), "edit {i}: {e}");
    }
}

/// A row learned late enters the undecayed sum at its own weight, and the
/// decayed ones at the weight handed.
#[test]
fn a_late_row_is_its_own_weight_in_the_level() {
    let c = FmCfg {
        decay: Decay::Halflife(10.0),
        ..cfg(2, 2)
    };
    let (_, mut m) = run(&c, &planted(2, 30, 2), |_| 2.0);
    let (level, rows, weight) = (m.target[0].level, m.scaler.rows, m.scaler.weight);
    m.hold_row_age(0.25, 20.0);
    m.step(&[0.3, -0.4], &[Some(1.0)], 0.0, 0.5);
    assert_eq!(m.target[0].level, level + 2.0);
    assert_eq!(m.scaler.rows, rows + 0.25);
    assert_eq!(m.scaler.weight, weight + 0.5);
    assert_eq!(m.own_size(0), 2.0);
}

#[test]
fn min_weight_withholds_each_target_on_its_own_weight() {
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        min_weight: 3.0,
        ..cfg(2, 2)
    })
    .unwrap();
    for i in 0..6 {
        let s = m.step(
            &[0.1, 0.2],
            &[Some(1.0), (i % 2 == 0).then_some(1.0)],
            1.0,
            1.0,
        );
        assert_eq!(s.pred[0].is_nan(), i < 3, "row {i}");
        assert_eq!(s.pred[1].is_nan(), i < 5, "row {i}");
    }
}
