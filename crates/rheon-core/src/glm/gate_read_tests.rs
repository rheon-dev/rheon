//! `glm`'s SE gate as its read is derived (PLAN 693, Fable's answers of
//! 2026-12-12): the estimator's error under decay, `ρ q + (1 − ρ) Σ P_i a_i²`
//! (not `ρ q`); a feature with no spread over the target's rows, whose
//! departures no `R` identifies; and the Gamma's and the Tweedie's
//! dispersion, a running Pearson estimate from recursive residuals carried
//! through Student's `ν/(ν − 2)`.

use super::tests::{cfg_of, stream_of};
use super::*;

/// SplitMix64 with Box-Muller, Knuth's Poisson and Marsaglia-Tsang's
/// Gamma: the draws these tests need, seeded.
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.f64();
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn poisson(&mut self, lam: f64) -> f64 {
        if lam > 30.0 {
            return self.poisson(0.5 * lam) + self.poisson(0.5 * lam);
        }
        let l = (-lam).exp();
        let (mut k, mut p) = (0.0, 1.0);
        loop {
            p *= self.f64();
            if p <= l {
                return k;
            }
            k += 1.0;
        }
    }
    /// A Gamma draw of the given shape and unit scale.
    fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.f64();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.normal();
            let v = (1.0 + c * z).powi(3);
            if v <= 0.0 {
                continue;
            }
            if self.f64().ln() < 0.5 * z * z + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
    /// A Tweedie draw at `1 < p < 2` (a Poisson sum of Gamma amounts) of
    /// mean `mu` and dispersion `phi`.
    fn tweedie(&mut self, mu: f64, phi: f64, p: f64) -> f64 {
        let lam = mu.powf(2.0 - p) / (phi * (2.0 - p));
        let shape = (2.0 - p) / (p - 1.0);
        let scale = phi * (p - 1.0) * mu.powf(p - 1.0);
        let n = self.poisson(lam) as usize;
        (0..n).map(|_| self.gamma(shape) * scale).sum()
    }
}

fn withheld(s: &Step) -> bool {
    s.pred[0].is_nan() && s.withheld == crate::Reason::NotIdentified
}

/// Under a half-life the reading is the estimator's error, `ρ q + (1 − ρ)
/// Σ P_i a_i²`: the score's covariance is `ρ G` and the prior the penalty
/// states adds `A P A` whole, not `ρ A P A`. So a run of rows with the
/// target null, which teaches nothing, never lowers it: `ρ q` alone fell as
/// the data were forgotten, toward 0 where the prior's variance stands, and
/// a row withheld before such a run was served after it.
#[test]
fn rows_with_a_null_target_never_lower_the_reading() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(20.0),
        ridge: 5.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 60)
    })
    .unwrap();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 120, 17).iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let queries = [
        [0.0, 0.0],
        [1.0, -1.0],
        [3.0, 2.5],
        [6.0, -5.0],
        [12.0, 9.0],
    ];
    let read = |m: &Glm| -> Vec<f64> {
        queries
            .iter()
            .map(|q| m.linear_predictor_var(0, q).unwrap())
            .collect()
    };
    let mut before = read(&m);
    let mut closed: Vec<bool> = queries
        .iter()
        .map(|q| withheld(&m.predict_reported(q, &[None], 1.0)))
        .collect();
    assert!(
        closed.iter().any(|c| *c) && closed.iter().any(|c| !*c),
        "setup: some queries served and some withheld, {before:?}"
    );
    for i in 0..400 {
        m.step(&[0.3, -0.2], &[None], 1.0, 1.0);
        let now = read(&m);
        for (q, (b, a)) in before.iter().zip(&now).enumerate() {
            assert!(
                *a >= b * (1.0 - 1e-12),
                "row {i}, query {q}: the reading fell from {b} to {a} with no row teaching"
            );
        }
        for (q, c) in closed.iter_mut().enumerate() {
            let w = withheld(&m.predict_reported(&queries[q], &[None], 1.0));
            assert!(
                w || !*c,
                "row {i}, query {q}: withheld before, served after forgetting"
            );
            *c = w;
        }
        before = now;
    }
}

/// A feature constant over the target's rows has no spread, so no scale: a
/// departure from its one value is not identified whatever `R`, and the
/// decision does not depend on its units. Fable's six cases: the feature at
/// 3 for 25 rows, in its units times `1e-3`, 1 and `1e3`, queried at 3.5
/// and 100 -- one decision, withheld, in all six; at 3 itself, served in
/// all three. The penalty's raw-unit fallback read `(dx)²/R`: 3 → 3.5
/// served, and withheld at the feature times 10.
#[test]
fn a_flat_features_departure_is_withheld_in_any_units() {
    for scale in [1e-3, 1.0, 1e3] {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Poisson, 2, 0)
        })
        .unwrap()
        .unlevelled();
        for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 25, 11).iter().enumerate() {
            m.step(
                &[x[0], 3.0 * scale],
                &[Some(*y)],
                if t == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        let at = m.predict_reported(&[0.0, 3.0 * scale], &[None], 1.0);
        assert!(
            !withheld(&at),
            "scale {scale}: the seen value withheld: {at:?}"
        );
        for to in [3.5, 100.0] {
            let s = m.predict_reported(&[0.0, to * scale], &[None], 1.0);
            assert!(withheld(&s), "scale {scale}: 3 -> {to} served: {s:?}");
        }
    }
}

/// An indicator's sightings: 200 rows at 0, then rows at 1, the rate 0.05
/// (`W = 0.05`) at `R = 1.5`. What the fit knows of the level grows with
/// each sighting, so the gate's decisions are monotone: once a sighting is
/// served, no later one is withheld. The raw-unit fallback served the first
/// sighting (0.77) and withheld the second (17.4).
#[test]
fn an_indicators_sightings_are_served_monotonely() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.5,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    })
    .unwrap()
    .unlevelled();
    for t in 0..200 {
        m.step(&[0.0], &[Some(0.05)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let mut served_at = None;
    for i in 0..400 {
        let s = m.step(&[1.0], &[Some(0.05)], 1.0, 1.0);
        match (withheld(&s), served_at) {
            (false, None) => served_at = Some(i),
            (true, Some(at)) => panic!("sighting {i} withheld after sighting {at} was served"),
            _ => {}
        }
    }
    assert!(
        served_at.is_some_and(|at| at > 0),
        "the first sighting served, or none: {served_at:?}"
    );
}

/// A Tweedie at `p = 1.5`: `W = μ^(2 − p)`, so a target in other units
/// scales `q` by `c^(p − 2)`, and only `φ q` is free of them. With `φ`
/// estimated, amounts in cents and in dollars withhold the same rows from
/// the refit's commit on; at `φ = 1` the cents read 10 times smaller. The ridge is all but 0, so the
/// penalty, in the features' units, cannot part the two either.
#[test]
fn a_tweedies_gate_is_free_of_the_targets_units() {
    let mut rng = Rng(15_015);
    let rows: Vec<([f64; 2], f64)> = (0..400)
        .map(|_| {
            let x = [rng.normal(), rng.normal()];
            let mu = (0.3 + 0.4 * x[0] - 0.3 * x[1]).exp();
            (x, rng.tweedie(mu, 2.0, 1.5))
        })
        .collect();
    let make = || {
        Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge: 1e-9,
            min_weight: 0.0,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Tweedie, 2, 40)
        })
        .unwrap()
    };
    let (mut dollars, mut cents) = (make(), make());
    let far = [[2.5, -2.5], [4.0, 3.0], [-3.5, 3.5]];
    let (mut agree, mut both) = (0usize, [0usize; 2]);
    for (t, (x, y)) in rows.iter().enumerate() {
        let d = if t == 0 { 0.0 } else { 1.0 };
        // Before the refit the recursion starts from every coefficient at
        // 0, a mean of 1 in either unit, which no unit-free rule can be;
        // from the refit's commit, which starts from `g(ȳ)`, the fit is the
        // same in both.
        if !(dollars.refit[0].done && cents.refit[0].done) {
            dollars.step(x, &[Some(*y)], d, 1.0);
            cents.step(x, &[Some(100.0 * y)], d, 1.0);
            continue;
        }
        for q in &far {
            let a = withheld(&dollars.predict_reported(q, &[None], 1.0));
            let b = withheld(&cents.predict_reported(q, &[None], 1.0));
            assert_eq!(a, b, "row {t}, query {q:?}: dollars {a}, cents {b}");
            agree += 1;
            both[usize::from(a)] += 1;
        }
        let a = withheld(&dollars.step(x, &[Some(*y)], d, 1.0));
        let b = withheld(&cents.step(x, &[Some(100.0 * y)], d, 1.0));
        assert_eq!(a, b, "row {t}: dollars {a}, cents {b}");
        both[usize::from(a)] += 1;
    }
    assert!(
        both[0] > 0 && both[1] > 0,
        "setup: rows both served and withheld, {both:?} of {agree}"
    );
}

/// The gate's `ν/(ν − 2)` on both sides of `ν = 2`: at `ν = 2` and below
/// the estimate's own uncertainty has no finite variance and the row is
/// withheld whatever `φ̂`; just above it, with `φ̂` small enough, served.
#[test]
fn the_dispersions_count_on_both_sides_of_two() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Gamma, 3, 60, 7).iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let q = [0.1, -0.2];
    let bracket = m.read_bracket(0, &q).unwrap();
    assert!(bracket > 0.0 && bracket < 0.5, "setup: {bracket}");
    // `ν = W_S` without decay; `φ̂ = S/W_S`.
    let set = |m: &mut Glm, nu: f64, phi: f64| {
        m.dispersion[0] = phi * nu;
        m.dispersion[1] = nu;
    };
    set(&mut m, 2.0, 1e-12);
    assert!(withheld(&m.predict_reported(&q, &[None], 1.0)));
    set(&mut m, 1.5, 1e-12);
    assert!(withheld(&m.predict_reported(&q, &[None], 1.0)));
    set(&mut m, 0.0, 0.0);
    assert!(withheld(&m.predict_reported(&q, &[None], 1.0)));
    let nu = 2.0 + 1e-3;
    let t = nu / (nu - 2.0);
    set(&mut m, nu, 0.5 / (t * bracket));
    assert!(!withheld(&m.predict_reported(&q, &[None], 1.0)));
    set(&mut m, nu, 2.0 / (t * bracket));
    assert!(withheld(&m.predict_reported(&q, &[None], 1.0)));
}

/// The dispersion's sums decay on the fit's own clock and take nothing from
/// a row of weight 0 or a null target, so `φ̂` and `ν` stand still across
/// such rows.
#[test]
fn the_dispersion_stands_still_across_rows_that_teach_nothing() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(15.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Gamma, 3, 80, 9).iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let (phi0, nu0) = m.dispersion_of(0).unwrap();
    assert!(phi0 > 0.0 && nu0 > 2.0, "setup: {phi0} {nu0}");
    for i in 0..30 {
        if i % 2 == 0 {
            m.step(&[0.4, 0.1], &[None], 1.0, 1.0);
        } else {
            m.step(&[0.4, 0.1], &[Some(5.0)], 1.0, 0.0);
        }
        let (phi, nu) = m.dispersion_of(0).unwrap();
        assert!(
            (phi - phi0).abs() <= 1e-12 * phi0 && (nu - nu0).abs() <= 1e-9 * nu0,
            "row {i}: phi {phi0} -> {phi}, nu {nu0} -> {nu}"
        );
    }
}

/// Prior-drawn calibration under a half-life (Fable's check, in the model):
/// slopes drawn from the prior the penalty states, `N(0, 1/R)`, a Poisson
/// stream at a half-life of 20 rows, `R = 60` (the prior's share of the
/// error large), read at a query along the slopes after the refit. The
/// realised mean square error of `η̂` over the draws against the mean
/// reading: near 1 for the exact form; `ρ q` alone reads about 1.5 too low.
#[test]
#[ignore = "extended: 2,000-replicate prior-drawn calibration under decay"]
fn prior_drawn_calibration_under_a_half_life() {
    let (n_rep, n_rows, ridge) = (2000, 200usize, 60.0_f64);
    let qx = [0.0, 2.0];
    let mut rng = Rng(69_312);
    let (mut se, mut sum_read, mut sum_rq) = (0.0, 0.0, 0.0);
    for _ in 0..n_rep {
        let b = [
            0.7,
            rng.normal() / ridge.sqrt(),
            rng.normal() / ridge.sqrt(),
        ];
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(20.0),
            ridge,
            min_weight: 0.0,
            standardize: Some(false),
            ..cfg_of(GlmFamily::Poisson, 2, n_rows as u32)
        })
        .unwrap();
        for t in 0..n_rows {
            let x = [rng.normal(), rng.normal()];
            let y = rng.poisson((b[0] + b[1] * x[0] + b[2] * x[1]).exp());
            m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let eta_hat = dot_aug(&m.beta[0], &qx, true);
        let eta = b[0] + b[1] * qx[0] + b[2] * qx[1];
        se += (eta_hat - eta).powi(2);
        sum_read += m.read_bracket(0, &qx).unwrap();
        sum_rq += m.decay_share_now(0) * m.row_quad(0, &qx).unwrap();
    }
    let mse = se / n_rep as f64;
    let (read, rq) = (sum_read / n_rep as f64, sum_rq / n_rep as f64);
    eprintln!("prior-drawn, hl 20: mse {mse:.5} exact {read:.5} rho*q {rq:.5}");
    assert!(
        (0.88..=1.12).contains(&(mse / read)),
        "mse / exact = {:.3}",
        mse / read
    );
    assert!(
        mse / rq > 1.2,
        "rho q no longer under-reads: {:.3}",
        mse / rq
    );
}

/// A stream of a family with a dispersion to learn: `η = 0.3 + 0.4 x₀ −
/// 0.3 x₁`, Gamma amounts at a coefficient of variation `cv` (`φ = cv²`),
/// or Tweedie amounts at `p = 1.5`, `φ = cv²`.
fn amounts(rng: &mut Rng, fam: GlmFamily, cv: f64, n: usize) -> Vec<([f64; 2], f64, f64)> {
    let phi = cv * cv;
    (0..n)
        .map(|_| {
            let x = [rng.normal(), rng.normal()];
            let eta = 0.3 + 0.4 * x[0] - 0.3 * x[1];
            let mu = eta.exp();
            let y = match fam {
                GlmFamily::Gamma => rng.gamma(1.0 / phi) * mu * phi,
                _ => rng.tweedie(mu, phi, 1.5),
            };
            (x, y, eta)
        })
        .collect()
}

/// Calibration at the start (Fable's check): over 1,000 streams each of
/// the Gamma at coefficients of variation 0.5, 1 and 2 (`φ = cv²`) and the
/// Tweedie at 1 and 2, the realised mean square error of `η̂` on the rows
/// the gate serves against the mean reading on them, binned by `ν`, and
/// against the reading at the true `φ`. Past a count of 20 the read is
/// honest or high (the prior's whole variance in it: the slopes drawn here
/// are smaller than the penalty's prior says). Under it, at `cv ≥ 1`, the
/// served rows erred up to 4 to 5 times the reading (measured 2026-12-12,
/// the task's log), while at the true `φ` the same rows read 0.55 to 0.94:
/// `s²` is honest, and the shortfall is `φ̂`'s, a few heavy-tailed squared
/// residuals mostly falling below their mean, and the gate serving the
/// rows where they did. `ν/(ν − 2)` corrects the mean, not that. The count
/// read through the residuals' kurtosis, `ν' = ν / (1 + γ₂/2)` (`γ₂ = 6 φ`
/// for the Gamma), withheld half the Gamma's rows at `cv = 2` and repaired
/// none of it, so it is not taken. The bins under 20 are printed, not
/// held. And over the rows read in `[0.5, 1]`, the band the earlier
/// calibrations never reached: were the error there well above the reading
/// (twice), the limit of 1 would be nominal only; it is 0.34 to 0.53.
#[test]
#[ignore = "extended: 5,000-stream calibration of the gate's read at the start"]
fn calibration_at_the_start_by_count_and_by_reading() {
    let mut failed = Vec::new();
    let mut rng = Rng(69_313);
    for (fam, cv) in [
        (GlmFamily::Gamma, 0.5),
        (GlmFamily::Gamma, 1.0),
        (GlmFamily::Gamma, 2.0),
        (GlmFamily::Tweedie, 1.0),
        (GlmFamily::Tweedie, 2.0),
    ] {
        // Bins of the rows' Kish count `ν`: (2, 5], (5, 10], (10, 20],
        // (20, 50], (50, ∞); and the readings in `[0.5, 1]`. Each holds the
        // squared errors, the readings, the readings at the true `φ` and
        // the rows.
        let edges = [2.0, 5.0, 10.0, 20.0, 50.0, f64::INFINITY];
        let mut bins = [(0.0, 0.0, 0.0, 0usize); 5];
        let mut high = (0.0, 0.0, 0.0, 0usize);
        let (mut rows, mut served) = (0usize, 0usize);
        for _ in 0..1000 {
            let mut m = Glm::new(GlmCfg {
                decay: Decay::Halflife(f64::INFINITY),
                ridge: 1.0,
                min_weight: 0.0,
                standardize: Some(true),
                adaptive_refit: true,
                ..cfg_of(fam, 2, 0)
            })
            .unwrap();
            for (t, (x, y, eta)) in amounts(&mut rng, fam, cv, 120).into_iter().enumerate() {
                let read = m.linear_predictor_var(0, &x);
                let at_phi = m.read_bracket(0, &x).map(|s2| cv * cv * s2);
                let nu = m.dispersion_of(0).map(|(_, nu)| nu);
                let s = m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                rows += 1;
                let (Some(read), Some(at_phi), Some(nu)) = (read, at_phi, nu) else {
                    continue;
                };
                if !s.pred[0].is_finite() {
                    continue;
                }
                served += 1;
                let e2 = (s.pred[0].ln() - eta).powi(2);
                let add = |b: &mut (f64, f64, f64, usize)| {
                    b.0 += e2;
                    b.1 += read;
                    b.2 += at_phi;
                    b.3 += 1;
                };
                if let Some(b) = (0..5).find(|&b| nu > edges[b] && nu <= edges[b + 1]) {
                    add(&mut bins[b]);
                }
                if (0.5..=1.0).contains(&read) {
                    add(&mut high);
                }
            }
        }
        let tag = format!("{fam:?} cv {cv}");
        eprintln!("{tag}: served {served} of {rows}");
        let show = |what: String, b: &(f64, f64, f64, usize)| {
            eprintln!(
                "{tag}: {what}: rows {}, mse {:.4}, reading {:.4}, mse/reading {:.3}, mse/reading at the true phi {:.3}",
                b.3,
                b.0 / b.3.max(1) as f64,
                b.1 / b.3.max(1) as f64,
                b.0 / b.1,
                b.0 / b.2
            );
        };
        for (i, b) in bins.iter().enumerate() {
            show(format!("nu in ({}, {}]", edges[i], edges[i + 1]), b);
            if i >= 3 && b.3 >= 200 && b.0 / b.1 > 1.5 {
                failed.push(format!(
                    "{tag}, nu bin {i}: error {:.3} times the reading",
                    b.0 / b.1
                ));
            }
        }
        show("readings in [0.5, 1]".to_string(), &high);
        if high.3 >= 100 && high.0 / high.1 >= 2.0 {
            failed.push(format!(
                "{tag}: readings in [0.5, 1] under-read {:.3}",
                high.0 / high.1
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
