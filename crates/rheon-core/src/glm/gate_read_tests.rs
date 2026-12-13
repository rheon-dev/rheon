//! `glm`'s SE gate as its read is derived (PLAN 693, Fable's answers of
//! 2026-12-12): the estimator's error under decay, `ρ q + (1 − ρ) Σ P_i a_i²`
//! (not `ρ q`); a feature with no spread over the target's rows, whose
//! departures no `R` identifies; and the Gamma's and the Tweedie's
//! dispersion, the family's estimate from recursive unit deviances read at
//! its 95% upper bound, over a floor of Pearson's estimate from the rows
//! whose fit was precise (Fable's answer of 2026-12-12, Q6).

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
    /// A log-normal amount of mean 1 and coefficient of variation `cv`.
    fn lognormal(&mut self, cv: f64) -> f64 {
        let s2 = (1.0 + cv * cv).ln();
        (s2.sqrt() * self.normal() - 0.5 * s2).exp()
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

/// The bound's factor, `ν/χ²_(ν, 0.05)` in Wilson and Hilferty's cube,
/// against the exact quantile: within 1% from a count of 7 up (the cube's
/// error is in its third order) and above it below, falling in `ν`, and infinite as the count
/// falls toward 0, with no cut on the count.
#[test]
fn the_bounds_factor_is_the_chi_square_quantiles_and_has_no_cut() {
    let mut last = f64::INFINITY;
    for nu in [1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 300.0, 1e4] {
        let f = upper_bound_factor(nu, dispersion_z(0.95));
        let exact = nu / crate::special::chi2_isf(0.95, nu);
        // Under a count of 7 the cube errs high (7% at 3, 95 against 45 at
        // 1.5): the safe side, where few rows are served anyway.
        if nu >= 7.0 {
            assert!((f / exact - 1.0).abs() < 0.01, "nu {nu}: {f} vs {exact}");
        } else {
            assert!(f >= exact, "nu {nu}: {f} vs {exact}");
        }
        assert!(f < last && f > 1.0, "nu {nu}: {f}");
        last = f;
    }
    // Past the cube's root (a count near 0.95 at this confidence) the
    // factor is infinite; just above it, unbounded.
    assert!(upper_bound_factor(1.0, dispersion_z(0.95)) > 1e6);
    assert!(upper_bound_factor(0.5, dispersion_z(0.95)).is_infinite());
    assert!(upper_bound_factor(0.0, dispersion_z(0.95)).is_infinite());
    // The table Fable's answer reads, the exact quantiles: 8.5 at 3, 2.5 at
    // 10, 1.44 at 50. The cube reads 9.14 at 3, 7% above.
    for (nu, want, tol) in [(3.0, 8.5, 0.08), (10.0, 2.5, 0.02), (50.0, 1.44, 0.02)] {
        let f = upper_bound_factor(nu, dispersion_z(0.95));
        assert!(
            (f / want - 1.0).abs() < tol && f >= want * 0.995,
            "nu {nu}: {f}"
        );
    }
}

/// The Gamma's closed form and its inverse: `deviance_at` undoes
/// `dispersion_at` to rounding at every `φ`, so the level's seed reads its
/// own Pearson `φ̂` back; and the Tweedie's deviance from its Fisher weight
/// is [`Family::unit_deviance`]'s.
#[test]
fn the_estimates_closed_form_is_undone_by_its_seed() {
    for phi in [0.01, 0.25, 1.0, 4.0, 50.0] {
        let back = dispersion_at(GlmFamily::Gamma, deviance_at(GlmFamily::Gamma, phi));
        assert!((back / phi - 1.0).abs() < 1e-12, "phi {phi}: {back}");
        assert_eq!(dispersion_at(GlmFamily::Tweedie, phi), phi);
    }
    let fam = crate::Family::new("glm", GlmFamily::Tweedie, GlmLink::Log, 1.5).unwrap();
    for (y, mu) in [(0.0_f64, 2.0_f64), (0.3, 2.0), (2.0, 2.0), (40.0, 0.7)] {
        let w = fam.fisher_weight(mu.ln()).unwrap();
        let got = log_link_unit_deviance(&fam, y, mu, w);
        let want = fam.unit_deviance(y, mu);
        assert!(
            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "{y} {mu}: {got} vs {want}"
        );
    }
}

/// Both sides of the precise cut: a row read at `φ_U s²` just under 1/16
/// joins Pearson's sums, one just over it does not; the deviance's sums
/// take both, at the noise's share of the row's variance, `1/(1 + W s²)`
/// (`W = 1` for the Gamma's log link).
#[test]
fn pearsons_sums_take_a_row_only_where_its_fit_was_precise() {
    for (side, joins) in [(1.0 - 1e-6, true), (1.0 + 1e-6, false)] {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 2, 0)
        })
        .unwrap()
        .unlevelled();
        for (t, (x, y)) in stream_of(GlmFamily::Gamma, 3, 80, 7).iter().enumerate() {
            m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let q = [0.2, -0.1];
        let s2 = m.read_bracket(0, &q).unwrap();
        let (_, nu) = m.dispersion_of(0).unwrap();
        // Place the bound at `side / (16 s²)`.
        let phi = side * ADAPTIVE_H_CUT / (s2 * upper_bound_factor(nu, dispersion_z(0.95)));
        let w = m.dispersion[1];
        m.dispersion[0] = w * deviance_at(GlmFamily::Gamma, phi);
        let (_, bound) = m.dispersion_read(0).unwrap();
        assert!(
            (bound * s2 / ADAPTIVE_H_CUT - side).abs() < 1e-9,
            "setup {}",
            bound * s2
        );
        let before = m.dispersion.clone();
        m.step(&q, &[Some(1.3)], 1.0, 1.0);
        let k = 1.0 / (1.0 + s2);
        assert!(
            (m.dispersion[1] - before[1] - k).abs() < 1e-12,
            "the deviance's weight: {} against {k}",
            m.dispersion[1] - before[1]
        );
        let added = m.dispersion[3] - before[3];
        assert_eq!(
            added == 1.0,
            joins,
            "side {side}: W_P {} -> {}",
            before[3],
            m.dispersion[3]
        );
        assert_eq!(m.dispersion[2] != before[2], joins);
    }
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
/// or Tweedie amounts at `p = 1.5`, `φ = cv²`; with `lognormal`,
/// log-normal amounts of the Gamma's mean and `cv` (its variance function
/// right, its shape wrong).
fn amounts(
    rng: &mut Rng,
    fam: GlmFamily,
    cv: f64,
    n: usize,
    lognormal: bool,
) -> Vec<([f64; 2], f64, f64)> {
    let phi = cv * cv;
    (0..n)
        .map(|_| {
            let x = [rng.normal(), rng.normal()];
            let eta = 0.3 + 0.4 * x[0] - 0.3 * x[1];
            let mu = eta.exp();
            let y = match fam {
                GlmFamily::Gamma if lognormal => rng.lognormal(cv) * mu,
                GlmFamily::Gamma => rng.gamma(1.0 / phi) * mu * phi,
                _ => rng.tweedie(mu, phi, 1.5),
            };
            (x, y, eta)
        })
        .collect()
}

/// The configuration the calibrations read: the default adaptive refit,
/// standardized, `ridge = 1`, no floor on the weight.
fn calibrated(fam: GlmFamily, hl: f64) -> Glm {
    calibrated_at(fam, hl, DEFAULT_GLM_DISPERSION_CONFIDENCE)
}

/// [`calibrated`] with the dispersion's bound at confidence `conf`.
fn calibrated_at(fam: GlmFamily, hl: f64, conf: f64) -> Glm {
    Glm::new(GlmCfg {
        dispersion_confidence: conf,
        decay: Decay::Halflife(hl),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        adaptive_refit: true,
        ..cfg_of(fam, 2, 0)
    })
    .unwrap()
}

/// What a calibration run gathers: by bins of the rows' Kish count, the
/// squared errors of `η̂` on the rows served, their readings and their
/// readings at the true `φ`, and the rows; the rows read in `[0.5, 1]`;
/// and against the gate at the true `φ` (the same `s²`), the rows it
/// serves and those of them served here, the rows it withholds and those
/// of them served here.
struct Calibration {
    confidence: f64,
    served: usize,
    edges: Vec<f64>,
    bins: Vec<(f64, f64, f64, usize)>,
    high: (f64, f64, f64, usize),
    oracle_serves: (usize, usize),
    oracle_withholds: (usize, usize),
}

impl Calibration {
    fn new(edges: &[f64]) -> Self {
        Self {
            confidence: DEFAULT_GLM_DISPERSION_CONFIDENCE,
            served: 0,
            edges: edges.to_vec(),
            bins: vec![(0.0, 0.0, 0.0, 0); edges.len() - 1],
            high: (0.0, 0.0, 0.0, 0),
            oracle_serves: (0, 0),
            oracle_withholds: (0, 0),
        }
    }

    /// Runs `streams` streams of `n` rows through a fresh model each.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        rng: &mut Rng,
        fam: GlmFamily,
        cv: f64,
        n: usize,
        streams: usize,
        hl: f64,
        lognormal: bool,
    ) {
        for _ in 0..streams {
            let mut m = calibrated_at(fam, hl, self.confidence);
            for (t, (x, y, eta)) in amounts(rng, fam, cv, n, lognormal).into_iter().enumerate() {
                let read = m.linear_predictor_var(0, &x);
                let at_phi = m.read_bracket(0, &x).map(|s2| cv * cv * s2);
                let nu = m.dispersion_of(0).map(|(_, nu)| nu);
                let s = m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                let (Some(read), Some(at_phi), Some(nu)) = (read, at_phi, nu) else {
                    continue;
                };
                let served = s.pred[0].is_finite();
                let cell = if at_phi <= LINEAR_PRED_VAR_CUT {
                    &mut self.oracle_serves
                } else {
                    &mut self.oracle_withholds
                };
                cell.0 += 1;
                cell.1 += usize::from(served);
                if !served {
                    continue;
                }
                self.served += 1;
                let e2 = (s.pred[0].ln() - eta).powi(2);
                let add = |b: &mut (f64, f64, f64, usize)| {
                    b.0 += e2;
                    b.1 += read;
                    b.2 += at_phi;
                    b.3 += 1;
                };
                let last = self.edges.len() - 1;
                if let Some(b) = (0..last).find(|&b| nu > self.edges[b] && nu <= self.edges[b + 1])
                {
                    add(&mut self.bins[b]);
                }
                if (0.5..=1.0).contains(&read) {
                    add(&mut self.high);
                }
            }
        }
    }

    /// Realised over read in bin `b`, and its rows.
    fn ratio(&self, b: usize) -> (f64, usize) {
        let v = self.bins[b];
        (v.0 / v.1, v.3)
    }

    fn print(&self, tag: &str) {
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
        for (i, b) in self.bins.iter().enumerate() {
            show(
                format!("nu in ({}, {}]", self.edges[i], self.edges[i + 1]),
                b,
            );
        }
        show("readings in [0.5, 1]".to_string(), &self.high);
        eprintln!(
            "{tag}: the gate at the true phi serves {} (served here {}), withholds {} (served here {})",
            self.oracle_serves.0,
            self.oracle_serves.1,
            self.oracle_withholds.0,
            self.oracle_withholds.1
        );
    }
}

/// Calibration at the start (Fable's check, Q2 and Q6): over 1,000 streams
/// of 120 rows each of the Gamma at coefficients of variation 0.5, 1 and 2
/// (`φ = cv²`) and the Tweedie at 1 and 2, the realised mean square error
/// of `η̂` on the rows the gate serves against the mean reading on them,
/// binned by the count `ν`, and the rows served against the gate at the
/// true `φ`. Held: past a count of 5 at most 1.3 (Fable measured at most
/// 1.21), in (2, 5] at most 1.75 (1.56 for the Gamma at cv 2, 1.37 for the
/// Tweedie); of the rows the true-`φ` gate withholds at most 5% served
/// (1.7% to 3.4%), of those it serves at least 85% (with the waiting level
/// and pre-commit cut-step gate, matching Q7's bound below); and the
/// rows read in `[0.5, 1]` under twice their reading. Pearson's estimate
/// through `ν/(ν − 2)` failed the first (3.76 at cv 2) and the last but
/// one (65%): a mean of a few squared residuals of a heavy-tailed family
/// mostly falls below its mean, and the gate served the rows where it did.
/// The family's estimate through `ν/(ν − 2)` failed the first too (1.91):
/// the gate decides on an estimate, so it needs a bound, not a mean.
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
        let mut c = Calibration::new(&[2.0, 5.0, 10.0, 20.0, 50.0, f64::INFINITY]);
        c.run(&mut rng, fam, cv, 120, 1000, f64::INFINITY, false);
        let tag = format!("{fam:?} cv {cv}");
        c.print(&tag);
        for b in 0..5 {
            let (r, rows) = c.ratio(b);
            let limit = if b == 0 { 1.75 } else { 1.3 };
            if rows >= 100 && r > limit {
                failed.push(format!("{tag}, nu bin {b}: error {r:.3} times the reading"));
            }
        }
        let (h, hr) = (c.high.0 / c.high.1, c.high.3);
        if hr >= 100 && h >= 2.0 {
            failed.push(format!("{tag}: readings in [0.5, 1] under-read {h:.3}"));
        }
        let over = c.oracle_withholds.1 as f64 / c.oracle_withholds.0.max(1) as f64;
        let kept = c.oracle_serves.1 as f64 / c.oracle_serves.0.max(1) as f64;
        if over > 0.05 {
            failed.push(format!(
                "{tag}: {over:.3} of the true-phi gate's withheld rows served"
            ));
        }
        if kept < 0.85 {
            failed.push(format!(
                "{tag}: {kept:.3} of the true-phi gate's served rows served"
            ));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Later, over 200 streams of 3,000 rows with no decay: under the family
/// (the Gamma at cv 2) the floor costs little, the rows at a count in (120,
/// 300] realising at least 0.6 of their reading (Fable measured 0.71;
/// Pearson's estimate from every row read 0.37, its early residuals taken
/// against a fit of a handful of rows, whose error enters a squared
/// residual `1 + 2φ` times as strongly as the leverage says); and under
/// the wrong shape (log-normal amounts of the same cv, fit as a Gamma),
/// where the family's estimate converges to the wrong number (0.34 of `φ`)
/// and Pearson's floor holds the read: past a count of 300 at most 1.1
/// (0.83 to 0.92; the family's estimate alone 2.4 to 2.8).
#[test]
#[ignore = "extended: 400 streams of 3,000 rows, the family and the wrong shape"]
fn later_the_floor_is_cheap_under_the_family_and_holds_the_wrong_shape() {
    let edges = [2.0, 50.0, 120.0, 300.0, 1000.0, f64::INFINITY];
    let mut rng = Rng(69_314);
    let mut gamma = Calibration::new(&edges);
    gamma.run(
        &mut rng,
        GlmFamily::Gamma,
        2.0,
        3000,
        200,
        f64::INFINITY,
        false,
    );
    gamma.print("Gamma cv 2, 3,000 rows");
    let mut wrong = Calibration::new(&edges);
    wrong.run(
        &mut rng,
        GlmFamily::Gamma,
        2.0,
        3000,
        200,
        f64::INFINITY,
        true,
    );
    wrong.print("log-normal cv 2 under a Gamma fit, 3,000 rows");
    let (r, rows) = gamma.ratio(2);
    assert!(
        rows >= 1000 && r >= 0.6,
        "Gamma cv 2, nu in (120, 300]: {r:.3} on {rows} rows"
    );
    for b in [3, 4] {
        let (r, rows) = wrong.ratio(b);
        assert!(
            rows >= 1000 && r <= 1.1,
            "log-normal, nu bin {b}: {r:.3} on {rows} rows"
        );
    }
}

/// One target at 1000 times its mean damages the fit (its squared error of
/// `η̂` rose from 0.009 to 1.15 over the next 50 rows in Fable's run), and
/// Pearson's floor is what sees it: the next 50 rows are withheld, where
/// the clean run of the same streams withholds none of them. The gate at
/// `φ = 1` and the family's estimate alone (a deviance is linear where
/// Pearson's statistic is quadratic) served every one.
#[test]
fn a_far_target_shuts_the_gate_on_the_rows_after_it() {
    let mut rng = Rng(69_400);
    let at = 300;
    for stream in 0..20 {
        let rows = amounts(&mut rng, GlmFamily::Gamma, 1.0, at + 51, false);
        for dirty in [false, true] {
            let mut m = calibrated(GlmFamily::Gamma, f64::INFINITY);
            for (t, (x, y, eta)) in rows.iter().enumerate() {
                let y = if dirty && t == at {
                    1000.0 * y.max(eta.exp())
                } else {
                    *y
                };
                let s = m.step(x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                if t > at {
                    assert_eq!(
                        s.pred[0].is_nan(),
                        dirty,
                        "stream {stream}, row {t}, {}",
                        if dirty {
                            "after the far target"
                        } else {
                            "clean"
                        }
                    );
                }
            }
        }
    }
}

/// The bound's confidence is the user's (`dispersion_confidence`): what it
/// trades is rows served at the start against how true their reading is
/// there. At 0.90, over 4,000 streams of the Gamma at cv 2, the gate
/// serves more rows and the bins (2, 5], (5, 10] and (10, 20] each read
/// higher realised/read than at the default 0.95 (1.08, 0.86 and 0.90 vs
/// 0.84, 0.67 and 0.75 with the waiting level) while staying calibrated.
#[test]
#[ignore = "extended: 8,000 streams of the start at two confidences"]
fn a_lower_confidence_serves_more_rows_and_reads_lower_at_the_start() {
    let edges = [2.0, 5.0, 10.0, 20.0, 50.0, f64::INFINITY];
    let mut at = Vec::new();
    for conf in [0.95, 0.90] {
        let mut rng = Rng(69_313);
        let mut c = Calibration::new(&edges);
        c.confidence = conf;
        c.run(
            &mut rng,
            GlmFamily::Gamma,
            2.0,
            120,
            4000,
            f64::INFINITY,
            false,
        );
        c.print(&format!("Gamma cv 2 at confidence {conf}"));
        at.push(c);
    }
    assert!(
        at[1].served > at[0].served,
        "{} vs {}",
        at[1].served,
        at[0].served
    );
    for (b, ceiling) in [(0, 1.35), (1, 1.10), (2, 1.05)] {
        let (r, _) = at[1].ratio(b);
        assert!(
            r > at[0].ratio(b).0 && r <= ceiling,
            "bin {b}: {r:.3} at 0.90 vs {:.3} at 0.95 (ceiling {ceiling})",
            at[0].ratio(b).0
        );
    }
}

/// The default confidence's normal quantile is the constant the bound was
/// first built with, to the bit, so a model at the default reads as it did;
/// a confidence of 0 or 1 (or past them) is refused, naming the keyword.
#[test]
fn the_dispersion_confidence_defaults_to_the_bit_and_refuses_its_ends() {
    assert_eq!(
        dispersion_z(DEFAULT_GLM_DISPERSION_CONFIDENCE).to_bits(),
        1.644_853_626_951_472_2_f64.to_bits()
    );
    for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
        let err = Glm::new(GlmCfg {
            dispersion_confidence: bad,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 2, 0)
        })
        .err()
        .unwrap_or_else(|| panic!("{bad} was taken"));
        assert!(err.contains("dispersion_confidence"), "{err}");
    }
}

/// `max_se` is the gate's limit on the standard error of `η̂` at the row:
/// a row whose reading sits just under `max_se²` is served and one just
/// over it withheld, on both sides of the default; 0 and below are refused.
#[test]
fn max_se_is_the_gates_limit_on_both_sides() {
    let make = |max_se: f64| {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            max_se,
            ..cfg_of(GlmFamily::Poisson, 2, 0)
        })
        .unwrap()
        .unlevelled();
        for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 40, 7).iter().enumerate() {
            m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        m
    };
    for max_se in [0.5, DEFAULT_GLM_MAX_SE, 2.0] {
        let m = make(max_se);
        // Along a ray from the features' means the reading grows without
        // bound: bisect for the point it crosses `max_se²`.
        let read = |t: f64| m.linear_predictor_var(0, &[t, -t]).unwrap();
        let (mut lo, mut hi) = (0.0, 1.0);
        while read(hi) <= max_se * max_se {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if read(mid) <= max_se * max_se {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert!(read(lo) <= max_se * max_se && read(hi) > max_se * max_se);
        assert!(
            !withheld(&m.predict_reported(&[lo, -lo], &[None], 1.0)),
            "{max_se}"
        );
        assert!(
            withheld(&m.predict_reported(&[hi, -hi], &[None], 1.0)),
            "{max_se}"
        );
    }
    for bad in [0.0, -1.0, f64::NAN] {
        let err = Glm::new(GlmCfg {
            max_se: bad,
            ..cfg_of(GlmFamily::Poisson, 2, 0)
        })
        .err()
        .unwrap_or_else(|| panic!("{bad} was taken"));
        assert!(err.contains("max_se"), "{err}");
    }
}

/// `se_eta` is the square root of the gate's reading where the prediction
/// is served under the gate and NaN where it is withheld, the same from a
/// step and from a prediction; `emit_se_eta` is refused where there is no
/// gate.
#[test]
fn se_eta_is_the_gates_reading_beside_each_served_prediction() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(30.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        emit_se_eta: true,
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap();
    let (mut served, mut withheld_rows) = (0, 0);
    for (t, (x, y)) in stream_of(GlmFamily::Gamma, 3, 200, 7).iter().enumerate() {
        let read = m.linear_predictor_var(0, &x[..2]);
        let p = m.predict(&x[..2], 1.0);
        let s = m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        let Some(crate::Extra::Glm { se_eta }) = &s.extra else {
            panic!("row {t}: {:?}", s.extra)
        };
        let Some(crate::Extra::Glm { se_eta: se_p }) = &p.extra else {
            panic!("row {t}: {:?}", p.extra)
        };
        assert_eq!(se_eta[0].to_bits(), se_p[0].to_bits(), "row {t}");
        if s.pred[0].is_finite() && !m.waits(0) {
            if let Some(r) = read {
                assert_eq!(se_eta[0].to_bits(), r.sqrt().to_bits(), "row {t}");
                served += 1;
            }
        } else {
            assert!(se_eta[0].is_nan(), "row {t}");
            withheld_rows += usize::from(s.pred[0].is_nan());
        }
    }
    assert!(
        served > 100 && withheld_rows > 0,
        "{served} {withheld_rows}"
    );
    let err = Glm::new(GlmCfg {
        emit_se_eta: true,
        standardize: Some(false),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .err()
    .unwrap();
    assert!(err.contains("emit_se_eta"), "{err}");
}

/// One design of Fable's Q7 runs: 120-row streams of the Gamma
/// (`gamma(1/φ) μ φ`) or the Tweedie (`φ`, `p`) at `η = 0.3 + b'x`, two
/// standard normal features, `b = (0.4, −0.3)` or drawn from the penalty's
/// own prior, N(0, 1); the gate at confidence `conf`, a half-life `hl`.
#[derive(Clone, Copy)]
struct Design {
    fam: GlmFamily,
    phi: f64,
    p: f64,
    conf: f64,
    prior: bool,
    hl: f64,
}

impl Design {
    fn gamma(cv: f64, conf: f64) -> Self {
        Self {
            fam: GlmFamily::Gamma,
            phi: cv * cv,
            p: 1.5,
            conf,
            prior: false,
            hl: f64::INFINITY,
        }
    }

    fn tweedie(p: f64, phi: f64) -> Self {
        Self {
            fam: GlmFamily::Tweedie,
            phi,
            p,
            ..Self::gamma(1.0, DEFAULT_GLM_DISPERSION_CONFIDENCE)
        }
    }
}

/// What a Q7 run gathers, by bin of the count `ν` (edges 0, 2, 5, 10, 20,
/// 50, ∞): the rows; those whose bound alone is under the true `φ` (the
/// bound's coverage, directly); the rows the gate at the true `φ` withholds
/// (`φ s² > 1`) and serves, how many of each were served here, and the
/// squared error of `η̂` and the reading on the rows served; and the rows
/// served before the stream's first positive target.
#[derive(Default, Clone, Copy)]
struct Bin {
    rows: usize,
    under: usize,
    withholds: (usize, usize),
    serves: (usize, usize),
    e2: f64,
    read: f64,
    before_positive: usize,
}

const COUNT_EDGES: [f64; 7] = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, f64::INFINITY];

fn coverage_run(d: Design, streams: usize) -> [Bin; 6] {
    let mut bins = [Bin::default(); 6];
    let mut rng = Rng(69_313);
    for _ in 0..streams {
        let mut m = Glm::new(GlmCfg {
            var_power: d.p,
            dispersion_confidence: d.conf,
            decay: Decay::Halflife(d.hl),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            adaptive_refit: true,
            ..cfg_of(d.fam, 2, 0)
        })
        .unwrap();
        let mut positive = false;
        let (b0, b1) = if d.prior {
            (rng.normal(), rng.normal())
        } else {
            (0.4, -0.3)
        };
        for t in 0..120 {
            let x = [rng.normal(), rng.normal()];
            let eta = 0.3 + b0 * x[0] + b1 * x[1];
            let mu = eta.exp();
            let y = match d.fam {
                GlmFamily::Gamma => rng.gamma(1.0 / d.phi) * mu * d.phi,
                _ => rng.tweedie(mu, d.phi, d.p),
            };
            let read = m.linear_predictor_var(0, &x);
            let s2 = m.read_bracket(0, &x);
            let nu = m.dispersion_of(0).map(|(_, nu)| nu);
            let dr = m.dispersion_read(0);
            let s = m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            let served = s.pred[0].is_finite();
            let had_positive = positive;
            positive |= y > 0.0;
            // A row the gate reads (a stream's first row, with no weight
            // yet, is served without a reading).
            if served && !had_positive && read.is_some() {
                bins[0].before_positive += 1;
            }
            let (Some(read), Some(s2), Some(nu), Some((_, bound))) = (read, s2, nu, dr) else {
                continue;
            };
            let Some(b) = (0..6).find(|&b| nu > COUNT_EDGES[b] && nu <= COUNT_EDGES[b + 1]) else {
                continue;
            };
            let b = &mut bins[b];
            b.rows += 1;
            b.under += usize::from(bound < d.phi);
            let cell = if d.phi * s2 > LINEAR_PRED_VAR_CUT {
                &mut b.withholds
            } else {
                &mut b.serves
            };
            cell.0 += 1;
            if served {
                cell.1 += 1;
                b.e2 += (s.pred[0].ln() - eta).powi(2);
                b.read += read;
            }
        }
    }
    eprintln!(
        "served under the gate before a positive target: {}",
        bins[0].before_positive
    );
    for (i, b) in bins.iter().enumerate() {
        eprintln!(
            "{:?} phi {} p {} conf {} prior {} hl {}: nu ({}, {}]: rows {}, bound under phi {:.4}, \
             true-phi gate withholds {} (served {}), serves {} (served {}), realised/read {:.3}",
            d.fam,
            d.phi,
            d.p,
            d.conf,
            d.prior,
            d.hl,
            COUNT_EDGES[i],
            COUNT_EDGES[i + 1],
            b.rows,
            b.under as f64 / b.rows.max(1) as f64,
            b.withholds.0,
            b.withholds.1,
            b.serves.0,
            b.serves.1,
            b.e2 / b.read
        );
    }
    bins
}

/// Q7's first bound: the dispersion's bound holds its stated confidence at
/// every count. In each bin of the count holding 2,000 rows, the share of
/// rows whose bound (without the floor) is under the true `φ` is at most
/// `1 − c`. A row whose predictive variance is mostly the fit's own error
/// says little about the noise, and counted whole it read the noise low:
/// unweighted, the Gamma at cv 2 missed on 12.2% of the rows at a count of
/// 2 to 5 at 0.95; weighted by the noise's share of the row's variance,
/// `1/(1 + h)`, at most 1.4% (4.5% at 0.90; Fable's runs).
#[test]
#[ignore = "extended: 16,000 streams of the start"]
fn the_bound_holds_its_confidence_at_every_count() {
    let mut failed = Vec::new();
    for d in [
        Design::gamma(2.0, 0.95),
        Design::gamma(2.0, 0.90),
        Design::gamma(1.0, 0.95),
        Design::gamma(0.5, 0.95),
    ] {
        for (i, b) in coverage_run(d, 4000).iter().enumerate() {
            let share = b.under as f64 / b.rows.max(1) as f64;
            if b.rows >= 2000 && share > 1.0 - d.conf {
                failed.push(format!("phi {} conf {} bin {i}: {share:.4}", d.phi, d.conf));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Q7's second to fourth bounds, on the Gamma at cv 2 (as built at 0.95
/// and 0.90, with slopes drawn from the prior, and under a half-life of 20):
/// of the rows the gate at the true `φ` withholds, at most `1 − c` are
/// served in every bin holding 500 of them; the rows served at a count of
/// 2 to 5 realise at most 1.5 times their reading and those past it at
/// most 1.3; and at least 85% of the rows the true-`φ` gate serves are
/// served. Unweighted the first bin read 2.01 (663 rows; 2.43 from the
/// prior, 2.44 under the half-life); weighted, 1.03, 1.25 and 1.15
/// (Fable's runs), at 88.4% of the servable rows.
#[test]
#[ignore = "extended: 16,000 streams of the start"]
fn the_gate_serves_few_rows_it_should_withhold_and_reads_them_honestly() {
    let mut failed = Vec::new();
    let prior = Design {
        prior: true,
        ..Design::gamma(2.0, 0.95)
    };
    let decayed = Design {
        hl: 20.0,
        ..Design::gamma(2.0, 0.95)
    };
    for (k, d) in [
        Design::gamma(2.0, 0.95),
        Design::gamma(2.0, 0.90),
        prior,
        decayed,
    ]
    .into_iter()
    .enumerate()
    {
        let bins = coverage_run(d, 4000);
        let tag = format!("design {k}");
        for (i, b) in bins.iter().enumerate() {
            let missed = b.withholds.1 as f64 / b.withholds.0.max(1) as f64;
            if b.withholds.0 >= 500 && missed > 1.0 - d.conf {
                failed.push(format!("{tag} bin {i}: served {missed:.4} of its withheld"));
            }
            let served = b.withholds.1 + b.serves.1;
            let limit = if i == 1 { 1.5 } else { 1.3 };
            if i >= 1 && served >= 100 && b.e2 / b.read > limit {
                failed.push(format!("{tag} bin {i}: realised {:.3}", b.e2 / b.read));
            }
        }
        if k == 0 {
            let (all, served) = bins
                .iter()
                .fold((0, 0), |a, b| (a.0 + b.serves.0, a.1 + b.serves.1));
            let share = served as f64 / all as f64;
            if share < 0.85 {
                failed.push(format!("{tag}: served {share:.3} of the servable"));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Q7's fifth bound. Before a Tweedie's first positive target its
/// dispersion is not identified: zeros alone fix `μ^(2−p)/φ`, not `φ`, and
/// as the fit follows them down their deviance goes to 0 with it. So no
/// row is served before a positive target; and at `p = 1.1`, `φ = 4`
/// (70% of targets 0), every bin past a count of 2 realises at most its
/// reading. Unweighted and started on zeros, 511 rows were served before a
/// positive target and the bins under a count of 10 read 2.25 and 1.82;
/// weighted and started at the first positive target, at most 0.77
/// (Fable's runs).
#[test]
#[ignore = "extended: 8,000 streams of the Tweedie's start"]
fn a_tweedies_dispersion_starts_at_its_first_positive_target() {
    let mut failed = Vec::new();
    for d in [Design::tweedie(1.1, 4.0), Design::tweedie(1.5, 4.0)] {
        let bins = coverage_run(d, 4000);
        if bins[0].before_positive > 0 {
            failed.push(format!(
                "p {}: {} rows served before a positive target",
                d.p, bins[0].before_positive
            ));
        }
        if d.p == 1.1 {
            for (i, b) in bins.iter().enumerate().skip(1) {
                if b.withholds.1 + b.serves.1 >= 100 && b.e2 / b.read > 1.0 {
                    failed.push(format!("p 1.1 bin {i}: realised {:.3}", b.e2 / b.read));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
