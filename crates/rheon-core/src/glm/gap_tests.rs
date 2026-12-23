//! A history of less than one row (the module docs; PLAN 870): a target
//! whose rows, aged by the decay of the row about to teach it, weigh less
//! than one of their own starts again on that row as a new stream starts.
//!
//! Each test was run with the restart switched off (`work.no_restart`) on
//! the build before it, and failed there for the reason its doc gives: the
//! fit carried across a gap of 20 or more half-lives (under a half-life of
//! 200 rows) latched, every later row withheld and a coefficient in the
//! thousands, or ran away.

use super::prox_tests::{gamma_draw, lcg, normal, poisson_draw, tweedie_draw};
use super::*;
use crate::oracle;

pub(super) const H: f64 = 200.0;
const NF: usize = 3;
/// The negative binomial's `α`.
const ALPHA: f64 = 0.5;
/// The Tweedie's power.
const POWER: f64 = 1.5;

/// Each family and link whose fit the gap latched: the log link's families
/// and the binomial's three links.
pub(super) const CASES: [(GlmFamily, GlmLink); 7] = [
    (GlmFamily::Binomial, GlmLink::Logit),
    (GlmFamily::Binomial, GlmLink::Probit),
    (GlmFamily::Binomial, GlmLink::CLogLog),
    (GlmFamily::Poisson, GlmLink::Log),
    (GlmFamily::Gamma, GlmLink::Log),
    (GlmFamily::Tweedie, GlmLink::Log),
    (GlmFamily::NegativeBinomial, GlmLink::Log),
];

/// The bank's default spec for the family and link: the adaptive refit,
/// the penalty on the features' spreads (or in raw units), the gate.
pub(super) fn spec(family: GlmFamily, link: GlmLink, standardize: bool) -> GlmCfg {
    GlmCfg {
        n_features: NF,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(H),
        family,
        link,
        var_power: match family {
            GlmFamily::NegativeBinomial => ALPHA,
            _ => POWER,
        },
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: true,
        standardize: Some(standardize),
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: DEFAULT_GLM_DISPERSION_CONFIDENCE,
        max_se: DEFAULT_GLM_MAX_SE,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

/// A draw of the family's target at mean `mu`.
fn draw(family: GlmFamily, mu: f64, s: &mut u64) -> f64 {
    match family {
        GlmFamily::Binomial => f64::from(lcg(s) < mu),
        GlmFamily::Poisson => counts(s, mu),
        GlmFamily::Gamma => gamma_draw(s, 2.0, mu / 2.0),
        GlmFamily::Tweedie => tweedie_draw(s, mu, POWER),
        GlmFamily::NegativeBinomial => {
            let rate = gamma_draw(s, 1.0 / ALPHA, ALPHA * mu);
            counts(s, rate)
        }
    }
}

/// A Poisson draw at any mean: [`poisson_draw`]'s product of uniforms runs
/// below the doubles past a mean of about 700, and past 300 the rounded
/// normal is the count to a hundredth of its spread.
fn counts(s: &mut u64, mu: f64) -> f64 {
    if mu < 300.0 {
        poisson_draw(s, mu)
    } else {
        (mu + mu.sqrt() * normal(s)).round().max(0.0)
    }
}

/// The repro's design: three features of different centres and spreads,
/// `η = −0.2 + 0.5 x0 − 0.3 x1 + 0.4 x2`, the target the family's at the
/// link's mean of it.
fn stream(c: &GlmCfg, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    stream_at(c, -0.2, n, seed)
}

/// [`stream`] at the intercept `level`.
pub(super) fn stream_at(c: &GlmCfg, level: f64, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let fam = c.family();
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0870;
    (0..n)
        .map(|_| {
            let x = vec![
                normal(&mut s),
                1.0 + 2.0 * normal(&mut s),
                -0.5 + 0.5 * normal(&mut s),
            ];
            let eta = level + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[2];
            let mu = fam.mean(eta).expect("a mean at every η here").1;
            (x, draw(c.family, mu, &mut s))
        })
        .collect()
}

/// What the rows after a gap did: the largest coefficient over every row
/// from the gap on (infinite where one was not finite), and the share of
/// the last 1,000 rows served.
struct After {
    worst: f64,
    served: f64,
}

/// `rows[..cut]` on a clock of one a row, one step of `1 + gap` half-lives
/// (`gap` in half-lives) to `rows[cut]`, then the rest at one a row. The
/// refit has run before the gap.
fn through_gap(m: &mut Glm, rows: &[(Vec<f64>, f64)], cut: usize, gap: f64) -> After {
    let mut worst: f64 = 0.0;
    let mut served = 0usize;
    for (i, (x, y)) in rows.iter().enumerate() {
        if i == cut {
            assert!(m.refit_status()[0].done, "the refit ran before the gap");
        }
        let d = if i == cut { 1.0 + gap * H } else { 1.0 };
        let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
        if i >= cut {
            let c = m.coefficients()[0]
                .iter()
                .map(|v| {
                    if v.is_finite() {
                        v.abs()
                    } else {
                        f64::INFINITY
                    }
                })
                .fold(0.0, f64::max);
            worst = worst.max(c);
        }
        if i + 1000 >= rows.len() {
            served += usize::from(p.is_finite());
        }
    }
    After {
        worst,
        served: served as f64 / 1000.0,
    }
}

/// The decayed batch fit of the rows, `GLM(freq_weights = λ^age)` with the
/// gap's step in the ages, by Newton on the oracle's LU, and its standard
/// errors: the inverse of `Σ v W x̃x̃'` at the fit, times the Pearson
/// dispersion where the family estimates one.
pub(super) fn decayed_batch(
    c: &GlmCfg,
    rows: &[(Vec<f64>, f64)],
    cut: usize,
    gap: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len();
    let age = |i: usize| (n - 1 - i) as f64 + if i < cut { gap * H } else { 0.0 };
    let mut buf = Vec::new();
    let (mut sv, mut svy) = (0.0, 0.0);
    for (i, (x, y)) in rows.iter().enumerate() {
        let v = (-(age(i) / H)).exp2();
        buf.extend_from_slice(x);
        buf.push(*y);
        buf.push(v);
        sv += v;
        svy += v * y;
    }
    let fam = c.family();
    let flat = GlmCfg {
        ridge: 1e-300,
        ..c.clone()
    };
    let mut start = vec![0.0; NF + 1];
    start[0] = fam.start_eta(svy / sv);
    let b = super::review_tests::batch(&flat, &buf, &start);
    let k = NF + 1;
    let mut info = vec![0.0; k * k];
    let mut pearson = 0.0;
    for row in buf.as_chunks::<{ NF + 2 }>().0 {
        let xt: Vec<f64> = std::iter::once(1.0)
            .chain(row[..NF].iter().copied())
            .collect();
        let wk = fam.working(dot_aug(&b, &row[..NF], true), row[NF]).unwrap();
        let v = row[NF + 1];
        for i in 0..k {
            for j in 0..k {
                info[i * k + j] += v * wk.w * xt[i] * xt[j];
            }
        }
        pearson += v * (row[NF] - wk.mu).powi(2) / fam.variance(wk.mu);
    }
    let phi = match c.family {
        GlmFamily::Gamma | GlmFamily::Tweedie => pearson / (sv - k as f64),
        _ => 1.0,
    };
    let inv = oracle::inverse(&info);
    let se = (0..k).map(|i| (phi * inv[i * k + i]).sqrt()).collect();
    (b, se)
}

/// The largest gap between `b` and the decayed batch fit, in the batch
/// fit's standard errors.
pub(super) fn gap_in_se(b: &[f64], want: &[f64], se: &[f64]) -> f64 {
    b.iter()
        .zip(want)
        .zip(se)
        .map(|((a, w), s)| (a - w).abs() / s)
        .fold(0.0, f64::max)
}

/// One stream through one gap: what the rows after it did, and where the
/// fit ended against the decayed batch fit, in its standard errors.
fn one(c: &GlmCfg, seed: u64, gap: f64, restart: bool) -> (After, f64, u64) {
    let rows = stream(c, 6000, seed);
    let mut m = Glm::new(c.clone()).unwrap();
    m.work.no_restart = !restart;
    let after = through_gap(&mut m, &rows, 3000, gap);
    let (want, se) = decayed_batch(c, &rows, 3000, gap);
    (
        after,
        gap_in_se(&m.coefficients()[0], &want, &se),
        m.restarts(),
    )
}

fn holds(c: &GlmCfg, gap: f64, seed: u64) {
    let (after, off, restarts) = one(c, seed, gap, true);
    let what = format!("{:?} {:?}, gap {gap}, seed {seed}", c.family, c.link);
    assert!(after.worst < 50.0, "{what}: |coef| reached {}", after.worst);
    assert!(
        after.served >= 0.95,
        "{what}: {} of the last 1,000 rows served",
        after.served
    );
    assert!(
        off < 1.0,
        "{what}: {off} standard errors off the decayed batch fit"
    );
    assert_eq!(restarts, 1, "{what}");
}

/// **Test 1, essential.** Under the default spec, each family and link the
/// gap latched, half-life 200, the refit run over 3,000 rows, one step of
/// 20 and of 50 half-lives, then 3,000 rows: every coefficient finite and
/// under 50 at every row after the gap, at least 95% of the last 1,000 rows
/// served, the fit at the end within a standard error of the decayed batch
/// fit of every row. Carried across the gap, the binomial's first row after
/// it took the intercept to 2.3e4, and on 7 of 10 streams at 20 half-lives
/// (the Gamma's on all 10, at 50 every family's) no later row was served.
#[test]
fn every_family_serves_again_after_a_gap() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for gap in [20.0, 50.0] {
            holds(&c, gap, 1);
        }
    }
}

/// **Test 1, every gap.** As above at gaps of 10, 15, 20, 30, 50, 200 and
/// 1,200 half-lives (the last two past where `λ W + 1` rounds to 1 and the
/// spreads fall to exactly 0, which latched one emulated stream in 10 at
/// 2,000), over three seeds.
#[test]
#[ignore = "extended: 7 families, 7 gaps and 3 seeds of 6,000 rows"]
fn every_family_serves_again_after_every_gap() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for gap in [10.0, 15.0, 20.0, 30.0, 50.0, 200.0, 1200.0] {
            for seed in 2..5 {
                holds(&c, gap, seed);
            }
        }
    }
}

/// The fit carried across the gap, the restart switched off: the latch the
/// tests above hold against, so they are known to read it. The binomial at
/// 50 half-lives under the default spec.
#[test]
fn carried_across_the_gap_the_binomial_latches() {
    let c = spec(GlmFamily::Binomial, GlmLink::Logit, true);
    let rows = stream(&c, 6000, 1);
    let mut m = Glm::new(c).unwrap();
    m.work.no_restart = true;
    // Hold the negative control to the pre-873 unscaled re-solve (whose slope
    // amplification drove the post-gap latch when restart was off).
    m.work.full_rescale = true;
    let after = through_gap(&mut m, &rows, 3000, 50.0);
    assert_eq!(m.restarts(), 0);
    assert!(
        after.served < 0.5 || after.worst > 1e3,
        "served {}, |coef| {}",
        after.served,
        after.worst
    );
}

/// **Test 2.** The first row after the gap a surprise where the held fit is
/// confident: along the fit's own slopes to `η` = 12, target 0. Without the
/// penalty's re-solve (`standardize` false) as with it: carried across 20
/// half-lives or more, 8 of 8 streams latched under both, the row's step
/// unguarded at an intercept the decay had all but freed.
#[test]
fn a_surprising_first_row_after_a_gap_does_not_latch() {
    for standardize in [true, false] {
        let c = spec(GlmFamily::Binomial, GlmLink::Logit, standardize);
        for gap in [20.0, 50.0] {
            for seed in 0..4u64 {
                for restart in [true, false] {
                    let rows = stream(&c, 5000, seed);
                    let mut m = Glm::new(c.clone()).unwrap();
                    m.work.no_restart = !restart;
                    // Hold the negative control to the unguarded Fisher step,
                    // which the binomial proximal step guard now stops as well.
                    m.work.unguarded = !restart;
                    for (x, y) in &rows[..3000] {
                        m.step(x, &[Some(*y)], 1.0, 1.0);
                    }
                    assert!(m.refit_status()[0].done);
                    let b = m.coefficients()[0].clone();
                    let norm = b[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
                    let xs: Vec<f64> = b[1..]
                        .iter()
                        .map(|v| v / norm * (12.0 - b[0]) / norm)
                        .collect();
                    assert!((dot_aug(&b, &xs, true) - 12.0).abs() < 1e-9);
                    m.step(&xs, &[Some(0.0)], 1.0 + gap * H, 1.0);
                    let mut worst: f64 = 0.0;
                    let mut served = 0usize;
                    for (i, (x, y)) in rows[3001..].iter().enumerate() {
                        let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                        let co = m.coefficients()[0]
                            .iter()
                            .map(|v| {
                                if v.is_finite() {
                                    v.abs()
                                } else {
                                    f64::INFINITY
                                }
                            })
                            .fold(0.0, f64::max);
                        worst = worst.max(co);
                        served += usize::from(i + 1000 >= 1999 && p.is_finite());
                    }
                    let what = format!("standardize {standardize}, gap {gap}, seed {seed}");
                    if restart {
                        assert!(worst < 50.0, "{what}: |coef| {worst}");
                        assert!(served >= 950, "{what}: served {served} of 1,000");
                        assert_eq!(m.restarts(), 1, "{what}");
                    } else {
                        assert!(
                            worst > 1e3 || served < 500,
                            "{what}: carried, |coef| {worst}, served {served}"
                        );
                    }
                }
            }
        }
    }
}

/// **Test 3.** No gap: the target null for 50 half-lives on the row clock,
/// every row of the stretch a step of 1 that decays the target's weight
/// and teaches it nothing. A `gap_cap` bounds one step, not a stretch.
/// Carried, 12 of 12 streams latched.
#[test]
fn a_stretch_of_null_targets_on_the_row_clock_does_not_latch() {
    let c = spec(GlmFamily::Binomial, GlmLink::Logit, true);
    for seed in 0..3u64 {
        let rows = stream(&c, 6000, seed);
        let mut m = Glm::new(c.clone()).unwrap();
        for (x, y) in &rows[..3000] {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert!(m.refit_status()[0].done);
        for (x, _) in rows[3000..].iter().cycle().take(50 * H as usize) {
            m.step(x, &[None], 1.0, 1.0);
        }
        let mut worst: f64 = 0.0;
        let mut served = 0usize;
        for (i, (x, y)) in rows[3000..].iter().enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let co = m.coefficients()[0]
                .iter()
                .map(|v| {
                    if v.is_finite() {
                        v.abs()
                    } else {
                        f64::INFINITY
                    }
                })
                .fold(0.0, f64::max);
            worst = worst.max(co);
            served += usize::from(i >= 2000 && p.is_finite());
        }
        assert!(worst < 50.0, "seed {seed}: |coef| {worst}");
        assert!(served >= 950, "seed {seed}: served {served} of 1,000");
        assert_eq!(m.restarts(), 1, "seed {seed}");
    }
}

/// The bits a row leaves: its prediction and the coefficients after it.
pub(super) fn bits(m: &mut Glm, x: &[f64], y: f64, d: f64) -> (u64, Vec<u64>) {
    let p = m.step(x, &[Some(y)], d, 1.0).pred[0].to_bits();
    (p, m.coefficients()[0].iter().map(|v| v.to_bits()).collect())
}

/// **Test 4, both sides of the line.** At a gap of 8 half-lives the rows
/// before keep `289 · 2^−8 ≈ 1.13` rows of weight, over one: nothing starts
/// again, the refit stays run, and every output is the recursion's own to
/// the bit (the restart switched off). At 9 they keep 0.56: the target
/// starts again with its refit armed, its prediction on the row after the
/// gap still the held fit's, and from the row after that its prediction and
/// coefficients are, to the bit, those of a new model fed the same rows
/// from the gap's row on.
#[test]
fn the_line_is_one_row_of_weight() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        let rows = stream(&c, 3600, 7);
        let warm = |restart: bool| {
            let mut m = Glm::new(c.clone()).unwrap();
            m.work.no_restart = !restart;
            for (x, y) in &rows[..3000] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert!(m.refit_status()[0].done);
            m
        };
        let what = format!("{family:?} {link:?}");
        // 8 half-lives: short of the line.
        let (mut a, mut b) = (warm(true), warm(false));
        let w = a.target_weights()[0];
        assert!((-(1.0 + 8.0 * H) / H).exp2() * w > 1.0, "{what}: {w} held");
        for (i, (x, y)) in rows[3000..].iter().enumerate() {
            let d = if i == 0 { 1.0 + 8.0 * H } else { 1.0 };
            assert_eq!(
                bits(&mut a, x, *y, d),
                bits(&mut b, x, *y, d),
                "{what}, row {i}"
            );
        }
        assert_eq!(a.restarts(), 0, "{what}");
        assert!(a.refit_status()[0].done, "{what}");
        // 9 half-lives: past it.
        let mut a = warm(true);
        let held = a.coefficients()[0].clone();
        let d9 = 1.0 + 9.0 * H;
        let (x0, y0) = &rows[3000];
        let said = a.predict_with(x0, &[Some(*y0)], d9).pred[0];
        let p0 = a.step(x0, &[Some(*y0)], d9, 1.0).pred[0];
        assert_eq!(
            p0.to_bits(),
            said.to_bits(),
            "{what}: the step's prediction is predict's"
        );
        assert_eq!(a.restarts(), 1, "{what}");
        assert!(!a.refit_status()[0].done, "{what}: the refit armed again");
        assert_eq!(a.refit_status()[0].learned, 1, "{what}");
        // The row after the gap is predicted from the fit held across it.
        let fam = c.family();
        let eta = dot_aug(&held, x0, true);
        let held_mean = predicted_mean(&fam, eta).unwrap();
        assert!(
            p0.is_nan() || p0.to_bits() == held_mean.to_bits(),
            "{what}: {p0} against the held fit's {held_mean}"
        );
        assert!(p0.is_finite() || said.is_nan(), "{what}");
        let mut fresh = Glm::new(c.clone()).unwrap();
        fresh.step(x0, &[Some(*y0)], d9, 1.0);
        let coef_bits =
            |m: &Glm| -> Vec<u64> { m.coefficients()[0].iter().map(|v| v.to_bits()).collect() };
        assert_eq!(
            coef_bits(&a),
            coef_bits(&fresh),
            "{what}: after the gap's row"
        );
        for (i, (x, y)) in rows[3001..].iter().enumerate() {
            assert_eq!(
                bits(&mut a, x, *y, 1.0),
                bits(&mut fresh, x, *y, 1.0),
                "{what}, row {i} after the gap's"
            );
        }
    }
}

/// Where the group's refit reservation is returned as its refits run, a
/// target started again once every refit of the group has run takes its
/// refit given up, as a group past the budget does: the room is no longer
/// the group's to take. Under a reservation kept, or another refit still
/// waiting, it is armed again.
#[test]
fn a_returned_reservation_is_not_taken_again() {
    let mut c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    c.n_targets = 2;
    let rows = stream(&spec(GlmFamily::Poisson, GlmLink::Log, true), 3200, 3);
    for (returned, other_waits, armed) in [
        (false, false, true),
        (true, false, false),
        (true, true, true),
    ] {
        let mut m = Glm::new(c.clone()).unwrap();
        m.set_refit_returned(returned);
        for (x, y) in &rows[..3000] {
            // The second target's refit waits where its rows have not come.
            let y1 = (!other_waits).then_some(*y);
            m.step(x, &[Some(*y), y1], 1.0, 1.0);
        }
        assert!(m.refit_status()[0].done);
        assert_eq!(m.refit_status()[1].done, !other_waits);
        let (x, y) = &rows[3000];
        m.step(x, &[Some(*y), None], 1.0 + 20.0 * H, 1.0);
        assert_eq!(m.restarts(), 1);
        let s = m.refit_status()[0];
        let what = format!("returned {returned}, other waits {other_waits}");
        assert_eq!(!s.done, armed, "{what}");
        assert_eq!(s.over_budget, !armed, "{what}");
        let mut served = 0usize;
        for (x, y) in &rows[3001..] {
            served += usize::from(m.step(x, &[Some(*y), None], 1.0, 1.0).pred[0].is_finite());
        }
        assert!(served > 0, "{what}: the target serves again");
    }
}

/// The levels a family's streams are drawn at: near 1, where most of this
/// file's are, and small and large. Under the log link a count of 17 or more
/// identifies a Poisson level by itself, which a mean near 1 never draws.
pub(super) fn levels(family: GlmFamily) -> &'static [f64] {
    match family {
        GlmFamily::Binomial => &[-0.2, -2.0, 2.0],
        _ => &[-0.2, -2.0, 4.0, 8.0],
    }
}

/// The start is not started again: every stream's second row has a
/// history of less than one row (its first, decayed by the step), which
/// the start's guards hold, as they do every row until the level is
/// identified and the refit has run. Under each family and link, at small
/// and large levels, with the refit, without one and with it given up past
/// the budget, over a decayed stream from its first row with no gap, no row
/// starts its target again, and the outputs are the recursion's own to the
/// bit (the curvature's re-read off in both, so that the two are the code
/// before either change). With the level read as the hysteresis, every
/// Poisson stream of `e^4` and up with no refit to run started again on
/// every row and served none.
#[test]
fn the_start_is_not_started_again() {
    for (family, link) in CASES {
        for &level in levels(family) {
            for (standardize, refit) in [
                (true, Some(true)),
                (false, Some(true)),
                (true, Some(false)),
                (true, None),
            ] {
                let mut c = spec(family, link, standardize);
                if refit.is_none() {
                    c.adaptive_refit = false;
                    c.refit_rows = 0;
                }
                let rows = stream_at(&c, level, 1500, 9);
                let mut a = Glm::new(c.clone()).unwrap();
                let mut b = Glm::new(c).unwrap();
                if refit == Some(false) {
                    a.refit_give_up();
                    b.refit_give_up();
                }
                a.work.frozen_curvature = true;
                b.work.frozen_curvature = true;
                b.work.no_restart = true;
                let what =
                    format!("{family:?} {link:?} at {level}, {standardize}, refit {refit:?}");
                for (i, (x, y)) in rows.iter().enumerate() {
                    assert_eq!(
                        bits(&mut a, x, *y, 1.0),
                        bits(&mut b, x, *y, 1.0),
                        "{what}, row {i}"
                    );
                }
                assert_eq!(a.restarts(), 0, "{what}");
            }
        }
    }
}

/// **The line asks the history to weigh less than the row too.** A state
/// whose weights' own size reads 1 beside weights of `10⁻⁴` -- as one saved
/// before the size was kept loads -- holds about 290 rows that the first
/// clause alone, `λ W < m`, read as none: the first row after the load
/// wiped the fit. With the second, `λ W < w`, the fit continues, and a gap
/// past the line still starts the target again, in the weights' own units.
#[test]
fn a_light_history_is_not_forgotten() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Binomial, GlmLink::Logit),
        (GlmFamily::Gamma, GlmLink::Log),
    ] {
        let c = spec(family, link, true);
        let rows = stream(&c, 3100, 13);
        let mut m = Glm::new(c.clone()).unwrap();
        for (x, y) in &rows[..3000] {
            m.step(x, &[Some(*y)], 1.0, 1e-4);
        }
        assert!(m.refit_status()[0].done, "{family:?}");
        let what = format!("{family:?}");
        let mut stripped = m.clone();
        stripped.own_size = Vec::new();
        let held = stripped.target_weights()[0];
        assert!(held < 1.0, "{what}: {held}");
        let (x, y) = &rows[3000];
        stripped.step(x, &[Some(*y)], 1.0, 1e-4);
        assert_eq!(stripped.restarts(), 0, "{what}");
        assert!(stripped.target_weights()[0] > held, "{what}");
        assert!(
            stripped.coefficients()[0].iter().any(|&b| b != 0.0),
            "{what}: the fit kept"
        );
        // Past the line in the weights' units, it still starts again.
        let mut gap = m.clone();
        gap.own_size = Vec::new();
        gap.step(x, &[Some(*y)], 1.0 + 20.0 * H, 1e-4);
        assert_eq!(gap.restarts(), 1, "{what}");
    }
}

/// **A refit pending at the gap reads the line too.** A pending refit
/// installs each check's fit and serves it, and steps it with the penalty's
/// re-solve, which the start's cap of 1 does not hold: carried across a gap
/// of 20 half-lives, Poisson and Gamma streams of 100 to 1,200 rows served
/// predictions of `5·10¹²` and `5·10⁸` against means under 1 (the build
/// before served them so). The gap here comes on the first row from the
/// 100th that finds a check tried and the refit pending. Started again with its refit armed, the target
/// is, from the row after the gap's, a new model fed the rows from the
/// gap's row on, to the bit.
#[test]
fn a_pending_refit_reads_the_line() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Gamma, GlmLink::Log),
        (GlmFamily::Binomial, GlmLink::Logit),
    ] {
        for seed in 0..4 {
            let c = spec(family, link, true);
            let rows = stream(&c, 700, 20 + seed);
            let what = format!("{family:?} {seed}");
            let mut m = Glm::new(c.clone()).unwrap();
            // The gap comes on the first row from the 100th that finds a
            // check tried and the refit still pending.
            let mut cut = None;
            for (i, (x, y)) in rows.iter().enumerate() {
                let r = &m.refit[0];
                if i >= 100 && !r.done && r.tried > 0 {
                    cut = Some(i);
                    break;
                }
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            let cut = cut.unwrap_or_else(|| panic!("{what}: no pending check"));
            let (x0, y0) = &rows[cut];
            let d = 1.0 + 20.0 * H;
            m.step(x0, &[Some(*y0)], d, 1.0);
            assert_eq!(m.restarts(), 1, "{what}");
            let s = m.refit_status()[0];
            assert_eq!((s.done, s.learned), (false, 1), "{what}");
            let mut fresh = Glm::new(c.clone()).unwrap();
            fresh.step(x0, &[Some(*y0)], d, 1.0);
            for (i, (x, y)) in rows[cut + 1..].iter().enumerate() {
                assert_eq!(
                    bits(&mut m, x, *y, 1.0),
                    bits(&mut fresh, x, *y, 1.0),
                    "{what}, row {i} after the gap's"
                );
            }
            assert_eq!(m.restarts(), 1, "{what}");
        }
    }
}

/// **The hysteresis holds the start.** A target started again has tried no
/// check, so the line is not read again before its rows reach the first:
/// on a dense stream from its first row no target starts again, at a
/// half-life of 200 rows and at half-lives down to 1.1 rows, where the
/// decayed count of rows in steady state, `1 / (1 − λ)`, keeps `λ W` above
/// one row; nor where a Poisson target's events are rare (a mean of 0.02,
/// one row of 16 events enough to identify a level), nor where a target
/// comes one row in 20.
#[test]
fn the_hysteresis_holds_the_start() {
    for half in [200.0, 3.0, 1.5, 1.1] {
        for (family, link) in CASES {
            let mut c = spec(family, link, true);
            c.decay = Decay::Halflife(half);
            let rows = stream(&c, 2000, 31);
            let mut m = Glm::new(c).unwrap();
            for (x, y) in &rows {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert_eq!(m.restarts(), 0, "{family:?} {link:?} at {half}");
        }
    }
    let c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    let mut s = 0x0870_u64;
    let mut m = Glm::new(c.clone()).unwrap();
    for _ in 0..3000 {
        let x = [normal(&mut s), normal(&mut s), normal(&mut s)];
        let y = poisson_draw(&mut s, 0.02 * (0.3 * x[0]).exp());
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.restarts(), 0, "rare events");
    let mut two = c;
    two.n_targets = 2;
    let rows = stream(&spec(GlmFamily::Poisson, GlmLink::Log, true), 3000, 32);
    let mut m = Glm::new(two).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        let sparse = (i % 20 == 0).then_some(*y);
        m.step(x, &[Some(*y), sparse], 1.0, 1.0);
    }
    assert_eq!(m.restarts(), 0, "a target one row in 20");
}

/// **PLAN 873: `rescale` scales only the rows' share `Λ`.**
///
/// After a committed refit has aged by 10 half-lives under decay, a mid-size
/// gap of 4 to 8 half-lives (below the restart line) leaves `λ G` small while
/// `(G + P) β` holds mostly `(1 − λ) P β` decay pulls. Without `Λ`
/// (`work.full_rescale = true`), a drop in feature spread (`P' < P`) makes
/// `rescale` read those pulls as rows and blow slopes outward by `0.2..1.0+`;
/// scaling by `Λ` reduces the post-gap rescale slope excursion to near zero
/// (`< 1e-2`), while keeping `rescale` full strength (`Λ ≈ 1`) right after
/// commit when an early small feature spread jumps upward.
#[test]
fn rows_share_eliminates_mid_gap_slope_excursions() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Binomial, GlmLink::Logit),
        (GlmFamily::Gamma, GlmLink::Log),
    ] {
        for standardize in [Some(true), None] {
            let mut c = spec(family, link, true);
            c.standardize = standardize;
            let rows = stream(&c, 3500, 73);
            let mut m = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows[..3000] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert!(m.refit_status()[0].done, "{family:?} {standardize:?}");
            assert!(
                m.rows_share_of(0) < 0.05,
                "{family:?} {standardize:?}: Λ should have decayed after commit, got {}",
                m.rows_share_of(0)
            );
            for gap_hl in [4.0, 6.0, 8.0] {
                let d_gap = 1.0 + gap_hl * H;
                let lam = c.decay.factor(d_gap);
                // Test both a row at the feature mean (`P' < P`, shrinking
                // spreads) and a wide row (`P' > P`, growing spreads).
                let mut worst_old = 0.0_f64;
                let mut worst_new = 0.0_f64;
                for x_probe in [[0.0, 1.0, -0.5], [5.0, 11.0, 2.0]] {
                    let measure_excursion = |full_rescale: bool| -> f64 {
                        let mut e = m.clone();
                        e.work.full_rescale = full_rescale;
                        let before = e.beta[0].clone();
                        e.gram[0].iter_mut().for_each(|v| *v *= lam);
                        e.decay_rows_share(0, lam);
                        e.ensure_work();
                        e.learn_scales(0, &x_probe, lam, 1.0, None);
                        e.rescale(0);
                        before[1..]
                            .iter()
                            .zip(&e.beta[0][1..])
                            .map(|(a, b)| (b - a).abs())
                            .fold(0.0_f64, f64::max)
                    };
                    let old_exc = measure_excursion(true);
                    let new_exc = measure_excursion(false);
                    assert!(
                        new_exc < 1e-3 && new_exc < 0.05 * old_exc,
                        "{family:?} {standardize:?} gap={gap_hl} x={x_probe:?}: Λ excursion {new_exc} vs old {old_exc}"
                    );
                    worst_old = worst_old.max(old_exc);
                    worst_new = worst_new.max(new_exc);
                }
                if gap_hl >= 6.0 {
                    assert!(
                        worst_old > 0.1,
                        "{family:?} {standardize:?} gap={gap_hl}: expected large old excursion (>0.1), got {worst_old}"
                    );
                }
                assert!(
                    worst_new < 1e-3,
                    "{family:?} {standardize:?} gap={gap_hl}: expected near-zero Λ excursion, got {worst_new}"
                );
            }
        }
    }
}

/// **PLAN 873 invariants:**
/// 1. Without decay (`half_life = inf`), `rows_share` stays empty (`1.0`) and
///    predictions/state are bit-identical to `full_rescale = true`.
/// 2. Curvature rescaling (`curv` on Poisson log) scales `G` and does NOT
///    scale `rows_share`.
/// 3. A zero-weight row with `d_clock = 0` (Hard Rule 9) leaves `rows_share`
///    bit-identical.
/// 4. Loading a state saved before `rows_share` existed defaults `rows_share`
///    to `1.0` and decays cleanly from load.
/// 5. `Glm::restore` refuses out-of-range or wrongly shaped `rows_share`.
#[test]
fn rows_share_invariants_and_old_state_default() {
    // 1. Undecayed: empty `rows_share` and bit-exact to `full_rescale = true`.
    let mut undec = spec(GlmFamily::Poisson, GlmLink::Log, true);
    undec.decay = Decay::Halflife(f64::INFINITY);
    let rows = stream(&undec, 300, 81);
    let mut a = Glm::new(undec.clone()).unwrap();
    let mut b = Glm::new(undec).unwrap();
    b.work.full_rescale = true;
    for (i, (x, y)) in rows.iter().enumerate() {
        let pa = a.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let pb = b.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        assert_eq!(pa.to_bits(), pb.to_bits(), "undecayed row {i}");
    }
    assert!(a.rows_share.is_empty(), "undecayed writes no rows_share");
    assert_eq!(a.rows_share_of(0), 1.0);

    // 2 & 3. Decayed Poisson log (curvature rescaling active): `rows_share`
    // tracks pure `lam^t` since commit and is untouched by a zero-weight
    // `d_clock = 0` row.
    let mut dec = spec(GlmFamily::Poisson, GlmLink::Log, true);
    dec.adaptive_refit = false;
    dec.refit_rows = 80;
    let lam = dec.decay.factor(1.0);
    let rows = stream(&dec, 200, 82);
    let mut m = Glm::new(dec.clone()).unwrap();
    let mut commit_row = None;
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if commit_row.is_none() && m.refit_status()[0].done {
            commit_row = Some(i);
            assert_eq!(
                m.rows_share_of(0),
                1.0,
                "commit resets rows_share to 1.0 at row {i}"
            );
            break;
        }
    }
    let commit_row = commit_row.expect("refit commits");
    let extra = 25usize;
    for (x, y) in &rows[commit_row + 1..commit_row + 1 + extra] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let want_share = lam.powi(extra as i32);
    assert!(
        (m.rows_share_of(0) - want_share).abs() <= 1e-12,
        "curv must not scale rows_share: got {}, want {want_share}",
        m.rows_share_of(0)
    );
    let before_zero = m.rows_share_of(0).to_bits();
    m.step(&rows[0].0, &[Some(99.0)], 0.0, 0.0);
    assert_eq!(
        m.rows_share_of(0).to_bits(),
        before_zero,
        "zero-weight d_clock=0 row leaves rows_share untouched"
    );

    // 4. Stripping `rows_share` (simulating a v61..v75 state) defaults to 1.0
    // on restore and decays cleanly on subsequent rows.
    let mut val = serde_json::to_value(m.state()).unwrap();
    let glm_obj = val["model"]["Glm"].as_object_mut().unwrap();
    assert!(glm_obj.remove("rows_share").is_some());
    let old_state: State = serde_json::from_value(val).unwrap();
    let mut loaded = Glm::restore(&old_state).unwrap();
    assert!(loaded.rows_share.is_empty());
    assert_eq!(loaded.rows_share_of(0), 1.0);
    let (x, y) = &rows[commit_row + 1 + extra];
    loaded.step(x, &[Some(*y)], 1.0, 1.0);
    assert!((loaded.rows_share_of(0) - lam).abs() <= 1e-15);

    // 5. Out-of-range and wrongly shaped `rows_share` are refused by restore.
    for bad in [vec![-0.1], vec![1.01], vec![f64::NAN], vec![0.5, 0.5]] {
        let mut s = m.state();
        if let ModelState::Glm(ref mut g) = s.model {
            g.rows_share = bad.clone();
        }
        assert!(
            Glm::restore(&s).is_err(),
            "restore must refuse bad rows_share {bad:?}"
        );
    }
    // Non-empty `rows_share` on a link that never calls `rescale` is refused.
    let inv = GlmCfg {
        family: GlmFamily::Gamma,
        link: GlmLink::Inverse,
        ..dec
    };
    let g_inv = Glm::new(inv).unwrap();
    let mut s = g_inv.state();
    if let ModelState::Glm(ref mut g) = s.model {
        g.rows_share = vec![0.5];
    }
    assert!(Glm::restore(&s).is_err());
}

/// **PLAN 874 (sibling `half_lives` check):** under a returned reservation
/// (`set_refit_returned(true)`), a restarted target whose own targets are all
/// done still rearms its refit while `set_sibling_refit_pending(true)` says a
/// sibling `half_life` in the same group holds the group's reservation, and
/// gives up (`over_budget = true`) once `set_sibling_refit_pending(false)`.
#[test]
fn sibling_refit_pending_allows_rearm_under_returned_reservation() {
    let c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    let rows = stream(&c, 3100, 74);
    for sibling_pending in [true, false] {
        let mut m = Glm::new(c.clone()).unwrap();
        m.set_refit_returned(true);
        for (x, y) in &rows[..3000] {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert!(m.refit_status()[0].done);
        m.set_sibling_refit_pending(sibling_pending);
        let (x, y) = &rows[3000];
        m.step(x, &[Some(*y)], 1.0 + 20.0 * H, 1.0);
        assert_eq!(m.restarts(), 1);
        let st = m.refit_status()[0];
        assert_eq!(
            !st.done, sibling_pending,
            "sibling_pending={sibling_pending}: refit armed"
        );
        assert_eq!(
            st.over_budget, !sibling_pending,
            "sibling_pending={sibling_pending}: over_budget"
        );
    }
}
