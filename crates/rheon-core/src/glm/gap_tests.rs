//! A history of less than one row (the module docs; PLAN 915): after a long
//! gap or a long stretch of null targets a target goes on from its fit, its
//! features' scales held to a memory of one row at the least.
//!
//! The tests that a target serves again were run with the floor switched
//! off (`work.no_floor`) and with the re-solve taken whole
//! (`work.full_rescale`), the recursion of 2.2.0: carried so across 20 or
//! more half-lives a fit latched, every later row withheld and a coefficient
//! in the thousands ([`carried_with_no_floor_the_binomial_latches`]).

use super::prox_tests::{gamma_draw, lcg, normal, poisson_draw, tweedie_draw};
use super::*;
use crate::oracle;

const H: f64 = 200.0;
const NF: usize = 3;
/// The negative binomial's `α`.
const ALPHA: f64 = 0.5;
/// The Tweedie's power.
const POWER: f64 = 1.5;

/// Each family and link whose fit the gap latched: the log link's families
/// and the binomial's three links.
const CASES: [(GlmFamily, GlmLink); 7] = [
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
fn spec(family: GlmFamily, link: GlmLink, standardize: bool) -> GlmCfg {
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
fn stream_at(c: &GlmCfg, level: f64, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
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
fn decayed_batch(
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
fn gap_in_se(b: &[f64], want: &[f64], se: &[f64]) -> f64 {
    b.iter()
        .zip(want)
        .zip(se)
        .map(|((a, w), s)| (a - w).abs() / s)
        .fold(0.0, f64::max)
}

/// One stream through one gap: what the rows after it did, and where the
/// fit ended against the decayed batch fit, in its standard errors.
fn one(c: &GlmCfg, seed: u64, gap: f64) -> (After, f64) {
    let rows = stream(c, 6000, seed);
    let mut m = Glm::new(c.clone()).unwrap();
    let after = through_gap(&mut m, &rows, 3000, gap);
    let (want, se) = decayed_batch(c, &rows, 3000, gap);
    (after, gap_in_se(&m.coefficients()[0], &want, &se))
}

fn holds(c: &GlmCfg, gap: f64, seed: u64) {
    let (after, off) = one(c, seed, gap);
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
}

/// Under the default spec, each family and link the gap latched, half-life
/// 200, the refit run over 3,000 rows, one step of 20 and of 50 half-lives,
/// then 3,000 rows: every coefficient finite and under 50 at every row after
/// the gap, at least 95% of the last 1,000 rows served, the fit at the end
/// within a standard error of the decayed batch fit of every row.
///
/// This guards the outcome, whichever part of the recursion secures it, and
/// not the floor on the scales: it passes with the floor off, since the
/// re-solve by the rows' share and the row's proximal root already stop these
/// streams from latching. What the floor alone holds is in
/// [`no_row_after_a_gap_is_served_far_off`] and
/// [`the_scales_memory_is_one_row_at_the_least`].
#[test]
fn every_family_serves_again_after_a_gap() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for gap in [20.0, 50.0] {
            holds(&c, gap, 1);
        }
    }
}

/// As above at gaps of 10, 15, 20, 30, 50, 200 and 1,200 half-lives (at the
/// last the decay is exactly 0), over three seeds.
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

/// The recursion of 2.2.0 across the gap, the scales' memory with no floor
/// and the re-solve taken whole: the latch the tests above hold against, so
/// they are known to read it. The binomial at 50 half-lives under the
/// default spec.
#[test]
fn carried_with_no_floor_the_binomial_latches() {
    let c = spec(GlmFamily::Binomial, GlmLink::Logit, true);
    let rows = stream(&c, 6000, 1);
    let mut m = Glm::new(c).unwrap();
    m.work.no_floor = true;
    m.work.full_rescale = true;
    let after = through_gap(&mut m, &rows, 3000, 50.0);
    assert!(
        after.served < 0.5 || after.worst > 1e3,
        "served {}, |coef| {}",
        after.served,
        after.worst
    );
}

/// The farthest a served row's `η` lies from the truth's over the 299 rows
/// after a gap of `gap` half-lives, over 12 streams of 1,000 rows before it.
fn farthest(c: &GlmCfg, gap: f64, floor: bool) -> f64 {
    let mut far = 0.0_f64;
    for seed in 100..112 {
        let mut m = Glm::new(c.clone()).unwrap();
        m.work.no_floor = !floor;
        for (i, (x, y)) in stream(c, 1300, seed).iter().enumerate() {
            let d = if i == 1000 { 1.0 + gap * H } else { 1.0 };
            let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
            if i > 1000 && p.is_finite() {
                let eta = match c.link {
                    GlmLink::Logit => (p / (1.0 - p)).ln(),
                    _ => p.ln(),
                };
                let truth = -0.2 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[2];
                far = far.max((eta - truth).abs());
            }
        }
    }
    far
}

/// **No row after a gap is served far off.** With the floor no served row is
/// more than 4 off in `η` after 20 or 50 half-lives, the scales about the
/// means or, with no intercept, about 0 (measured: at most 3.6). Without it
/// the slopes, all but unpenalized, run before the rows after the gap hold
/// them: at 50 half-lives served rows were 7 to 33 off under the binomial,
/// the Poisson and the Tweedie, and the Gamma's with an intercept 7.
#[test]
fn no_row_after_a_gap_is_served_far_off() {
    for (family, link) in CASES {
        if !matches!(link, GlmLink::Log | GlmLink::Logit) {
            continue;
        }
        for intercept in [true, false] {
            let mut c = spec(family, link, true);
            c.fit_intercept = intercept;
            let what = format!("{family:?}, intercept {intercept}");
            for gap in [20.0, 50.0] {
                let far = farthest(&c, gap, true);
                assert!(far < 4.0, "{what}, {gap}: a served row {far} off");
            }
            let runs = match family {
                GlmFamily::Binomial | GlmFamily::Poisson | GlmFamily::Tweedie => true,
                GlmFamily::Gamma => intercept,
                GlmFamily::NegativeBinomial => false,
            };
            let far = farthest(&c, 50.0, false);
            assert!(!runs || far > 6.0, "{what}: {far} with no floor");
        }
    }
}

/// The largest coefficient, infinite where one is not finite.
fn worst(m: &Glm) -> f64 {
    m.coefficients()[0]
        .iter()
        .map(|v| {
            if v.is_finite() {
                v.abs()
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

/// The first row after the gap a surprise where the held fit is confident:
/// along the fit's own slopes to `η` = 12, target 0. With the penalty in
/// scaled units and in raw ones, where the scales are not read and the
/// binomial's exact step alone holds it: with the step unguarded the raw
/// units' streams latched, 8 of 8.
#[test]
fn a_surprising_first_row_after_a_gap_does_not_latch() {
    for standardize in [true, false] {
        let c = spec(GlmFamily::Binomial, GlmLink::Logit, standardize);
        for gap in [20.0, 50.0] {
            for seed in 0..4u64 {
                for held in [true, false] {
                    let rows = stream(&c, 5000, seed);
                    let mut m = Glm::new(c.clone()).unwrap();
                    m.work.unguarded = !held;
                    m.work.no_floor = !held;
                    m.work.full_rescale = !held;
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
                    let (mut top, mut served) = (0.0_f64, 0usize);
                    for (i, (x, y)) in rows[3001..].iter().enumerate() {
                        let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                        top = top.max(worst(&m));
                        served += usize::from(i + 1000 >= 1999 && p.is_finite());
                    }
                    let what = format!("standardize {standardize}, gap {gap}, seed {seed}");
                    if held {
                        assert!(top < 50.0, "{what}: |coef| {top}");
                        assert!(served >= 950, "{what}: served {served} of 1,000");
                    } else {
                        assert!(
                            top > 1e3 || served < 500,
                            "{what}: carried, |coef| {top}, served {served}"
                        );
                    }
                }
            }
        }
    }
}

/// No gap: the target null for 50 half-lives on the row clock, every row of
/// the stretch a step of 1 that decays the target's weight and its scales'
/// and teaches it nothing. A `gap_cap` bounds one step, not a stretch.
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
        let (mut top, mut served) = (0.0_f64, 0usize);
        for (i, (x, y)) in rows[3000..].iter().enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            top = top.max(worst(&m));
            served += usize::from(i >= 2000 && p.is_finite());
        }
        assert!(top < 50.0, "seed {seed}: |coef| {top}");
        assert!(served >= 950, "seed {seed}: served {served} of 1,000");
    }
}

/// The bits a row leaves: its prediction and the coefficients after it.
fn bits(m: &mut Glm, x: &[f64], y: f64, d: f64) -> (u64, Vec<u64>) {
    let p = m.step(x, &[Some(y)], d, 1.0).pred[0].to_bits();
    (p, m.coefficients()[0].iter().map(|v| v.to_bits()).collect())
}

/// Every number the model holds, to the bit.
fn saved(m: &Glm) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// The scales after a row of weight `w` at `x`, their history entering at
/// the weight `held`: the weighted mean and the weighted variance of the two
/// (about 0 with no means kept), from their definitions.
fn pooled(c: &GlmCfg, before: &Glm, x: &[f64], held: f64, w: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let total = held + w;
    let (mut mean, mut square) = (Vec::new(), Vec::new());
    for (i, &v) in x.iter().enumerate() {
        let s = before.x_square[i];
        if c.keeps_means() {
            let m = before.x_mean[i];
            let to = (held * m + w * v) / total;
            mean.push(to);
            square.push((held * (s + (m - to).powi(2)) + w * (v - to).powi(2)) / total);
        } else {
            square.push((held * s + w * v * v) / total);
        }
    }
    (total, mean, square)
}

/// **The scales' recursion on both sides of each threshold.** A row's
/// history enters the scales at the row's own weight where, aged to the row,
/// it weighs less than the row and less than one of the target's rows, and
/// at its aged weight otherwise, there to the bit what the recursion without
/// the floor leaves. Histories of 400 rows of weight 1, and of weight 3; the
/// scales about their means, and as mean squares with no intercept.
#[test]
fn the_scales_memory_is_one_row_at_the_least() {
    for intercept in [true, false] {
        for unit in [1.0, 3.0] {
            let mut c = spec(GlmFamily::Poisson, GlmLink::Log, true);
            c.fit_intercept = intercept;
            let rows = stream(&c, 401, 7);
            let mut m = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows[..400] {
                m.step(x, &[Some(*y)], 1.0, unit);
            }
            let (x, y) = &rows[400];
            // The history's weight aged to the row, and the row's, in the
            // target's rows, and whether the history is short.
            for (aged, w, short) in [
                (0.999, 1.0, true),
                (1.001, 1.0, false),
                (0.999, 2.0, true),
                (1.001, 2.0, false),
                (0.499, 0.5, true),
                (0.501, 0.5, false),
                (1e-6, 1.0, true),
                (1e-6, 1e-7, false),
            ] {
                let what = format!("intercept {intercept}, unit {unit}: {aged} beside {w}");
                let (aged, w) = (aged * unit, w * unit);
                let d = H * (m.x_weight[0] / aged).log2();
                let lam = c.decay.factor(d);
                assert!((lam * m.x_weight[0] / aged - 1.0).abs() < 1e-9, "{what}");
                let held = if short { w } else { lam * m.x_weight[0] };
                let (weight, mean, square) = pooled(&c, &m, x, held, w);
                let (mut a, mut b) = (m.clone(), m.clone());
                b.work.no_floor = true;
                a.step(x, &[Some(*y)], d, w);
                b.step(x, &[Some(*y)], d, w);
                let near = |g: f64, w: f64| (g - w).abs() <= 1e-12 * w.abs().max(1e-3);
                assert!(near(a.x_weight[0], weight), "{what}: {}", a.x_weight[0]);
                for i in 0..NF {
                    assert!(near(a.x_square[i], square[i]), "{what}: spread {i}");
                    if intercept {
                        assert!(near(a.x_mean[i], mean[i]), "{what}: mean {i}");
                    }
                }
                assert_eq!(saved(&a) != saved(&b), short, "{what}");
            }
        }
    }
}

/// A decay of exactly 0, by a gap past the doubles and by a stretch of null
/// targets: the history enters at the row's weight, `f = 1/2`.
#[test]
fn a_history_aged_to_nothing_enters_as_one_row() {
    let c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    assert_eq!(c.decay.factor(1200.0 * H), 0.0);
    let rows = stream(&c, 401, 8);
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y) in &rows[..400] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let (x, y) = &rows[400];
    for nulls in [false, true] {
        let mut a = m.clone();
        if nulls {
            a.step(x, &[None], 1200.0 * H, 1.0);
            assert_eq!(a.x_weight[0], 0.0);
        }
        let (_, mean, square) = pooled(&c, &a, x, 1.0, 1.0);
        a.step(x, &[Some(*y)], if nulls { 1.0 } else { 1200.0 * H }, 1.0);
        assert_eq!(a.x_weight[0], 2.0, "nulls {nulls}");
        for i in 0..NF {
            assert!((a.x_mean[i] - mean[i]).abs() < 1e-12, "nulls {nulls}");
            assert!((a.x_square[i] - square[i]).abs() < 1e-12, "nulls {nulls}");
        }
        assert!(worst(&a) < 50.0, "nulls {nulls}");
    }
}

/// The start of a stream is as it was: about a mean the first row finds no
/// spread, nor does the second, whose history is one row aged a step, so
/// neither is averaged with the zeros the state starts at. A first row
/// alone before a long gap has no spread to hold up. Where the scales are
/// mean squares the second row of a decayed stream finds one, and its
/// history enters whole.
#[test]
fn a_history_with_no_spread_is_not_held_up() {
    for intercept in [true, false] {
        for gap in [1.0, 30.0 * H] {
            let mut c = spec(GlmFamily::Poisson, GlmLink::Log, true);
            c.fit_intercept = intercept;
            let rows = stream(&c, 2, 9);
            let mut m = Glm::new(c.clone()).unwrap();
            m.step(&rows[0].0, &[Some(rows[0].1)], 1.0, 1.0);
            assert_eq!(m.x_weight[0], 1.0);
            for (i, &v) in rows[0].0.iter().enumerate() {
                let (mean, square) = if intercept { (v, 0.0) } else { (0.0, v * v) };
                assert_eq!(m.x_square[i], square);
                assert!(!intercept || m.x_mean[i] == mean);
            }
            m.step(&rows[1].0, &[Some(rows[1].1)], gap, 1.0);
            let want = if intercept {
                c.decay.factor(gap) + 1.0
            } else {
                2.0
            };
            assert_eq!(m.x_weight[0], want, "intercept {intercept}, gap {gap}");
        }
    }
}

/// The levels a family's streams are drawn at: near 1, where most of this
/// file's are, and small and large. Under the log link a count of 17 or more
/// identifies a Poisson level by itself, which a mean near 1 never draws.
fn levels(family: GlmFamily) -> &'static [f64] {
    match family {
        GlmFamily::Binomial => &[-0.2, -2.0, 2.0],
        _ => &[-0.2, -2.0, 4.0, 8.0],
    }
}

/// How the first rows are fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Start {
    /// The default adaptive refit.
    Refit,
    /// `refit_rows=0`.
    NoRefit,
    /// The refit given up before it begins, as a group past `refit_budget`.
    GivenUp,
}

const STARTS: [Start; 3] = [Start::Refit, Start::NoRefit, Start::GivenUp];

fn model(c: &GlmCfg, start: Start) -> Glm {
    let mut c = c.clone();
    if start == Start::NoRefit {
        c.adaptive_refit = false;
        c.refit_rows = 0;
    }
    let mut m = Glm::new(c).unwrap();
    if start == Start::GivenUp {
        m.refit_give_up();
    }
    m
}

fn poisson(half: f64) -> GlmCfg {
    let mut c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    c.decay = Decay::Halflife(half);
    c
}

/// The probit's mean at an intercept of −2 is about 0.02: at a half-life of
/// 200 rows its few events leave rows past `max_se`, which the gate
/// withholds.
fn rare(link: GlmLink, level: f64) -> bool {
    link == GlmLink::Probit && level == -2.0
}

/// A stream with no gap never meets the floor: at half-lives of 200 and 1.5
/// rows every family, at small and large levels, with the refit, without one
/// and with it given up, is the recursion without the floor to the bit. (The
/// third row's history, `λ + λ²`, weighs one row or more at half-lives of
/// 1.44 rows and up.)
#[test]
fn a_stream_with_no_gap_never_meets_the_floor() {
    for half in [H, 1.5] {
        for (family, link) in CASES {
            let mut c = spec(family, link, true);
            c.decay = Decay::Halflife(half);
            for &level in levels(family) {
                let rows = stream_at(&c, level, 800, 9);
                for start in STARTS {
                    let (mut a, mut b) = (model(&c, start), model(&c, start));
                    b.work.no_floor = true;
                    for (i, (x, y)) in rows.iter().enumerate() {
                        assert_eq!(
                            bits(&mut a, x, *y, 1.0),
                            bits(&mut b, x, *y, 1.0),
                            "{family:?} {link:?} at {level}, {half}, {start:?}, row {i}"
                        );
                    }
                }
            }
        }
    }
}

/// **Each clause alone would misread a history.** A state whose weights' own
/// size reads 1 beside weights of `10⁻⁴`, as one saved before the size was
/// kept loads, holds about 290 rows that weigh less than 1; and a row 10,000
/// times the others weighs more than 290 of them. Neither is short: the row
/// after leaves what the recursion without the floor does, to the bit. A gap
/// past the line still meets the floor in the weights' own units.
#[test]
fn a_light_history_and_a_heavy_row_are_not_short() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Binomial, GlmLink::Logit),
        (GlmFamily::Gamma, GlmLink::Log),
    ] {
        let c = spec(family, link, true);
        let rows = stream(&c, 3001, 13);
        let (x, y) = &rows[3000];
        for (unit, strip, w) in [(1e-4, true, 1e-4), (1.0, false, 1e4)] {
            let mut m = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows[..3000] {
                m.step(x, &[Some(*y)], 1.0, unit);
            }
            assert!(m.refit_status()[0].done, "{family:?}");
            if strip {
                m.own_size = Vec::new();
            }
            let held = m.x_weight[0];
            assert!(held < 1.0 || held < w, "{family:?}: {held} beside {w}");
            let mut b = m.clone();
            b.work.no_floor = true;
            let mut gap = m.clone();
            m.step(x, &[Some(*y)], 1.0, w);
            b.step(x, &[Some(*y)], 1.0, w);
            assert_eq!(saved(&m), saved(&b), "{family:?}, {unit}");
            gap.step(x, &[Some(*y)], 1.0 + 20.0 * H, w);
            assert_eq!(gap.x_weight[0], 2.0 * w, "{family:?}, {unit}");
        }
    }
}

/// **A refit pending at the gap.** A pending refit installs each check's fit
/// and serves it, and steps it with the penalty's re-solve, which the
/// start's cap of 1 does not hold: across a gap of 20 half-lives 2.2.0's
/// Poisson and Gamma streams of 100 to 1,200 rows served
/// predictions of `5·10¹²` and `5·10⁸` against means under 1. The gap comes
/// on the first row from the 100th that finds a check tried and the refit
/// pending. No served row is more than 4 off in `η`, and the refit goes on
/// with the rows it holds.
#[test]
fn a_refit_pending_at_the_gap_goes_on() {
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
            let learned = m.refit_status()[0].learned;
            let (mut off, mut served) = (0.0_f64, 0usize);
            for (i, (x, y)) in rows[cut..].iter().enumerate() {
                let d = if i == 0 { 1.0 + 20.0 * H } else { 1.0 };
                let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
                if i == 0 {
                    assert_eq!(m.refit_status()[0].learned, learned + 1, "{what}");
                }
                if p.is_finite() {
                    let eta = if family == GlmFamily::Binomial {
                        (p / (1.0 - p)).ln()
                    } else {
                        p.ln()
                    };
                    let truth = -0.2 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[2];
                    off = off.max((eta - truth).abs());
                    served += usize::from(i >= 100);
                }
            }
            assert!(off < 4.0, "{what}: a served row {off} off in eta");
            assert!(
                served * 10 >= (rows.len() - cut - 100) * 9,
                "{what}: {served}"
            );
        }
    }
}

/// Poisson streams of means `e^2` to `e^12` at half-lives of 20 to 1e6
/// rows, with no refit and with it given up: every row from the tenth is
/// served. One count of 17 or more identifies a level by itself, so a rule
/// that read such a target's start as over would find a history of less than
/// one row at its second row.
#[test]
fn a_poisson_of_large_counts_with_no_refit_is_served() {
    for level in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0] {
        for half in [20.0, 200.0, 2000.0, 1e6] {
            let c = poisson(half);
            for start in [Start::NoRefit, Start::GivenUp] {
                let mut m = model(&c, start);
                for (i, (x, y)) in stream_at(&c, level, 600, 4).iter().enumerate() {
                    let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                    assert!(
                        i < 10 || p.is_finite(),
                        "e^{level}, half-life {half}, {start:?}: row {i} withheld"
                    );
                }
            }
        }
    }
}

/// Every family, with and without a refit, at small and large levels: the
/// fit after 3,000 rows at a half-life of 200 is within half a standard
/// error of the decayed maximum-likelihood fit of the same rows (Newton on
/// the oracle's LU; the worst read 0.37), and at least 90% are served.
#[test]
#[ignore = "extended: 7 families at 3 or 4 levels, 3 starts, a batch fit each"]
fn every_start_ends_at_the_decayed_maximum() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for &level in levels(family) {
            let rows = stream_at(&c, level, 3000, 11);
            let (want, se) = decayed_batch(&c, &rows, 0, 0.0);
            for start in STARTS {
                let mut m = model(&c, start);
                let mut served = 0usize;
                for (x, y) in &rows {
                    served += usize::from(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0].is_finite());
                }
                let off = gap_in_se(&m.coefficients()[0], &want, &se);
                let what = format!("{family:?} {link:?} at {level}, {start:?}");
                assert!(off < 0.5, "{what}: {off} standard errors off");
                assert!(
                    served >= 2700 || rare(link, level),
                    "{what}: served {served}"
                );
            }
        }
    }
}

/// With no refit, and with one given up, a history of 1,000 rows and a gap
/// of 20 half-lives, twice: no coefficient runs away, the rows after are
/// served, and the fit ends within a standard error of the decayed batch
/// fit of the rows since the last gap, which are all but the whole weight.
#[test]
fn a_target_with_no_refit_goes_on_after_a_gap() {
    for level in [-0.2, 4.0, 8.0] {
        let c = poisson(H);
        let rows = stream_at(&c, level, 3400, 5);
        for start in [Start::NoRefit, Start::GivenUp] {
            let what = format!("e^{level}, {start:?}");
            let mut m = model(&c, start);
            let mut top = 0.0_f64;
            for (i, (x, y)) in rows.iter().enumerate() {
                let gap = i == 1000 || i == 1400;
                let d = if gap { 1.0 + 20.0 * H } else { 1.0 };
                let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
                top = top.max(worst(&m));
                let since = if i < 1400 {
                    i.wrapping_sub(1000)
                } else {
                    i - 1400
                };
                assert!(i < 1000 || since < 100 || p.is_finite(), "{what}: row {i}");
            }
            assert!(top < 50.0, "{what}: |coef| {top}");
            let (want, se) = decayed_batch(&c, &rows[1400..], 0, 0.0);
            let off = gap_in_se(&m.coefficients()[0], &want, &se);
            assert!(off < 1.0, "{what}: {off} standard errors off");
        }
    }
}

/// At a half-life of 1 to 1.44 rows a regular stream's own history is short of
/// one row once, on its third row, after which the scales hold two rows'
/// weight and a step leaves one or more; at under a row it is short on every
/// row from the third, and the floor holds the scales at the last two rows' or
/// so. At a tenth of a row, where
/// each row stands alone, coefficients reached 1,412 with no floor and 189
/// with it, over four seeds; at half a row and more, 60 either way.
#[test]
fn a_half_life_under_a_row_runs_nothing_away() {
    for half in [1.2, 1.0, 0.9, 0.5, 0.1] {
        for (family, link) in CASES {
            let mut c = spec(family, link, true);
            c.decay = Decay::Halflife(half);
            for &level in levels(family) {
                for start in STARTS {
                    let mut m = model(&c, start);
                    for (i, (x, y)) in stream_at(&c, level, 300, 6).iter().enumerate() {
                        m.step(x, &[Some(*y)], 1.0, 1.0);
                        let top = worst(&m);
                        assert!(
                            top < 200.0,
                            "{family:?} {link:?} at {level}, {half}, {start:?}, row {i}: {top}"
                        );
                    }
                }
            }
        }
    }
}

/// One or two rows, a gap of 20, 50 or 1,200 half-lives, then a stream: no
/// coefficient runs away and the last rows are served.
#[test]
fn a_gap_within_the_start_is_carried() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for &level in levels(family) {
            for start in STARTS {
                for (first, gap) in [(1, 20.0), (1, 50.0), (2, 1200.0)] {
                    let what =
                        format!("{family:?} {link:?} at {level}, {start:?}, {first} rows, {gap}");
                    let rows = stream_at(&c, level, 1500, 12);
                    let mut m = model(&c, start);
                    let (mut top, mut served) = (0.0_f64, 0usize);
                    for (i, (x, y)) in rows.iter().enumerate() {
                        // The second of two first rows at the same stamp.
                        let d = match i {
                            i if i == first => 1.0 + gap * H,
                            1 => 0.0,
                            _ => 1.0,
                        };
                        let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
                        top = top.max(worst(&m));
                        served += usize::from(i >= 1000 && p.is_finite());
                    }
                    assert!(top < 50.0, "{what}: |coef| {top}");
                    assert!(
                        served >= 475 || rare(link, level),
                        "{what}: served {served} of 500"
                    );
                }
            }
        }
    }
}

/// **PLAN 873: `rescale` scales only the rows' share `Λ`.**
///
/// After a committed refit has aged by 10 half-lives under decay, a mid-size
/// gap of 4 to 8 half-lives (one row of weight or more left) leaves `λ G` small while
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
                        e.learn_scales(0, &x_probe, lam, 1.0, e.short_history(0, lam, 1.0), None);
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

/// The families whose dispersion the gate estimates.
const ESTIMATED: [GlmFamily; 2] = [GlmFamily::Gamma, GlmFamily::Tweedie];

/// Target 0's dispersion sums aged by `lam`, with the row `(x, y)` of
/// weight `w` taken whole at the fit before it, in Pearson's two only where
/// `precise`: the module docs' formulas, with the family's own mean, Fisher
/// weight and unit deviance.
fn taken_whole(m: &Glm, x: &[f64], y: f64, lam: f64, w: f64, precise: bool) -> [f64; 4] {
    let fam = m.cfg.family();
    let eta = dot_aug(&m.beta[0], x, true);
    let mu = predicted_mean(&fam, eta).unwrap();
    let info = fam.fisher_weight(eta).unwrap();
    let one_h = 1.0 + info * m.read_bracket(0, x).unwrap();
    let r = y - mu;
    let dev = (log_link_unit_deviance(&fam, y, mu, info) / one_h).max(0.0);
    let r2 = r * r * info / (mu * mu * one_h);
    let k = one_h.recip();
    let mut d = [0.0; 4];
    for (v, held) in d.iter_mut().zip(&m.dispersion) {
        *v = held * lam;
    }
    d[0] += w * k * dev;
    d[1] += w * k;
    if precise {
        d[2] += w * r2;
        d[3] += w;
    }
    d
}

/// Sets target 0's deviance so that the gate's bound at `x` is `at / s²`.
fn place_bound(m: &mut Glm, x: &[f64], at: f64) {
    let s2 = m.read_bracket(0, x).unwrap();
    let (_, nu) = m.dispersion_of(0).unwrap();
    let phi = at / (s2 * upper_bound_factor(nu, m.bound_z));
    m.dispersion[0] = m.dispersion[1] * deviance_at(m.cfg.family, phi);
    let bound = m.dispersion_read(0).unwrap().1;
    assert!((bound * s2 / at - 1.0).abs() < 1e-9, "{bound} at {s2}");
}

fn bits4(d: &[f64]) -> Vec<u64> {
    d.iter().map(|v| v.to_bits()).collect()
}

/// **The Pearson floor after a history of less than one row.** Such a row
/// enters the deviance's sums whole, and Pearson's only where the fit was
/// precise at the curvature aged to it: `φ_U s² ≤ λ/16`, both sides of the
/// cut. A fit precise at the curvature before the gap alone is not. Where
/// the history is one row or more the cut is `1/16` as on every row: over a
/// gap of 4 half-lives, for a history of light weights whose own size reads
/// 1, and beside a row 10,000 times the others.
#[test]
fn a_short_rows_pearson_floor_is_read_at_the_curvature_aged_to_it() {
    let cut = ADAPTIVE_H_CUT;
    let (under, over) = (1.0 - 1e-6, 1.0 + 1e-6);
    for family in ESTIMATED {
        let c = spec(family, GlmLink::Log, true);
        // At a mean of about 50 few Tweedie targets are 0, so its bound is
        // the deviance's.
        let rows = stream_at(&c, 4.0, 1501, 31);
        let (x, _) = &rows[1500];
        let mu = 60.0;
        for (unit, strip, w) in [(1.0, false, 1.0), (1e-4, true, 1e-4), (1.0, false, 1e4)] {
            let mut m = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows[..1500] {
                m.step(x, &[Some(*y)], 1.0, unit);
            }
            assert!(m.refit_status()[0].done, "{family:?}");
            if strip {
                m.own_size = Vec::new();
            }
            for (gap, short) in [(20.0, true), (4.0, false), (0.0, false)] {
                let d = 1.0 + gap * H;
                let lam = c.decay.factor(d);
                // Four half-lives leave 18 rows: a history longer than a
                // row of its own weight, not than one of 10,000 times it.
                let what = format!("{family:?}, {unit}, {w}, gap {gap}");
                assert_eq!(m.short_history(0, lam, w), short, "{what}");
                let aged = if short { lam } else { 1.0 };
                for (at, precise) in [
                    (cut * aged * under, true),
                    (cut * aged * over, false),
                    (cut * under, !short),
                    (cut * (1.0 + lam) / 2.0, !short),
                ] {
                    let mut m = m.clone();
                    place_bound(&mut m, x, at);
                    let want = taken_whole(&m, x, mu, lam, w, precise);
                    let held = m.dispersion.clone();
                    m.step(x, &[Some(mu)], d, w);
                    assert_eq!(bits4(&m.dispersion), bits4(&want), "{what}, at {at}");
                    if !precise {
                        assert_eq!(m.dispersion[2], held[2] * lam, "{what}, at {at}");
                        assert_eq!(m.dispersion[3], held[3] * lam, "{what}, at {at}");
                    }
                }
            }
        }
    }
}

/// A gap that decays the history to 0 leaves no curvature to be precise at:
/// the row enters the deviance's sums whole and Pearson's not at all, also
/// where `φ_U s²` is 0 to the doubles, and nothing is left that is not
/// finite.
#[test]
fn no_fit_is_precise_across_a_gap_that_leaves_nothing() {
    for family in ESTIMATED {
        let c = spec(family, GlmLink::Log, true);
        let rows = stream_at(&c, 4.0, 1200, 32);
        let mut m = Glm::new(c.clone()).unwrap();
        for (x, y) in &rows[..1000] {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        let d = 1.0 + 2000.0 * H;
        assert_eq!(c.decay.factor(d), 0.0);
        for underflows in [false, true] {
            let mut m = m.clone();
            let (x, y) = &rows[1000];
            if underflows {
                m.dispersion[0] = m.dispersion[1] * 1e-322;
                let (_, bound) = m.dispersion_read(0).unwrap();
                assert!(bound > 0.0, "{bound}");
                assert_eq!(bound * m.read_bracket(0, x).unwrap(), 0.0);
            }
            let want = taken_whole(&m, x, *y, 0.0, 1.0, false);
            m.step(x, &[Some(*y)], d, 1.0);
            assert_eq!(bits4(&m.dispersion), bits4(&want), "{family:?}");
            assert_eq!(m.dispersion[2..], [0.0, 0.0], "{family:?}");
            for (x, y) in &rows[1001..] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
                assert!(m.dispersion.iter().all(|v| v.is_finite()), "{family:?}");
                assert!(worst(&m) < 50.0, "{family:?}: {}", worst(&m));
            }
            Glm::restore(&m.state()).unwrap();
        }
    }
}

/// On a stream with no gap no history is short, so every row's sums, and
/// the standard error read from them, are the ones the cut of `1/16` alone
/// leaves, to the bit: half-lives of 2 to 2,000 rows, after the refit and
/// without one.
#[test]
fn an_ordinary_streams_dispersion_is_judged_as_before() {
    for family in ESTIMATED {
        for half in [2.0, 20.0, H, 2000.0] {
            let mut c = spec(family, GlmLink::Log, true);
            c.decay = Decay::Halflife(half);
            let lam = c.decay.factor(1.0);
            let rows = stream(&c, 1500, 33);
            for start in [Start::Refit, Start::NoRefit] {
                let mut m = model(&c, start);
                let (mut taken, mut left) = (0, 0);
                for (i, (x, y)) in rows.iter().enumerate() {
                    let what = format!("{family:?} {half} {start:?}, row {i}");
                    assert!(!m.short_history(0, lam, 1.0), "{what}");
                    let fitted = m.refit.first().is_none_or(|r| r.done)
                        && !m.waits(0)
                        && m.dispersion[1] > 0.0;
                    let want = fitted.then(|| {
                        let bound = m.dispersion_read(0).unwrap().1;
                        let precise = bound * m.read_bracket(0, x).unwrap() <= ADAPTIVE_H_CUT;
                        taken += usize::from(precise);
                        left += usize::from(!precise);
                        taken_whole(&m, x, *y, lam, 1.0, precise)
                    });
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                    if let Some(want) = want {
                        assert_eq!(bits4(&m.dispersion), bits4(&want), "{what}");
                    }
                }
                // Both sides of the cut are met where a fit is kept that long.
                assert!(
                    half < H || start == Start::Refit || (taken > 1000 && left > 20),
                    "{family:?} {half}: {taken} taken, {left} left"
                );
            }
        }
    }
}

/// **A level that rose over a long gap.** The first row after it, scored at
/// the old mean, reads a squared residual of up to `e^20` times the noise's.
/// Carried in the Pearson floor it withheld every row for thousands: over a
/// rise of `e^10` and a gap of 50 half-lives a Gamma served none of its rows
/// 100 to 300. Out of the floor, every stream serves some of them, and the
/// Tweedie, or a Gamma over a rise of `e^5`, nearly all; the served rows are within 1.96 of the standard
/// errors read on 19 in 20.
#[test]
fn after_a_rise_over_a_long_gap_rows_are_served_within_their_errors() {
    for family in ESTIMATED {
        let steep = if family == GlmFamily::Gamma { 1 } else { 190 };
        for (rise, least) in [(5.0, 190), (10.0, steep)] {
            let mut c = spec(family, GlmLink::Log, true);
            c.emit_se_eta = true;
            let (mut n, mut inside) = (0usize, 0usize);
            for seed in 0..8u64 {
                let mut rows = stream(&c, 3000, seed);
                rows.extend(stream_at(&c, -0.2 + rise, 300, seed + 100));
                let mut m = Glm::new(c.clone()).unwrap();
                let mut served = 0;
                for (i, (x, y)) in rows.iter().enumerate() {
                    if i == 3000 {
                        assert!(m.refit_status()[0].done, "{family:?}, {seed}");
                    }
                    let d = if i == 3000 { 1.0 + 50.0 * H } else { 1.0 };
                    let out = m.step(x, &[Some(*y)], d, 1.0);
                    let p = out.pred[0];
                    if i < 3000 || !p.is_finite() {
                        continue;
                    }
                    served += usize::from(i >= 3100);
                    let Some(crate::Extra::Glm { se_eta }) = &out.extra else {
                        panic!("no standard error");
                    };
                    let eta = -0.2 + rise + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[2];
                    n += 1;
                    inside += usize::from((p.ln() - eta).abs() <= 1.96 * se_eta[0]);
                }
                assert!(
                    served >= least,
                    "{family:?} +{rise}, {seed}: {served} of 200"
                );
            }
            assert!(20 * inside >= 19 * n, "{family:?} +{rise}: {inside} of {n}");
        }
    }
}
