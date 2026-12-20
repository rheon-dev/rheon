//! PLAN 584 (review M8): the penalty in the features' units, the intercept
//! left out of it, the adaptive refit's conditions read from the data and
//! the decay, and the exact step under the log link. Each test holds one
//! side of a condition and its other side.

use super::review_tests::batch;
use super::tests::{cfg_of, stream_of};
use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn adaptive(family: GlmFamily, nf: usize) -> GlmCfg {
    GlmCfg {
        adaptive_refit: true,
        ..cfg_of(family, nf, 0)
    }
}

/// M8-1: **a feature's units do not change the fit.** The same Poisson
/// stream with its features multiplied by 0.001 and by 1000: every
/// prediction is the same to rounding, since each slope's penalty is `R`
/// times its feature's mean square and the slope scales inversely. Under
/// the former absolute ridge the small-unit feature's slope was all but
/// held at 0 for tens of thousands of rows.
#[test]
fn m8_1_a_features_units_do_not_change_the_fit() {
    let rows = stream_of(GlmFamily::Poisson, 3, 2000, 5);
    let run = |scale: f64| {
        let mut m = Glm::new(adaptive(GlmFamily::Poisson, 2)).unwrap();
        rows.iter()
            .map(|(x, y)| {
                let xs: Vec<f64> = x.iter().map(|v| v * scale).collect();
                m.step(&xs, &[Some(*y)], 1.0, 1.0).pred[0]
            })
            .collect::<Vec<f64>>()
    };
    let unit = run(1.0);
    for scale in [1e-3, 1e3] {
        let got = run(scale);
        for (i, (a, b)) in got.iter().zip(&unit).enumerate() {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * b.abs(),
                "scale {scale} row {i}: {a} vs {b}"
            );
        }
    }
}

/// M8-2: **the intercept is not penalized.** An intercept-only Poisson
/// stream (its one feature 0 on every row) of mean 0.01: the refit's fit
/// of its rows is `ln ȳ` exactly, the unpenalized maximum, where a penalty
/// on the intercept pulled it toward `η = 0`, a mean of 1 (the review's
/// 1.64 times the rate at 10,000 rows of a rate of 0.1%).
#[test]
fn m8_2_the_intercept_is_not_pulled_toward_zero() {
    let mut s = 11u64;
    let mut buf = Vec::new();
    let (mut n, mut events) = (0.0, 0.0);
    for _ in 0..4000 {
        let y = f64::from(lcg(&mut s) < 0.01);
        buf.extend_from_slice(&[0.0, y, 1.0]);
        n += 1.0;
        events += y;
    }
    let c = cfg_of(GlmFamily::Poisson, 1, 4000);
    let (b, _, converged) = refit_fit(&c, &buf, 1).unwrap();
    assert!(converged);
    let want = (events / n).ln();
    assert!((b[0] - want).abs() < 1e-9, "{} vs {want}", b[0]);
    assert_eq!(b[1], 0.0);
}

/// M8-3: **a check commits only where the data determine the fit.** Both
/// sides at the first check, 16 rows of an intercept (its one feature 0 on
/// every row, so each row's leverage is exactly 1/16): a Bernoulli target
/// that is 0 on all 16 rows determines no rate (the fit sits at the link's
/// clip and its standard error in `η` is enormous), so the check does not
/// commit; a Poisson target of mean 20 does (its `η` known to a quarter of
/// a unit at every row).
#[test]
fn m8_3_sixteen_rows_of_zeros_determine_no_rate() {
    // The first check's leverage rules alone: the replay holds every first
    // check back.
    let mut zeros = Glm::new(adaptive(GlmFamily::Binomial, 1)).unwrap();
    let mut counts = Glm::new(adaptive(GlmFamily::Poisson, 1)).unwrap();
    zeros.work.replay_off = true;
    counts.work.replay_off = true;
    for i in 0..16 {
        let x = [0.0];
        zeros.step(&x, &[Some(0.0)], 1.0, 1.0);
        let y = 18.0 + f64::from(i % 5);
        counts.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let (z, c) = (zeros.refit_status()[0], counts.refit_status()[0]);
    assert_eq!((z.learned, z.done), (16, false), "{z:?}");
    assert_eq!(zeros.refit[0].tried, 16);
    assert_eq!((c.learned, c.done), (16, true), "{c:?}");
}

/// M8-3: **a rare-event stream is fitted to its own rate.** Bernoulli at
/// a rate of 0.2%, an intercept and one feature of no effect, 20,000 rows,
/// four seeds: the default model's final intercept is within one standard
/// error (`1/√(n μ)`) of the batch fit of every row, where committing at
/// the first check left it several standard errors off for good.
#[test]
#[ignore = "extended: a statistical test, 4 seeds of 20,000 rows"]
fn m8_3_a_rare_event_stream_is_fitted_to_its_own_rate() {
    for seed in 1..=4u64 {
        let mut s = seed * 7919;
        let mut m = Glm::new(adaptive(GlmFamily::Binomial, 1)).unwrap();
        let mut buf = Vec::new();
        let mut events = 0.0;
        let n = 20_000;
        for _ in 0..n {
            let x = lcg(&mut s) - 0.5;
            let y = f64::from(lcg(&mut s) < 0.002);
            events += y;
            m.step(&[x], &[Some(y)], 1.0, 1.0);
            buf.extend_from_slice(&[x, y, 1.0]);
        }
        let c = cfg_of(GlmFamily::Binomial, 1, n);
        let want = batch(&c, &buf, &[(events / f64::from(n)).ln(), 0.0]);
        let se = 1.0 / events.sqrt();
        let got = m.beta[0][0];
        assert!(
            (got - want[0]).abs() <= se,
            "seed {seed}: {got} vs {} ({} events, SE {se})",
            want[0],
            events
        );
        assert!(m.refit_status()[0].done);
    }
}

/// M8-3: **a check that does not commit installs its fit where its rows'
/// bulk determines it.** An intercept (its one feature 0 on every row) and
/// Poisson counts of mean 0.15: at the 64-row check each row's leverage is
/// 1/64, so the bulk is every row, but the rate is not yet known to a
/// quarter of a unit, so it does not commit; the model's coefficients are
/// then the refit of its buffer's rows, not the capped recursion's. (A fit
/// a few rows hold is not installed: `test_second_opinion_glm.py`'s seed 96
/// at `p = 3`.)
#[test]
fn m8_3_a_check_that_does_not_commit_installs_its_fit() {
    let mut s = 9u64;
    let mut m = Glm::new(adaptive(GlmFamily::Poisson, 1)).unwrap();
    for _ in 0..64 {
        let y = f64::from(lcg(&mut s) < 0.15);
        m.step(&[0.0], &[Some(y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert_eq!((st.learned, st.done), (64, false), "{st:?}");
    let (b, _, converged) = refit_fit(&m.cfg, &m.refit[0].rows, 1).unwrap();
    assert!(converged);
    assert_eq!(m.beta[0], b);
}

/// M8-4: **the plateau is read from the decay, not from the weights.** A
/// stream whose leverage never settles: one feature 0 on every row but
/// every eighth, where it is 30, so an eighth of the rows sit above half
/// the cut and neither leverage rule passes. Under heavy-tailed weights
/// (lognormal, log-spread 2) and no decay the buffer has not committed at
/// 1,024 rows, and the share its rows keep stays 1; under a half-life of 5
/// rows it commits by the 64-row check, the rows of the 32-row check
/// having kept `2^(−32/5)` of their weight.
#[test]
fn m8_4_the_plateau_is_the_decays_alone() {
    let stream = |s: &mut u64, i: usize| {
        let x = if i % 8 == 7 { 30.0 } else { 0.0 };
        let y = (-(lcg(s).ln())) * 2.0;
        (x, y)
    };
    let mut s = 21u64;
    let mut m = Glm::new(adaptive(GlmFamily::Gamma, 1)).unwrap();
    for i in 0..1024 {
        let (x, y) = stream(&mut s, i);
        let (u, v) = (lcg(&mut s), lcg(&mut s));
        let z = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
        m.step(&[x], &[Some(y)], 1.0, (2.0 * z).exp());
        assert_eq!(m.refit[0].kept, 1.0);
    }
    assert!(!m.refit_status()[0].done, "{:?}", m.refit_status()[0]);
    let mut s = 21u64;
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(5.0),
        ..adaptive(GlmFamily::Gamma, 1)
    })
    .unwrap();
    let mut at = None;
    for i in 0..200 {
        let (x, y) = stream(&mut s, i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        if at.is_none() && m.refit_status()[0].done {
            at = Some(i + 1);
        }
    }
    let at = at.expect("the plateau commits");
    assert!(at <= 64, "{at}");
}

/// A stream whose leverage does not settle (M8-4's: the feature 30 on every
/// eighth row and 0 on the rest), through the check at 256 learned rows,
/// row `i` a clock step of `d(i)`; the check's record.
fn check_at_256(half: f64, d: impl Fn(usize) -> f64, seed: u64) -> (Check, bool) {
    let mut s = seed;
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(half),
        ..adaptive(GlmFamily::Gamma, 1)
    })
    .unwrap();
    // The plateau's rule alone: these streams' recursion is not what the
    // tests read.
    m.work.replay_off = true;
    for i in 0..256 {
        let x = if i % 8 == 7 { 30.0 } else { 0.0 };
        let y = (-(lcg(&mut s).ln())) * 2.0;
        m.step(&[x], &[Some(y)], d(i), 1.0);
        assert!(!m.refit[0].done || i == 255, "seed {seed}: done at {i}");
    }
    let k = *m.work.checks.last().unwrap();
    assert_eq!(k.rows, 256, "seed {seed}: {:?}", m.work.checks);
    (k, m.refit[0].done)
}

/// **A single clock gap is no plateau** (review 2.2 A, B4; PLAN 781). A
/// gap of 6 half-lives eight rows before the check at 256 rows fades the
/// rows of the check at 128 at once, under 1.6% of their weight, and the
/// plateau committed on the eight rows after the gap, whatever they were.
/// (The review's gap was 20 half-lives; one that leaves the rows less than
/// one row of weight now starts the target again, PLAN 870, so the rule is
/// read below that line, where it still decides: 6 half-lives leave about
/// 3.6 rows.)
/// The fade must be spread over the rows since the last check: the row
/// midway through them (the 193rd) keeps at least the square root of what
/// the last check's row keeps. After the gap it keeps as little, and the
/// check waits for the leverage rules, as a fresh start's does.
#[test]
fn a_gap_before_a_check_is_no_plateau() {
    let half = 400.0;
    for seed in 1..=6 {
        let gap = |i: usize| if i == 247 { 6.0 * half } else { 1.0 };
        let (k, done) = check_at_256(half, gap, seed);
        assert!(!k.plateau && !done, "seed {seed}: {k:?}");
    }
}

/// **A steady fade is a plateau** (the other side of the gap's rule). A
/// half-life of 20 rows, no gap: at the check of 256 rows the rows of the
/// check at 128 keep `2^(−128/20)` of their weight and the midway row
/// `2^(−63/20)`, more than its square root, so the plateau commits. So it
/// does where the gap (of 6 half-lives, short of the restart's line) comes
/// just after the last check: the midway row came after it, and the 125
/// rows since the gap hold the fit.
#[test]
fn a_steady_fade_is_a_plateau() {
    for seed in 1..=6 {
        let (k, done) = check_at_256(20.0, |_| 1.0, seed);
        assert!(k.plateau && done, "seed {seed}: {k:?}");
        let half = 400.0;
        let early = |i: usize| if i == 130 { 6.0 * half } else { 1.0 };
        let (k, done) = check_at_256(half, early, seed);
        assert!(k.plateau && done, "seed {seed}: {k:?}");
    }
}

/// M8-10: **under the log link an upward row's move rises with its
/// target.** From one fit, a Poisson row at targets rising past the point
/// where the former guard switched on: the row's own `η` moves by a
/// strictly rising amount, and every move lands on the row's proximal root.
#[test]
fn m8_10_an_upward_rows_move_rises_with_its_target() {
    let rows = stream_of(GlmFamily::Poisson, 3, 400, 4);
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 2, 100)).unwrap();
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.refit_status()[0].done);
    let x = [0.4, -0.3];
    let eta = dot_aug(&m.beta[0], &x, true);
    let mut last = 0.0;
    for t in 1..400 {
        let y = eta.exp() * (1.0 + 0.05 * f64::from(t));
        let mut e = m.clone();
        e.step(&x, &[Some(y)], 1.0, 1.0);
        let moved = dot_aug(&e.beta[0], &x, true) - eta;
        assert!(moved > last, "target {y}: {moved} after {last}");
        assert!(eta + moved <= y.ln() + 1e-12);
        last = moved;
    }
}

/// M10-15: **a log-link mean past the clip is withheld, not read at the
/// clip.** The same Gamma stream in two units: its mean near 1.6 and the
/// same times `2.5e14` (a notional in won). In the small units every row
/// past the refit predicts; in the large ones the fitted `η` is near 33,
/// past [`crate::family::ETA_CLIP`], where the build before read `e^30`,
/// about 37 times low, on every row, and now none is predicted. At `1e12`
/// times (`η` near 28, inside the clip) every row predicts the small
/// units' prediction times `1e12`.
#[test]
fn m10_15_a_log_mean_past_the_clip_is_withheld() {
    let rows = stream_of(GlmFamily::Gamma, 3, 600, 4);
    let run = |scale: f64| {
        let mut m = Glm::new(adaptive(GlmFamily::Gamma, 2)).unwrap();
        rows.iter()
            .map(|(x, y)| m.step(x, &[Some(y * scale)], 1.0, 1.0).pred[0])
            .collect::<Vec<f64>>()
    };
    let unit = run(1.0);
    let tail = 400..600;
    assert!(unit[tail.clone()].iter().all(|p| p.is_finite()));
    let inside = run(1e12);
    for i in tail.clone() {
        assert!(
            (inside[i] - 1e12 * unit[i]).abs() <= 1e-6 * 1e12 * unit[i],
            "row {i}: {} vs {}",
            inside[i],
            1e12 * unit[i]
        );
    }
    let past = run(2.5e14);
    assert!(
        past[tail].iter().all(|p| p.is_nan()),
        "{:?}",
        &past[400..410]
    );
}

/// Hard rule 9 beside a null target: **a row whose target is null teaches
/// what a row of weight 0 does**, nothing, and every later row is the same
/// to rounding. The penalty's scales are the mean squares of the rows that
/// teach; read from every row of positive weight, a null target's features
/// moved the penalty and with it every later fit (the binomial stream's
/// predictions 0.2% apart).
#[test]
fn a_null_target_teaches_what_a_zero_weight_row_does() {
    for family in [GlmFamily::Binomial, GlmFamily::Poisson, GlmFamily::Gamma] {
        for adaptive_refit in [false, true] {
            // A binomial outcome is whether the Poisson stream's count
            // passes 1.
            let source = if family == GlmFamily::Gamma {
                family
            } else {
                GlmFamily::Poisson
            };
            let rows: Vec<(Vec<f64>, f64)> = stream_of(source, 3, 400, 9)
                .into_iter()
                .map(|(x, y)| match family {
                    GlmFamily::Binomial => (x, f64::from(u8::from(y > 1.0))),
                    _ => (x, y),
                })
                .collect();
            let c = GlmCfg {
                adaptive_refit,
                decay: Decay::Halflife(50.0),
                ..cfg_of(family, 2, 0)
            };
            let run = |null: bool| {
                let mut m = Glm::new(c.clone()).unwrap();
                rows.iter()
                    .enumerate()
                    .map(|(i, (x, y))| {
                        let xs: Vec<f64> = x.iter().map(|v| 3.0 * v).collect();
                        let (t, w) = match i {
                            21 if null => (None, 1.0),
                            21 => (Some(*y), 0.0),
                            _ => (Some(*y), 1.0),
                        };
                        m.step(&xs, &[t], 1.0, w).pred[0]
                    })
                    .collect::<Vec<f64>>()
            };
            let (a, b) = (run(true), run(false));
            for (i, (p, q)) in a.iter().zip(&b).enumerate().skip(22) {
                assert!(
                    (p.is_nan() && q.is_nan()) || (p - q).abs() <= 1e-9 * q.abs().max(1e-12),
                    "{family:?} adaptive={adaptive_refit} row {i}: {p} vs {q}"
                );
            }
        }
    }
}
