//! One far target under the inverse link (review 584): the exact step's
//! pull to the fit before, taken as the family's own deviance of the rows
//! it stands for, against the quadratic it replaced, which let one target
//! 1,000 times its mean take the whole fit to the domain's edge for good.

use super::prox_tests::{batch_with_se, canonical_cfg, canonical_stream};
use super::*;

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The stream through the default adaptive refit, the pull quadratic or
/// not: the median over the last third of its predictions over the batch
/// fit's (the rows' own, the far target among them).
fn prediction_ratio(rows: &[(Vec<f64>, f64)], quadratic: bool) -> f64 {
    let c = GlmCfg {
        adaptive_refit: true,
        ..canonical_cfg(GlmFamily::Gamma, GlmLink::Inverse, 0.0, 2, 0)
    };
    let (batch, _) = batch_with_se(&c, rows);
    let mut m = Glm::new(c).unwrap();
    m.work.quadratic_pull = quadratic;
    let tail = 2 * rows.len() / 3;
    let mut ratios = Vec::new();
    for (i, (x, y)) in rows.iter().enumerate() {
        let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        if i >= tail {
            ratios.push(p * dot_aug(&batch, x, true));
        }
    }
    median(ratios)
}

/// **One far target does not own the fit after the refit.** A Gamma
/// stream under the inverse link (`η = 0.5 + 0.15 x1 − 0.1 x2`, shape 2,
/// 3,000 rows), its row 1,500's target 1,000 times its draw, through the
/// default adaptive refit. The unit is the batch fit's own prediction of
/// the same rows (the far target among them), which the far target moves
/// as it moves the fit, so it does not hide a collapse as a standard error
/// the far target inflates does.
///
/// The step's pull to the fit before stands for `n = 1/(q W(η))` rows at
/// the fit's mean. As a quadratic in `η` it is that deviance's expansion at
/// the fit, and the family's curvature `W = μ²` grows without bound as `η`
/// falls: the far target's step took its `η` from 0.5 to about `1/y`, the
/// whole fit with it, and every later row entered `G` at `1/u²`, up to 1e15
/// where the truth's is 4 to 12, freezing the fit at the domain's edge. As
/// the rows' own deviance the row's mean is the pooled `(w y + n μ₀)/(w +
/// n)`: at row 1,500 the far target moves its mean about three times, not
/// a thousand. Measured over these 20 seeds (2026-12-02): the median
/// prediction over the batch fit's, over the last 1,000 rows, ran past 2 on
/// 2 of 20 with the quadratic (6.9 and 8.4) and on none with the deviance
/// (the worst 1/0.71); against the median target, past 2 on 11 of 40 seeds
/// with the quadratic (to 161) and on none with the deviance.
#[test]
fn one_far_target_does_not_own_the_fit_after_the_refit() {
    let mut worst: f64 = 0.0;
    let mut quadratic_worst: f64 = 0.0;
    for seed in 0..20u64 {
        let mut rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 3000, 0.5, seed);
        rows[1500].1 *= 1000.0;
        let r = prediction_ratio(&rows, false);
        worst = worst.max(r.max(1.0 / r));
        let q = prediction_ratio(&rows, true);
        quadratic_worst = quadratic_worst.max(q.max(1.0 / q));
    }
    assert!(worst < 1.6, "the deviance's pull: worst ratio {worst}");
    assert!(
        quadratic_worst > 5.0,
        "the quadratic pull: worst ratio {quadratic_worst}"
    );
}

/// The step's cost, ns a row, the rows' deviance against the quadratic,
/// over 200,000 rows after the refit (`cargo test --release -- --ignored
/// the_steps_cost --nocapture`).
#[test]
#[ignore = "a timing, run by hand in release"]
fn the_steps_cost() {
    let rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 200_000, 0.5, 1);
    for round in 0..2 {
        for quadratic in [true, false] {
            let c = GlmCfg {
                adaptive_refit: true,
                ..canonical_cfg(GlmFamily::Gamma, GlmLink::Inverse, 0.0, 2, 0)
            };
            let mut m = Glm::new(c).unwrap();
            m.work.quadratic_pull = quadratic;
            for (x, y) in &rows[..5_000] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            let t = std::time::Instant::now();
            for (x, y) in &rows[5_000..] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            let ns = t.elapsed().as_nanos() as f64 / (rows.len() - 5_000) as f64;
            eprintln!("round {round} quadratic {quadratic}: {ns:.1} ns a row");
        }
    }
}
