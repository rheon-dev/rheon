//! The adaptive check on a buffer set by hand: what a row may bar, what the
//! first check may commit, and what a check may write where it does not
//! commit.

use super::super::tests::cfg_of;
use super::*;
use crate::{Decay, GlmCfg};

/// A model of one feature and an intercept, its refit adaptive.
fn model(family: GlmFamily) -> Glm {
    let c = GlmCfg {
        adaptive_refit: true,
        ..cfg_of(family, 1, 0)
    };
    let mut m = Glm::new(c).unwrap();
    m.work.x = vec![1.0; 2];
    m
}

/// The buffer holding `rows`, each `(x, y, weight)`, after `tried` rows were
/// learned at the last check.
fn held(m: &mut Glm, rows: &[(f64, f64, f64)], tried: u32) {
    let r = &mut m.refit[0];
    r.rows = rows.iter().flat_map(|&(x, y, w)| [x, y, w]).collect();
    r.decay = 1.0;
    r.learned = rows.len() as u32;
    r.tried = tried;
}

/// A check at the batch fit `b`: whether it committed, the reading of the
/// replay, and whether the check's own rules allowed a commit.
fn check(m: &mut Glm, b: [f64; 2]) -> (bool, f64, bool) {
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (b.to_vec(), 1, true);
    let (committed, replay) = m.adaptive_check(0, &cfg, Some(&fit), false);
    let allowed = m.work.checks.last().unwrap().commit;
    (committed, replay, allowed)
}

/// Rows of one value, `n` of them of weight 1.
fn ones(n: usize) -> Vec<(f64, f64, f64)> {
    vec![(0.0, 1.0, 1.0); n]
}

/// The first check has no last check to read its replay from, and does not
/// commit; the next one reads it.
#[test]
fn the_first_check_reads_no_replay() {
    let mut m = model(GlmFamily::Poisson);
    held(&mut m, &ones(40), 0);
    let (committed, replay, allowed) = check(&mut m, [0.0, 0.0]);
    assert!(allowed && !committed, "{replay}");
    assert_eq!(replay, f64::INFINITY);
    held(&mut m, &ones(80), 40);
    let (committed, replay, _) = check(&mut m, [0.0, 0.0]);
    assert!(committed && replay.is_finite());
}

/// A row the link clips at the batch fit says the fit has not found its
/// mean: the check neither commits nor installs it. A clipped row of no
/// weight says nothing.
#[test]
fn a_clipped_row_of_weight_bars_the_fit() {
    for (weight, installed) in [(1.0, false), (0.0, true)] {
        let mut m = model(GlmFamily::Poisson);
        let mut rows = ones(40);
        // `η = x` at 40 is past the clip of 30.
        rows.push((40.0, 1.0, weight));
        held(&mut m, &rows, 0);
        let (_, _, allowed) = check(&mut m, [0.0, 1.0]);
        assert_eq!(allowed, installed, "weight {weight}");
        let want = if installed { [0.0, 1.0] } else { [0.0, 0.0] };
        assert_eq!(m.beta[0], want, "weight {weight}");
    }
}

/// The bulk's rule asks at most one row in 20 above half the leverage cut,
/// and a row at half the cut exactly is not above it. With `b = 0`, each
/// row's Poisson mean is 1 and, `x = 0` throughout, its leverage is its
/// weight over the weight of 64: 1/32, half the cut, for the 28 rows of
/// weight 2, and 1/8, past it, for the one of weight 8.
#[test]
fn a_row_at_half_the_cut_is_in_the_bulk() {
    let mut m = model(GlmFamily::Poisson);
    let mut rows = vec![(0.0, 1.0, 2.0); 28];
    rows.push((0.0, 1.0, 8.0));
    held(&mut m, &rows, 0);
    let (_, _, allowed) = check(&mut m, [0.0, 0.0]);
    assert!(allowed);
}

/// A check that installs its fit without committing leaves the dispersion to
/// the rows the recursion takes, unless the start fell back and took none:
/// then it seeds it from the buffer.
#[test]
fn an_uncommitted_check_seeds_the_dispersion_only_after_a_fallback() {
    let rows: Vec<_> = (0..40)
        .map(|i| (0.0, if i % 2 == 0 { 0.5 } else { 1.5 }, 1.0))
        .collect();
    for (fallback, seeded) in [(false, false), (true, true)] {
        // Standardized, so that the gate keeps a dispersion.
        let c = GlmCfg {
            adaptive_refit: true,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 1, 0)
        };
        let mut m = Glm::new(c).unwrap();
        m.work.x = vec![1.0; 2];
        assert_eq!(m.dispersion.len(), 4);
        held(&mut m, &rows, 0);
        m.refit[0].fallback = fallback;
        let (committed, _, _) = check(&mut m, [0.0, 0.0]);
        assert!(!committed);
        assert_eq!(m.beta[0], [0.0, 0.0]);
        assert_eq!(m.dispersion.iter().any(|v| *v != 0.0), seeded, "{fallback}");
    }
}
