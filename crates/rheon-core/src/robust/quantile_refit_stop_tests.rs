//! The rules `quantile`'s refit stops on (`Robust::refit_done` and
//! `Robust::damped_done`, their docs): a move within [`REFIT_TOL`] of the
//! pass's scale, or one inside the rounding band that is not under half the
//! last pass's of the same kind.

use super::*;
use crate::huber_refit::RefitBuf;
use crate::{Decay, HuberScale, RobustCfg, RobustLoss};

fn model() -> Robust {
    Robust::new(RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Quantile { tau: 0.75 },
        ridge: 0.0,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    })
    .unwrap()
}

/// One buffered row at features 0: a step of the intercept alone moves its
/// fitted value by exactly that step, and the fitted value's terms are the
/// intercept's size.
fn one_row() -> (Vec<f64>, Vec<f64>) {
    let mut b = RefitBuf::new();
    b.learn(&[0.0, 0.0], 0.0, 1.0, 1.0, 1.0, 9);
    let t = b.take();
    (t.rows, t.ages)
}

/// The fit's level, so large that its rounding band is far above the
/// tolerance on the pass's scale.
const LEVEL: f64 = 1_048_576.0;

/// The rounding band at [`LEVEL`]: 256 units in the last place of the
/// fitted value's terms.
fn band() -> f64 {
    REFIT_ROUNDING * LEVEL
}

/// A move inside the band at [`LEVEL`], exactly representable beside it.
const IN_BAND: f64 = 2.328_306_436_538_696_3e-8; // 100 / 2^32

/// The fit a pass moves from and to: the intercept at `level`, then moved.
/// Small moves are judged from a level of 0, where they are representable and
/// the rounding band is nothing beside the tolerance.
fn fits(level: f64, move_: f64) -> ([f64; 3], [f64; 3]) {
    ([level, 0.0, 0.0], [level + move_, 0.0, 0.0])
}

/// `refit_done` on one pass, against the last pass's `(kind, move)`: the
/// answer and what it left.
fn refit_done(
    m: &Robust,
    (before, after): ([f64; 3], [f64; 3]),
    scale: f64,
    kind: usize,
    last: Option<(usize, f64)>,
) -> (bool, Option<(usize, f64)>) {
    let (buf, ages) = one_row();
    let rows = Rows::new(&buf, &ages, 2);
    let mut last = last;
    let done = m.refit_done(&rows, Some(&before), &after, Some(scale), kind, &mut last);
    (done, last)
}

fn damped_done(
    m: &Robust,
    (before, after): ([f64; 3], [f64; 3]),
    scale: f64,
    kind: usize,
    last: Option<(usize, f64)>,
) -> (bool, Option<(usize, f64)>) {
    let (buf, ages) = one_row();
    let rows = Rows::new(&buf, &ages, 2);
    let mut last = last;
    let done = m.damped_done(&rows, &before, &after, Some(scale), kind, &mut last);
    (done, last)
}

#[test]
fn the_bands_premise_holds() {
    let (before, after) = fits(LEVEL, IN_BAND);
    const { assert!(REFIT_TOL * 4.0 < IN_BAND) };
    assert!(IN_BAND < band());
    assert_eq!(after[0] - before[0], IN_BAND);
}

/// The refit stops at once on a move within the tolerance on its pass's
/// scale; past it, only inside the rounding band and only if the last pass of
/// the same kind moved at most twice as far. The pass's move is kept either
/// way.
#[test]
fn a_refit_pass_stops_within_tolerance_or_on_rounding_that_no_longer_shrinks() {
    let m = model();
    // Within the tolerance, on the scale of 4: `REFIT_TOL · s`, not less.
    let tol = REFIT_TOL * 4.0;
    for move_ in [tol / 2.0, tol] {
        let (done, last) = refit_done(&m, fits(0.0, move_), 4.0, 1, None);
        assert!(done, "{move_}");
        assert_eq!(last, Some((1, move_)));
    }
    // Past the tolerance on a scale of 1, however far: not done, and neither
    // is a move of the scale's size.
    assert!(!refit_done(&m, fits(0.0, 0.5), 1.0, 1, None).0);
    assert!(!refit_done(&m, fits(LEVEL, 2.0 * band()), 1.0, 1, None).0);
    // Past the band, though it is no smaller than the last: not rounding.
    let far = 2.0 * band();
    assert!(!refit_done(&m, fits(LEVEL, far), 1.0, 1, Some((1, far))).0);
    // Inside the band, the first of its kind: still converging for all it
    // shows.
    let (done, last) = refit_done(&m, fits(LEVEL, IN_BAND), 1.0, 1, None);
    assert!(!done);
    assert_eq!(last, Some((1, IN_BAND)));
    // Inside the band after a pass of another kind: not judged by it.
    let p = fits(LEVEL, IN_BAND);
    assert!(!refit_done(&m, p, 1.0, 1, Some((2, IN_BAND))).0);
    // Inside the band and not under half the last of its kind: rounding.
    assert!(refit_done(&m, p, 1.0, 1, Some((1, IN_BAND))).0);
    assert!(refit_done(&m, p, 1.0, 1, Some((1, 2.0 * IN_BAND))).0);
    // Under half the last: still shrinking.
    assert!(!refit_done(&m, p, 1.0, 1, Some((1, 4.0 * IN_BAND))).0);
}

/// A state saved before the rule (`warm_by_variance` false) keeps the stop it
/// had: a move inside the band stops it at once, with nothing kept.
#[test]
fn a_state_from_before_the_rule_stops_on_the_first_move_in_the_band() {
    let mut m = model();
    m.warm_by_variance = false;
    let (done, last) = refit_done(&m, fits(LEVEL, IN_BAND), 1.0, 1, None);
    assert!(done);
    assert_eq!(last, None);
    assert!(!refit_done(&m, fits(LEVEL, 2.0 * band()), 1.0, 1, None).0);
}

/// A halved step stops the refit only once two in a row, of the same kind,
/// moved inside the band and no longer shrink: a single damped step, however
/// small, does not, and a move past the band never does.
#[test]
fn halved_steps_stop_the_refit_only_once_two_have_stalled() {
    let m = model();
    // The first halved step, however small, waits for the next.
    let tiny = REFIT_TOL / 2.0;
    let (done, last) = damped_done(&m, fits(0.0, tiny), 1.0, 1, None);
    assert!(!done);
    assert_eq!(last, Some((1, tiny)));
    let p = fits(LEVEL, IN_BAND);
    assert!(!damped_done(&m, p, 1.0, 1, None).0);
    // The second, not under half the first: stalled.
    assert!(damped_done(&m, p, 1.0, 1, Some((1, IN_BAND))).0);
    assert!(damped_done(&m, p, 1.0, 1, Some((1, 2.0 * IN_BAND))).0);
    // After one of another kind, or one more than twice as large: not yet.
    assert!(!damped_done(&m, p, 1.0, 1, Some((2, IN_BAND))).0);
    assert!(!damped_done(&m, p, 1.0, 1, Some((1, 4.0 * IN_BAND))).0);
    // Past the band, though no longer shrinking: the line search is not at
    // its floor. From a level and from 0, on a scale of 1 and of 4.
    let far = 2.0 * band();
    assert!(!damped_done(&m, fits(LEVEL, far), 1.0, 1, Some((1, far))).0);
    assert!(!damped_done(&m, fits(0.0, 0.5), 1.0, 1, Some((1, 0.5))).0);
    // The tolerance on the pass's scale is part of the band, `REFIT_TOL · s`:
    // from a level of 0 the rest of it is nothing.
    let tol = REFIT_TOL * 4.0;
    assert!(damped_done(&m, fits(0.0, tol / 2.0), 4.0, 1, Some((1, tol / 2.0))).0);
    // A state saved before the rule never stops here.
    let mut old = model();
    old.warm_by_variance = false;
    assert!(!damped_done(&old, p, 1.0, 1, Some((1, IN_BAND))).0);
}
