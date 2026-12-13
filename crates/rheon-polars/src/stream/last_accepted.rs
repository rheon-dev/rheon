//! The last row of a chunk a group's stream accepts at a weight other than
//! 0, where `coef` is written without a cadence. Split from `stream.rs` to
//! keep it under the repository's file-size cap.

use super::*;

/// The last of a group's input rows `base..base + n` in the chunk that the
/// stream accepts and learns at a weight other than 0: where `coef` is
/// written without a cadence (review round 4, PB2). `None` when every one
/// is skipped or weighs 0, and the chunk writes no `coef` for the group: a
/// row of weight 0 counts in nothing (hard rule 9).
///
/// Read from the columns, a row at a time from the last: [`accepts`]'s test
/// on the same values, before any run has copied them into rows.
pub fn last_accepted(
    features: &FeatureCols,
    weight: Option<&[f64]>,
    base: usize,
    n: usize,
) -> Option<usize> {
    (base..base + n)
        .rev()
        .find(|&i| features.usable_at(i) && weight.map(|w| counts(w[i])).unwrap_or(true))
}

/// [`last_accepted`] aware of `on_step_back = "skip"`: skips stale rows whose
/// clock stepped backward so `coef` still lands on the true last accepted row
/// of the chunk. Delegates directly to [`last_accepted`] under `"error"`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn last_accepted_for_chunk(
    stream: &Stream,
    cfg: &rheon_core::ClockCfg,
    features: &FeatureCols,
    clock: Option<&ClockCol>,
    session: Option<&[u64]>,
    weight: Option<&[f64]>,
    session_bounds: &[usize],
    base: usize,
    n: usize,
) -> Option<usize> {
    if !cfg.on_clock_reset.skips() {
        return last_accepted(features, weight, base, n);
    }
    last_accepted_for_chunk_skip(
        stream,
        cfg,
        features,
        clock,
        session,
        weight,
        session_bounds,
        base,
        n,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn last_accepted_for_chunk_skip(
    stream: &Stream,
    cfg: &rheon_core::ClockCfg,
    features: &FeatureCols,
    clock: Option<&ClockCol>,
    session: Option<&[u64]>,
    weight: Option<&[f64]>,
    session_bounds: &[usize],
    base: usize,
    n: usize,
) -> Option<usize> {
    let mut state = stream.persisted.clock.clone();
    let mut next_bound = 0usize;
    let mut last = None;
    for ri in 0..n {
        if session_bounds.get(next_bound) == Some(&ri) {
            state = ClockState::new();
            next_bound += 1;
        }
        let i = base + ri;
        if weight.is_some_and(|w| w[i] == 0.0) {
            continue;
        }
        let adv = state.advance(cfg, clock.map(|c| c.at(i)), session.map(|s| s[i]), true);
        if !adv.skipped_step_back
            && features.usable_at(i)
            && weight.map(|w| counts(w[i])).unwrap_or(true)
        {
            last = Some(i);
        }
    }
    last
}

/// A usable weight other than 0: a row of weight 0 is scored and counts in
/// nothing (hard rule 9), so it carries no `coef` either.
#[inline]
fn counts(w: f64) -> bool {
    usable_weight(w) && w != 0.0
}
