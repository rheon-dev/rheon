//! A row of weight 0 in the schedule (hard rule 9; the user, 2026-11-21:
//! "Zero weight rows should not count in the clock the next row should
//! decay as if they were not present. This is always true on every model.";
//! docs/PLAN.md task 539).

use super::*;

/// Whether a row weighs 0, and if so which state it is scored by: the state
/// as it stands, a fresh stream's (a session change that starts one), a
/// copy blended toward the long run (`session_shrink`) with its lags
/// cleared, or a copy with its lags cleared (a gap past `gap_cap`) -- the
/// four classes `predict` scores a row by ([`Stream::predict_chunk`], read
/// by [`Weightless::of`] for both). The models are never touched: a fresh,
/// blended or unlagged state is a copy for the one row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Weightless {
    /// A row of positive weight, or one only replayed or scored.
    No,
    AsIs,
    Fresh,
    Blended,
    Unlagged,
}

impl Weightless {
    /// The class a row only scored falls in, from its step read on a copy
    /// of the clock: one rule for `predict` and for a row of weight 0
    /// (review 584, P4a-1), so the two cannot drift apart.
    pub(super) fn of(spec: &Spec, adv: &rheon_core::ClockAdvance) -> Self {
        if adv.reset || (adv.session_changed && spec.closes_on_session()) {
            Weightless::Fresh
        } else if adv.session_changed {
            Weightless::Blended
        } else if adv.capped {
            Weightless::Unlagged
        } else {
            Weightless::AsIs
        }
    }
}

impl Stream {
    /// The plan of a row of weight 0. The
    /// row is scored as `predict` scores a row: from the last row that
    /// counted, over its step read on a copy of the clock
    /// ([`ClockState::advance_scoring`]), a session change that would start
    /// a fresh stream or blend toward the long run read as such a copy of
    /// the model ([`Weightless`]). The stream's clock, its row count, the
    /// `coef` cadence and the fresh fold (`fresh`, a drift reset's) are
    /// read and never moved, so the next row steps from the last row that
    /// counted -- one step on a row clock, one gap under `gap_cap`, one
    /// session rule -- and no model, window, diagnostic or held-row buffer
    /// sees the row. Under an `embargo` or `label_clock` it releases no held
    /// row, as `predict` releases none: the live models stay what the
    /// stream without it holds (the user, 2026-11-23: "Score as predict";
    /// review 2026-11-23, STRM-1), and it is scored over the held rows'
    /// clock and its own step, as a held row is. Its clock, without a clock
    /// column, is the place the next row that counts takes: a row clock
    /// counts no such row.
    #[cold]
    #[inline(never)]
    pub(super) fn weightless_plan(
        &self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        (clock_state, fresh): (&ClockState, Option<&ClockState>),
        (c, session): (Option<ClockValue>, Option<u64>),
        (ri, i, fed, accept): (usize, usize, u64, bool),
    ) -> RowPlan {
        let adv = clock_state.clone().advance_scoring(cfg, c, session);
        let d_fresh = fresh.map_or(0.0, |f| f.clone().advance_scoring(cfg, c, session).d_clock);
        let zero = Weightless::of(spec, &adv);
        // Its own stamp, for a model whose read decides a window's edge,
        // and under `label_clock` for its distance from the newest row
        // learned (review 584, P4a-2).
        let stamp = (spec.reads_at_stamp() || spec.label_clock.is_some())
            .then(|| read_stamp(clock_state, cfg, &self.exact_caps, c, session))
            .flatten();
        RowPlan {
            ri,
            i,
            pending: usize::MAX,
            d_clock: adv.d_clock,
            d_fresh,
            elapsed_step: adv.d_clock,
            stamp,
            clock: c.or(Some(ClockValue::F64(fed as f64))),
            reset: false,
            blend: false,
            session_changed: false,
            backwards: false,
            stale: false,
            capped: false,
            accept,
            want_coef: false,
            emit: true,
            drift_ri: ri,
            learn: false,
            buffered: false,
            parks: false,
            w: 0.0,
            zero,
            label_step: None,
            age: 0.0,
        }
    }
}

/// The stamp a row only scored is read at, on a copy of the clock: the one
/// it would take were it learned, or, for a row the clock would refuse as a
/// step back, the last learned row's, where a read of it stands (a step of
/// 0). `None` before the first stamped row.
pub(super) fn read_stamp(
    clock: &ClockState,
    cfg: &rheon_core::ClockCfg,
    caps: &rheon_core::ExactCaps,
    c: Option<ClockValue>,
    session: Option<u64>,
) -> Option<Stamp> {
    let adv = clock.clone().advance_stamped(cfg, caps, c, session, true);
    if adv.backwards.is_none() && !adv.skipped_step_back {
        return adv.stamp;
    }
    clock
        .clone()
        .advance_stamped(cfg, caps, clock.last_clock(), session, true)
        .stamp
}
