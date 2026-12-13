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
            .then(|| read_stamp(clock_state, cfg, &self.shared.exact_caps, c, session))
            .flatten();
        let behind = steps_back(clock_state, cfg, &self.shared.exact_caps, c, session);
        RowPlan {
            ri,
            i,
            pending: usize::MAX,
            d_clock: adv.d_clock,
            d_fresh,
            elapsed_step: adv.d_clock,
            stamp,
            elapsed: None,
            clock: c.or(Some(ClockValue::F64(fed as f64))),
            reset: false,
            blend: false,
            session_changed: false,
            backwards: false,
            stale: false,
            behind,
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
            outside: false,
            label: f64::NAN,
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
    if !refused_as_step_back(&adv) {
        return adv.stamp;
    }
    clock
        .clone()
        .advance_stamped(cfg, caps, clock.last_clock(), session, true)
        .stamp
}

/// Whether the clock, learning a row at `c`, would refuse it as a step back
/// or skip it as stale: the case [`read_stamp`] reads at the last learned
/// row's stamp instead.
fn refused_as_step_back(adv: &rheon_core::ClockAdvance) -> bool {
    adv.backwards.is_some() || adv.skipped_step_back
}

/// Whether a row only scored at `c` sits behind the last learned row's
/// clock, by the rule the clock would refuse or skip it by were it learned
/// ([`refused_as_step_back`]): a restart a step back starts is no such row,
/// since it is scored by a fresh state. Only a clock below the last
/// learned row's can be one, so the step is read on a copy only for such a
/// row; the rest, nearly every row of weight 0, pay one comparison.
pub(super) fn steps_back(
    clock: &ClockState,
    cfg: &rheon_core::ClockCfg,
    caps: &rheon_core::ExactCaps,
    c: Option<ClockValue>,
    session: Option<u64>,
) -> bool {
    let below = matches!((c, clock.last_clock()), (Some(c), Some(p)) if c.is_before(p));
    below && refused_as_step_back(&clock.clone().advance_stamped(cfg, caps, c, session, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rheon_core::{ClockCfg, ExactCaps, OnClockReset};

    fn cfg(on_clock_reset: OnClockReset, min_backwards_jump: f64) -> ClockCfg {
        ClockCfg {
            gap_cap: 1e9,
            on_clock_reset,
            session_gap: None,
            min_backwards_jump,
        }
    }

    /// A clock that has learned rows at 10 and 20.
    fn clock(cfg: &ClockCfg) -> ClockState {
        let mut c = ClockState::new();
        for t in [10.0, 20.0] {
            c.advance_stamped(
                cfg,
                &ExactCaps::default(),
                Some(ClockValue::F64(t)),
                None,
                true,
            );
        }
        c
    }

    /// A row scored only is a step back where the clock would refuse or skip
    /// it: below the last learned row's clock under `error` and `skip`, and
    /// under a restart policy where the step is no more than the jump (a late
    /// row), but not where it restarts; never at or past that clock, with no
    /// clock, or before any row.
    #[test]
    fn a_row_only_scored_steps_back_where_the_clock_would_refuse_or_skip_it() {
        let caps = ExactCaps::default();
        let at = |t: f64| Some(ClockValue::F64(t));
        for (policy, jump, below, step_back) in [
            (OnClockReset::Error, 0.0, 15.0, true),
            (OnClockReset::Skip, 0.0, 15.0, true),
            (OnClockReset::ResetState, 8.0, 15.0, true),
            (OnClockReset::ResetState, 3.0, 15.0, false),
            (OnClockReset::ResetState, 0.0, 15.0, false),
            (OnClockReset::SkipOrReset, 8.0, 15.0, true),
            (OnClockReset::SkipOrReset, 3.0, 15.0, false),
        ] {
            let cfg = cfg(policy, jump);
            let c = clock(&cfg);
            let what = format!("{policy:?} {jump}");
            assert_eq!(
                steps_back(&c, &cfg, &caps, at(below), None),
                step_back,
                "{what}"
            );
            assert!(!steps_back(&c, &cfg, &caps, at(20.0), None), "{what}");
            assert!(!steps_back(&c, &cfg, &caps, at(25.0), None), "{what}");
            assert!(!steps_back(&c, &cfg, &caps, None, None), "{what}");
            assert!(
                !steps_back(&ClockState::new(), &cfg, &caps, at(below), None),
                "{what}"
            );
            // The stamp such a row is read at: the last learned row's where
            // the clock refuses it, else the one it would take.
            let read = read_stamp(&c, &cfg, &caps, at(below), None);
            let last = read_stamp(&c, &cfg, &caps, at(20.0), None);
            if step_back {
                assert_eq!(read, last, "{what}");
            } else {
                assert_ne!(read, last, "{what}");
            }
        }
    }
}
