//! A refit's reservation returned as the refit runs (PLAN 584-tr, review
//! item 2b (i)).
//!
//! Each new group reserves, against its spec's `refit_budget`, the most its
//! refit buffers can hold ([`super::reserve_refits`]). A refit that has run
//! holds no row, so where nothing can rebuild a group's model the
//! reservation is returned on the row the refit finishes, and the budget
//! bounds the buffers held at once, which is what memory is. Kept for the
//! bank's life, as before, it let the first `budget / reservation` groups
//! refit and gave every later group's refit up however long ago the first
//! ones had freed their rows: under `glm`'s defaults about 1,280 groups.
//!
//! Which groups refit must not depend on the chunking (hard rule 3), so the
//! rule is stated on rows: a new group is admitted when, at its first row,
//! the reservations of the groups whose refits have not finished before
//! that row leave room for its own. A new group that fits with no
//! reservation returned in its chunk is admitted as the bank first sees it,
//! as before. One that does not is held back ([`Deferral`]) until every
//! group with an earlier first row has run its chunk, the groups whose
//! reservations are in doubt run a row at a time
//! ([`crate::stream::RefitWatch`]) so that the row each refit finishes on
//! is known, and it is then admitted or given up by the rule. Its decision
//! needs only the rows before its first, so waves run only while the
//! budget is full and some group of the chunk is still waiting.
//!
//! A group that leaves the bank with its refit still waiting gives its
//! reservation back as it leaves: dropped (`Bank::drop_groups`), between
//! calls; or closed under `group_close = "monotone"`, on the first row of
//! the next larger key. That row is the next new group's first, and it
//! closes every other group of the spec, so a new group there is admitted
//! against its own reservation alone ([`admit_alone`]), a rule on rows
//! whatever the chunking (review 2026-12-05, IMP-08). The figure is the
//! groups' own ([`waiting`]), and a file is read so.
//!
//! A spec whose groups' models can start over -- `restart_after_step_back`,
//! `session_gap = "reset"`, `group_close = "session"`, `drift_action =
//! "reset"` -- keeps each reservation for the bank's life: a rebuilt model
//! refits again, and would need the room back on a row no other group can
//! see from its own run.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use rheon_core::{ClockCfg, SessionGap};

use super::{GroupKey, Released, Spec, give_up_refits};
use crate::stream::{RefitWatch, Stream};

/// The bytes the groups whose refits still wait have reserved: what a
/// returning spec's reservations are, read off its groups.
pub(super) fn waiting<'s>(streams: impl Iterator<Item = &'s Stream>) -> f64 {
    streams.map(held).sum()
}

/// The bytes one group of a returning spec holds reserved: its refit's,
/// while the refit waits and was not given up. What the group gives back
/// when it leaves the bank -- dropped, or closed -- with its refit still
/// waiting.
pub(super) fn held(stream: &Stream) -> f64 {
    if !stream.refit_over_budget() && stream.refit_pending() {
        stream.refit_reservation() as f64
    } else {
        0.0
    }
}

/// One `(spec, group)` task of a chunk, as [`super::process`] takes it.
pub(super) type Work<'a> = (usize, &'a GroupKey, &'a [usize], usize, &'a mut Stream);

/// Whether a spec's refit reservations are returned as each refit runs:
/// it has a refit budget, and nothing rebuilds a group's model mid-stream.
pub(super) fn returns_reservations(spec: &Spec, cfg: &ClockCfg) -> bool {
    spec.model.refit_budget_mib().is_some()
        && !cfg.on_clock_reset.resets()
        && !matches!(cfg.session_gap, Some(SessionGap::Reset))
        && !spec.closes_on_session()
        // A close at a row of the stream decides each span's admission in
        // row order itself (`closes.rs`), and keeps it for the span's life.
        && !spec.closes_at_rows()
        && spec.drift_action.as_deref() != Some("reset")
}

/// A new group of a returning spec whose groups close in the order of
/// their keys (`group_close = "monotone"`): its first row closes every
/// other group of the spec, each giving its reservation back on that row,
/// so it is admitted against its own reservation alone, its reservation
/// added (`true`), or held back for [`Deferral`] to give up (`false`).
pub(super) fn admit_alone(spec: &Spec, stream: &Stream, reserved: &mut f64) -> bool {
    let mut alone = 0.0;
    let admitted = admit_at_once(spec, stream, &mut alone, false);
    *reserved += alone;
    admitted
}

/// A new group of a returning spec as the bank first sees it: admitted
/// (`true`, its reservation added) where it fits beside what is reserved
/// with no reservation of its chunk returned, and no earlier new group of
/// the chunk was held back; else held back for [`Deferral`] (`false`). A
/// spec with no budget, or a group with nothing to reserve, is admitted.
pub(super) fn admit_at_once(
    spec: &Spec,
    stream: &Stream,
    reserved: &mut f64,
    held_before: bool,
) -> bool {
    let need = stream.refit_reservation() as f64;
    let Some(budget) = spec.model.refit_budget_mib() else {
        return true;
    };
    if need == 0.0 {
        return true;
    }
    if !held_before && *reserved + need <= budget * 1024.0 * 1024.0 {
        *reserved += need;
        return true;
    }
    false
}

/// The groups of one layer held back from the first wave, per spec, and
/// the reservations the layer's waves returned.
pub(super) struct Deferral<'a> {
    specs: Vec<SpecHeld<'a>>,
    /// Every reservation returned in the layer, with the row where known.
    released: Vec<Released>,
    /// The groups decided and not yet run: the given up, and the admitted
    /// whose rows no later decision needs.
    last: Vec<Work<'a>>,
    finished: bool,
}

struct SpecHeld<'a> {
    si: usize,
    /// In the order of their first rows.
    held: VecDeque<Work<'a>>,
    /// Admitted and not yet run.
    admitted: Vec<Work<'a>>,
    /// The returns not yet counted, by row: `(row, index in released)`.
    returns: BinaryHeap<Reverse<(usize, usize)>>,
    /// The bytes returned before the first row decided last: the groups
    /// are decided in the order of their first rows, so a return counted
    /// stays counted.
    freed: f64,
}

impl<'a> Deferral<'a> {
    /// Split a layer's work into the first wave and the groups held back
    /// (`held(si, key)`), marking for the first wave which streams to
    /// follow: every group of a returning spec says whether its refit
    /// finished, and those of a spec with a group held back on which row.
    pub(super) fn split(
        work: Vec<Work<'a>>,
        returns: impl Fn(usize) -> bool,
        held: impl Fn(usize, &GroupKey) -> bool,
    ) -> (Vec<Work<'a>>, Self) {
        let mut first = Vec::with_capacity(work.len());
        let mut specs: Vec<SpecHeld<'a>> = Vec::new();
        for w in work {
            if held(w.0, w.1) {
                match specs.iter_mut().find(|s| s.si == w.0) {
                    Some(s) => s.held.push_back(w),
                    None => specs.push(SpecHeld {
                        si: w.0,
                        held: VecDeque::from([w]),
                        admitted: Vec::new(),
                        returns: BinaryHeap::new(),
                        freed: 0.0,
                    }),
                }
            } else {
                first.push(w);
            }
        }
        for s in &mut specs {
            s.held.make_contiguous().sort_by_key(|w| w.2[0]);
        }
        for w in &mut first {
            if returns(w.0) {
                w.4.refit_watch = RefitWatch {
                    track: true,
                    exact: specs.iter().any(|s| s.si == w.0),
                };
            }
        }
        let deferral = Self {
            specs,
            released: Vec::new(),
            last: Vec::new(),
            finished: false,
        };
        (first, deferral)
    }

    /// The reservations a wave returned.
    pub(super) fn observe(&mut self, released: Vec<Released>) {
        for r in released {
            if let Some(s) = self.specs.iter_mut().find(|s| s.si == r.si) {
                s.returns.push(Reverse((r.row, self.released.len())));
            }
            self.released.push(r);
        }
    }

    /// Every reservation the layer's waves returned, once the last has run.
    pub(super) fn released(&self) -> &[Released] {
        &self.released
    }

    /// The next wave to run, deciding the held groups in the order of their
    /// first rows until one needs a reservation that only groups admitted
    /// and not yet run could return: those are the wave. `None` once every
    /// group is decided and has run. Each admission adds the group's
    /// reservation to `reserved`; each refusal gives the group's refits up
    /// and raises the notice once a bank.
    pub(super) fn next_wave(
        &mut self,
        specs: &[Spec],
        reserved: &mut [f64],
        noticed: &mut [bool],
        notices: &mut Vec<String>,
    ) -> Option<Vec<Work<'a>>> {
        while let Some(s) = self.specs.first_mut() {
            let si = s.si;
            let budget = specs[si]
                .model
                .refit_budget_mib()
                .expect("a spec holds groups back only under a budget");
            let bytes = budget * 1024.0 * 1024.0;
            while let Some(w) = s.held.front_mut() {
                let first_row = w.2[0];
                let need = w.4.refit_reservation() as f64;
                while let Some(&Reverse((row, at))) = s.returns.peek()
                    && row < first_row
                {
                    s.freed += self.released[at].bytes;
                    s.returns.pop();
                }
                if reserved[si] - s.freed + need <= bytes {
                    reserved[si] += need;
                    w.4.refit_watch = RefitWatch {
                        track: true,
                        exact: true,
                    };
                    let w = s.held.pop_front().expect("the front was there");
                    s.admitted.push(w);
                    continue;
                }
                if !s.admitted.is_empty() {
                    // Every group before this one has run but these: what
                    // they return before its first row decides it.
                    return Some(std::mem::take(&mut s.admitted));
                }
                let w = s.held.pop_front().expect("the front was there");
                give_up_refits(&specs[si], w.1, w.4, need, true, &mut noticed[si], notices);
                self.last.push(w);
            }
            let s = self.specs.remove(0);
            // No later decision reads where these finish.
            let mut admitted = s.admitted;
            for w in &mut admitted {
                w.4.refit_watch.exact = false;
            }
            self.last.extend(admitted);
        }
        if self.finished {
            return None;
        }
        self.finished = true;
        Some(std::mem::take(&mut self.last)).filter(|w| !w.is_empty())
    }
}

/// The notice, once a bank, that a `huber`, `quantile` or
/// `sgd(loss="huber")` spec runs without its refit of the first rows
/// because its default finds no room for it: its group's `max_state_bytes`
/// holds fewer than two rows a coefficient a target
/// ([`rheon_core::default_adaptive_refit`]; review 584 M19-8: the switch
/// was silent). A count given turns it on at any width.
pub(super) fn refit_off_by_default(spec: &Spec, noticed: &mut bool, notices: &mut Vec<String>) {
    use crate::ModelKind as K;
    let (defaulted, key) = match &spec.model {
        K::Huber {
            huber_refit_rows: None,
            huber_refit_span: None,
            huber_delta,
            ..
        } => {
            // Off for reasons of its own under least squares and the
            // sum-scale prior.
            (
                !huber_delta.is_some_and(|d| d.0.is_infinite())
                    && !crate::stream::huber_ridge_scale_sum(spec),
                "huber_refit_rows",
            )
        }
        K::Quantile {
            quantile_refit_rows: None,
            quantile_refit_span: None,
            ..
        } => (true, "quantile_refit_rows"),
        K::Sgd {
            loss,
            huber_refit_rows: None,
            huber_refit_span: None,
            ..
        } => (loss.as_deref() == Some("huber"), "huber_refit_rows"),
        _ => (false, ""),
    };
    if *noticed || !defaulted || crate::stream::default_refit_has_room(spec) {
        return;
    }
    *noticed = true;
    let k = spec.k();
    if matches!(spec.model, K::Quantile { .. }) {
        // `quantile`'s fixed count, `max(500, 10 · features)`, off past 100.
        notices.push(format!(
            "spec {:?}: the refit of each target's first rows, on by default, is off past \
             100 features, so at its {k} features the spec fits in one pass alone, and a \
             share of outliers among its first rows can pull the fit and its residual scale \
             for good. To refit them, give {key} (at least the coefficients).",
            spec.name,
        ));
        return;
    }
    if spec.refit_fixed() {
        // A saved bank's fixed count, off past 100 features.
        notices.push(format!(
            "spec {:?}: the bank was saved with the refit of each target's first rows off \
             past 100 features, and keeps that for the groups it meets, so at its {k} \
             features the spec fits in one pass alone. To refit them, give {key} (at least \
             the coefficients).",
            spec.name,
        ));
        return;
    }
    notices.push(format!(
        "spec {:?}: max_state_bytes holds fewer than two rows a coefficient of each target's \
         first rows at its {k} features, so the refit of those rows, on by default, is off: \
         the spec fits in one pass alone, and a share of outliers among its first rows can \
         pull the fit and its residual scale for good. To refit anyway, raise \
         max_state_bytes, or give {key} (at least the coefficients).",
        spec.name,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(budget: &str) -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": 1000,
                "refit_budget": {budget}}}, "targets": ["y"], "features": ["x0", "x1"],
                "half_life": 50.0, "group": "g", "group_close": "monotone"}}"#
        ))
        .unwrap()
    }

    /// A group of a spec whose groups close in key order is admitted against
    /// its own reservation alone, and that reservation is added to what is
    /// reserved where it fits; where it does not fit the group is held back
    /// and nothing is added.
    #[test]
    fn a_new_group_adds_its_own_reservation_to_the_reserved() {
        let s = spec("64.0");
        let stream = Stream::new_for(&s, 0).unwrap();
        let need = stream.refit_reservation() as f64;
        assert!(need > 0.0);
        for before in [0.0, 1000.0, 1e6] {
            let mut reserved = before;
            assert!(admit_alone(&s, &stream, &mut reserved));
            assert_eq!(reserved, before + need);
        }
        // A budget the one group cannot fit: held back, nothing added.
        let tight = spec("0.0001");
        let stream = Stream::new_for(&tight, 0).unwrap();
        let mut reserved = 7.0;
        assert!(!admit_alone(&tight, &stream, &mut reserved));
        assert_eq!(reserved, 7.0);
    }
}
