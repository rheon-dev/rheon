//! The row scratch a run borrows (PLAN 665): one set per model instance,
//! lent by the thread that runs the group for the run and given back after
//! it, where each stream once kept its own for life. Kept by the stream it
//! held 688 bytes an instance and the buffers a run grew in them, about
//! 1 KiB and ten allocations a group, in every group of the bank, idle or
//! not; lent, it is one set a thread.
//!
//! What a set held for one group is cleared before another borrows it, to
//! the state a fresh set starts in with its room kept ([`Scratch::clear`]),
//! so a run reads nothing another group's run wrote. The one part of it a
//! later run of the same group may read, the window copy a read cut
//! (`cuts`), goes back to the stream ([`Lease::give_back`]) and is lent with
//! the set again. A stream loaded from a file holds no copy, so losing one
//! (a run that returns early) only costs the next read its cut.

use super::*;
use std::cell::Cell;

/// A window copy a read cut, under its key ([`Scratch::read_copy`]).
pub(super) type ReadCopy = (Option<CutKey>, Box<AnyModel>);

thread_local! {
    /// The sets this thread lends: taken whole by a run, so a run that
    /// starts inside another on the same thread (rayon's work stealing)
    /// finds none and makes its own.
    static SETS: Cell<Vec<Scratch>> = const { Cell::new(Vec::new()) };
}

/// One run's scratch, one set per model instance.
pub(super) struct Lease(Vec<Scratch>);

impl Lease {
    /// `n` sets from this thread, carrying the copies `copies` kept.
    pub(super) fn take(n: usize, copies: &mut Vec<Option<ReadCopy>>) -> Self {
        let mut sets = SETS.with(Cell::take);
        sets.truncate(n);
        sets.resize_with(n, Scratch::default);
        for (set, copy) in sets.iter_mut().zip(copies.drain(..)) {
            set.read_copy = copy;
        }
        *copies = Vec::new();
        Lease(sets)
    }

    pub(super) fn sets(&mut self) -> &mut [Scratch] {
        &mut self.0
    }

    /// The run is over: its window copies to `copies`, where any is kept,
    /// and the sets, cleared, back to this thread.
    pub(super) fn give_back(mut self, copies: &mut Vec<Option<ReadCopy>>) {
        if self.0.iter().any(|s| s.read_copy.is_some()) {
            *copies = self.0.iter_mut().map(|s| s.read_copy.take()).collect();
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut sets = std::mem::take(&mut self.0);
        sets.iter_mut().for_each(Scratch::clear);
        SETS.with(|c| c.set(sets));
    }
}

impl Scratch {
    /// The state [`Scratch::default`] starts in, with every buffer's room
    /// kept. Every field is named, so one added is cleared here or fails to
    /// compile.
    fn clear(&mut self) {
        let Scratch {
            read_copy,
            ys,
            r,
            sig,
            noise_sig,
            zs,
            tn,
            infl,
            row_infl,
            eps,
            lost,
            r_defl,
            of_robust,
            gram_h,
            gram_g_inv_x,
            gram_diag,
            z,
            step,
            ahead,
            ungated,
            r_spread,
            target_kish,
            smoothed,
            span_closed,
        } = self;
        *read_copy = None;
        ys.clear();
        lost.clear();
        for v in [
            r,
            sig,
            noise_sig,
            zs,
            tn,
            infl,
            row_infl,
            eps,
            r_defl,
            of_robust,
            gram_h,
            gram_g_inv_x,
            gram_diag,
            z,
            ungated,
            r_spread,
            target_kish,
        ] {
            v.clear();
        }
        clear_step(step);
        clear_step(ahead);
        let rheon_core::Smoothed {
            emitted,
            label,
            held,
            coef,
            var,
        } = smoothed;
        emitted.clear();
        label.clear();
        held.clear();
        coef.clear();
        var.clear();
        span_closed.clear();
    }
}

/// `step` as [`rheon_core::Step::default`] has it, its buffers' room kept.
fn clear_step(step: &mut rheon_core::Step) {
    let rheon_core::Step {
        pred,
        n_eff,
        extra,
        withheld,
        target_n_eff,
        target_kish,
    } = step;
    let fresh = rheon_core::Step::default();
    pred.clear();
    target_n_eff.clear();
    target_kish.clear();
    *n_eff = fresh.n_eff;
    *extra = fresh.extra;
    *withheld = fresh.withheld;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A set given back is a fresh set with its room kept: every buffer
    /// empty, the step's scalars as `Step::default` has them.
    #[test]
    fn a_set_given_back_is_cleared_to_a_fresh_one() {
        let mut copies = Vec::new();
        let mut lease = Lease::take(2, &mut copies);
        for s in lease.sets() {
            s.ys.push(Some(1.0));
            s.r.push(2.0);
            s.z.push(3.0);
            s.step.pred.push(4.0);
            s.step.n_eff = 5.0;
            s.step.target_n_eff.push(6.0);
            s.smoothed.coef.push(7.0);
            s.ahead.pred.push(8.0);
            s.ahead.n_eff = 9.0;
        }
        drop(lease);
        let mut again = Lease::take(3, &mut copies);
        for s in again.sets() {
            assert!(s.ys.is_empty() && s.r.is_empty() && s.z.is_empty());
            assert!(s.step.pred.is_empty() && s.step.target_n_eff.is_empty());
            assert_eq!(
                s.step.n_eff.to_bits(),
                rheon_core::Step::default().n_eff.to_bits()
            );
            assert!(s.smoothed.coef.is_empty());
            assert!(s.ahead.pred.is_empty() && s.ahead.n_eff.to_bits() == s.step.n_eff.to_bits());
        }
        assert!(again.sets()[0].r.capacity() >= 1, "the room is kept");
        again.give_back(&mut copies);
        assert!(copies.is_empty(), "no copy, no list");
    }
}
