//! `spectral`'s window cut at the row read (PLAN 688; `ewridge`'s `settle`
//! module has the account): the closed blocks whose first row has left the
//! window at the read are taken out of the total there, as a learned row
//! takes them out, and where even the open block has left, the read is of
//! no row. Nothing is solved, so there is no fit to bring due.

use super::*;

impl Spectral {
    pub(super) fn next_stamp(&self, d_clock: f64) -> Option<crate::Stamp> {
        let win = self.win.as_ref()?;
        Some(win.ring.next_at(win.clock, d_clock).stamp)
    }

    pub(super) fn settle_at(&mut self, now: crate::Stamp) {
        let cfg = &self.cfg;
        let Some(win) = self.win.as_mut() else {
            return;
        };
        let Some(width) = cfg.window else {
            return;
        };
        let bytes = block_bytes(cfg);
        if !win.ring.settle(now, win.clock, || BlockMark(bytes)) {
            return;
        }
        let closed = if win.closed_both {
            crate::WindowClosed::Both
        } else {
            crate::WindowClosed::Right
        };
        let tau = win.clock;
        let (mut residue, mut gone) = (false, false);
        while win.blocks.len() > 1
            && win.blocks.front().is_some_and(|b| match b.stamp {
                Some(st) => closed.has_left(now, st, width),
                None => left(win.closed_both, tau - b.origin, width),
            })
        {
            let b = win.blocks.pop_front().expect("a block");
            let g = cfg.decay.factor(tau - b.last);
            add_turned(&mut win.total, &b, cfg, b.origin - win.reference, g, -1.0);
            win.total_w -= g * b.w;
            residue = residue || Self::left_a_residue(win, &b, g, cfg);
            gone = true;
        }
        if win.blocks.len() == 1 {
            for t in &mut win.total {
                t.zero();
            }
            win.total_w = 0.0;
        } else if residue {
            #[cfg(test)]
            RESIDUE_RETOTALS.with(|c| c.set(c.get() + 1));
            Self::retotal(win, cfg, &mut self.anchors);
        }
        if gone {
            // A window left at a level by the rows that went (PLAN 796).
            Self::level_at_cut(win, cfg, &mut self.anchors);
        }
    }

    pub(super) fn settle_for_step(&mut self, d_clock: f64) {
        if let Some(now) = self.next_stamp(d_clock) {
            self.settle_at(now);
        }
    }

    /// Whether the last read left no row inside the window.
    pub(super) fn emptied(&self) -> bool {
        self.win.as_ref().is_some_and(|w| w.ring.is_emptied())
    }

    /// The copy a read at `now` reads, where it differs from the model.
    pub(super) fn copy_read_at(&self, now: crate::Stamp) -> Option<Self> {
        if !self.win.as_ref()?.ring.moves_at(now) {
            return None;
        }
        let mut copy = self.clone();
        copy.settle_at(now);
        Some(copy)
    }

    pub(super) fn cut_key(&self, now: crate::Stamp) -> Option<crate::CutKey> {
        let win = self.win.as_ref()?;
        win.ring.moves_at(now).then(|| win.ring.cut_key_at(now))
    }

    pub(super) fn cut_key_holds(&self, now: crate::Stamp, key: &crate::CutKey) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| win.ring.moves_at(now) && win.ring.cut_holds(now, key))
    }

    /// [`crate::OnlineModel::predict`] of the model as it stands.
    pub(super) fn predict_settled(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        let mut view = ViewKept::default();
        self.view_into(&mut view);
        self.read(&view, &mut out);
        out
    }
}
