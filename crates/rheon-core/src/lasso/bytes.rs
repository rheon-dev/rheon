//! What a window's ring grows by, in bytes: the next snapshot's, and the most
//! that late rows add to those it holds.

use super::Lasso;

impl Lasso {
    /// The bytes of the snapshot the window's ring would take of the model
    /// as it stands, undecayed, with the low parts a window without decay
    /// keeps from its first row: what its shadow sizes the next one by.
    pub(super) fn next_bytes(&self) -> usize {
        let acc = self.acc.snapshot_bytes(false, !self.cfg.decay.decays());
        acc + crate::window::floats(&self.sel_w)
            + self
                .sel_err
                .iter()
                .map(|e| crate::window::floats(e))
                .sum::<usize>()
    }

    /// [`crate::OnlineModel::window_could_outgrow`]: a Gram a target where a row
    /// can part them.
    pub(super) fn could_outgrow(&self, rows: usize, growth: crate::WindowGrowth) -> Option<usize> {
        let win = self.win.as_ref()?;
        if !growth.parts || self.cfg.target_gaps == crate::gaps::TargetGaps::Pairwise {
            return None;
        }
        let lows = !self.cfg.decay.decays();
        let now = self.acc.snapshot_bytes(false, lows);
        let most = self.acc.snapshot_bytes(true, lows);
        let next = self.next_bytes();
        win.snaps.could_outgrow(rows, next, next - now + most)
    }
}
