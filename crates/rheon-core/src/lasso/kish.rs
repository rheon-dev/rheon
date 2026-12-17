//! Each target's Kish size, `(Σw)²/Σw²` of the rows its fit is read from:
//! what the default `min_weight` floor reads, target by target, in the
//! model's step and its read alike, so the two agree on which targets a
//! row serves. Split from `lasso.rs` to keep it under the repository's
//! file-size cap.

use super::Lasso;
use crate::EwCov;
use crate::sqsum::kish_meets;

impl Lasso {
    /// Each target's Kish size before the row, into `out`; `false`, with
    /// `out` empty, where the floor reads the weight instead.
    pub(super) fn targets_kish(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.min_weight_kish {
            return false;
        }
        // Each target's alone, so a row reads them with nothing allocated.
        let cut = self.win.as_ref().and_then(|win| {
            win.snaps
                .cut(win.clock, self.cfg.decay, 0)
                .filter(|(_, old)| !old.acc.is_empty())
        });
        out.extend((0..self.cfg.n_targets).map(|j| {
            let g = self.acc.grams.of[j];
            match &cut {
                Some((f, old)) => self.acc.window_kish_of(&old.acc, *f, g),
                None => EwCov::n_kish(&self.acc.grams.grams[g]),
            }
            .unwrap_or(0.0)
        }));
        true
    }

    /// Whether the floor withholds some of the row's predictions: under the
    /// default floor, a target short of it by its Kish size (the sizes left
    /// in `short`); otherwise every target, by the weight `n_eff` (`short`
    /// left empty).
    pub(super) fn floor_withholds(&self, n_eff: f64, short: &mut Vec<f64>) -> bool {
        if self.targets_kish(short) {
            short.iter().any(|&n| !kish_meets(n, self.cfg.min_weight))
        } else {
            n_eff < self.cfg.min_weight
        }
    }

    /// Withhold the predictions [`Lasso::floor_withholds`] found short:
    /// every one where `short` is empty, else each short target's `np`.
    pub(super) fn withhold_short(&self, short: &[f64], pred: &mut [f64], np: usize) {
        if short.is_empty() {
            pred.fill(f64::NAN);
        }
        for (j, &n) in short.iter().enumerate() {
            if !kish_meets(n, self.cfg.min_weight) {
                pred[j * np..(j + 1) * np].fill(f64::NAN);
            }
        }
    }

    /// Whether target `j`'s prediction is served under the default floor
    /// read by `kish` (always where the floor reads the weight).
    pub(super) fn kish_serves(&self, by_kish: bool, kish: &[f64], j: usize) -> bool {
        !by_kish || kish_meets(kish[j], self.cfg.min_weight)
    }
}
