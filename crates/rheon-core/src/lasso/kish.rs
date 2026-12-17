//! Each target's Kish size, `(Σw)²/Σw²` of the rows its fit is read from:
//! what the default `min_weight` floor reads, target by target, in the
//! model's step and its read alike, so the two agree on which targets a
//! row serves. Split from `lasso.rs` to keep it under the repository's
//! file-size cap.

use super::Lasso;
use crate::EwCov;
use crate::sqsum::kish_meets;

impl Lasso {
    /// Each target's Kish size before the row, in target order, with
    /// nothing allocated; `None` where the floor reads the weight instead.
    pub(super) fn kish_sizes(&self) -> Option<impl Iterator<Item = f64> + '_> {
        if !self.min_weight_kish {
            return None;
        }
        let cut = self.win.as_ref().and_then(|win| {
            win.snaps
                .cut(win.clock, self.cfg.decay, 0)
                .filter(|(_, old)| !old.acc.is_empty())
        });
        Some((0..self.cfg.n_targets).map(move |j| {
            let g = self.acc.grams.of[j];
            match &cut {
                Some((f, old)) => self.acc.window_kish_of(&old.acc, *f, g),
                None => EwCov::n_kish(&self.acc.grams.grams[g]),
            }
            .unwrap_or(0.0)
        }))
    }

    /// Each target's Kish size before the row, into `out`; `false`, with
    /// `out` empty, where the floor reads the weight instead.
    pub(super) fn targets_kish(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.kish_sizes() {
            Some(sizes) => {
                out.extend(sizes);
                true
            }
            None => false,
        }
    }

    /// Whether the floor withholds some of the row's predictions: under the
    /// default floor, a target short of it by its Kish size in `sizes` (the
    /// step's, which `step_into` fills before the row; read here where it
    /// is not filled); otherwise every target, by the weight `n_eff`.
    pub(super) fn floor_withholds(&self, n_eff: f64, sizes: &mut Vec<f64>) -> bool {
        if !self.min_weight_kish {
            return n_eff < self.cfg.min_weight;
        }
        if sizes.len() != self.cfg.n_targets {
            self.targets_kish(sizes);
        }
        sizes.iter().any(|&n| !kish_meets(n, self.cfg.min_weight))
    }

    /// Withhold the predictions [`Lasso::floor_withholds`] found short:
    /// every one where `sizes` is empty, else each short target's `np`.
    pub(super) fn withhold_short(&self, sizes: &[f64], pred: &mut [f64], np: usize) {
        if sizes.is_empty() {
            pred.fill(f64::NAN);
        }
        for (j, &n) in sizes.iter().enumerate() {
            if !kish_meets(n, self.cfg.min_weight) {
                pred[j * np..(j + 1) * np].fill(f64::NAN);
            }
        }
    }

    /// Whether the floor serves a target of Kish size `size` (`None`: the
    /// floor reads the weight, checked by the caller).
    pub(super) fn kish_serves(&self, size: Option<f64>) -> bool {
        size.is_none_or(|n| kish_meets(n, self.cfg.min_weight))
    }
}
