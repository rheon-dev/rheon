//! Per-target kept band system (`BandSystem`, `BandSystems`) and rank-one
//! updates between solves for `quantile` regression.

use serde::{Deserialize, Serialize};

use super::{Robust, RobustLoss, SolveScratch};
use crate::SpdFactor;
use crate::solve::QuadWork;

/// A target's band system as a solve factorizes it -- `A`, the band Gram
/// over the kept columns, scaled, with the ridge on its diagonal -- the
/// columns kept and their scales: what a nudge reads its row's full leverage
/// from (review 2026-10-05, TC1b). `factor` is `None` where no column was
/// kept: a step then moves the intercept alone, and through the origin
/// nothing. A scale of a column not kept can be infinite (a variance that
/// overflowed), so the scales are written with [`crate::humanfloat`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct BandSystem {
    pub(super) factor: Option<SpdFactor>,
    pub(super) keep: Vec<usize>,
    #[serde(with = "crate::humanfloat::vec_f64_or_tag")]
    pub(super) s: Vec<f64>,
}

/// Each target's [`BandSystem`], kept for the nudges between solves: decay
/// moves neither the band Gram's moments nor `A`, and a row inside the band
/// moves the Gram, and the system with it where the move is exact
/// ([`Robust::move_band_system`]) or drops it, for the next nudge to build
/// again (task 170). Only a quantile fit keeps one: its nudges are the one
/// reader. State since schema 33: a system kept from a solve or built at a
/// nudge holds the Gram's system to the bit, but one a band row moved holds
/// it to rounding ([`SpdFactor::MAX_MOVES`]), and a model restored without
/// it built a fresh one where the saved model read the moved one, so a
/// resumed fit at `ridge = 0` parted from the uninterrupted one by a
/// rounding (`1e-13`). Saved, a restored model reads the factor the saved
/// one held, its moves and its cap with it, and two models with different
/// systems are not equal. A model state written before 33 carries none,
/// and its first nudge builds one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct BandSystems(pub(super) Vec<Option<BandSystem>>);

impl BandSystems {
    /// Target `j`'s slot among `n`, the slots made on first use (a model
    /// state written before schema 33 carries none).
    pub(super) fn slot(&mut self, n: usize, j: usize) -> &mut Option<BandSystem> {
        if self.0.len() != n {
            self.0 = vec![None; n];
        }
        &mut self.0[j]
    }
}

/// A nudge's working space, kept between rows so that reading a row's
/// leverage allocates nothing ([`Robust::nudge_movement`]): the row's scaled
/// deviations, and the column their quadratic form is solved in. Not state,
/// and equal whatever it holds.
#[derive(Debug, Clone, Default)]
pub(super) struct NudgeScratch {
    pub(super) u: Vec<f64>,
    pub(super) work: QuadWork,
}

impl PartialEq for NudgeScratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Robust {
    /// Keep target `j`'s band system from its solve for the nudges that
    /// follow: the kept columns and scales in `sc`, and a copy of the
    /// solve's factor, `None` where no column was kept. Only a quantile fit
    /// nudges, so only a quantile fit keeps one; a Huber fit's would be
    /// state that nothing reads (task 170). The system is written into the
    /// one the target holds, where it holds one, and a factor into its
    /// factor of the same order: the same system as a new one.
    pub(super) fn keep_band_system(
        &mut self,
        j: usize,
        sc: &mut SolveScratch,
        factor: Option<&SpdFactor>,
    ) {
        let slot = self.systems.slot(self.cfg.n_targets, j);
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            *slot = None;
            return;
        }
        // Else into the lists of the one a band row last dropped.
        let sys = slot.get_or_insert_with(|| {
            sc.band.take().unwrap_or_else(|| BandSystem {
                factor: None,
                keep: Vec::new(),
                s: Vec::new(),
            })
        });
        sys.keep.clone_from(&sc.keep);
        sys.s.clone_from(&sc.s);
        match (factor, &mut sys.factor) {
            (Some(f), Some(held)) => held.clone_from(f),
            (f, held) => *held = f.cloned(),
        }
    }

    /// The step a row inside the band makes to target `j`'s kept band
    /// system, read before the Gram moves: `v` with `A' = a·A + v vᵀ` before
    /// any rescaling, or `None` where no move is exact or wanted (task 170).
    ///
    /// The row moves the mean-form Gram as `EwCov::update` does, with the
    /// row's `a` and `b` and its deviations `d` from the means before it:
    /// the centred `C' = a·C + a·b·d dᵀ`, and through the origin, where the
    /// system is the raw Gram `R = C + m mᵀ` and `m' = m + b·d`, `R' = a·R +
    /// b·z zᵀ`, since `a + b = 1`. The scaled system is `A = D⁻¹ C D⁻¹ + r·I`
    /// (`R` through the origin), `D` the scales, so with `ũ = D⁻¹d` (`D⁻¹z`)
    /// `A' = E (a·(A − r·I) + v vᵀ) E + r·I` with `v = √(a·b)·ũ` (`√b·ũ`)
    /// and `E = D'⁻¹D`, the scales' change, the identity unstandardized. A
    /// ridge `r > 0` leaves a diagonal shift `(1 − a)·r·I` over the move,
    /// which no `O(k²)` move makes, so the move is exact only at `r = 0`.
    /// It is wanted only by the quantile loss, whose nudges read the system;
    /// a Huber fit drops it, as every model did before.
    pub(super) fn band_step(&self, j: usize, a: f64, b: f64) -> Option<Vec<f64>> {
        if self.cfg.ridge != 0.0 || !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            return None;
        }
        let sys = self.systems.0.get(j)?.as_ref()?;
        if !sys.factor.as_ref()?.can_move() {
            return None;
        }
        let cov = &self.cov[j];
        Some(if self.cfg.fit_intercept {
            let root = (a * b).sqrt();
            sys.keep
                .iter()
                .map(|&i| root * (cov.deviation(i + 1, self.zbuf[i + 1]) / sys.s[i]))
                .collect()
        } else {
            let root = b.sqrt();
            sys.keep
                .iter()
                .map(|&i| root * (self.zbuf[i] / sys.s[i]))
                .collect()
        })
    }

    /// Target `j`'s kept band system after a row inside the band moved its
    /// Gram, the row's step read before by [`Self::band_step`]: moved in
    /// `O(k²)` -- the factor updated by `a` and the step, then rescaled by
    /// the scales' change under `standardize` -- where the move is exact,
    /// else dropped for the next nudge to build again. Unstandardized the
    /// scales and columns cannot change; standardized, a column the Gram
    /// now keeps or no longer keeps changes the system's shape, which no
    /// move makes. A factor that refuses its move -- jittered, at its cap of
    /// moves, or left with a pivot that is not a positive number -- is
    /// dropped too (`SpdFactor::updated`).
    pub(super) fn move_band_system(&mut self, j: usize, a: f64, step: Option<Vec<f64>>) {
        let n = self.cfg.n_targets;
        if step.is_some() && self.scales_relative() {
            self.flush_spread_scale_target(j);
        }
        let moved = step.and_then(|mut v| {
            let mut sys = self.systems.slot(n, j).take()?;
            let mut factor = sys.factor.take()?.updated(a, &mut v)?;
            if self.scales_relative() {
                let mut sc = std::mem::take(&mut self.scratch);
                self.band_scales_into(j, &mut sc.s, &mut sc.keep);
                let next_factor = if sc.keep != sys.keep {
                    None
                } else {
                    sc.inv_s.clear();
                    sc.inv_s.extend(sc.keep.iter().map(|&i| sys.s[i] / sc.s[i]));
                    factor.congruent(&sc.inv_s)
                };
                if let Some(f) = next_factor {
                    sys.s.clear();
                    sys.s.extend_from_slice(&sc.s);
                    self.scratch = sc;
                    factor = f;
                } else {
                    self.scratch = sc;
                    return None;
                }
            }
            sys.factor = Some(factor);
            Some(sys)
        });
        // A system the row dropped is the next build's: its factor a spare,
        // its lists the next system's.
        if let Some(mut old) = std::mem::replace(self.systems.slot(n, j), moved) {
            if let Some(f) = old.factor.take() {
                self.scratch.give(f);
            }
            self.scratch.band = Some(old);
        }
    }
}
