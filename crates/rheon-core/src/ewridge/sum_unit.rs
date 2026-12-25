//! The size of a pseudo-row for [`EwRidge`]'s priors on the sum scale (PLAN
//! 788, 802): `ridge` under `ridge_scale`, and `prior_weight`, count
//! pseudo-rows of each target's decayed mean weight `m_j = Σ λ^a w / Σ λ^a`
//! over the rows of weight above 0 its fit is read from
//! ([`crate::own_size`]), so a factor on every weight moves no fit.

use super::*;

impl EwRidge {
    /// Target `j`'s rows' mean weight over every row so far
    /// ([`Self::own_size`]): the size of a pseudo-row of the sum-scale
    /// ridge. 1 to the bit while
    /// every weight has been 0 or 1.
    #[inline]
    pub(crate) fn sum_unit(&self, j: usize) -> f64 {
        self.own_size
            .as_deref()
            .map_or(1.0, |v| crate::own_size::of(v, j))
    }

    /// Every target's, empty while each is 1.
    #[inline]
    pub(super) fn own_sizes(&self) -> &[f64] {
        self.own_size.as_deref().map_or(&[], Vec::as_slice)
    }

    /// [`Self::sum_unit`] of a Gram read by `readers`: the same for each,
    /// since they learned the same rows.
    #[inline]
    pub(crate) fn sum_unit_of(&self, readers: &[usize]) -> f64 {
        readers.first().map_or(1.0, |&j| self.sum_unit(j))
    }

    /// Under `ridge_scale`, each target's rows' weight and mean weight, `(W,
    /// m)`, the weight its Gram holds: what a shard merge pools.
    pub(crate) fn sum_unit_parts(&self) -> Vec<(f64, f64)> {
        let g = &self.acc.grams;
        (0..self.cfg.n_targets)
            .map(|j| (g.grams[g.of[j]].n_eff(), self.sum_unit(j)))
            .collect()
    }

    /// Set the targets' mean weights a shard merge pooled, and solve at
    /// them.
    pub(crate) fn set_sum_units(&mut self, m: Vec<f64>) {
        self.own_size = (!crate::own_size::unit(&m)).then(|| Box::new(m));
        self.solve();
    }

    /// Target `j`'s prior weight as its solve adds it (PLAN 802):
    /// `prior_weight` pseudo-rows of the rows' mean weight, `τ m_j`
    /// ([`Self::prior_unit`]). `prior_weight` to the bit while every weight
    /// has been 0 or 1.
    #[inline]
    pub(super) fn prior_tau(&self, j: usize) -> Option<f64> {
        self.cfg.prior_weight.map(|tau| tau * self.prior_unit(j))
    }

    /// The mean weight of the rows target `j`'s fit is read from, the size
    /// of one of `prior_weight`'s pseudo-rows: [`Self::sum_unit`], and in a
    /// window the mean of the rows inside it,
    ///
    /// ```text
    /// m = (W − f W_u) / (W/m − f W_u/m_u)
    /// ```
    ///
    /// `W_u` and `m_u` the target's at the window's edge and `f` their decay
    /// since: each term of the denominator is a decayed count of rows, as
    /// each of the numerator is a decayed weight. The mean over every row
    /// would size a window's prior by rows that have left it.
    pub(super) fn prior_unit(&self, j: usize) -> f64 {
        if self.own_size.is_none() {
            return 1.0;
        }
        let live = self.sum_unit(j);
        let Some((f, old)) = self
            .win
            .as_ref()
            .and_then(|win| win.snaps.cut(win.clock, self.cfg.decay, 0))
        else {
            return live;
        };
        let (w, w_old) = (self.acc.wj[j], old.acc.weight_of(j));
        let count = w / live - f * w_old / crate::own_size::of(&old.own_size, j);
        let m = (w - f * w_old) / count;
        // A target with no row inside has no fit, and one whose sums cancel
        // to the rounding no mean: the mean over its rows so far.
        if count > 0.0 && m.is_finite() && m > 0.0 {
            m
        } else {
            live
        }
    }

    /// Each target's mean weight after a row of `weight` at decay `lam`
    /// ([`Self::sum_unit`]), before the sums learn it, where the fit reads
    /// one (`ridge_scale` or `prior_weight`). Under `ridge_scale` a target
    /// whose Gram learns the row (every one under `pairwise`, one present
    /// under `own_rows`) steps over the weight its Gram held; under
    /// `prior_weight` alone, a target present on it over its own weight. Each
    /// is aged as its sums age it ([`crate::gaps::decay_into`]). `late` is a
    /// late row's age ([`crate::own_size::after_late`]).
    #[allow(clippy::box_collection)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn learn_sum_units(
        own_size: &mut Option<Box<Vec<f64>>>,
        acc: &Acc,
        cfg: &EwRidgeCfg,
        y: &[Option<f64>],
        lam: f64,
        weight: f64,
        late: Option<f64>,
    ) {
        // A weight that is not above 0 (NaN included) teaches no mean.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(weight > 0.0) || !(cfg.ridge_scale || cfg.prior_weight.is_some()) {
            return;
        }
        let m = y.len();
        let every = cfg.ridge_scale && cfg.target_gaps == TargetGaps::Pairwise;
        for (j, yj) in y.iter().enumerate() {
            if !every && yj.is_none() {
                continue;
            }
            let held = if cfg.ridge_scale {
                acc.grams.grams[acc.grams.of[j]].n_eff()
            } else {
                acc.wj[j]
            };
            let l = crate::gaps::decay_into(lam, held, weight);
            let at = own_size
                .as_deref()
                .map_or(1.0, |v| crate::own_size::of(v, j));
            let next = match late {
                None => crate::own_size::after(at, l * held, weight),
                Some(age) => crate::own_size::after_late(at, l * held, weight, age),
            };
            if next != at {
                crate::own_size::set(own_size.get_or_insert_with(Default::default), m, j, next);
            }
        }
    }
}
