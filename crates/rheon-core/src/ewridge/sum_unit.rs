//! The sum-scale prior's size for [`EwRidge`] (PLAN 788): under
//! `ridge_scale`, `ridge` counts pseudo-rows of each target's decayed mean
//! weight `m_j = Σ λ^a w / Σ λ^a` over the rows of weight above 0 its Gram
//! learned ([`crate::own_size`]), so a factor on every weight moves no fit.

use super::*;

impl EwRidge {
    /// Under `ridge_scale`, target `j`'s rows' mean weight ([`Self::own_size`]):
    /// the size of a pseudo-row of the sum-scale prior. 1 to the bit while
    /// every weight has been 0 or 1.
    #[inline]
    pub(crate) fn sum_unit(&self, j: usize) -> f64 {
        self.own_size
            .as_deref()
            .map_or(1.0, |v| crate::own_size::of(v, j))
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

    /// Under `ridge_scale`, each target's mean weight after a row of
    /// `weight` at decay `lam` ([`Self::sum_unit`]), before the Grams learn
    /// it: a target whose Gram learns the row (every one under `pairwise`,
    /// one present under `own_rows`) steps over the weight its Gram held,
    /// aged as the Gram ages it ([`crate::gaps::decay_into`]).
    #[allow(clippy::box_collection)]
    pub(super) fn learn_sum_units(
        own_size: &mut Option<Box<Vec<f64>>>,
        acc: &Acc,
        y: &[Option<f64>],
        lam: f64,
        weight: f64,
        gaps: crate::gaps::TargetGaps,
    ) {
        // A weight that is not above 0 (NaN included) teaches no mean.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(weight > 0.0) {
            return;
        }
        let m = y.len();
        for (j, yj) in y.iter().enumerate() {
            if gaps != crate::gaps::TargetGaps::Pairwise && yj.is_none() {
                continue;
            }
            let held = acc.grams.grams[acc.grams.of[j]].n_eff();
            let l = crate::gaps::decay_into(lam, held, weight);
            let at = own_size
                .as_deref()
                .map_or(1.0, |v| crate::own_size::of(v, j));
            let next = crate::own_size::after(at, l * held, weight);
            if next != at {
                crate::own_size::set(own_size.get_or_insert_with(Default::default), m, j, next);
            }
        }
    }
}
