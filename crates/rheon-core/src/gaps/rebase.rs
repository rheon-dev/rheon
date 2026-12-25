//! The regressions' sums rebuilt at their window's scale
//! ([`crate::window::rebase`]): the Grams, the cross-moments and the targets'
//! moments, live and in each snapshot.

use super::*;
use crate::window::rebase::{
    ByWeight, Loss, loss, mean_left, moments_loss, moments_stay, shares, target_stays, unproven,
    variance, weight_left,
};

impl Acc {
    /// The worst [`Loss`] over every Gram's features and every target's
    /// variance with the snapshot `old` subtracted, `f` the decay since.
    /// `None` while a block holds rows, whose moments are not yet read.
    ///
    /// The targets keep no runs, so one that held a value over the window and
    /// one whose spread is lost both leave a remainder of rounding. The
    /// cross-moments part them: they are linear in the target and keep digits
    /// where its square has none, and a target that does not move has none
    /// (Cauchy-Schwarz). So a target's loss is `All` only where a
    /// cross-moment stands above its own rounding ([`Self::moves_with_a_slot`]),
    /// and otherwise what [`unproven`] says.
    pub(crate) fn loss(&self, old: &AccSnap, f: f64) -> Loss {
        let (Some(told), false) = (old.tm.as_ref(), self.grams.has_pending()) else {
            return Loss::None;
        };
        if old.is_empty() {
            return Loss::None;
        }
        let mut worst = Loss::None;
        for (g, gram) in self.grams.grams.iter().enumerate() {
            if let Some(then) = self.grams.ancestor(g, &old.grams.of, &old.grams.grams) {
                worst = worst.max(moments_loss(gram, then, f));
            }
        }
        for j in 0..self.wj.len() {
            let Some((ratio, g)) = shares(self.wj[j], f * old.wj[j]) else {
                continue;
            };
            if !self.holds_rows_of(old, j) {
                continue;
            }
            let (c, c_old, d) = self.tm.against(told, j);
            let (before, left) = variance((ratio, g), c, c_old, d);
            if loss(before, left, 0) == Loss::None {
                continue;
            }
            let rows = self.window_rows_of(old, j);
            let q = crate::sqsum::window_q(
                self.tm.q_value(j),
                self.tm.q_lo_value(j),
                told.q_value(j),
                told.q_lo_value(j),
                f,
                Some(rows),
            );
            let w = self.wj[j] - f * old.wj[j];
            let l = ByWeight::of(g, rows, self.cross.nj[j], w, Some(q)).loss(before, left, rows);
            worst = worst.max(match l {
                Loss::All if !self.moves_with_a_slot(old, j, (ratio, g), before, rows) => {
                    let m = (self.tm.means()[j], told.means()[j]);
                    let (mean, rounding) = mean_left((ratio, g), m, before, rows);
                    unproven(mean, rounding)
                }
                l => l,
            });
        }
        worst
    }

    /// Whether every feature and target keeps every edge up to the snapshot
    /// `mid` from the mark ([`crate::window::rebase::Guard`]).
    pub(crate) fn stays(&self, mid: &AccSnap, f: f64) -> bool {
        let Some(then) = mid.tm.as_ref() else {
            return false;
        };
        !self.grams.has_pending()
            && self.grams.grams.iter().enumerate().all(|(g, gram)| {
                self.grams
                    .ancestor(g, &mid.grams.of, &mid.grams.grams)
                    .is_some_and(|m| moments_stay(gram, m, f))
            })
            && (0..self.wj.len()).all(|j| {
                self.holds_rows_of(mid, j)
                    && shares(self.wj[j], f * mid.wj[j])
                        .is_some_and(|s| target_stays(s, self.tm.against(then, j)))
            })
    }

    /// Whether some cross-moment of target `j` inside the window stands above
    /// its rounding ([`Self::loss`]): `n ε` of `√(B_x·B_y)`, what the `n` rows
    /// left in it, of the terms subtracted, and of the means at their level,
    /// `ratio·g·|d_z|·|ȳ|` and its like, as [`crate::truncated`]'s bound.
    fn moves_with_a_slot(
        &self,
        old: &AccSnap,
        j: usize,
        (ratio, g): (f64, f64),
        before: f64,
        rows: u64,
    ) -> bool {
        let (now, then) = (&self.cross, &old.cross);
        let gram = &self.grams.grams[self.grams.of[j]];
        let dy = then.my[j] - now.my[j];
        gram.vars().enumerate().any(|(i, v)| {
            let dz = then.mj[j][i] - now.mj[j][i];
            let left = g * now.c[j][i] - ratio * then.c[j][i] - ratio * g * dz * dy;
            let terms = g * now.c[j][i].abs() + ratio * then.c[j][i].abs();
            let my = now.my[j].abs() + then.my[j].abs();
            let mz = now.mj[j][i].abs() + then.mj[j][i].abs();
            let level = ratio * g * (dz.abs() * my + dy.abs() * mz);
            let whole = (g * v).sqrt() * before.sqrt() + terms + level;
            left.abs() > rows.max(64) as f64 * f64::EPSILON * whole
        })
    }

    /// The live sums made the window's, `view` being [`Self::window_into`]'s:
    /// what a read of the window reads does not change. The counts of rows
    /// stand.
    pub(crate) fn stand_on(&mut self, view: &AccView) {
        for (g, v) in self.grams.grams.iter_mut().zip(&view.grams) {
            g.stand_on(v);
        }
        self.wj.clone_from(&view.wj);
        self.cross.stand_on(&view.cross);
        if let Some(tm) = &view.tm {
            self.tm.stand_on(tm);
        }
    }

    /// The live sums with no row in them, the counts of rows as they stand.
    pub(crate) fn start_over(&mut self) {
        self.grams.grams.iter_mut().for_each(EwCov::start_over);
        self.wj.fill(0.0);
        let none = Cross::new(self.wj.len(), self.cross.m.len());
        self.cross.stand_on(&none);
        self.tm.start_over();
    }
}

impl Cross {
    /// The moments of `view`, with the counts of rows kept.
    fn stand_on(&mut self, view: &Cross) {
        let (nj, n) = (std::mem::take(&mut self.nj), self.n);
        self.clone_from(view);
        (self.nj, self.n) = (nj, n);
    }
}

impl AccSnap {
    /// This snapshot with the ring's edge `base` subtracted, `f` the decay
    /// from its row to this one's, as [`Acc::window_into`] subtracts it from
    /// the live sums; the counts of rows stand.
    pub(crate) fn less(&mut self, base: &AccSnap, f: f64, work: &mut TruncWork) {
        let targets = self.wj.len();
        let per: Vec<Option<(f64, f64)>> = (0..targets)
            .map(|j| {
                let rows = self.cross.nj[j] > base.cross.nj[j];
                shares(self.wj[j], f * base.wj[j]).filter(|_| rows)
            })
            .collect();
        for g in 0..self.grams.grams.len() {
            let reads = self.grams.of.iter().position(|&o| o == g);
            let then = reads.and_then(|j| base.grams.grams.get(*base.grams.of.get(j)?));
            if let Some(then) = then {
                self.grams.grams[g].less(then, f, work);
            }
        }
        let mut wj = vec![0.0; targets];
        for (j, w) in wj.iter_mut().enumerate() {
            if per[j].is_some() {
                *w = weight_left(self.wj[j], f * base.wj[j]);
            }
        }
        if let (Some(tm), Some(then)) = (self.tm.as_mut(), base.tm.as_ref()) {
            let mut left = TargetMoments::new(0);
            let rows = |j: usize| self.cross.nj[j].saturating_sub(base.cross.nj[j]) as f64;
            tm.truncated_into(then, f, &per, |j| Some((wj[j], rows(j))), &mut left);
            tm.stand_on(&left);
        }
        let mut left = Cross::new(targets, self.cross.m.len());
        if self.cross.n > base.cross.n {
            self.cross.truncated_into(&base.cross, f, &per, &mut left);
        }
        self.cross.stand_on(&left);
        // A snapshot keeps no low parts ([`Acc::snapshot`]).
        self.cross.m_lo = Vec::new();
        self.cross.my_lo = Vec::new();
        self.cross.mj_lo = Vec::new();
        self.wj = wj;
    }
}
