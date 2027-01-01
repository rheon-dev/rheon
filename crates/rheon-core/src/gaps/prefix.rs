//! What a state saved before a window's sums were its own needs to be read
//! once, on its load ([`AccSnap::of_prefix`]): each entry of its ring held
//! every row before one of the window's, and the window was the live sums
//! less that, by the pooling identity backwards, with a floor under each
//! number for the digits the difference had lost.

use super::*;
use crate::window::{EMPTY_FRACTION, TruncWork};

/// The accumulators inside a window as the live ones less a snapshot.
#[derive(Default)]
pub(super) struct PrefixView {
    pub(super) grams: Vec<EwCov>,
    pub(super) wj: Vec<f64>,
    pub(super) cross: Cross,
    pub(super) tm: Option<TargetMoments>,
    /// Each target's share of the window's weight, and the buffers the Grams
    /// are truncated in.
    per: Vec<Option<(f64, f64)>>,
    work: TruncWork,
}

impl PrefixView {
    /// Per target, whether its variance over the window is lost rather than
    /// 0: the target moved there, and a value far off that has left the
    /// window took every digit of its variance ([`Acc::target_moved`];
    /// PLAN 981). Read off the view, whose covariances are 0 for a target
    /// with no variance unless it moved.
    pub(super) fn spreads_lost(&self) -> Vec<bool> {
        (0..self.wj.len())
            .map(|j| {
                self.tm.as_ref().is_some_and(|tm| tm.vars()[j] == 0.0)
                    && self.cross.c[j].iter().any(|&c| c != 0.0)
            })
            .collect()
    }
}

impl Cross {
    /// The rows after a snapshot `old`, `f` the decay since it, as
    /// `crate::truncated` takes them from a Gram: `None` when no weight is
    /// left inside the window. With `ratio = W_u/W_R` over every row and
    /// `per[j] = (ratio_j, g_j)` -- `W_u,j/W_R,j` and `W_j/W_R,j` -- over
    /// target `j`'s own (`None` where nothing of it is left), the pooling
    /// identity again, `c_R = g_j·c − ratio_j·c_u − ratio_j·g_j·(m_j,u −
    /// m_j)(ȳ_u − ȳ)`, and every mean by `x_R = x − ratio·(x_u − x)` at its
    /// own ratio. The snapshot's means are read as the doubles it holds.
    /// Into `out`, written over in place once it has the shape
    /// ([`Self::reset`]); `false`, and `out` not touched, where that is `None`.
    fn truncated_into(
        &self,
        old: &Self,
        f: f64,
        per: &[Option<(f64, f64)>],
        out: &mut Self,
    ) -> bool {
        let w_old = f * old.w;
        let w = self.w - w_old;
        if w <= EMPTY_FRACTION * self.w || !w.is_finite() {
            return false;
        }
        let ratio = w_old / w;
        Self::reset(out, self.my.len(), self.m.len());
        out.w = w;
        for ((o, m), mu) in out.m.iter_mut().zip(&self.m).zip(&old.m) {
            *o = m - ratio * (mu - m);
        }
        for (j, p) in per.iter().enumerate() {
            let Some((rj, gj)) = *p else { continue };
            let dy = old.my[j] - self.my[j];
            let into = out.c[j].iter_mut().zip(out.mj[j].iter_mut());
            let now = self.c[j].iter().zip(&self.mj[j]);
            let then = old.c[j].iter().zip(&old.mj[j]);
            for (((oc, om), (c, m)), (cu, mu)) in into.zip(now).zip(then) {
                let dz = mu - m;
                *oc = gj * c - rj * cu - rj * gj * dz * dy;
                *om = m - rj * dz;
            }
            out.my[j] = self.my[j] - rj * dy;
        }
        true
    }
}

impl Grams {
    /// The Gram that `g`'s targets read in `old`. They have only ever been
    /// split apart, never joined, so all of them read one Gram at any
    /// earlier time, and `g`'s rows up to its split are that Gram's.
    pub(super) fn ancestor<'a>(
        &self,
        g: usize,
        old_of: &[usize],
        old: &'a [Moments],
    ) -> Option<&'a Moments> {
        let j = self.of.iter().position(|&o| o == g)?;
        old.get(*old_of.get(j)?)
    }

    /// Each Gram with everything before the row the snapshot `old` precedes
    /// removed
    /// (`crate::truncated`; `f` the decay since it), and an empty one where
    /// nothing of it is left. A Gram made after the snapshot is truncated
    /// against its ancestor's there ([`Grams::ancestor`]).
    ///
    /// Into `out`, one Gram a live one, each written over in place
    /// ([`crate::window::truncated_into`]), so a view kept between solves
    /// allocates nothing.
    fn truncated_into(&self, old: &GramsSnap, f: f64, out: &mut Vec<EwCov>, work: &mut TruncWork) {
        if out.len() != self.grams.len() {
            out.clone_from(&self.grams);
        }
        for (g, (live, o)) in self.grams.iter().zip(out.iter_mut()).enumerate() {
            let cut = self
                .ancestor(g, &old.of, &old.grams)
                .is_some_and(|then| crate::window::truncated_into(live, then, f, o, work));
            if !cut {
                empty_into(live, o, work);
            }
        }
    }
}

/// `cov` with nothing in it -- no weight, zero moments -- written over `out`
/// in place ([`crate::window::emptied_into`]): what a Gram with no row
/// inside a window reads as.
fn empty_into(cov: &EwCov, out: &mut EwCov, work: &mut TruncWork) {
    crate::window::emptied_into(cov, cov.q_sum().map(|_| 0.0), out, work);
}

impl Acc {
    /// Whether the window since the snapshot `old` holds a row of positive
    /// weight of target `j`: the live count less the snapshot's, exact,
    /// where the weights' difference is a remainder that rounding leaves
    /// above 0 (docs/PLAN.md task 217). A window that holds none is empty
    /// for the target: it predicts and gates as a target never seen does.
    pub(super) fn holds_rows_of(&self, old: &AccSnap, j: usize) -> bool {
        self.cross.nj[j] > old.cross.nj[j]
    }

    /// The rows of positive weight of target `j` learned since the snapshot
    /// `old`: the live count less the snapshot's, exact, which a window's
    /// Kish size reads where its sum of squares keeps no digit
    /// (`crate::sqsum::window_rows`; PLAN 778).
    pub(super) fn window_rows_of(&self, old: &AccSnap, j: usize) -> u64 {
        self.cross.nj[j].saturating_sub(old.cross.nj[j])
    }

    /// Whether the window since the snapshot `old` holds a row of positive
    /// weight at all ([`Self::holds_rows_of`] over every row).
    pub(super) fn holds_rows(&self, old: &AccSnap) -> bool {
        self.cross.n > old.cross.n
    }

    /// The targets' part of [`Self::window_into`]: each one's weight inside
    /// the window, its shares of the live and the snapshot's sums, and the
    /// target moments there.
    fn window_targets_into(
        &self,
        old: &AccSnap,
        f: f64,
        wj: &mut Vec<f64>,
        per: &mut Vec<Option<(f64, f64)>>,
        tm: &mut Option<TargetMoments>,
    ) {
        let m = self.wj.len();
        wj.clear();
        wj.resize(m, 0.0);
        per.clear();
        per.resize(m, None);
        for j in 0..m {
            // The truncated weight is what makes a target's moments a mean
            // again; the test is `crate::truncated_mean`'s, and a window that
            // holds none of the target's rows is empty for it, whatever the
            // weights' difference leaves ([`Self::holds_rows_of`]).
            let wj_old = f * old.wj[j];
            let w = self.wj[j] - wj_old;
            if w > EMPTY_FRACTION * self.wj[j] && w.is_finite() && self.holds_rows_of(old, j) {
                wj[j] = w;
                per[j] = Some((wj_old / w, self.wj[j] / w));
            }
        }
        // The target moments where the snapshot carries them (docs/PLAN.md
        // task 136); a snapshot from before has none, and the Gram export
        // then says `None` until the ring has rolled over.
        match old.tm.as_ref() {
            Some(t) => {
                let into = tm.get_or_insert_with(|| TargetMoments::new(0));
                // A target's Kish sum with no digit left reads the window's
                // count of the target's rows (PLAN 778).
                let wj = &*wj;
                let counts = |j: usize| Some((wj[j], self.window_rows_of(old, j) as f64));
                self.tm.truncated_into(t, f, per, counts, into);
            }
            None => *tm = None,
        }
    }

    /// The accumulators with everything before the row the snapshot `old`
    /// precedes removed, `f` the decay since it, into `out`, written over in place once it has its
    /// shape: `false`, and `out` not to be read, where that is `None`. A
    /// solve under a window reads the view every time it runs, and formed
    /// afresh its Grams, cross-moments and target moments were 18 of a
    /// windowed `ewridge`'s 19 allocations a row at four features.
    pub(super) fn window_into(&self, old: &AccSnap, f: f64, out: &mut PrefixView) -> bool {
        if old.cross.w == 0.0 {
            return false;
        }
        let (m, k) = (self.wj.len(), self.cross.m.len());
        let PrefixView {
            grams,
            wj,
            cross,
            tm,
            per,
            work,
        } = out;
        self.window_targets_into(old, f, wj, per, tm);
        let cut = self.holds_rows(old) && self.cross.truncated_into(&old.cross, f, per, cross);
        if cut {
            self.grams.truncated_into(&old.grams, f, grams, work);
            // A slot with no spread in the window of the Gram a target
            // reads has none over the target's rows inside it either, so
            // no covariance with the target there (Cauchy-Schwarz): zero
            // exactly, where the subtraction left a remainder that a
            // ridge divides by its penalty. The Gram's zero is exact for
            // a feature that held one value over the window (PLAN task
            // 94, `crate::truncated`).
            for (j, p) in per.iter().enumerate() {
                let (Some(_), Some(gram)) = (p, grams.get(self.grams.of[j])) else {
                    continue;
                };
                for (i, c) in cross.c[j].iter_mut().enumerate() {
                    if gram.var(i) == 0.0 {
                        *c = 0.0;
                    }
                }
            }
            // And a target with no spread in the window has no
            // covariance with any slot there, by the same inequality.
            // Its variance is 0 where the subtraction cannot resolve it
            // (`TargetMoments::truncated`, `crate::truncated`'s bound),
            // and the cross-moments' remainder then is the target's mean
            // rounded at its level: with two rows of weight 1e100 at one
            // target value inside the window, slopes of 6.6e-4 at a
            // level of 1e8 where the rows give 1e-95 (docs/PLAN.md task
            // 217). The rows' slopes are at most the target's spread
            // over the feature's, so 0 moves a prediction by less than
            // the spread the window cannot resolve. A covariance above
            // every rounding it can hold says that the target did move, and
            // that its variance alone lost its digits, to a value far off
            // that has left the window: the covariances are then kept
            // ([`Self::target_moved`]; docs/PLAN.md task 981).
            if let Some(tm) = tm.as_ref() {
                for (j, p) in per.iter().enumerate() {
                    if p.is_none() || tm.vars()[j] != 0.0 {
                        continue;
                    }
                    let gram = grams.get(self.grams.of[j]);
                    if !gram.is_some_and(|g| self.target_moved(old, j, g, wj[j], &cross.c[j])) {
                        cross.c[j].iter_mut().for_each(|c| *c = 0.0);
                    }
                }
            }
        } else {
            if grams.len() != self.grams.grams.len() {
                grams.clone_from(&self.grams.grams);
            }
            for (live, o) in self.grams.grams.iter().zip(grams.iter_mut()) {
                empty_into(live, o, work);
            }
            wj.fill(0.0);
            Cross::reset(cross, m, k);
            if let Some(t) = tm.as_mut() {
                let n = t.means().len();
                TargetMoments::empty_into(t, n);
            }
        }
        true
    }

    /// Whether target `j`, whose variance over the window cannot be
    /// resolved, still moved inside it: whether its covariance `c` with any
    /// slot is above every rounding it can hold
    /// ([`crate::window::covariance_resolved`]; docs/PLAN.md task 981).
    /// `held` is the window of the Gram the target reads and `wr` the
    /// target's weight in it. Read only where the variance is 0, so an
    /// ordinary window never asks.
    #[cold]
    fn target_moved(&self, old: &AccSnap, j: usize, held: &EwCov, wr: f64, c: &[f64]) -> bool {
        use crate::window::{Side, covariance_resolved};
        let live = &self.grams.grams[self.grams.of[j]];
        let (now, then) = (&self.cross, &old.cross);
        let y = Side {
            mean: now.my[j],
            then: then.my[j],
            live: self.tm.vars()[j],
            left: 0.0,
        };
        // The Gram's rows hold the target's, so by weight its scatter is no
        // less than the slot's over the target's rows, under either
        // `target_gaps`.
        let (more, more_left) = (live.n_eff() / self.wj[j], held.n_eff() / wr);
        // Every row counts, the target's or not: one it is absent on rounds
        // its weight and the decay.
        let rows = self.cross.n.saturating_sub(old.cross.n);
        let g = self.wj[j] / wr;
        c.iter().enumerate().any(|(i, &c)| {
            let z = Side {
                mean: now.mj[j][i],
                then: then.mj[j][i],
                live: more * live.var(i),
                left: more_left * held.var(i),
            };
            covariance_resolved(c, g, z, y, rows)
        })
    }
}

/// What such a build wrote and read, for the tests of the reading.
#[cfg(test)]
impl Acc {
    /// The entry it kept of these sums, decayed by `lam`: of the means' low
    /// parts only the targets' own moments' are in it, which its subtraction
    /// read.
    pub(super) fn snapshot(&self, lam: f64) -> AccSnap {
        let mut old = AccSnap {
            tm: Some(self.tm.decayed(lam)),
            ..AccSnap::held(self, lam)
        };
        (old.cross.my_lo, old.cross.mj_lo) = Default::default();
        old.grams.grams.iter_mut().for_each(|g| g.m_lo.clear());
        old
    }

    /// [`Self::window_into`] a view of its own.
    pub(super) fn window(&self, old: &AccSnap, f: f64) -> Option<PrefixView> {
        let mut view = PrefixView::default();
        self.window_into(old, f, &mut view).then_some(view)
    }
}

#[cfg(test)]
impl Cross {
    pub(super) fn truncated(&self, old: &Self, f: f64, per: &[Option<(f64, f64)>]) -> Option<Self> {
        let mut out = Self::default();
        self.truncated_into(old, f, per, &mut out).then_some(out)
    }
}
