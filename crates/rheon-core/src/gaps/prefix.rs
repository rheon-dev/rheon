//! What a state saved before a window's sums were its own needs to be read
//! once, on its load ([`AccSnap::of_prefix`]): each entry of its ring held
//! every row before one of the window's, and the window was the live sums
//! less that, by the pooling identity backwards, with a floor under each
//! number for the digits the difference had lost. The sums are kept as the
//! difference leaves them and the floors beside them, for the reads
//! ([`crate::window::since`] has the reason).

use super::*;
use crate::window::{EMPTY_FRACTION, Side, covariance_floor, raise};

/// Per target, the bounds kept of the rounding in its moments, in the units
/// of a sum: its variance's, and each of `k` slots' variance's and
/// covariance's with it.
#[derive(Clone, Copy)]
pub(crate) struct Bounds<'a> {
    pub(crate) y: f64,
    pub(crate) z: &'a [f64],
    pub(crate) c: &'a [f64],
}

impl<'a> Bounds<'a> {
    /// How many numbers the bounds of `t` targets are.
    pub(crate) fn len(t: usize, k: usize) -> usize {
        t * (1 + 2 * k)
    }

    /// Target `j`'s.
    pub(crate) fn of(all: &'a [f64], k: usize, j: usize) -> Self {
        let own = &all[j * (1 + 2 * k)..][..1 + 2 * k];
        let (z, c) = own[1..].split_at(k);
        Self { y: own[0], z, c }
    }
}

/// The accumulators inside a window as the live ones less a snapshot.
pub(super) struct Since {
    /// `None` for a Gram with no row inside.
    pub(super) grams: Vec<Option<EwCov>>,
    pub(super) wj: Vec<f64>,
    pub(super) cross: Cross,
    /// `None` where the state was saved before snapshots carried them.
    pub(super) tm: Option<TargetMoments>,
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
    pub(super) fn since(&self, old: &Self, f: f64, per: &[Option<(f64, f64)>]) -> Option<Self> {
        let w_old = f * old.w;
        let w = self.w - w_old;
        if w <= EMPTY_FRACTION * self.w || !w.is_finite() {
            return None;
        }
        let ratio = w_old / w;
        let mut out = Self::new(self.my.len(), self.m.len());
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
        Some(out)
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

    /// Each target's weight inside the window since the snapshot `old`, and
    /// its shares `(W_u/W_R, W/W_R)` of the snapshot's and the live sums.
    fn targets_since(&self, old: &AccSnap, f: f64) -> (Vec<f64>, Vec<Option<(f64, f64)>>) {
        let of = |j: usize| {
            // The truncated weight is what makes a target's moments a mean
            // again; the test is `crate::truncated_mean`'s, and a window that
            // holds none of the target's rows is empty for it, whatever the
            // weights' difference leaves ([`Self::holds_rows_of`]).
            let wj_old = f * old.wj[j];
            let w = self.wj[j] - wj_old;
            if w > EMPTY_FRACTION * self.wj[j] && w.is_finite() && self.holds_rows_of(old, j) {
                (w, Some((wj_old / w, self.wj[j] / w)))
            } else {
                (0.0, None)
            }
        };
        (0..self.wj.len()).map(of).unzip()
    }

    /// The accumulators of the rows learned since the snapshot `old`, `f` the
    /// decay since it; `None` where `old` holds no row, and these are all
    /// they are. `bounds` ([`Bounds`]) are raised to the rounding in them.
    pub(super) fn since(&self, old: &AccSnap, f: f64, bounds: &mut [f64]) -> Option<Since> {
        if old.cross.w == 0.0 {
            return None;
        }
        let (t, k) = (self.wj.len(), self.cross.m.len());
        let (wj, per) = self.targets_since(old, f);
        // A window that holds no learned row at all is empty, whatever the
        // weights' difference leaves.
        let cross = (self.cross.n > old.cross.n)
            .then(|| self.cross.since(&old.cross, f, &per))
            .flatten();
        let Some(mut cross) = cross else {
            let mut tm = TargetMoments::new(t);
            tm.none_without_rows(&vec![0.0; t]);
            return Some(Since {
                grams: vec![None; self.grams.grams.len()],
                wj: vec![0.0; t],
                cross: Cross::new(t, k),
                tm: old.tm.is_some().then_some(tm),
            });
        };
        // The target moments where the snapshot carries them (docs/PLAN.md
        // task 136).
        let tm = old.tm.as_ref().map(|then| {
            let mut out = TargetMoments::new(t);
            // A target's Kish sum with no digit left reads the window's count
            // of the target's rows (PLAN 778).
            let rows = |j: usize| self.cross.nj[j].saturating_sub(old.cross.nj[j]);
            let counts = |j: usize| Some((wj[j], rows(j) as f64));
            self.tm.truncated_into(then, f, &per, counts, &mut out);
            for (j, floor) in self.tm.floors(then, &per).into_iter().enumerate() {
                raise(&mut bounds[j * (1 + 2 * k)], wj[j], floor);
            }
            out
        });
        // Each Gram less its ancestor's there. A Gram made after the snapshot
        // is the difference of the two's rows too ([`Grams::ancestor`]).
        let mut own = vec![0.0; k];
        let grams: Vec<Option<EwCov>> = (self.grams.grams.iter().enumerate())
            .map(|(g, live)| {
                own.fill(0.0);
                let then = self.grams.ancestor(g, &old.grams.of, &old.grams.grams)?;
                let cut = crate::window::since(live, then, f, &mut own)?;
                for j in (0..t).filter(|&j| self.grams.of[j] == g) {
                    let of = &mut bounds[j * (1 + 2 * k)..][1..1 + k];
                    of.iter_mut().zip(&own).for_each(|(b, o)| *b = b.max(*o));
                }
                Some(cut)
            })
            .collect();
        for j in 0..t {
            let (Some((_, g)), Some(gram)) = (per[j], &grams[self.grams.of[j]]) else {
                continue;
            };
            // A slot that held one value over the window, as its run says,
            // has no covariance with any target there.
            for (i, c) in cross.c[j].iter_mut().enumerate() {
                if gram.var(i) == 0.0 {
                    *c = 0.0;
                }
            }
            let of = &mut bounds[j * (1 + 2 * k)..][1 + k..][..k];
            for (i, b) in of.iter_mut().enumerate() {
                let floor = self.covariance_floor(old, (j, i), gram, (wj[j], g));
                raise(b, wj[j], floor);
            }
        }
        Some(Since {
            grams,
            wj,
            cross,
            tm,
        })
    }

    /// What rounding can leave in target `j`'s covariance with slot `i` over
    /// the window ([`crate::window::covariance_floor`]): a target whose
    /// variance has no digit left did move inside the window where a
    /// covariance of its is above this (docs/PLAN.md task 981). `held` is the
    /// window of the Gram the target reads, `wr` the target's weight in it
    /// and `g` the live weight over that.
    fn covariance_floor(
        &self,
        old: &AccSnap,
        (j, i): (usize, usize),
        held: &EwCov,
        (wr, g): (f64, f64),
    ) -> f64 {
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
        let z = Side {
            mean: now.mj[j][i],
            then: then.mj[j][i],
            live: more * live.var(i),
            left: more_left * held.var(i).max(0.0),
        };
        // Every row counts, the target's or not: one it is absent on rounds
        // its weight and the decay.
        let rows = now.n.saturating_sub(then.n);
        let floor = covariance_floor(g, z, y, rows);
        if floor.is_nan() { f64::INFINITY } else { floor }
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

    /// The window since `old` as the first read after a load has it: `old`
    /// made the window's sums ([`AccSnap::of_prefix`]), pooled with live sums
    /// of no row.
    pub(super) fn window(&self, old: &AccSnap, f: f64) -> AccView {
        let mut bounds = vec![0.0; Bounds::len(self.wj.len(), self.cross.m.len())];
        let older = AccSnap::of_prefix(self, old, f, &mut bounds);
        let mut live = self.clone();
        live.clear_rows();
        let mut view = AccView::default();
        view.set_pooled(&live, &older, 1.0, Some((1.0, &bounds)));
        view
    }
}
