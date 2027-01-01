//! `lasso`'s hard window: its accumulators and each target's selection
//! errors as sums of the window's own rows ([`crate::Stacks`]), pooled as
//! [`crate::gaps`]'s `window` module pools them, and `ewridge`'s. The
//! selection ages by a decay of its own, so the window keeps two running
//! products. A path point's error is a weighted mean of squares over the rows
//! it was scored on, infinite where it was scored on none of them: it is then
//! never the least.

use super::*;
use crate::ewcov::pool::no_weight;
use crate::gaps::{AccRow, Bounds, Older, pool_acc_words, sums_bytes};
use crate::window::{Aggregate, Closed, Kept, Late, Live, Offer, Packer, floats};

/// The window's clock and the sums of its older rows; the model's own are of
/// its newest alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Windowed {
    pub(super) clock: f64,
    pub(super) snaps: crate::Stacks<LassoMoments>,
    /// The rows of positive weight learned, per target and then over every
    /// row: more than the window holds once one has aged out of it.
    #[serde(default)]
    pub(super) learned: Vec<u64>,
    /// Per target, whether the selection has ever scored a row of it; empty,
    /// and not written, while it has scored none ([`Lasso::unscored_choice`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) judged: Vec<bool>,
    /// The learned row's selection errors, lists kept between rows. Not
    /// state.
    #[serde(skip)]
    pub(super) scored: Kept<Scored>,
}

/// Every accumulator the path is read from, over some of a window's rows: a
/// row alone where `acc` is one.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct LassoMoments {
    pub(super) acc: AccSnap,
    pub(super) sel_w: Vec<f64>,
    pub(super) sel_err: Vec<Vec<f64>>,
}

crate::clone_fields!(LassoMoments {
    acc,
    sel_w,
    sel_err
});

crate::pack_fields!(LassoMoments {
    acc,
    sel_w,
    sel_err
}
const COUNTS: bool = true;

/// What [`Lasso::older`] and [`Lasso::window_sel_err`] read.
#[inline]
fn refill_counts(&mut self, from: &mut crate::Unpacker<'_>) {
    self.acc.refill_counts(from);
    crate::Pack::refill(&mut self.sel_w, from);
    crate::Pack::refill(&mut self.sel_err, from);
});

/// A row's selection errors: per target the weight the selection scored it
/// at, 0 where it did not, and per path point the error there, infinite where
/// its square is no number.
#[derive(Debug, Default, Clone)]
pub(super) struct Scored {
    pub(super) w: Vec<f64>,
    pub(super) err: Vec<f64>,
}

impl Scored {
    pub(super) fn clear(&mut self) {
        self.w.clear();
        self.err.clear();
    }

    /// The next target's: its value where the selection scores it, against
    /// `pred`, one a path point, at the selection's weight `w`.
    pub(super) fn push(&mut self, y: Option<f64>, pred: &[f64], w: f64) {
        let from = self.err.len();
        self.err.extend(pred.iter().map(|p| {
            y.map(|y| y - p)
                .filter(|e| (e * e).is_finite())
                .unwrap_or(f64::INFINITY)
        }));
        let any = self.err[from..].iter().any(|e| e.is_finite());
        self.w.push(if any { w } else { 0.0 });
    }
}

/// The mean error of two sets of rows, `e1` and `e2` of weights `w1` and `w2`
/// above 0 between them, one infinite where it scored none.
#[inline]
fn pooled_error((w1, e1): (f64, f64), (w2, e2): (f64, f64)) -> f64 {
    if no_weight(w1) || e1 == f64::INFINITY {
        e2
    } else if no_weight(w2) || e2 == f64::INFINITY {
        e1
    } else {
        let w = w1 + w2;
        (w1 / w) * e1 + (w2 / w) * e2
    }
}

/// The bytes a budget counts of one entry of the window: `n` Grams, `t`
/// targets, `k` slots and `np` path points.
fn entry_bytes(n: usize, t: usize, k: usize, np: usize) -> usize {
    sums_bytes(n, t, k) + t * (1 + np) * std::mem::size_of::<f64>()
}

impl crate::Footprint for LassoMoments {
    fn footprint(&self) -> usize {
        crate::Footprint::footprint(&self.acc)
            + floats(&self.sel_w)
            + self.sel_err.iter().map(|v| floats(v)).sum::<usize>()
    }
}

impl LassoMoments {
    /// Whether this is an entry of a window of `m`'s, whose live sums are
    /// the finest parted: a row alone only where `row` says one may stand.
    fn fits(&self, m: &Lasso, row: bool) -> bool {
        let (t, k, np) = (m.cfg.n_targets, m.cfg.k_total(), m.cfg.n_lambdas());
        let brought = (m.win.as_ref()).is_some_and(|w| w.snaps.rounding().is_some());
        self.acc.fits(t, k, &m.acc.grams.of, row)
            && self.sel_w.len() == t
            && self.sel_w.iter().all(|w| w.is_finite() && *w >= 0.0)
            && self.sel_err.len() == t
            && self.sel_err.iter().all(|e| e.len() == np)
            // Below 0 only by the rounding a state's sums brought.
            && self.sel_err.iter().flatten().all(|e| *e >= 0.0 || brought && e.is_finite())
    }

    /// The same of a snapshot of a state saved before the window's sums were
    /// its own, which holds every row before one of its blocks.
    fn fits_prefix(&self, m: &Lasso) -> bool {
        let (t, k, np) = (m.cfg.n_targets, m.cfg.k_total(), m.cfg.n_lambdas());
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        self.acc.has_shape(t, k)
            && self.acc.lows_follow(&m.acc)
            && self.acc.has_valid_weights()
            && self.sel_w.len() == t
            && self.sel_w.iter().copied().all(non_neg)
            && self.sel_err.len() == t
            && self.sel_err.iter().all(|e| e.len() == np)
            && self.sel_err.iter().flatten().copied().all(non_neg)
    }
}

impl Aggregate for LassoMoments {
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool) {
        self.acc.pool_in(&other.acc, f, older);
        let f = f.get(1).copied().unwrap_or(1.0);
        let theirs = other.sel_w.iter().zip(&other.sel_err);
        for ((w, err), (&w2, err2)) in self.sel_w.iter_mut().zip(&mut self.sel_err).zip(theirs) {
            let w2 = f * w2;
            if no_weight(w2) {
                continue;
            }
            for (e, &e2) in err.iter_mut().zip(err2) {
                *e = pooled_error((w2, e2), (*w, *e));
            }
            *w += w2;
        }
    }

    fn emptied(&self) -> Self {
        Self {
            acc: self.acc.emptied(),
            sel_w: vec![0.0; self.sel_w.len()],
            sel_err: self.sel_err.iter().map(|e| vec![0.0; e.len()]).collect(),
        }
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        let &[by, sel] = f else { return false };
        let Some(((w, d), (b_w, b_d))) = pool_acc_words(out, (newer, of), (block, its), by) else {
            return false;
        };
        // What follows in both: the selection's weights, and its errors, a
        // list a target.
        let (of, its) = (&of[d..], &its[b_d..]);
        let (&[t, t2, ref nps @ ..], true) = (of, of == its) else {
            return false;
        };
        let np = nps.first().copied().unwrap_or(0);
        if t != t2 || nps.len() != t || nps.iter().any(|&n| n != np) {
            return false;
        }
        let ((w1, e1), (w2, e2)) = (newer[w..].split_at(t), block[b_w..].split_at(t));
        let (w_out, e_out) = out[w..].split_at_mut(t);
        for j in 0..t {
            let (at, theirs) = (j * np..(j + 1) * np, sel * w2[j]);
            let (into, own) = (&mut e_out[at.clone()], &e1[at.clone()]);
            if no_weight(theirs) {
                into.copy_from_slice(own);
                w_out[j] = w1[j];
                continue;
            }
            for ((o, &e1), &e2) in into.iter_mut().zip(own).zip(&e2[at]) {
                *o = pooled_error((theirs, e2), (w1[j], e1));
            }
            w_out[j] = w1[j] + theirs;
        }
        true
    }
}

/// One learned row as a window's block.
#[derive(Clone, Copy)]
struct RowOf<'a> {
    acc: AccRow<'a>,
    /// [`Scored`]'s two lists.
    sel_w: &'a [f64],
    errs: &'a [f64],
    /// The path's points.
    np: usize,
}

impl RowOf<'_> {
    /// Target `j`'s weight in the selection, and its errors.
    fn target(&self, j: usize) -> (f64, impl Iterator<Item = f64> + '_) {
        let w = self.sel_w.get(j).copied().unwrap_or(0.0);
        let err = move |li: usize| {
            if w > 0.0 {
                let e = self.errs[j * self.np + li];
                e * e
            } else {
                0.0
            }
        };
        (w, (0..self.np).map(err))
    }
}

impl Offer<LassoMoments> for RowOf<'_> {
    fn bytes(&self) -> usize {
        self.acc.bytes() + self.acc.of.len() * (1 + self.np) * std::mem::size_of::<f64>()
    }

    fn write(&self, out: &mut Packer) {
        let t = self.acc.of.len();
        self.acc.write(out);
        out.dim(t);
        (0..t).for_each(|j| out.f64(self.target(j).0));
        out.dim(t);
        for j in 0..t {
            out.dim(self.np);
            self.target(j).1.for_each(|e| out.f64(e));
        }
    }

    fn into_snapshot(self) -> LassoMoments {
        let t = self.acc.of.len();
        LassoMoments {
            sel_w: (0..t).map(|j| self.target(j).0).collect(),
            sel_err: (0..t).map(|j| self.target(j).1.collect()).collect(),
            acc: self.acc.owned(),
        }
    }
}

/// A row about to be learned, as the window takes it.
#[derive(Clone, Copy)]
struct LassoRow<'a> {
    z: &'a [f64],
    y: &'a [Option<f64>],
    w: f64,
    sel_w: &'a [f64],
    errs: &'a [f64],
}

impl LassoRow<'_> {
    /// No row: the live sums beside a read.
    const NONE: Self = Self {
        z: &[],
        y: &[],
        w: 0.0,
        sel_w: &[],
        errs: &[],
    };
}

/// The model's own sums, of the window's newest rows, and the row about to be
/// learned.
struct LiveOf<'a> {
    acc: &'a mut Acc,
    sel_w: &'a mut [f64],
    sel_err: &'a mut [Vec<f64>],
    row: LassoRow<'a>,
    np: usize,
    gaps: crate::gaps::TargetGaps,
    lams: [f64; 2],
}

impl Live<LassoMoments> for LiveOf<'_> {
    fn row(&self) -> impl Offer<LassoMoments> + '_ {
        RowOf {
            acc: AccRow {
                of: &self.acc.grams.of,
                z: self.row.z,
                y: self.row.y,
                w: self.row.w,
                gaps: self.gaps,
            },
            sel_w: self.row.sel_w,
            errs: self.row.errs,
            np: self.np,
        }
    }

    fn sums(&self) -> LassoMoments {
        LassoMoments {
            acc: AccSnap::held(self.acc, self.lams[0]),
            sel_w: self.sel_w.iter().map(|w| w * self.lams[1]).collect(),
            sel_err: self.sel_err.to_vec(),
        }
    }

    fn sums_into(&self, out: &mut LassoMoments) {
        out.acc.set_held(self.acc, self.lams[0]);
        out.sel_w.clear();
        out.sel_w
            .extend(self.sel_w.iter().map(|w| w * self.lams[1]));
        out.sel_err.resize(self.sel_err.len(), Vec::new());
        for (out, own) in out.sel_err.iter_mut().zip(self.sel_err.iter()) {
            out.clone_from(own);
        }
    }

    fn clear(&mut self) {
        self.acc.clear_rows();
        self.sel_w.fill(0.0);
        self.sel_err.iter_mut().for_each(|e| e.fill(0.0));
    }
}

/// The accumulators a windowed path is fitted from: the model's own pooled
/// with the sums the window keeps of its older rows. The selection reads its
/// errors a target at a time ([`Lasso::window_sel_err`]).
#[derive(Default)]
pub(super) struct LassoView {
    pub(super) acc: AccView,
    closed: Closed<LassoMoments>,
}

impl Lasso {
    /// The window, and the model's side of a learned `row` beside it, at its
    /// step's decays `lams`.
    fn beside<'a>(
        &'a mut self,
        row: LassoRow<'a>,
        lams: [f64; 2],
    ) -> (Option<&'a mut Windowed>, LiveOf<'a>) {
        let live = LiveOf {
            acc: &mut self.acc,
            sel_w: &mut self.sel_w,
            sel_err: &mut self.sel_err,
            row,
            np: self.cfg.n_lambdas(),
            gaps: self.cfg.target_gaps,
            lams,
        };
        (self.win.as_mut(), live)
    }

    /// The window cut at a read at `now`; whether it moved.
    pub(super) fn settle_window(&mut self, now: crate::Stamp) -> bool {
        let (Some(win), mut live) = self.beside(LassoRow::NONE, [1.0; 2]) else {
            return false;
        };
        win.snaps.settle(now, &mut live)
    }

    /// The model's own sums back to those of no row.
    pub(super) fn clear_rows(&mut self) {
        self.beside(LassoRow::NONE, [1.0; 2]).1.clear();
    }

    pub(super) fn set_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let (Some(win), mut live) = self.beside(LassoRow::NONE, [1.0; 2]) {
            win.snaps.set_budget(budget, &mut live);
        }
    }

    /// The buffer a windowed row's selection errors are written in.
    pub(super) fn scored_buffer(&mut self) -> Kept<Scored> {
        (self.win.as_mut()).map_or_else(Kept::default, |w| w.scored.take())
    }

    pub(super) fn keep_scored(&mut self, kept: Kept<Scored>) {
        if let Some(win) = self.win.as_mut() {
            win.scored.put(kept);
        }
    }

    /// A step's side of the window and of the selection: the learned row,
    /// its features in `zbuf`, given to the ring, its errors `scored` folded
    /// where the model's own sums learn it, and each target's penalty chosen
    /// on the errors inside the window. Whether those sums learn the row, or
    /// the window keeps it among its older ones.
    pub(super) fn window_step(
        &mut self,
        y: &[Option<f64>],
        w: f64,
        scored: &Scored,
        (d_clock, lams): (f64, [f64; 2]),
    ) -> bool {
        let z = std::mem::take(&mut self.zbuf);
        let row = LassoRow {
            z: &z,
            y,
            w,
            sel_w: &scored.w,
            errs: &scored.err,
        };
        let learned = self.window_row(row, d_clock, lams);
        self.zbuf = z;
        if let Some(win) = self.win.as_mut()
            && scored.w.iter().any(|&w| w > 0.0)
        {
            win.judged.resize(scored.w.len(), false);
            let judged = win.judged.iter_mut().zip(&scored.w);
            judged.for_each(|(seen, &w)| *seen |= w > 0.0);
        }
        let np = self.cfg.n_lambdas();
        for (j, &w_sel) in scored.w.iter().enumerate() {
            let errs = &scored.err[j * np..(j + 1) * np];
            let aged = lams[1] * self.sel_w[j];
            if learned && w_sel > 0.0 {
                let w_new = aged + w_sel;
                let (a, b) = (aged / w_new, w_sel / w_new);
                for (s, &e) in self.sel_err[j].iter_mut().zip(errs) {
                    // A point its own rows have not scored has no mean yet.
                    *s = if a == 0.0 || *s == f64::INFINITY {
                        e * e
                    } else if e == f64::INFINITY {
                        *s
                    } else {
                        a * *s + b * e * e
                    };
                }
                self.sel_w[j] = w_new;
            } else {
                self.sel_w[j] = aged;
            }
            // Chosen again on every row, scored or not, since the rows inside
            // the window change on every row (PLAN task 95). A point this row
            // could not score is out of the choice on it.
            let out = |li: usize| w_sel > 0.0 && errs[li] == f64::INFINITY;
            if let Some(best) = self.window_sel_err(j).and_then(|e| least(&e, out)) {
                self.sel_idx[j] = best;
            }
        }
        learned
    }

    /// The learned row given to the window, before the model's own sums take
    /// it: whether those learn it too.
    fn window_row(&mut self, row: LassoRow<'_>, d_clock: f64, lams: [f64; 2]) -> bool {
        self.acc.part(row.y, row.w, self.cfg.target_gaps);
        let (Some(win), mut live) = self.beside(row, lams) else {
            return true;
        };
        if row.w > 0.0 {
            win.count(row.y);
        }
        if !win.snaps.next_is_late() {
            win.snaps.learn(&mut win.clock, d_clock, &lams, &mut live);
            return true;
        }
        // A row older than the newest block, learned when its label came
        // (PLAN 670): taken into the block of its own time, with no step.
        let block = live.row().into_snapshot();
        let went = win.snaps.absorb_late(
            &lams,
            &mut live,
            |_| None,
            |sums, f, _| {
                sums.pool_in(&block, &[1.0 / f[0], 1.0 / f[1]], true);
            },
        );
        matches!(went, Late::Live { .. })
    }

    /// The window's rows that the model's own sums do not hold: `None` where
    /// they hold every row, and are then the window's to the bit.
    #[inline]
    pub(super) fn older(&self) -> Option<Older<'_>> {
        let win = self.win.as_ref()?;
        let (front, run) = win.snaps.parts();
        let front = front.map(|(s, f)| (&s.acc, f[0]));
        Older::of(front, run.map(|(s, f)| (&s.acc, f[0])))
    }

    /// The accumulators the path is fitted from: the live ones, or -- with a
    /// `window` -- those pooled with the sums of the window's older rows
    /// ([`EwRidge::view`](crate::EwRidge)'s reading of the same
    /// accumulators). `None` where the live ones hold every row there is.
    pub(super) fn view(&self) -> Option<LassoView> {
        let mut view = LassoView::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// shape ([`AccView::set_pooled`]): `false`, and `view` not to be read,
    /// where that is `None`.
    pub(super) fn view_into(&self, view: &mut LassoView) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let LassoView { acc, closed } = view;
        let Some((f, older)) = win.snaps.closed(closed) else {
            return false;
        };
        if no_weight(f[0] * older.acc.weight_of_all()) {
            return false;
        }
        acc.set_pooled(&self.acc, &older.acc, f[0], win.snaps.rounding());
        true
    }

    /// Target `j`'s selection errors inside the window as it stands: the
    /// live ones where they are all there are. `None`, and the choice stands,
    /// where the window holds no scored row of it: the errors of rows the
    /// window has dropped choose nothing (review 2026-09-25).
    ///
    /// The live errors are lent, not copied: the choice reads them once for
    /// an argmin, and a copy was an allocation per target per row (task
    /// 270, C-2).
    pub(super) fn window_sel_err(&self, j: usize) -> Option<Cow<'_, [f64]>> {
        let live = (self.sel_w[j], self.sel_err[j].as_slice());
        let Some(win) = self.win.as_ref() else {
            return Some(Cow::Borrowed(live.1));
        };
        let of = |s: &'_ LassoMoments| s.sel_w[j];
        let (front, run) = win.snaps.parts();
        // As the sums are pooled: the front with the closed blocks, and the
        // two with the live.
        let (w_front, w_run) = (
            front.map_or(0.0, |(s, f)| f[1] * of(s)),
            run.map_or(0.0, |(s, _)| of(s)),
        );
        let to = run.map_or(1.0, |(_, f)| f[1]);
        let w_older = to * (w_front + w_run);
        if no_weight(w_older) {
            return (live.0 > 0.0).then_some(Cow::Borrowed(live.1));
        }
        let at = |p: crate::window::Part<'_, LassoMoments>, li: usize| {
            p.map_or(f64::INFINITY, |(s, _)| s.sel_err[j][li])
        };
        let pooled = |li: usize| {
            let older = pooled_error((w_front, at(front, li)), (w_run, at(run, li)));
            // Below 0 only by the rounding a state's sums brought.
            crate::solve::clamp_rounding(pooled_error((w_older, older), (live.0, live.1[li])))
        };
        Some(Cow::Owned((0..live.1.len()).map(pooled).collect()))
    }

    /// Whether target `j`'s penalty is the path's first: a row has left the
    /// window, and the selection has scored none of the target's so far, as
    /// where the window holds too few for a fit that could be scored. Every
    /// error is then a mean over no row, and of penalties that tie the choice
    /// is the heaviest, which a window too short to tell them apart serves
    /// best.
    pub(super) fn unscored_choice(&self, j: usize) -> bool {
        let judged = |w: &Windowed| w.judged.get(j) == Some(&true);
        self.win.as_ref().is_some_and(|w| !judged(w))
    }

    /// The weight [`Self::window_sel_err`]'s errors are means over.
    #[cfg(test)]
    pub(super) fn window_sel_weight(&self, j: usize) -> f64 {
        let (front, run) = self.win.as_ref().unwrap().snaps.parts();
        let to = run.map_or(1.0, |(_, f)| f[1]);
        let older = front.map_or(0.0, |(s, f)| f[1] * s.sel_w[j]);
        to * (older + run.map_or(0.0, |(s, _)| s.sel_w[j])) + self.sel_w[j]
    }

    /// Whether a row of Gram `g` has aged out of the window: one that has
    /// holds its span's rows however long the stream.
    pub(super) fn at_limit(&self, g: usize) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let older = self.older();
        let t = self.cfg.n_targets;
        let left = |i: usize, live: u64, then: Option<u64>| {
            win.learned
                .get(i)
                .is_some_and(|&n| n > live + then.unwrap_or(0))
        };
        if self.cfg.target_gaps == crate::gaps::TargetGaps::Pairwise {
            return left(t, self.acc.cross.n, older.map(|o| o.rows()));
        }
        (0..t)
            .filter(|&j| self.acc.grams.of[j] == g)
            .any(|j| left(j, self.acc.cross.nj[j], older.map(|o| o.rows_of(j))))
    }

    /// The bytes the budget counts of the window's next block, as the sums it
    /// becomes: with a Gram a target where `parts`.
    pub(super) fn entry_bytes(&self, parts: bool) -> usize {
        let (n, t) = (self.acc.grams.grams.len(), self.cfg.n_targets);
        let n = if parts { n.max(t) } else { n };
        entry_bytes(n, t, self.cfg.k_total(), self.cfg.n_lambdas())
    }

    /// [`crate::OnlineModel::window_could_outgrow`]: a Gram a target where a
    /// row can part them; and every block as many Grams as the live sums
    /// have, which one learned before they parted has from the next turn-over
    /// on.
    pub(super) fn could_outgrow(&self, rows: usize, growth: crate::WindowGrowth) -> Option<usize> {
        let win = self.win.as_ref()?;
        let parts = growth.parts && self.cfg.target_gaps != crate::gaps::TargetGaps::Pairwise;
        let (next, most) = (self.entry_bytes(false), self.entry_bytes(parts));
        win.snaps.could_outgrow(rows, next, most)
    }

    /// Whether every sum the window keeps is one a stream writes, of the
    /// model's shape.
    pub(super) fn window_fits(&self) -> bool {
        let t = self.cfg.n_targets;
        self.win.as_ref().is_none_or(|win| {
            win.clock.is_finite()
                && win.clock >= 0.0
                && if win.snaps.is_of_prefixes() {
                    win.snaps.prefixes().all(|s| s.fits_prefix(self))
                } else {
                    (win.learned.is_empty() || win.learned.len() == t + 1)
                        && (win.judged.is_empty() || win.judged.len() == t)
                        && win
                            .snaps
                            .rounding_fits(Bounds::len(self.cfg.n_targets, self.cfg.k_total()))
                        && win.snaps.iter().all(|(s, row)| s.fits(self, row))
                }
        })
    }

    /// The window of a state saved before its sums were its own made one
    /// whose are: each snapshot, every row before one of its blocks, becomes
    /// the sums from that block on, by the subtraction the state was read by,
    /// so the first read after the load is the one it would have made.
    pub(super) fn convert_window(&mut self) {
        let Some(mut win) = self.win.take() else {
            return;
        };
        if !win.snaps.is_of_prefixes() {
            self.win = Some(win);
            return;
        }
        let (decay, select, clock) = (self.cfg.decay, self.select_decay(), win.clock);
        let none = vec![0.0; self.cfg.n_lambdas()];
        let all = Bounds::len(self.cfg.n_targets, self.cfg.k_total());
        win.snaps.convert(2, all, |at, f, old, bounds| {
            let since = clock - at.clock;
            let (f, sel) = f.map_or_else(
                || (decay.factor(since), select.factor(since)),
                |f| (f[0], f[1]),
            );
            let acc = AccSnap::of_prefix(&self.acc, &old.acc, f, bounds);
            let of = |j: usize| {
                let live = (self.sel_w[j], &self.sel_err[j]);
                if old.sel_w[j] == 0.0 {
                    return (live.0, live.1.clone());
                }
                // Unscored rows leave the errors as they stood and their
                // weight to decay, to a remainder below the normal range
                // (PLAN 1143).
                let unscored =
                    live.0.is_subnormal() && live.0 <= old.sel_w[j] && *live.1 == old.sel_err[j];
                (acc.weight(j) > 0.0 && !unscored)
                    .then(|| {
                        crate::truncated_mean(live.0, live.1, old.sel_w[j], &old.sel_err[j], sel)
                    })
                    .flatten()
                    .unwrap_or_else(|| (0.0, none.clone()))
            };
            let (sel_w, sel_err) = (0..self.cfg.n_targets).map(of).unzip();
            LassoMoments {
                acc,
                sel_w,
                sel_err,
            }
        });
        win.learned = self.acc.cross.nj.clone();
        win.learned.push(self.acc.cross.n);
        if self.sel_w.iter().any(|&w| w > 0.0) {
            win.judged = self.sel_w.iter().map(|&w| w > 0.0).collect();
        }
        self.win = Some(win);
        self.clear_rows();
        self.acc.set_runs_off();
    }
}

impl Windowed {
    pub(super) fn new(snaps: crate::Stacks<LassoMoments>) -> Self {
        Self {
            clock: 0.0,
            snaps,
            learned: Vec::new(),
            judged: Vec::new(),
            scored: Kept::default(),
        }
    }

    /// Count a learned row of the targets present in `y`.
    fn count(&mut self, y: &[Option<f64>]) {
        let t = y.len();
        self.learned.resize(t + 1, 0);
        for (n, y) in self.learned.iter_mut().zip(y) {
            *n += u64::from(y.is_some());
        }
        self.learned[t] += 1;
    }
}
