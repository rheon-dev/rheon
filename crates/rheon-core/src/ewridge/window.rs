//! `ewridge`'s hard window: its accumulators and residual variances as sums
//! of the window's own rows ([`crate::Stacks`]), pooled as
//! [`crate::gaps`]'s `window` module pools them. A target's residual
//! variance is a weighted mean of squares, `σ² = a σ²_1 + b σ²_2` over the
//! rows it had a residual on, and its rows' mean weight pools through their
//! decayed count, `m = (W1 + W2) / (W1/m1 + W2/m2)` ([`crate::own_size`]).

use super::*;
use crate::ewcov::pool::{no_weight, set};
use crate::gaps::{AccRow, Bounds, Older, pool_acc_words, sums_bytes};
use crate::window::{Aggregate, Closed, Kept, Late, Live, Offer, Packer, floats, pass};

/// The window's clock and the sums of its older rows; the model's own are of
/// its newest alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Windowed {
    pub(super) clock: f64,
    pub(super) snaps: crate::Stacks<RidgeMoments>,
    /// The learned row's residuals, a list kept between rows. Not state.
    #[serde(skip)]
    pub(super) resids: Kept<Vec<Option<f64>>>,
    /// The window's view a solve reads, kept between solves and written over
    /// ([`EwRidge::view_into`]). Not state.
    #[serde(skip)]
    pub(super) view: Kept<RidgeView>,
}

/// Every accumulator a fit is read from, over some of a window's rows: a row
/// alone where `acc` is one.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct RidgeMoments {
    acc: AccSnap,
    /// Per target, the weight of the rows it had a residual on, and the mean
    /// of the squares there, each over its row's deflator.
    wsig: Vec<f64>,
    sig2: Vec<f64>,
    /// Per target, its rows' mean weight ([`EwRidge::own_size`]), 1 where it
    /// holds none. Empty, and not written, where the fit reads none
    /// ([`sized`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    own_size: Vec<f64>,
}

crate::clone_fields!(RidgeMoments {
    acc,
    wsig,
    sig2,
    own_size
});

crate::pack_fields!(RidgeMoments {
    acc,
    wsig,
    sig2,
    own_size
}
const COUNTS: bool = true;

/// What [`EwRidge::older`] and [`EwRidge::window_unit`] read.
#[inline]
fn refill_counts(&mut self, from: &mut crate::Unpacker<'_>) {
    self.acc.refill_counts(from);
    pass(&mut self.wsig, from);
    pass(&mut self.sig2, from);
    crate::Pack::refill(&mut self.own_size, from);
});

/// The mean square of two sets of rows, `s1` and `s2` of weights `w1` and
/// `w2` above 0 between them.
#[inline]
fn pooled_square_mean((w1, s1): (f64, f64), (w2, s2): (f64, f64)) -> f64 {
    let w = w1 + w2;
    (w1 / w) * s1 + (w2 / w) * s2
}

/// The mean weight of the rows since a snapshot, from the weight and mean
/// weight of every row and of those before it: their decayed count is a
/// difference as their weight is, and where it is lost to its rounding the
/// mean over every row stands.
pub(super) fn unit_since((w, unit): (f64, f64), (then, unit_then): (f64, f64)) -> f64 {
    let (left, count) = (w - then, w / unit - then / unit_then);
    let m = left / count;
    if count > 0.0 && m.is_finite() && m > 0.0 {
        m
    } else {
        unit
    }
}

/// Whether the fit reads its rows' mean weight, which every entry of the
/// window then holds, so that none grows when the first weight other than 1
/// comes. (`ridge_scale` reads it too, and takes no window.)
fn sized(cfg: &super::EwRidgeCfg) -> bool {
    cfg.prior_weight.is_some()
}

/// The bytes a budget counts of one entry of the window over `n` Grams, `t`
/// targets and `k` slots, with each target's mean weight where `sized`.
fn entry_bytes(n: usize, t: usize, k: usize, sized: bool) -> usize {
    sums_bytes(n, t, k) + (2 + usize::from(sized)) * t * std::mem::size_of::<f64>()
}

impl crate::Footprint for RidgeMoments {
    fn footprint(&self) -> usize {
        crate::Footprint::footprint(&self.acc)
            + floats(&self.wsig)
            + floats(&self.sig2)
            + floats(&self.own_size)
    }
}

impl RidgeMoments {
    /// Per target, the weight and the mean square of its residuals.
    #[cfg(test)]
    pub(super) fn residuals(&self) -> (Vec<f64>, Vec<f64>) {
        (self.wsig.clone(), self.sig2.clone())
    }

    /// Whether this is an entry of a window of `m`'s, whose live sums are
    /// the finest parted: a row alone only where `row` says one may stand.
    fn fits(&self, m: &EwRidge, row: bool) -> bool {
        let (t, k) = (m.cfg.n_targets, m.cfg.k_total());
        let non_neg = |v: &f64| v.is_finite() && *v >= 0.0;
        self.acc.fits(t, k, &m.acc.grams.of, row)
            && self.wsig.len() == t
            && self.wsig.iter().all(non_neg)
            && self.sig2.len() == t
            && crate::own_size::fits(&self.own_size, t)
    }

    /// The same of a snapshot of a state saved before the window's sums were
    /// its own, which holds every row before one of its blocks.
    fn fits_prefix(&self, m: &EwRidge) -> bool {
        let (t, k) = (m.cfg.n_targets, m.cfg.k_total());
        self.acc.has_shape(t, k)
            && self.acc.lows_follow(&m.acc)
            && self.wsig.len() == t
            && self.sig2.len() == t
            && crate::own_size::fits(&self.own_size, t)
    }
}

impl Aggregate for RidgeMoments {
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool) {
        let by = f.first().copied().unwrap_or(1.0);
        let t = self.wsig.len();
        if other.wsig.len() != t {
            return;
        }
        if !(self.own_size.is_empty() && other.own_size.is_empty()) {
            // Read against the weights the two hold before they are added.
            let sizes = (0..t).map(|j| {
                crate::own_size::pooled(
                    (crate::own_size::of(&other.own_size, j), other.acc.weight(j)),
                    by,
                    (crate::own_size::of(&self.own_size, j), self.acc.weight(j)),
                )
            });
            self.own_size = sizes.collect();
        }
        self.acc.pool_in(&other.acc, f, older);
        for j in 0..t {
            let (w1, w2) = (self.wsig[j], by * other.wsig[j]);
            if no_weight(w2) {
                continue;
            }
            self.sig2[j] = pooled_square_mean((w2, other.sig2[j]), (w1, self.sig2[j]));
            self.wsig[j] = w1 + w2;
        }
    }

    fn emptied(&self) -> Self {
        let t = self.wsig.len();
        Self {
            acc: self.acc.emptied(),
            wsig: vec![0.0; t],
            sig2: vec![0.0; t],
            own_size: Vec::new(),
        }
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        let f = f.first().copied().unwrap_or(1.0);
        let Some(((w, d), (b_w, b_d))) = pool_acc_words(out, (newer, of), (block, its), f) else {
            return false;
        };
        // What follows: the residuals' weights and mean squares, no mean
        // weight of the rows' in either.
        let (&[t, t2, 0], &[b_t, b_t2, 0]) = (&of[d..], &its[b_d..]) else {
            return false;
        };
        if [t2, b_t, b_t2] != [t; 3] {
            return false;
        }
        let ((w1, s1), (w2, s2)) = (newer[w..].split_at(t), block[b_w..].split_at(t));
        let (w_out, s_out) = out[w..].split_at_mut(t);
        for j in 0..t {
            let theirs = f * w2[j];
            (w_out[j], s_out[j]) = if no_weight(theirs) {
                (w1[j], s1[j])
            } else {
                let s = pooled_square_mean((theirs, s2[j]), (w1[j], s1[j]));
                (w1[j] + theirs, s)
            };
        }
        true
    }
}

/// One learned row as a window's block.
#[derive(Clone, Copy)]
struct RowOf<'a> {
    acc: AccRow<'a>,
    /// Per target, its residual over the row's deflator, where the residual
    /// variance takes one.
    resids: &'a [Option<f64>],
    /// The row's own weight, where the fit reads the rows' mean weight.
    own: Option<f64>,
}

impl RowOf<'_> {
    fn square(&self, j: usize) -> Option<f64> {
        self.resids.get(j).copied().flatten().map(|r| r * r)
    }
}

impl Offer<RidgeMoments> for RowOf<'_> {
    fn bytes(&self) -> usize {
        let t = self.acc.of.len();
        self.acc.bytes() + (2 + usize::from(self.own.is_some())) * t * std::mem::size_of::<f64>()
    }

    fn write(&self, out: &mut Packer) {
        let t = self.acc.of.len();
        self.acc.write(out);
        out.dim(t);
        (0..t).for_each(|j| out.f64(self.square(j).map_or(0.0, |_| self.acc.w)));
        out.dim(t);
        (0..t).for_each(|j| out.f64(self.square(j).unwrap_or(0.0)));
        out.dim(self.own.map_or(0, |_| t));
        if let Some(own) = self.own {
            (0..t).for_each(|_| out.f64(own));
        }
    }

    fn into_snapshot(self) -> RidgeMoments {
        let t = self.acc.of.len();
        RidgeMoments {
            wsig: (0..t)
                .map(|j| self.square(j).map_or(0.0, |_| self.acc.w))
                .collect(),
            sig2: (0..t).map(|j| self.square(j).unwrap_or(0.0)).collect(),
            own_size: self.own.map_or_else(Vec::new, |own| vec![own; t]),
            acc: self.acc.owned(),
        }
    }
}

/// A row about to be learned, as the window takes it.
#[derive(Clone, Copy)]
pub(super) struct RidgeRow<'a> {
    pub(super) z: &'a [f64],
    pub(super) y: &'a [Option<f64>],
    /// Its weight, times the decay it has already taken where it is late.
    pub(super) w: f64,
    pub(super) resids: &'a [Option<f64>],
    /// The decay a late row has already taken.
    pub(super) age: Option<f64>,
}

impl RidgeRow<'_> {
    /// No row: the live sums beside a read.
    const NONE: Self = Self {
        z: &[],
        y: &[],
        w: 0.0,
        resids: &[],
        age: None,
    };
}

/// The model's own sums, of the window's newest rows, and the row about to be
/// learned.
pub(super) struct LiveOf<'a> {
    acc: &'a mut Acc,
    wsig: &'a mut [f64],
    sig2: &'a mut [f64],
    #[allow(clippy::box_collection)]
    own_size: &'a mut Option<Box<Vec<f64>>>,
    row: RidgeRow<'a>,
    /// Whether the fit reads its rows' mean weight.
    sized: bool,
    gaps: TargetGaps,
    lam: f64,
}

impl LiveOf<'_> {
    /// What the sums hold beside the accumulator's, written over `out`.
    fn set_own(&self, out: &mut RidgeMoments) {
        out.wsig.clear();
        out.wsig.extend(self.wsig.iter().map(|w| w * self.lam));
        set(&mut out.sig2, self.sig2);
        match self.own_size.as_deref() {
            Some(own) => set(&mut out.own_size, own),
            None => {
                out.own_size.clear();
                let n = if self.sized { self.wsig.len() } else { 0 };
                out.own_size.resize(n, 1.0);
            }
        }
    }
}

impl Live<RidgeMoments> for LiveOf<'_> {
    fn row(&self) -> impl Offer<RidgeMoments> + '_ {
        let RidgeRow {
            z,
            y,
            w,
            resids,
            age,
        } = self.row;
        let own = crate::own_size::own(w, age);
        RowOf {
            acc: AccRow {
                of: &self.acc.grams.of,
                z,
                y,
                w,
                gaps: self.gaps,
            },
            resids,
            own: self.sized.then_some(if own > 0.0 { own } else { 1.0 }),
        }
    }

    fn sums(&self) -> RidgeMoments {
        let mut out = RidgeMoments {
            acc: AccSnap::held(self.acc, self.lam),
            wsig: Vec::new(),
            sig2: Vec::new(),
            own_size: Vec::new(),
        };
        self.set_own(&mut out);
        out
    }

    fn sums_into(&self, out: &mut RidgeMoments) {
        out.acc.set_held(self.acc, self.lam);
        self.set_own(out);
    }

    fn clear(&mut self) {
        self.acc.clear_rows();
        self.wsig.fill(0.0);
        self.sig2.fill(0.0);
        *self.own_size = None;
    }
}

/// The accumulators a windowed fit reads: the model's own pooled with the
/// sums the window keeps of its older rows.
#[derive(Default)]
pub(super) struct RidgeView {
    /// A target with no row left in the window has weight 0 here, and then
    /// reports nothing (review 2026-09-12, C2).
    pub(super) acc: AccView,
    pub(super) sig2: Vec<f64>,
    closed: Closed<RidgeMoments>,
}

impl EwRidge {
    /// The window, and the model's side of a learned `row` beside it, at its
    /// step's decay `lam`.
    fn beside<'a>(
        &'a mut self,
        row: RidgeRow<'a>,
        lam: f64,
    ) -> (Option<&'a mut Windowed>, LiveOf<'a>) {
        let live = LiveOf {
            acc: &mut self.acc,
            wsig: &mut self.wsig,
            sig2: &mut self.sig2,
            own_size: &mut self.own_size,
            row,
            sized: sized(&self.cfg),
            gaps: self.cfg.target_gaps,
            lam,
        };
        (self.win.as_deref_mut(), live)
    }

    /// The window cut at a read at `now`; whether it moved.
    pub(super) fn settle_window(&mut self, now: crate::Stamp) -> bool {
        let (Some(win), mut live) = self.beside(RidgeRow::NONE, 1.0) else {
            return false;
        };
        win.snaps.settle(now, &mut live)
    }

    /// The model's own sums back to those of no row.
    pub(super) fn clear_rows(&mut self) {
        self.beside(RidgeRow::NONE, 1.0).1.clear();
    }

    pub(super) fn set_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let (Some(win), mut live) = self.beside(RidgeRow::NONE, 1.0) {
            win.snaps.set_budget(budget, &mut live);
        }
    }

    /// A step's side of the window and of the residual variances: the row
    /// given to the ring, and each target's squared residual, `resid_of` it,
    /// folded where the model's own sums learn the row. What is left of the
    /// row's weight for those.
    #[inline(never)]
    pub(super) fn window_step(
        &mut self,
        (z, y): (&[f64], &[Option<f64>]),
        (weight, age): (f64, Option<f64>),
        resid_of: impl Fn(usize) -> Option<f64>,
        (d_clock, lam): (f64, f64),
    ) -> f64 {
        let mut kept = (self.win.as_mut()).map_or_else(Kept::default, |w| w.resids.take());
        let resids = kept.get();
        resids.clear();
        // A square past the doubles teaches nothing ([`fold_resid`]).
        let square = |r: &f64| (r * r).is_finite();
        resids.extend((0..y.len()).map(|j| resid_of(j).filter(square)));
        let row = RidgeRow {
            z,
            y,
            w: weight,
            resids,
            age,
        };
        let learned = self.window_row(row, d_clock, lam);
        for (j, &r) in resids.iter().enumerate() {
            let r = r.filter(|_| learned > 0.0);
            fold_resid(&mut self.sig2[j], &mut self.wsig[j], r, lam, learned);
        }
        if let Some(win) = self.win.as_mut() {
            win.resids.put(kept);
        }
        learned
    }

    /// The learned row given to the window, before the model's own sums take
    /// it: what is left of its weight for them, 0 where the window keeps it
    /// among its older rows.
    fn window_row(&mut self, row: RidgeRow<'_>, d_clock: f64, lam: f64) -> f64 {
        let w = row.w;
        if self.win.is_none() {
            return w;
        }
        self.acc.part(row.y, w, self.cfg.target_gaps);
        let (Some(win), mut live) = self.beside(row, lam) else {
            return w;
        };
        if !win.snaps.next_is_late() {
            win.snaps.learn(&mut win.clock, d_clock, &[lam], &mut live);
            return w;
        }
        // A row older than the newest block, learned when its label came
        // (PLAN 670): taken into the block of its own time, with no step.
        let block = live.row().into_snapshot();
        let went = win.snaps.absorb_late(
            &[lam],
            &mut live,
            |_| None,
            |sums, f, _| {
                sums.pool_in(&block, &[1.0 / f[0]], true);
            },
        );
        if matches!(went, Late::Live { .. }) {
            w
        } else {
            0.0
        }
    }

    /// The window's rows that the model's own sums do not hold: `None` where
    /// they hold every row, and are then the window's to the bit.
    #[inline]
    pub(super) fn older(&self) -> Option<Older<'_>> {
        let win = self.win.as_deref()?;
        let (front, run) = win.snaps.parts();
        let front = front.map(|(s, f)| (&s.acc, f[0]));
        Older::of(front, run.map(|(s, f)| (&s.acc, f[0])))
    }

    /// The accumulators a fit is read from: the live ones, or -- with a
    /// `window` -- those pooled with the sums of the window's older rows.
    /// `None` where the live ones hold every row there is.
    pub(super) fn view(&self) -> Option<RidgeView> {
        let mut view = RidgeView::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// shape ([`AccView::set_pooled`]): `false`, and `view` not to be read,
    /// where that is `None`.
    pub(super) fn view_into(&self, view: &mut RidgeView) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let RidgeView { acc, sig2, closed } = view;
        let Some((f, older)) = win.snaps.closed(closed) else {
            return false;
        };
        if no_weight(f[0] * older.acc.weight_of_all()) {
            return false;
        }
        acc.set_pooled(&self.acc, &older.acc, f[0], win.snaps.rounding());
        sig2.clear();
        sig2.extend((0..self.cfg.n_targets).map(|j| {
            let (w1, w2) = (f[0] * older.wsig[j], self.wsig[j]);
            // A target with no row in the window has no residual there.
            if acc.wj[j] <= 0.0 || no_weight(w1 + w2) {
                0.0
            } else if no_weight(w1) {
                self.sig2[j]
            } else {
                // Below 0 only by the rounding a state's sums brought.
                let s = pooled_square_mean((w1, older.sig2[j]), (w2, self.sig2[j]));
                crate::solve::clamp_rounding(s)
            }
        }));
        true
    }

    /// Target `j`'s rows' mean weight over the rows its fit is read from
    /// ([`Self::own_size`]), the window's under one.
    pub(super) fn window_unit(&self, j: usize) -> f64 {
        let own = |s: &[f64]| crate::own_size::of(s, j);
        let live = (own(self.own_sizes()), self.acc.wj[j]);
        let Some(win) = self.win.as_deref() else {
            return live.0;
        };
        let part = |s: &RidgeMoments| (own(&s.own_size), s.acc.weight(j));
        let (front, run) = win.snaps.parts();
        // As the sums themselves are pooled: the front with the closed
        // blocks, and the two with the live.
        let older = match (front, run) {
            (None, None) => return live.0,
            (Some((s, f)), None) | (None, Some((s, f))) => (part(s), f[0]),
            (Some((s, f)), Some((run, to))) => {
                let (first, then) = (part(s), part(run));
                let m = crate::own_size::pooled(first, f[0], then);
                let f = crate::gaps::decay_into(f[0], first.1, then.1);
                ((m, f * first.1 + then.1), to[0])
            }
        };
        crate::own_size::pooled(older.0, older.1, live)
    }

    /// The bytes the budget counts of the window's next block, as the sums it
    /// becomes: with a Gram a target where `parts`.
    pub(super) fn entry_bytes(&self, parts: bool) -> usize {
        let t = self.cfg.n_targets;
        let n = self.acc.grams.grams.len();
        entry_bytes(
            if parts { n.max(t) } else { n },
            t,
            self.cfg.k_total(),
            sized(&self.cfg),
        )
    }

    /// Whether every sum the window keeps is of the model's shape.
    pub(super) fn window_fits(&self) -> bool {
        self.win.as_deref().is_none_or(|win| {
            if win.snaps.is_of_prefixes() {
                win.snaps.prefixes().all(|s| s.fits_prefix(self))
            } else {
                win.snaps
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
        let (decay, clock, t) = (self.cfg.decay, win.clock, self.cfg.n_targets);
        let all = Bounds::len(t, self.cfg.k_total());
        win.snaps.convert(1, all, |at, f, old, bounds| {
            let f = f.map_or_else(|| decay.factor(clock - at.clock), |f| f[0]);
            let whole = old.acc.is_empty();
            let acc = AccSnap::of_prefix(&self.acc, &old.acc, f, bounds);
            let (mut wsig, mut sig2) = (vec![0.0; t], vec![0.0; t]);
            for j in 0..t {
                if whole {
                    (wsig[j], sig2[j]) = (self.wsig[j], self.sig2[j]);
                } else if acc.weight(j) > 0.0
                    && let Some((w, s)) = crate::truncated_scalar(
                        self.wsig[j],
                        self.sig2[j],
                        old.wsig[j],
                        old.sig2[j],
                        f,
                    )
                {
                    (wsig[j], sig2[j]) = (w, s);
                }
            }
            let own_size = match self.own_sizes() {
                [] if sized(&self.cfg) => vec![1.0; t],
                [] => Vec::new(),
                sizes if whole => sizes.to_vec(),
                sizes => (0..t)
                    .map(|j| {
                        let then = crate::own_size::of(&old.own_size, j);
                        let then = (f * old.acc.weight(j), then);
                        unit_since((self.acc.wj[j], sizes[j]), then)
                    })
                    .collect(),
            };
            RidgeMoments {
                acc,
                wsig,
                sig2,
                own_size,
            }
        });
        self.win = Some(win);
        self.clear_rows();
        self.acc.set_runs_off();
    }
}
